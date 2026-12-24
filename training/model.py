"""ESM-2 with normalized residue means. No trainable pooling or auxiliary projection."""
from contextlib import nullcontext
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEMPERATURE = 0.1


class Retriever(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        if getattr(backbone, 'contact_head', None) is not None:
            backbone.contact_head.requires_grad_(False)

    @classmethod
    def pretrained(cls, path):
        from transformers import EsmModel
        backbone = EsmModel.from_pretrained(path, local_files_only=True,
                                           add_pooling_layer=False, torch_dtype=torch.float32)
        backbone.config.use_cache = False
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return cls(backbone)

    def forward(self, inputs):
        with amp(inputs['input_ids'].device):
            hidden = self.backbone(input_ids=inputs['input_ids'],
                                   attention_mask=inputs['attention_mask']).last_hidden_state
        weights = inputs['residue_mask'].unsqueeze(-1).float()
        if not weights.any(dim=1).all():
            raise ValueError('No valid residues')
        return (F.normalize(hidden.float(), dim=-1) * weights).sum(1) / weights.sum(1)


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def packed_chunks(ids, tokens, max_proteins=8, token_budget=8192):
    """Length-sort without changing sample identity; no sequence is cropped here."""
    order = sorted(range(len(ids)), key=lambda j: len(tokens[int(ids[j])]))
    chunk = []
    longest = 0
    for position in order:
        length = len(tokens[int(ids[position])])
        if chunk and (len(chunk) >= max_proteins or max(longest, length) * (len(chunk) + 1) > token_budget):
            yield chunk
            chunk, longest = [], 0
        chunk.append(position)
        longest = max(longest, length)
    if chunk:
        yield chunk


def token_batch(ids, tokens, pad_id, special_ids, device):
    rows = [tokens[int(i)].long() for i in ids]
    x = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad_id).to(device)
    attention = x.ne(pad_id)
    residue = attention.clone()
    for value in special_ids:
        residue &= x.ne(value)
    return {'input_ids': x, 'attention_mask': attention.long(), 'residue_mask': residue}


def encode_ids(model, ids, content, device, *, max_proteins=8, token_budget=8192):
    values, positions = [], []
    for chunk in packed_chunks(ids, content['tokens'], max_proteins, token_budget):
        inputs = token_batch([ids[j] for j in chunk], content['tokens'], content['pad_id'],
                             content['special_ids'], device)
        values.append(model(inputs))
        positions.extend(chunk)
    return torch.cat(values)[torch.as_tensor(np.argsort(positions), device=device)]


@torch.no_grad()
def encode_catalog(model, content, ids, device, *, batch=16, token_budget=8192, tag='catalog'):
    model.eval()
    dim = model.backbone.config.hidden_size
    n = len(content['tokens'])
    # Unencoded rows must never be queried; fill NaN so misuse fails visibly.
    vectors = torch.full((n, dim), torch.nan)
    order = sorted(ids, key=lambda i: len(content['tokens'][i]))
    started = time.perf_counter()
    for start in range(0, len(order), batch):
        chosen = order[start:start + batch]
        output = encode_ids(model, chosen, content, device,
                            max_proteins=batch, token_budget=token_budget)
        vectors[chosen] = output.cpu()
        if start == 0 or start % (batch * 100) == 0 or start + batch >= len(order):
            elapsed = time.perf_counter() - started
            done = min(start + batch, len(order))
            print(json.dumps({'event': 'encode', 'tag': tag, 'done': done, 'total': len(order),
                              'seconds': elapsed, 'remaining_seconds_estimate': elapsed / done * (len(order) - done)}), flush=True)
    return vectors


class PureQK(nn.Module):
    """The trainable projections are initialized to reproduce squared L2."""

    def __init__(self, dim):
        super().__init__()
        self.delta_q = nn.Parameter(torch.zeros(dim + 2, dim + 2))
        self.delta_k = nn.Parameter(torch.zeros_like(self.delta_q))
        self.logit_bias = nn.Parameter(torch.zeros(()))

    def logit(self, raw):
        return raw / TEMPERATURE + self.logit_bias

    def roles(self, z):
        norm = -z.square().sum(-1, keepdim=True)
        ones = torch.ones_like(norm)
        prefix = math.sqrt(2.) * z
        x = torch.cat((prefix, norm, ones), dim=-1)
        k0 = torch.cat((prefix, ones, norm), dim=-1)
        return x + F.linear(x, self.delta_q), k0 + F.linear(x, self.delta_k)

    def pair(self, a, b):
        qa, ka = self.roles(a)
        qb, kb = self.roles(b)
        return .5 * ((qa * kb).sum(-1) + (ka * qb).sum(-1))

    def index_vectors(self, z):
        q, k = self.roles(z)
        return torch.cat((q, k), dim=-1) / 2, torch.cat((k, q), dim=-1)


class Cosine(nn.Module):
    """Normalized pooled vectors, no projection. Same temperature as the QK head."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('logit_bias', torch.zeros(()))

    def logit(self, raw):
        return raw / TEMPERATURE

    def pair(self, a, b):
        return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1)

    def index_vectors(self, z):
        unit = F.normalize(z, dim=-1)
        return unit, unit


def make_metric(dim, arm):
    return Cosine(dim) if arm == 'cosine' else PureQK(dim)


@torch.no_grad()
def verify_initial_score(metric, vectors):
    sample = vectors
    left, right = sample[::2], sample[1::2]
    actual = metric.pair(left, right)
    torch.testing.assert_close(actual, metric.pair(right, left))
    queries, keys = metric.index_vectors(sample)
    if isinstance(metric, Cosine):
        expected = F.cosine_similarity(left, right, dim=-1, eps=1e-12)
        norms = sample.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        baseline_matrix = (sample @ sample.T) / (norms * norms.T)
    else:
        expected = -(left - right).square().sum(-1)
        norms = sample.square().sum(-1, keepdim=True)
        baseline_matrix = 2 * (sample @ sample.T) - norms - norms.T
    matrix = queries @ keys.T
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(matrix, baseline_matrix, atol=2e-6, rtol=2e-6)
    # Compare top-100 membership, accepting differences only within roundoff ties.
    size = min(100, len(sample))
    ranked = matrix.topk(size, dim=1).indices
    found = baseline_matrix.gather(1, ranked).sort(dim=1, descending=True).values
    expected_top = baseline_matrix.topk(size, dim=1).values
    torch.testing.assert_close(found, expected_top, atol=2e-6, rtol=2e-6)
    return float((matrix - baseline_matrix).abs().max())
