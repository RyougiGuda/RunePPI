"""Train RunePPI and matched controls, then select a checkpoint on validation data."""
import argparse
from functools import partial
import hashlib
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch

from .data import load_benchmark, tokens_for, verify_model
from .diagnostics import GradientProbe
from .model import Retriever, make_metric, TEMPERATURE, encode_ids, encode_catalog, verify_initial_score
from .records import (MAX_RESIDUES, MODEL_FILES, FASTA_SHA256, code_hashes, log,
                     read, require, sha, write_json)
from .sampling import (POS, NEG, WEAK, FIRST, LAST, RANK_WEIGHT, ARMS, epoch_rows, digest,
                      mine, random_pools, loss_terms)
from .validation import GlobalValidation, validation_metrics

BATCH = 8
WARMUP = 100
EVAL = 400
SAVE = 100
PROBE = 100
MINIMUM = 10000
MAXIMUM = 16000
PATIENCE = 6
ENCODER_LR = 1e-5
HEAD_LR = 3e-4
# Supervised draw hashes from the original training runs.
FIRST_EPOCH = {
    42: 'dce4282b2a3590211c3ff6f735f61e7347c3112544cd21398ee33050f45d57c4',
    43: 'fa9268bb6285a6926387a46ff55dbe19711232a27f2cbca29f4018d93f71879d',
    44: '19e4ecc50b39b875a5c858b6a232113d04e71ea371a4561bd8deb17af2906f25',
}


def check_arm(arm, seed, dataset):
    if dataset == "gold":
        require(seed == 42 and arm == "g2", "Gold expects the main model and seed 42")
        return
    require(dataset == "dscript", "Invalid dataset")
    require(arm in ARMS and seed in FIRST_EPOCH and (seed == 42 or arm == 'g2'),
            'Expected seed 42 control or RunePPI seed 42, 43 or 44')


def lr_factor(step, decay_end):
    if step <= WARMUP:
        return step / WARMUP
    frac = min(1.0, (step - WARMUP) / (decay_end - WARMUP))
    return .1 + .45 * (1 + math.cos(math.pi * frac))


def make_optimizer(model, metric):
    groups = []
    for module, rate in [(model, ENCODER_LR), (metric, HEAD_LR)]:
        for decay in (True, False):
            params = [p for name,p in module.named_parameters() if p.requires_grad and
                      (p.ndim > 1 and not name.endswith('bias')) == decay]
            if params:
                groups.append(dict(params=params, lr=rate, peak_lr=rate, weight_decay=.01 if decay else 0.))
    return torch.optim.AdamW(groups)


def save(path, state):
    part = path.with_suffix('.partial')
    torch.save(state, part)
    part.replace(path)


def must_stop(step, best):
    return step >= MINIMUM and step - best >= PATIENCE * EVAL


def train(bench, content, model, global_dev, device, output, dataset, arm, seed, stop):
    check_arm(arm, seed, dataset)
    require((dataset == 'dscript') == (global_dev is not None), 'Inconsistent validation mode')
    require(not (output/'CHECKPOINT_LOCK.json').exists(), 'Run already locked')
    auxiliary = arm != 'supervised_only'
    mined = auxiliary and arm != 'random_weak'
    weight = RANK_WEIGHT if auxiliary else 0.
    weak_count = WEAK if auxiliary else 0
    normalization = 'separate' if auxiliary else 'supervised_only'
    per_epoch = math.ceil(len(bench.queries) / BATCH)
    decay_end = 8 * per_epoch
    config = dict(dataset=dataset, job=arm, seed=seed, code_sha256=code_hashes(),
                  dataset_manifest_sha256=bench.digest, sequence_order_sha256=bench.sequence_hash,
                  model_files=MODEL_FILES, max_residues=MAX_RESIDUES, sampling=bench.audit,
                  pooling='mean_of_unit_residues', scoring='cosine' if arm == 'cosine' else 'symmetric_qk',
                  temperature=TEMPERATURE,
                  torch=str(torch.__version__), cuda=torch.version.cuda, precision='bf16 encoder, fp32 head',
                  tf32=False, queries_per_update=BATCH, updates_per_epoch=per_epoch, lr_decay_end=decay_end,
                  warmup_updates=WARMUP, floor_fraction=.1, encoder_lr=ENCODER_LR, head_lr=HEAD_LR,
                  optimizer='AdamW', matrix_decay=.01, clip_norm=1., protein_batch_train=8,
                  protein_batch_eval=16, token_budget=8192, positive=POS, uniform_negative=NEG,
                  static_hard_negative=0, static_pool_size=0, static_policy=None,
                  supervised_loss='ranking', trainable_bias=False,
                  training_only=True, weak=weak_count, pos_weight=None, fixed_weight=weight,
                  ranking_only_if_no_negative=auxiliary, mining_ranks=[FIRST,LAST] if auxiliary else None,
                  weak_source='mined' if mined else 'random_permutation' if auxiliary else 'none',
                  normalization=normalization,
                  b_diagnostic='weak_ranking' if auxiliary else None,
                  refresh_every=EVAL if auxiliary else None, eval_every=EVAL, save_every=SAVE,
                  gradient_probe_every=PROBE, stop_min=MINIMUM, target_step=MAXIMUM, patience=PATIENCE,
                  selection_rule='validation_global_R100000' if global_dev is not None else 'validation_AP',
                  global_validation=global_dev.identity if global_dev is not None else None)
    log('configuration', **config)
    metric = make_metric(model.backbone.config.hidden_size, arm).to(device)
    metric.logit_bias.requires_grad_(False)
    opt = make_optimizer(model, metric)
    params = [p for group in opt.param_groups for p in group['params']]
    last = output / 'last.pt'
    state = dict(step=0, best_step=None, history=[], gradients=[], mining=[], audit_files=[],
                 query_exposures=0, weak_pairs=0, exposure_hash=bytes(32).hex())
    weak_rng = np.random.default_rng([seed, 0, 1])
    pools = {}
    audit = []
    rows = epoch_rows(bench.queries, seed, 0)
    draws_sha = digest(rows)
    initial_info = dict(initial_bias=0., initial_mean_sigmoid=None, sampled_pairs=0,
                        first_epoch_sha256=draws_sha,
                        static_pool_sha256=None)
    resume = last.exists()
    if resume:
        # Resume files belong only to this job and are never loaded from external releases.
        saved = torch.load(last, map_location='cpu', weights_only=False)
        require(config == saved['config'], 'Configuration, data or training code changed')
        model.load_state_dict(saved['model'], strict=True)
        metric.load_state_dict(saved['metric'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        state, pools = saved['state'], saved['pools']
        weak_rng.bit_generator.state = saved['weak_rng']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        del saved
        require((output / f"best-step-{state['best_step']}.pt").is_file(), 'Lost validation winner')
        require(float(metric.logit_bias.detach()) == 0., 'RunePPI bias drift')
        require(initial_info == state['initial'], 'Initialization or supervised draws changed')
        require(read(output/'config.json') == {**config, **initial_info}, 'Stored settings changed')
        require(set(pools) == ({q for q,_,_ in bench.queries} if auxiliary else set()),
                'Resume mining pool mismatch')
        for item in state['audit_files']:
            require(sha(output/item['name']) == item['sha256'], 'Sampling audit changed')
        log('resumed', step=state['step'], best_step=state['best_step'])

    def refresh(vectors):
        nonlocal pools
        pools = (mine(bench, vectors.to(device), metric) if mined else
                 random_pools(bench, seed, state['step']))
        sizes = [len(items) for items in pools.values()]
        meta = dict(step=state['step'], min_size=min(sizes), mean_size=float(np.mean(sizes)),
                    queries=len(sizes), sha256=hashlib.sha256(
                        b''.join(np.asarray([q,len(p),*p], dtype='<i4').tobytes()
                                 for q,p in pools.items())).hexdigest())
        state['mining'].append(meta)
        log('mined' if mined else 'random_pools', **meta)

    def validate():
        step = state['step']
        v = encode_catalog(model, content, bench.catalogs['val'], device, tag=f'validation_{step}')
        val = validation_metrics(v.to(device), bench, metric)
        curves = global_dev(model, metric, step) if global_dev is not None else []
        cls = val['pair_classification']
        key = (next(r['known_positive_recall'] for r in curves if r['budget'] == 100000)
               if global_dev is not None else cls['AP'])
        require(math.isfinite(key), 'Nonfinite selection score')
        result = dict(step=step, selection_key=key, validation=val, global_recovery=curves,
                      logit_bias=float(metric.logit_bias.detach()), exposure_hash=state['exposure_hash'])
        if not state['history'] or key > max(r['selection_key'] for r in state['history']):
            save(output/f'best-step-{step}.pt', dict(model=model.state_dict(), metric=metric.state_dict(),
                                                   step=step, seed=seed, dataset=dataset, arm=arm))
            state['best_step'] = step
        state['history'].append(result)
        log('validation', step=step, best_step=state['best_step'], selection_key=key,
            AP=cls['AP'], AUROC=cls['AUROC'], Recall100=val['macro']['Recall@100'],
            **{f"global_Recall{r['budget']}":r['known_positive_recall'] for r in curves})

    def checkpoint():
        if audit:
            path = output / f"draws-{state['step']:05d}.npy"
            tmp = path.with_suffix('.part')
            with tmp.open('wb') as file:
                np.save(file, np.asarray(audit, dtype='<i4'), allow_pickle=False)
            tmp.replace(path)
            state['audit_files'].append(dict(name=path.name, sha256=sha(path), rows=len(audit)))
            audit.clear()
        save(last, dict(config=config, state=state, pools=pools, weak_rng=weak_rng.bit_generator.state,
                        model=model.state_dict(), metric=metric.state_dict(), optimizer=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
        # The winning checkpoint referenced by last.pt now exists. Prune only our old winners.
        for path in output.glob('best-step-*.pt'):
            if path.name != f"best-step-{state['best_step']}.pt":
                path.unlink()
        write_json(output/'progress.json', dict(step=state['step'], best_step=state['best_step'],
                   history=state['history'], weak_pairs=state['weak_pairs']))
        log('checkpoint_saved', step=state['step'], best_step=state['best_step'])

    if not resume:
        ids = sorted(bench.train_ids)[:256]
        initial = encode_catalog(model, content, sorted(bench.train_ids) if mined else ids,
                                 device, tag='initial_train')
        delta = verify_initial_score(metric, initial[ids[:len(ids)//2*2]].to(device))
        state['initial'] = initial_info
        require(float(metric.logit_bias.detach()) == 0., 'Expected zero RunePPI bias')
        log('initialized', **{'max_cosine_error' if arm == 'cosine' else 'max_qk_error': delta},
            **state['initial'])
        write_json(output/'config.json', {**config, **state['initial']})
        write_json(output/'sequence_ids.json', [hashlib.sha256(s.encode()).hexdigest()
                                               for s in bench.sequences])
        if auxiliary:
            refresh(initial)
        del initial
        validate()
        checkpoint()

    starting_step = state['step']
    epoch_index = 0
    train_seconds = 0.
    while state['step'] < MAXIMUM and not must_stop(state['step'], state['best_step']):
        if stop() or (output/'STOP_REQUESTED').exists():
            if audit:
                checkpoint()
            log('paused', step=state['step'])
            return False
        start = time.perf_counter()
        epoch, offset = divmod(state['step'], per_epoch)
        if epoch != epoch_index:
            rows = epoch_rows(bench.queries, seed, epoch)
            epoch_index = epoch
        if not offset:
            if epoch == 0:
                require(digest(rows) == state['initial']['first_epoch_sha256'], 'First epoch replay drift')
            log('epoch', epoch=epoch+1, sha256=digest(rows))
        batch = rows[offset*BATCH:(offset+1)*BATCH]
        state['exposure_hash'] = hashlib.sha256(bytes.fromhex(state['exposure_hash']) +
                                                batch.astype('<i8').tobytes()).hexdigest()
        step = state['step'] + 1
        model.train()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr'] = group['peak_lr'] * lr_factor(step, decay_end)
        probe = GradientProbe(params, weight) if step == 1 or step % PROBE == 0 else None
        total_a = total_b = 0.
        for row in batch:
            q = int(row[0])
            sampled = weak_rng.choice(pools[q], size=weak_count, replace=False).tolist() if auxiliary else []
            state['weak_pairs'] += len(sampled)
            audit.append([step, state['mining'][-1]['step'] if auxiliary else -1, *row, *sampled])
            ids, inverse = np.unique([*row[row >= 0], *sampled], return_inverse=True)
            z = encode_ids(model, ids.tolist(), content, device)[inverse.tolist()]
            a,b = loss_terms(metric, z, row[-1] >= 0, arm)
            if probe:
                probe.observe(a, b, len(batch))
            ((a + weight*b) / len(batch)).backward()
            total_a += float(a.detach()) / len(batch)
            total_b += float(b.detach()) / len(batch)
        diagnostic = probe.record(step, metric.logit_bias, state['exposure_hash']) if probe else None
        del probe
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        if diagnostic:
            diagnostic['actual_preclip_norm'] = norm
            state['gradients'].append(diagnostic)
            log('gradient_probe', **diagnostic)
        if step == 1:
            if arm == 'cosine':
                require(not list(metric.parameters()), 'Expected fixed cosine head')
            else:
                require(all(p.grad is not None and float(p.grad.norm()) > 0
                            for p in (metric.delta_q,metric.delta_k)), 'QK disconnected')
            require(any(p.grad is not None and float(p.grad.norm()) > 0
                        for p in model.backbone.parameters()), 'Encoder disconnected')
            require(not metric.logit_bias.requires_grad and metric.logit_bias.grad is None,
                    'Unexpected RunePPI bias gradient')
        opt.step()
        state['step'] = step
        state['query_exposures'] += len(batch)
        train_seconds += time.perf_counter() - start
        if step == 1 or step % 10 == 0:
            log('train_step', step=step, A_loss=total_a, B_loss=total_b, B_weight=weight,
                gradient_norm=norm, query_exposures=state['query_exposures'], weak_pairs=state['weak_pairs'],
                bias=float(metric.logit_bias.detach()), encoder_lr=opt.param_groups[0]['lr'],
                mean_training_seconds_per_update=train_seconds / (step-starting_step))
        if step % EVAL == 0 or step == MAXIMUM:
            validate()
            if auxiliary and step < MAXIMUM and not must_stop(step, state['best_step']):
                refresh(encode_catalog(model, content, sorted(bench.train_ids), device,
                                       tag=f'mining_{step}') if mined else None)
            checkpoint()
        elif step % SAVE == 0:
            checkpoint()

    winner = max(state['history'], key=lambda r:r['selection_key'])
    require(winner['step'] == state['best_step'], 'Selection mismatch')
    require(sum(f['rows'] for f in state['audit_files']) == state['query_exposures'], 'Lost audit rows')
    require(state['weak_pairs'] == weak_count*state['query_exposures'], 'Lost draws')
    require(float(metric.logit_bias.detach()) == 0., 'RunePPI bias drift')
    reason = 'budget_cap' if state['step'] == MAXIMUM else 'validation_patience'
    write_json(output/'metrics.json', dict(**state, settings={**config, **state['initial']},
               completed_updates=state['step'], validation_selected=winner, stop_reason=reason))
    chosen = output/f"best-step-{winner['step']}.pt"
    write_json(output/'CHECKPOINT_LOCK.json', dict(dataset=dataset, job=arm, seed=seed,
               checkpoint=chosen.name, checkpoint_sha256=sha(chosen), selected_step=winner['step'],
               metrics_sha256=sha(output/'metrics.json'), selection_rule=config['selection_rule'],
               code_sha256=config['code_sha256'], completed_updates=state['step'], stop_reason=reason))
    log('training_complete', step=state['step'], selected_step=winner['step'], stop_reason=reason)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['dscript', 'gold'], required=True)
    parser.add_argument('--arm', choices=('runeppi', *ARMS), default='runeppi',
                        help='Use runeppi for the main model. The original g2 ID remains valid.')
    parser.add_argument('--seed', type=int, choices=tuple(FIRST_EPOCH), default=42)
    parser.add_argument('--data', type=Path, required=True, help='Published train and validation files')
    parser.add_argument('--model', type=Path, required=True, help='Pinned ESM-2 directory')
    parser.add_argument('--fasta', type=Path, help='Human Swiss-Prot file for D-SCRIPT validation')
    parser.add_argument('--output', type=Path, help='Dedicated directory for one run')
    parser.add_argument('--check-inputs', action='store_true', help='Check files and draws on CPU and exit')
    parser.add_argument('--resume', action='store_true', help='Resume a trusted local run from last.pt')
    args = parser.parse_args()
    if args.arm == 'runeppi':
        args.arm = 'g2'  # Preserve historical draw streams and checkpoint identities.
    check_arm(args.arm, args.seed, args.dataset)
    if args.dataset == 'dscript' and not args.fasta:
        parser.error('--fasta is required for D-SCRIPT')
    if not args.check_inputs and not args.output:
        parser.error('--output is required for training')

    if not args.check_inputs:
        output = args.output
        require(not (output/'CHECKPOINT_LOCK.json').exists(), 'Run already locked')
        if args.resume:
            require((output/'last.pt').is_file(), 'No checkpoint to resume')
            require(not (output/'STOP_REQUESTED').exists(), 'Remove STOP_REQUESTED before resuming')
        else:
            require(not output.exists() or not any(output.iterdir()), 'Use a fresh output directory')
        paused = []
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: paused.append(True))
        require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'Expected one BF16 GPU')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(args.seed)
    device = torch.device('cpu' if args.check_inputs else 'cuda:0')
    verify_model(args.model)
    bench = load_benchmark(args.dataset, args.data)
    expected = (FIRST_EPOCH[args.seed] if args.dataset == 'dscript' else
                '26d4dcadfc108ec2f4c938b49cffbb6b31073cb2eb8e11acf3d3ed44503f63ee')
    require(digest(epoch_rows(bench.queries, args.seed, 0)) == expected, 'Supervised draw stream changed')
    tokenize = partial(tokens_for, path=args.model)
    content = None if args.check_inputs else tokenize(bench.sequences)
    dev = None
    if args.dataset == 'dscript':
        dev = GlobalValidation(bench, device, FASTA_SHA256,
                               (lambda seqs: None) if args.check_inputs else tokenize, args.fasta)
    log('data_verified', dataset=args.dataset, **bench.audit, manifest=bench.manifest,
        validation=dev.identity if dev else None, first_draws=expected)
    if args.check_inputs:
        return 0
    model = Retriever.pretrained(args.model).to(device)
    require(model.backbone.config.hidden_size == 1280, 'Expected ESM-2 650M')
    output.mkdir(parents=True, exist_ok=True)
    completed = train(bench, content, model, dev, device, output, args.dataset, args.arm,
                      args.seed, lambda: bool(paused))
    return 0 if completed else 75


if __name__ == '__main__':
    raise SystemExit(main())
