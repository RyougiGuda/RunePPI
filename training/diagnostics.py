"""Batch gradient diagnostics before clipping."""
import math
import torch


class GradientProbe:
    """Sum unweighted per-query gradients before taking norms. Never write to .grad."""
    def __init__(self, params, weight):
        self.params, self.weight = params, weight
        self.a, self.b = [None]*len(params), [None]*len(params)

    def observe(self, a, b, n):
        # For supervised-only ranking, the ordinary accumulated gradient already is g_A.
        if not self.weight:
            return
        for loss, buffers in ((a,self.a), (b,self.b)):
            if not loss.requires_grad:
                continue
            gradients = torch.autograd.grad(loss / n, self.params, retain_graph=True, allow_unused=True)
            for j,g in enumerate(gradients):
                if g is None:
                    continue
                if buffers[j] is None:
                    buffers[j] = g.detach().clone()
                else:
                    buffers[j].add_(g.detach())
            del gradients

    @torch.no_grad()
    def record(self, step, bias, exposure):
        # Reduce per tensor on the device. Avoid concatenating all ESM parameters.
        sums = torch.zeros(3, device=self.params[0].device, dtype=torch.float64)
        for j,p in enumerate(self.params):
            a = self.a[j] if self.weight else p.grad
            b = self.b[j]
            if a is not None:
                sums[0].add_(a.norm().double().square())
            if b is not None:
                sums[1].add_(b.norm().double().square())
                if a is not None:
                    sums[2].add_(torch.dot(a.flatten(), b.flatten()).double())
        aa,bb,ab = sums.tolist()
        if not all(math.isfinite(v) for v in (aa,bb,ab)):
            raise ValueError('Non-finite gradient diagnostic')
        na,nb = math.sqrt(aa),math.sqrt(bb)
        return dict(step=step, A_norm=na, B_norm=nb, weighted_B_norm=self.weight*nb,
                    cosine=max(-1.,min(1.,ab/(na*nb))) if na and nb else None,
                    weighted_B_over_A=self.weight*nb/na if na else None,
                    joint_norm=math.sqrt(sum_norm(aa,bb,ab,self.weight)),
                    logit_bias=float(bias.detach()), a_exposure_sha256=exposure)


def sum_norm(aa,bb,ab,weight):
    return max(0.,aa+weight*weight*bb+2*weight*ab)
