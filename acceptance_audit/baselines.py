"""Fixed-sample baselines applied to the same cells (orders reused where the design allows).
All accept if the stated statistic reaches r0; 'wrong acceptance' = accept while full-network recall < r0.
  agency_rule(share)   : simple random sample of share*N images; accept if sample recall >= r0 (NCHRP Synthesis 636,
                         15% and 20%; 'match' read as recall).
  wilson_800           : images in sampling order until >= 800 reference boxes; boxes treated as independent;
                         accept if the one-sided 95% Wilson lower bound >= r0.
  submitted_block_800  : blocks (similarity blocks, s2/g4/blocks.csv) in random order until >= 800 reference boxes;
                         ratio estimate with block-clustered linearization variance; accept if the one-sided 95%
                         lower bound >= r0 (a fixed-size block-interval rule; 400 boxes for Baghdad, four classes).
  cluster_robust(share): simple random sample of share*N images; ratio estimate with cluster-robust (sandwich, by
                         block) variance (Hong, Lim, Bae 2026, arXiv 2606.03656); accept if the one-sided 95% lower
                         bound >= r0.
Baselines 1, 2 and 6 of the design (benchmark promise, label-free forecast, prediction-powered inference) are read
from the registered outputs, not rerun here."""
import numpy as np
Z = 1.6448536269514722  # one-sided 95%


def _ratio_lb_clustered(mm, rr, cl):
    """Ratio m/r over sampled units grouped by cluster id cl; linearization (sandwich) variance by cluster."""
    R = mm.sum() / max(rr.sum(), 1e-12)
    z = mm - R * rr
    ids, inv = np.unique(cl, return_inverse=True)
    zc = np.bincount(inv, weights=z); rc = np.bincount(inv, weights=rr)
    G = len(ids)
    if G < 2 or rc.sum() == 0:
        return R, -np.inf
    rbar = rc.sum() / G
    var = G / (G - 1) * np.sum(zc**2) / (G * rbar) ** 2
    return R, R - Z * np.sqrt(var)


def agency_rule(m, ref, orders, share):
    n = int(np.ceil(share * len(m) - 1e-9)); O = orders[:, :n]
    return m[O].sum(1) / np.maximum(ref[O].sum(1), 1e-12)


def wilson_800(m, ref, orders, boxes=800):
    cr = np.cumsum(ref[orders], 1); cm = np.cumsum(m[orders], 1)
    idx = np.argmax(cr >= boxes, 1); ok = cr[:, -1] >= boxes
    idx = np.where(ok, idx, orders.shape[1] - 1)
    nb = cr[np.arange(len(idx)), idx].astype(float); k = cm[np.arange(len(idx)), idx].astype(float)
    p = k / np.maximum(nb, 1)
    den = 1 + Z**2 / nb
    lb = (p + Z**2 / (2 * nb) - Z * np.sqrt(p * (1 - p) / nb + Z**2 / (4 * nb**2))) / den
    return lb, idx + 1, ok


def cluster_robust(m, ref, block, orders, share):
    n = int(np.ceil(share * len(m) - 1e-9)); out = np.empty(len(orders))
    for t, O in enumerate(orders[:, :n]):
        out[t] = _ratio_lb_clustered(m[O], ref[O], block[O])[1]
    return out


def submitted_block_800(m, ref, block, rng, T, boxes=800):
    ids, inv = np.unique(block, return_inverse=True)
    bm = np.bincount(inv, weights=m); br = np.bincount(inv, weights=ref)
    out = np.empty(T); nimg = np.empty(T); size = np.bincount(inv)
    for t in range(T):
        perm = rng.permutation(len(ids)); cr = np.cumsum(br[perm])
        j = int(np.argmax(cr >= boxes)) if cr[-1] >= boxes else len(ids) - 1
        sel = perm[: j + 1]
        out[t] = _ratio_lb_clustered(bm[sel], br[sel], sel)[1]
        nimg[t] = size[sel].sum()
    return out, nimg
