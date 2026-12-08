"""Code-review checks before the freeze (independent of the vectorized code paths)."""
import json, math, sys, numpy as np, pandas as pd
from audit_core import log_wealth, run_audits, decision_record, cell_seed, look_points, _binom_sf
import baselines as BL
from run_full import block_accept
out = {}
# 1. scalar re-implementation of the betting test, straight from ALPHA 2.2.1 / 2.5
def slow(x, null_total, N, B, clip=0.75):
    lw, S, sxx, res = 0.0, 0.0, 0.0, []
    for i, xi in enumerate(x):
        mu = (null_total - S) / (N - i)
        if math.isinf(lw):
            pass
        elif mu <= 0:
            lw = math.inf
        elif mu >= B:
            lw = -math.inf
        else:
            mhat = (S + mu) / (i + 1)
            v = (sxx - S * S / i) / (i - 1) if i > 1 else (B / 4) ** 2
            d = mhat - mu
            lam = min(max(d / (v + d * d + 1e-12), 0.0), clip / max(mu, 1e-12))
            lw += math.log1p(lam * (xi - mu))
        S += xi; sxx += xi * xi
        if null_total - S < 0:
            lw = math.inf
        res.append(lw)
    return np.array(res)
rng = np.random.default_rng(1); worst = 0.0
for t in range(30):
    N = int(rng.integers(50, 400)); B = 50.0; pop = rng.uniform(0, B, N) * rng.binomial(1, 0.6, N)
    nt = pop.sum() * rng.uniform(0.7, 1.3); x = rng.permutation(pop)[: int(N * 0.6)]
    a = log_wealth(x[None, :], nt, N, B)[0]; b = slow(x, nt, N, B)
    fin = np.isfinite(a) & np.isfinite(b)
    assert np.array_equal(np.isposinf(a), np.isposinf(b)) and np.array_equal(np.isneginf(a), np.isneginf(b)), t
    worst = max(worst, float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0)
out["betting_vs_scalar_max_abs_diff"] = worst
# 2. block-sampling sensitivity validity at the boundary (clustered synthetic network, true recall = r0)
rng = np.random.default_rng(cell_seed("blk-test")); N = 1500
blk = np.repeat(np.arange(300), 5); ref = rng.poisson(rng.gamma(1, 2, 300)[blk]).astype(float)
m = rng.binomial(ref.astype(int), rng.beta(1, 3, 300)[blk]).astype(float); R = m.sum() / ref.sum()
import run_full; run_full.T = 2000
acc = block_accept(m, ref, blk.astype(str), R, np.random.default_rng(5))
out["block_accept_at_r0_rate"] = float(acc.mean())
# 3. baselines sanity: Wilson against a direct computation; cluster-robust with singleton clusters vs ratio formula
mm = rng.binomial(1, 0.3, 900).astype(float); rr = np.ones(900)
lb, n_used, ok = BL.wilson_800(mm, rr, np.arange(900)[None, :])
p = mm[:800].mean(); z = 1.6448536269514722; n = 800
ref_lb = (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
out["wilson_diff"] = abs(float(lb[0]) - ref_lb); out["wilson_images_used"] = int(n_used[0])
R_, lb2 = BL._ratio_lb_clustered(mm[:500], rr[:500], np.arange(500))
se_direct = math.sqrt(np.var(mm[:500], ddof=1) / 500)
out["cluster_singleton_vs_binomial_se_diff"] = abs((R_ - lb2) / z - se_direct)
# 4. decision record is valid JSON
res = run_audits(m, ref, 0.05, np.random.default_rng(2).permutation(N)[None, :].astype(np.int32))
rec = decision_record("synthetic", "det", "crack", "text", "source", 0.05, N, res, 136.69, true_recall=R)
json.dumps(rec, allow_nan=False); out["decision_record_json_ok"] = True; out["record_outcome"] = rec["outcome"]
# 5. look points
out["looks_ecuador"] = look_points(1291); out["looks_beijing"] = look_points(7995)
# 6. Georgia / Turkiye: calibration and held-out labels disjoint by image
W = sys.argv[1] + "/06_pod_outputs/post_reg/revision/attempt_04/.control/mac-inputs/workspace"
for c in ("nrdd2024_georgia", "nrdd2024_turkiye"):
    a = set(pd.read_parquet(f"{W}/phase_a/ext18/{c}/open/labels_calibration.parquet").file)
    b = set(pd.read_parquet(f"{W}/phase_a/ext18/private/heldout_labels_{c}.parquet").file)
    pool = set(open(f"{W}/phase_a/ext18/{c}/pool_final.txt").read().split())
    out[c] = dict(cal_images=len(a), heldout_images=len(b), overlap=len(a & b), labelled_not_in_pool=len((a | b) - pool), pool=len(pool))
print(json.dumps(out, indent=1))
