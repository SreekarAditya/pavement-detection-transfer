"""Synthetic checks of the frozen audit on populations of known recall (run before the freeze).
Pass criteria (register Section 4): in every null-true cell, wrong decisions <= 5% by the exact one-sided binomial
test at 0.05; the stop rule fires on an image above B; the uncapped audit always decides when recall != r0."""
import sys, json, numpy as np
from audit_core import run_audits, cell_seed, exact_check, min_orders_for_power, look_points
T = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
res = {}

def population(kind, N, rng):
    if kind == "independent":
        ref = rng.poisson(1.6, N); p = rng.beta(2, 5, N)
    elif kind == "clustered":
        blk = np.repeat(np.arange(N // 10 + 1), 10)[:N]; pb = rng.beta(1, 3, blk.max() + 1)
        ref = rng.poisson(rng.gamma(1.0, 2.0, blk.max() + 1)[blk]); p = pb[blk]
    elif kind == "dense":
        ref = np.minimum(rng.negative_binomial(1, 0.08, N), 45); p = rng.beta(3, 4, N)
    elif kind == "sparse":
        ref = rng.binomial(1, 0.12, N) * rng.integers(1, 4, N); p = rng.beta(1, 6, N)
    m = rng.binomial(ref, p)
    return m.astype(float), ref.astype(float)

def orders_for(N, T, seed, D):
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((T, N)), axis=1)[:, :D]

rows = []
for kind in ("independent", "clustered", "dense", "sparse"):
    rng = np.random.default_rng(cell_seed("synthetic", kind))
    N = 1500; m, ref = population(kind, N, rng); R = m.sum() / ref.sum()
    O = orders_for(N, T, cell_seed("orders", kind), look_points(N)[-1])
    for label, r0 in (("at_r0", R), ("just_above", min(R + 0.02, 0.99)), ("just_below", max(R - 0.02, 0.01))):
        out = run_audits(m, ref, r0, O)["outcome"]
        acc = int((out == "accept").sum()); ada = int((out == "adapt_early").sum())
        row = dict(population=kind, recall=round(R, 4), r0=round(r0, 4), cell=label, orders=T,
                   accept=acc / T, adapt_early=ada / T, adapt_cap=float((out == "adapt_cap").mean()))
        if R <= r0:   # accept-test null true
            row["p_wrong_accept_gt_005"] = exact_check(acc, T)
        if R >= r0:   # adapt-test null true
            row["p_wrong_adapt_gt_005"] = exact_check(ada, T)
        rows.append(row)

# stop rule
m = np.zeros(200); ref = np.ones(200); ref[7] = 60; m[:] = 0.5 * ref
O = np.tile(np.arange(200), (1, 1)); O = np.array([np.r_[7, np.delete(np.arange(200), 7)]])
stop = run_audits(m, ref, 0.3, O)["outcome"][0]
# uncapped decides
rng = np.random.default_rng(cell_seed("uncapped")); m2, ref2 = population("independent", 600, rng); R2 = m2.sum() / ref2.sum()
O2 = orders_for(600, 200, cell_seed("uncapped-orders"), 600)
u_hi = run_audits(m2, ref2, R2 - 0.01, O2, cap=None)["outcome"]; u_lo = run_audits(m2, ref2, R2 + 0.01, O2, cap=None)["outcome"]
summary = dict(rows=rows,
               stop_rule_outcome=stop,
               uncapped_above_all_decided=bool(np.isin(u_hi, ["accept", "adapt_early"]).all()),
               uncapped_above_wrong_adapt=float((u_hi == "adapt_early").mean()),
               uncapped_below_all_decided=bool(np.isin(u_lo, ["accept", "adapt_early"]).all()),
               uncapped_below_wrong_accept=float((u_lo == "accept").mean()),
               min_orders_for_power=min_orders_for_power())
fails = [r for r in rows if r.get("p_wrong_accept_gt_005", 1) < 0.05 or r.get("p_wrong_adapt_gt_005", 1) < 0.05]
summary["pass"] = (not fails) and stop == "invalid" and summary["uncapped_above_all_decided"] and summary["uncapped_below_all_decided"]
json.dump(summary, open(sys.argv[2] if len(sys.argv) > 2 else "synthetic_checks.json", "w"), indent=1)
for r in rows: print(r)
print({k: v for k, v in summary.items() if k != "rows"})
