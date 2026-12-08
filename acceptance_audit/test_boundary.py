"""Boundary checks for v1.1 (exact cases; run before the corrected evaluation).

1. Exhaustive boundary nulls, both directions. A network of N = 80 images in which one image carries the whole
   score: true recall equals r0 exactly, so the null of the test in question is true. Every position of that image
   among the 80 is equally likely under simple random sampling, so enumerating the 80 positions gives the exact
   probability of a wrong decision. Requirement: <= 0.05 for v1.1. v1 is run on the same cases for the record.
2. Exact-arithmetic reference. A scalar implementation of the betting test in Python fractions (no floating point
   in K, in the certainty test or in the cannot-reject test) is compared with v1.1 on random populations, including
   populations built to sit exactly at, and one box below, the requirement. The +inf / -inf flags must agree
   everywhere; finite log wealth must agree to 1e-9.
3. Requirements that are not multiples of 1/10000 are refused by v1.1; v1's floating-point behaviour on such a
   requirement (one floating-point step above the true recall) is recorded.
Writes boundary_checks.json."""
import json, math, sys, itertools
from fractions import Fraction as F
import numpy as np
import audit_core as AC

out = {}
B = 50.0


def exhaustive(m, ref, r0, exact):
    """Exact outcome probabilities over all positions of the single special image (index 0)."""
    N = len(m); n_cap = AC.look_points(N)[-1]
    rows = []
    for pos in range(N):
        o = list(range(1, N)); o.insert(pos, 0)
        rows.append(o[:n_cap])
    res = AC.run_audits(m, ref, r0, np.array(rows, np.int32), exact=exact)["outcome"]
    return {k: int((res == k).sum()) for k in ("accept", "adapt_early", "adapt_cap", "invalid")}, N


# 1a. accept test, null 'recall <= r0' true at the boundary: one image fully matched, 79 fully missed
N = 80
m = np.zeros(N); ref = np.full(N, 50.0); m[0] = 50.0          # recall = 50 / 4000 = 0.0125
r0 = 0.0125
for ver, ex in (("v1", False), ("v1_1", True)):
    cnt, n = exhaustive(m, ref, r0, ex)
    out[f"boundary_accept_{ver}"] = dict(N=n, true_recall=float(m.sum() / ref.sum()), r0=r0, outcomes=cnt,
                                         wrong_accept_probability=cnt["accept"] / n)
# 1b. adapt test, null 'recall >= r0' true at the boundary: one image fully missed, 79 fully matched
m2 = np.full(N, 50.0); m2[0] = 0.0; ref2 = np.full(N, 50.0)    # recall = 3950 / 4000 = 0.9875
r02 = 0.9875
for ver, ex in (("v1", False), ("v1_1", True)):
    cnt, n = exhaustive(m2, ref2, r02, ex)
    out[f"boundary_adapt_{ver}"] = dict(N=n, true_recall=float(m2.sum() / ref2.sum()), r0=r02, outcomes=cnt,
                                        wrong_early_adapt_probability=cnt["adapt_early"] / n)


# 2. Fraction reference
def ref_log_wealth(xs_frac, null_total_frac, N, Bf, clip=0.75, xs_float=None):
    """K, certainty and cannot-reject in exact fractions; the bet from the same float scores that the vectorized
    code sees (xs_float), because the bet is any predictable value in [0, clip / mu] and is not part of validity."""
    lw, S, Sf, sxx, res = 0.0, 0.0, F(0), 0.0, []
    for i, xf in enumerate(xs_frac):
        x = float(xf) if xs_float is None else float(xs_float[i]); nrem = N - i
        K = null_total_frac - Sf
        mu = float(K / nrem)
        if math.isinf(lw):
            pass
        elif K < 0:
            lw = math.inf
        elif K >= Bf * nrem:
            lw = -math.inf
        elif K == 0:
            pass
        else:
            mhat = (S + mu) / (i + 1)
            v = (sxx - S * S / i) / (i - 1) if i > 1 else (float(Bf) / 4) ** 2
            d = mhat - mu
            lam = min(max(d / (v + d * d + 1e-12), 0.0), clip / max(mu, 1e-12))
            lw += math.log1p(lam * (x - mu))
        S += x; Sf += xf; sxx += x * x
        if null_total_frac - Sf < 0 and not (math.isinf(lw) and lw < 0):
            lw = math.inf
        res.append(lw)
    return np.array(res)


def compare(m, ref, r0, order):
    """v1.1 accept and adapt log wealth along one order against the Fraction reference."""
    N = len(m); rF = F(round(r0 * 10000), 10000); BF = F(50)
    a = [F(int(m[i])) - rF * int(ref[i]) + rF * BF for i in order]
    x = np.array([[float(v) for v in a]])
    p, q = AC.exact_r0(r0)
    xi = np.array([[q * int(m[i]) - p * int(ref[i]) + p * 50 for i in order]], np.int64)
    got_a = AC.log_wealth(x, r0 * 50 * N, N, 50.0, Xint=xi, null_int=p * 50 * N, scale=q)[0]
    got_b = AC.log_wealth(50.0 - x, (1 - r0) * 50 * N, N, 50.0, Xint=q * 50 - xi, null_int=(q - p) * 50 * N, scale=q)[0]
    exp_a = ref_log_wealth(a, rF * BF * N, N, BF, xs_float=x[0])
    exp_b = ref_log_wealth([BF - v for v in a], (1 - rF) * BF * N, N, BF, xs_float=(50.0 - x)[0])
    worst = 0.0
    for g, e in ((got_a, exp_a), (got_b, exp_b)):
        if not (np.array_equal(np.isposinf(g), np.isposinf(e)) and np.array_equal(np.isneginf(g), np.isneginf(e))):
            return None
        f = np.isfinite(g)
        if f.any():
            worst = max(worst, float(np.max(np.abs(g[f] - e[f]))))
    return worst


rng = np.random.default_rng(AC.cell_seed("v1.1-boundary"))
n_cases, worst, flag_mismatch, kinds = 0, 0.0, 0, {"random": 0, "at_r0": 0, "one_box_below": 0}
for t in range(600):
    N = int(rng.integers(20, 120))
    ref = rng.integers(0, 8, N) * rng.binomial(1, 0.7, N)
    m = rng.binomial(ref, rng.uniform(0.05, 0.95))
    if ref.sum() == 0:
        continue
    kind = ("random", "at_r0", "one_box_below")[t % 3]
    if kind == "random":
        r0 = round(float(rng.uniform(0.05, 0.95)), 4)
    else:
        # choose r0 with 4 decimals, then adjust the matched counts so that recall equals r0 exactly
        # (or sits one matched box below it): needs sum(ref) * r0 to be an integer
        tot = int(ref.sum()); cands = [k for k in range(1, tot) if (k * 10000) % tot == 0]
        if not cands:
            continue
        k = int(rng.choice(cands)); r0 = k / tot
        if kind == "one_box_below":
            k -= 1
        diff = int(m.sum()) - k; idx = rng.permutation(N)
        for i in idx:                                   # move matched counts toward k without exceeding ref
            if diff > 0 and m[i] > 0:
                d = min(diff, m[i]); m[i] -= d; diff -= d
            elif diff < 0 and m[i] < ref[i]:
                d = min(-diff, ref[i] - m[i]); m[i] += d; diff += d
        if diff != 0 or abs(round(r0, 4) - r0) > 1e-15:
            continue
        r0 = round(r0, 4)
    order = rng.permutation(N)[: max(2, int(0.6 * N))]
    w = compare(m.astype(float), ref.astype(float), r0, order)
    n_cases += 1; kinds[kind] += 1
    if w is None:
        flag_mismatch += 1
    else:
        worst = max(worst, w)
out["fraction_reference"] = dict(cases=n_cases, by_kind=kinds, flag_mismatches=flag_mismatch,
                                 max_abs_finite_log_wealth_diff=worst)

# 3. Requirements off the 1/10000 grid are refused. On the grid, a nonzero exact K is at least 1/10000, far above
#    floating-point error, so the only floating-point risk left is K = 0 exactly, which section 1 covers. Off the
#    grid, v1 could declare the null false from rounding alone. Floats within 1e-12 of a grid point are read as that
#    grid point (the evaluation's requirements are 4-decimal numbers held as floats).
refused = []
for bad in (1 / 3, 0.123456, 0.0125 + 1e-9):
    try:
        AC.exact_r0(bad); refused.append(False)
    except ValueError:
        refused.append(True)
# a float that represents a 4-decimal requirement maps to it exactly (0.1 + 0.2 is the requirement 0.3)
out["off_grid_requirements_refused"] = all(refused) and AC.exact_r0(0.1 + 0.2) == (3000, 10000)
# v1 on an off-grid requirement one hair above the recall of the section-1 network
N3 = 80
m3 = np.zeros(N3); ref3 = np.full(N3, 50.0); m3[0] = 50.0
r_hair = float(np.nextafter(0.0125, 1.0))
cnt = {"accept": 0}
for pos in range(N3):
    o = list(range(1, N3)); o.insert(pos, 0)
    res = AC.run_audits(m3, ref3, r_hair, np.array([o[:AC.look_points(N3)[-1]]], np.int32), exact=False)["outcome"][0]
    cnt["accept"] += int(res == "accept")
out["v1_off_grid_hair_above_recall"] = dict(N=N3, r0=repr(r_hair), true_recall=0.0125, v1_accepts=cnt["accept"],
                                            wrong_accept_probability=cnt["accept"] / N3)

ok = (out["boundary_accept_v1_1"]["wrong_accept_probability"] <= 0.05
      and out["boundary_adapt_v1_1"]["wrong_early_adapt_probability"] <= 0.05
      and out["fraction_reference"]["flag_mismatches"] == 0
      and out["fraction_reference"]["max_abs_finite_log_wealth_diff"] < 1e-9
      and out["off_grid_requirements_refused"])
out["pass"] = bool(ok)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "boundary_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
