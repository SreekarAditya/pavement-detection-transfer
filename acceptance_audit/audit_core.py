"""Sequential acceptance audit of a pavement distress detector on a finite road network (version 1.1).

v1.1 corrects the boundary handling of v1 (tag acceptance-audit-freeze-v1): see log_wealth. Nothing else changes.

Population: every image of the network. Quantity: recall at the label-free operating threshold, i.e. matched
reference boxes / reference boxes over all images (one-to-one, same class, intersection over union >= 0.5; locked
pdt_core.QuotaRun). Per-image score a = m - r0*ref + r0*B lies in [0, B] when ref <= B; recall >= r0 exactly when
the population mean of a is >= r0*B.

Two one-sided betting tests (ALPHA family, sampling without replacement; Stark 2023, Sections 2.2.1 and 2.5):
  accept : null 'recall <= r0' on a;      rejects -> ACCEPT
  adapt  : null 'recall >= r0' on B - a;  rejects -> ADAPT EARLY
Each test is valid at any stopping time (Ville's inequality) at level alpha = 0.05. Guarantees are stated per test
and per requirement level; no family-wise claim is made.
Looks every 5% of the network's images; cap 20% ('adapt at cap'); an uncapped mode runs to a decision or to N.
Stop rule: an audited image with more than B reference boxes ends the audit as 'invalid' (full manual review).
"""
import json, math, zlib, numpy as np

ALPHA, LOOK, CAP, CLIP, B_DEFAULT = 0.05, 0.05, 0.20, 0.75, 50.0
OUTCOMES = ("accept", "adapt_early", "adapt_cap", "invalid", "undecided_uncapped")


def cell_seed(*keys):
    """Seed 2026 combined with a stable hash of the cell's keys (detector, collection, class set)."""
    return (2026 * 1_000_003 + zlib.crc32("|".join(map(str, keys)).encode())) % (2**32)


def look_points(N, look=LOOK, cap=CAP):
    """Draw counts at which the tests are read: ceil(j * look * N) for j = 1..; the last one is the cap
    (uncapped: cap=None, looks continue to N)."""
    pts, j = [], 1
    while True:
        n = int(np.ceil(j * look * N - 1e-9))
        if cap is not None and n > int(np.ceil(cap * N - 1e-9)):
            break
        n = min(n, N)
        if pts and n == pts[-1]:
            break
        pts.append(n)
        if n >= N:
            break
        j += 1
    if cap is not None:
        c = int(np.ceil(cap * N - 1e-9))
        if pts[-1] != c:
            pts.append(c)
    return pts


def exact_r0(r0, scale=10000):
    """Requirement as an exact fraction p/scale. Every requirement in the evaluation has at most four decimals
    (hardest-case levels are rounded to 4 decimals; sweep and R 85 levels have 2), so p is an integer. v1.1."""
    p = round(float(r0) * scale)
    if abs(p / scale - float(r0)) > 1e-12:
        raise ValueError(f"r0={r0!r} is not a multiple of 1/{scale}")
    return int(p), int(scale)


def log_wealth(X, null_total, N, B, clip=CLIP, Xint=None, null_int=None, scale=1):
    """Betting supermartingale for H0: mean of the N-image population <= null_total / N (sampling without
    replacement). X: (orders, draws) scores in [0, B]. Returns log wealth after each draw, shape (orders, draws).
    Bet: predictable plug-in; mean estimate shrunk toward the current null mean by one pseudo-draw; variance from
    the sample (B/4)^2 before two draws); lambda = d / (v + d^2), clipped to [0, clip / mu] so every wealth
    factor is >= 1 - clip.

    Boundary handling (v1.1; corrects v1). Let K be the null total minus the drawn total.
      K < 0           : the drawn images alone exceed the null total, so the null is false for certain (+inf).
      K = 0           : the null is still possible (every remaining image would have to score 0); a drawn score of
                        0 leaves the wealth unchanged, a positive one makes K < 0. v1 treated K = 0 as certain
                        rejection, which can reject a true null.
      K >= B * nrem   : every remaining score is consistent with the null, so the test cannot reject (-inf).
    With Xint (integer scores times `scale`) and null_int (integer null total times `scale`), K and these three
    comparisons are evaluated in exact integer arithmetic; the float path keeps v1's comparisons for reference
    only. The bet itself uses floats; it is predictable and nonnegative whatever its rounding."""
    T, D = X.shape
    exact = Xint is not None
    out = np.empty((T, D)); lw = np.zeros(T); S = np.zeros(T); sxx = np.zeros(T)
    if exact:
        Xint = np.asarray(Xint, dtype=np.int64); Si = np.zeros(T, dtype=np.int64)
        null_int = int(null_int); Bint = int(round(B * scale))
    for i in range(D):
        nrem = N - i
        if exact:
            K = null_int - Si                          # exact, in units of 1/scale
            mu = K / (scale * nrem)
            certain = K < 0
            zero = K == 0
            cannot = K >= Bint * nrem
        else:
            mu = (null_total - S) / nrem
            certain = mu <= 0                          # v1 behaviour (kept only for comparison)
            zero = np.zeros(T, bool)
            cannot = mu >= B
        mhat = (S + mu) / (i + 1)
        if i > 1:
            vhat = (sxx - S**2 / i) / (i - 1)
        else:
            vhat = np.full(T, (B / 4.0) ** 2)
        d = mhat - mu
        lam = np.clip(d / (vhat + d**2 + 1e-12), 0.0, clip / np.maximum(mu, 1e-12))
        lam = np.where(zero, 0.0, lam)                 # K = 0: no bet; a positive draw is caught below as K < 0
        x = X[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            inc = np.log1p(lam * (x - mu))
        inc = np.where(zero, 0.0, inc)
        inc = np.where(certain, np.inf, inc)
        inc = np.where(cannot & ~certain, -np.inf, inc)
        lw = np.where(np.isposinf(lw) | np.isneginf(lw), lw, lw + inc)
        S += x; sxx += x * x
        if exact:
            Si += Xint[:, i]
            lw = np.where((null_int - Si < 0) & ~np.isneginf(lw), np.inf, lw)
        else:
            lw = np.where(null_total - S < 0, np.inf, lw)
        out[:, i] = lw
    return out


def perturb(M, R, rng, kind=None, q=0.0):
    """Auditor-error sensitivity (supplement). M, R: matched and reference counts of drawn images (orders x draws).
    'miss_uniform': each reference box missed with probability q (matched and unmatched alike).
    'miss_unmatched': only boxes the detector missed are missed by the auditor, with probability q (the direction
    that inflates recall). 'shift': each matched box fails to match with probability q (box drawn differently)."""
    if kind is None or q == 0:
        return M, R
    M = M.astype(np.int64); R = R.astype(np.int64); U = R - M
    if kind == "miss_uniform":
        M2 = M - rng.binomial(M, q); U2 = U - rng.binomial(U, q)
    elif kind == "miss_unmatched":
        M2 = M; U2 = U - rng.binomial(U, q)
    elif kind == "shift":
        lost = rng.binomial(M, q); M2 = M - lost; U2 = U + lost
    else:
        raise ValueError(kind)
    return M2, M2 + U2


def run_audits(m, ref, r0, orders, B=B_DEFAULT, alpha=ALPHA, look=LOOK, cap=CAP, noise=None, rng=None, clip=CLIP,
               exact=True):
    """Run the audit for every sampling order. m, ref: per-image matched and reference counts (population, length N).
    orders: (T, D) image indices without replacement, D >= last look. Returns dict of arrays per order:
    outcome (str), images (labeled images at the decision), wealth_accept / wealth_adapt at each look."""
    N = len(m); T, D = orders.shape
    pts = look_points(N, look, cap)
    D = min(D, pts[-1]); orders = orders[:, :D]
    M, R = m[orders], ref[orders]
    if noise is not None:
        M, R = perturb(M, R, rng, *noise)
    over = R > B
    first_over = np.where(over.any(1), over.argmax(1), D + 1)
    Rc = np.minimum(R, B)                         # values beyond the stop point are never used
    A = M - r0 * Rc + r0 * B
    A = np.clip(A, 0.0, B)
    if exact:                                     # v1.1: certainty and cannot-reject decided in integers
        p, q = exact_r0(r0); Bi = int(round(B))
        if Bi != B:
            raise ValueError("B must be an integer")
        Ai = q * np.asarray(M, np.int64) - p * np.asarray(Rc, np.int64) + p * Bi   # q * a, exact
        Ai = np.clip(Ai, 0, q * Bi)              # as A above; only images past an 'invalid' stop can leave [0, q B]
        La = log_wealth(A, r0 * B * N, N, B, clip, Xint=Ai, null_int=p * Bi * N, scale=q)
        Lb = log_wealth(B - A, (1 - r0) * B * N, N, B, clip, Xint=q * Bi - Ai, null_int=(q - p) * Bi * N, scale=q)
    else:
        La = log_wealth(A, r0 * B * N, N, B, clip)
        Lb = log_wealth(B - A, (1 - r0) * B * N, N, B, clip)
    thr = np.log(1.0 / alpha)
    outcome = np.full(T, "adapt_cap" if cap is not None else "undecided_uncapped", dtype=object)
    images = np.full(T, float(pts[-1])); done = np.zeros(T, bool)
    wa = np.full((T, len(pts)), np.nan); wb = np.full((T, len(pts)), np.nan)
    for j, n in enumerate(pts):
        inv = ~done & (first_over < n)
        outcome[inv] = "invalid"; images[inv] = first_over[inv] + 1; done |= inv
        wa[:, j] = La[:, n - 1]; wb[:, j] = Lb[:, n - 1]
        acc = ~done & (La[:, n - 1] >= thr)
        ada = ~done & ~acc & (Lb[:, n - 1] >= thr)
        outcome[acc] = "accept"; outcome[ada] = "adapt_early"
        images[acc | ada] = n; done |= acc | ada
    return dict(outcome=outcome, images=images, looks=pts, log_wealth_accept=wa, log_wealth_adapt=wb)


def _w(lw):
    """Wealth for the record: a number, or 'null impossible' / 'cannot reject' when the bound was reached."""
    if np.isposinf(lw):
        return "null impossible (decided)"
    if np.isneginf(lw):
        return "cannot reject"
    return round(float(np.exp(lw)), 4)


def decision_record(network, detector, class_set, requirement, requirement_source, r0, N, res, k, B=B_DEFAULT,
                    alpha=ALPHA, true_recall=None):
    """One audit's record (res: run_audits output for a single order)."""
    n_dec = int(res["images"][0]); pts = res["looks"]
    looks = []
    for j, n in enumerate(pts):
        if n > n_dec:
            break
        looks.append(dict(images_labeled=int(n), share=round(n / N, 4),
                          wealth_accept=_w(res["log_wealth_accept"][0, j]),
                          wealth_adapt=_w(res["log_wealth_adapt"][0, j])))
    rec = dict(network=network, detector=detector, class_set=class_set,
               requirement=dict(recall=r0, source=requirement_source, text=requirement),
               risk_limit=alpha, decision_threshold_wealth=1 / alpha, bound_boxes_per_image=B,
               operating_threshold=dict(rule="top floor(k N / 100) predictions over all images", k=k),
               network_images=N, look_interval=LOOK, cap_share=CAP,
               looks=looks, outcome=str(res["outcome"][0]), images_labeled=n_dec)
    if true_recall is not None:
        rec["full_label_recall_for_evaluation_only"] = true_recall
    return rec


def _binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), exact (log-space sum)."""
    if k <= 0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k, n + 1)]
    mx = max(terms)
    return min(1.0, math.exp(mx) * sum(math.exp(t - mx) for t in terms))


def min_orders_for_power(p0=0.05, p1=0.10, alpha=0.05, power=0.80):
    """Smallest n for which the exact one-sided binomial test of 'rate <= p0' at level alpha has the given power
    against rate p1 (register Section 4; Cohen 1992 for power 0.80)."""
    for n in range(10, 5000):
        c = 0
        while _binom_sf(c, n, p0) > alpha:
            c += 1
        if _binom_sf(c, n, p1) >= power:
            return n, c
    return None


def exact_check(k, n, p0=0.05):
    """One-sided exact binomial p-value of k wrong decisions in n orders against rate p0."""
    return _binom_sf(k, n, p0)
