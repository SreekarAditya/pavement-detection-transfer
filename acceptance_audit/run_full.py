"""Full evaluation (run after the freeze): every per-image table in <tables>, 2,000 sampling orders per cell.
  python run_full.py <tables dir> <out dir> [workers] [orders]
Cells per table: hardest-case r0 = true recall + d (d in -0.15,-0.10,-0.05,-0.02,+0.02,+0.05,+0.10,+0.15; clamped
to [0.01, 0.99]); AASHTO R 85 levels 0.33, 0.60, 0.85 (merged cracks only); operating-characteristic sweep r0 = 0.05,
0.10, ..., 0.95 (the curve's axis, not a decision threshold).
Outputs: cells.csv (main audit), sensitivity.csv (B = 100; clip 0.5; looks every 2.5%; block sampling with
probability proportional to size, accept test only), planning.csv (uncapped audit at hardest-case cells),
baselines.csv (fixed-sample rules on the same cells), checks.json (exact binomial checks)."""
import sys, os, glob, json, numpy as np, pandas as pd
from multiprocessing import Pool
from audit_core import run_audits, cell_seed, look_points, exact_check, min_orders_for_power, log_wealth, exact_r0
import baselines as BL
T = int(sys.argv[4]) if __name__ == "__main__" and len(sys.argv) > 4 else 2000
OFFS = (-0.15, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.15)
R85 = (0.33, 0.60, 0.85)
SWEEP = tuple(round(0.05 * i, 2) for i in range(1, 20))


def summarize(base, out, R, r0, N):
    o = out["outcome"]; im = out["images"]; row = dict(base, r0=r0, gap=round(R - r0, 4), orders=len(o))
    for k in ("accept", "adapt_early", "adapt_cap", "invalid", "undecided_uncapped"):
        row[k] = float((o == k).mean())
    dec = np.isin(o, ["accept", "adapt_early"])
    row["median_share_decided"] = float(np.median(im[dec]) / N) if dec.any() else np.nan
    row["p90_share_decided"] = float(np.quantile(im[dec], 0.9) / N) if dec.any() else np.nan
    row["median_images_decided"] = float(np.median(im[dec])) if dec.any() else np.nan
    if R < r0:
        k = int((o == "accept").sum()); row["wrong_accept"] = k; row["p_exact_wrong_accept"] = exact_check(k, len(o))
    if R > r0:
        k = int((o == "adapt_early").sum()); row["wrong_adapt_early"] = k; row["p_exact_wrong_adapt"] = exact_check(k, len(o))
    return row


def block_accept(m, ref, block, r0, rng, B=50.0, clip=0.75, alpha=0.05, look=0.05, cap=0.20, exact=True):
    """Sensitivity: blocks drawn without replacement with probability proportional to image count (ALPHA Section 4.2);
    accept test only; looks at completed 5% increments of images; cap 20%.
    v1.1: the null's certainty (drawn total above the null total) and K = 0 are decided in exact integers, as in
    audit_core.log_wealth; v1 rejected at K = 0 and compared floats."""
    ids, inv = np.unique(block, return_inverse=True)
    nb = np.bincount(inv).astype(float); Mb = np.bincount(inv, weights=m); Rb = np.bincount(inv, weights=ref)
    N = nb.sum(); K = len(nb)
    keys = np.log(rng.random((T, K))) / nb[None, :]; order = np.argsort(-keys, 1)
    cumn = np.cumsum(nb[order], 1); maxd = int((cumn <= cap * N + 1e-9).sum(1).max())
    order, cumn = order[:, :maxd], cumn[:, :maxd]
    A = Mb[order] - r0 * Rb[order] + r0 * B * nb[order]; X = A / nb[order]
    if exact:
        p, q = exact_r0(r0); Bi = int(round(B))
        Ai = (q * Mb.astype(np.int64) - p * Rb.astype(np.int64) + p * Bi * nb.astype(np.int64))[order]
        null_i = p * Bi * int(N); Si = np.zeros(T, np.int64)
    lw = np.zeros(T); S = np.zeros(T); nrem = np.full(T, N); sx = np.zeros(T); sxx = np.zeros(T); cnt = np.zeros(T)
    dec = np.zeros(T, bool); nxt = np.full(T, look * N)
    for i in range(maxd):
        if exact:
            Kint = null_i - Si
            mu = Kint / (q * nrem); certain = Kint < 0; zero = Kint == 0
        else:
            mu = (r0 * B * N - S) / nrem; certain = mu <= 0; zero = np.zeros(T, bool)
        mhat = (sx + mu) / (cnt + 1)
        vhat = np.where(cnt > 1, (sxx - sx**2 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), (B / 4) ** 2)
        d = mhat - mu; lam = np.clip(d / (vhat + d**2 + 1e-12), 0, clip / np.maximum(mu, 1e-12))
        lam = np.where(zero, 0.0, lam)
        with np.errstate(invalid="ignore", divide="ignore"):
            inc = np.where(certain, np.inf, np.where(zero, 0.0, np.log1p(lam * (X[:, i] - mu))))
        lw = np.where(dec, lw, lw + inc)
        S += A[:, i]; nrem -= nb[order[:, i]]; sx += X[:, i]; sxx += X[:, i] ** 2; cnt += 1
        if exact:
            Si += Ai[:, i]
            lw = np.where(~dec & (null_i - Si < 0), np.inf, lw)
        at_look = (cumn[:, i] >= nxt - 1e-9) & (cumn[:, i] <= cap * N + 1e-9)   # looks only within the cap
        hit = ~dec & at_look & (lw >= np.log(1 / alpha)); dec |= hit
        nxt = np.where(at_look, (np.floor(cumn[:, i] / (look * N) + 1e-9) + 1) * look * N, nxt)
    return dec


def one_table(path):
    det, coll, cs = os.path.basename(path)[:-8].split("__")
    df = pd.read_parquet(path); m = df.matched.to_numpy(float); ref = df.refs.to_numpy(float)
    block = df.block.fillna(df.file).astype(str).to_numpy(); N = len(df); R = m.sum() / ref.sum()
    base = dict(detector=det, collection=coll, class_set=cs, N=N, true_recall=R, refs=int(ref.sum()), max_refs=int(ref.max()))
    rng = np.random.default_rng(cell_seed(det, coll, cs))
    full = np.argsort(rng.random((T, N)), 1).astype(np.int32)
    hard = sorted({round(min(max(R + d, 0.01), 0.99), 4) for d in OFFS} | (set(R85) if cs == "crack" else set()))
    allr = sorted(set(hard) | set(SWEEP))
    cells, sens, plan, basel = [], [], [], []
    for r0 in allr:
        cells.append(summarize(dict(base, analysis="main"), run_audits(m, ref, r0, full), R, r0, N))
    for r0 in hard:
        sens.append(summarize(dict(base, analysis="B100"), run_audits(m, ref, r0, full, B=100.0), R, r0, N))
        sens.append(summarize(dict(base, analysis="looks_2.5pct"), run_audits(m, ref, r0, full, look=0.025), R, r0, N))
        sens.append(summarize(dict(base, analysis="clip_0.5"), run_audits(m, ref, r0, full, clip=0.5), R, r0, N))
        acc = block_accept(m, ref, block, r0, np.random.default_rng(cell_seed(det, coll, cs, "block")))
        row = dict(base, analysis="block_pps_accept_only", r0=r0, gap=round(R - r0, 4), orders=T, accept=float(acc.mean()))
        if R < r0:
            row["wrong_accept"] = int(acc.sum()); row["p_exact_wrong_accept"] = exact_check(int(acc.sum()), T)
        sens.append(row)
        plan.append(summarize(dict(base, analysis="uncapped"), run_audits(m, ref, r0, full, cap=None), R, r0, N))
    # fixed-sample baselines: statistics per order are independent of r0
    ag15 = BL.agency_rule(m, ref, full, 0.15); ag20 = BL.agency_rule(m, ref, full, 0.20)
    M_BOX = 400 if (coll == "ird" and cs == "four") else 800      # fixed-size block-interval rule: 800 boxes, 400 where the network has too few
    wl, wl_n, wl_ok = BL.wilson_800(m, ref, full, boxes=M_BOX)
    cr15 = BL.cluster_robust(m, ref, block, full, 0.15); cr20 = BL.cluster_robust(m, ref, block, full, 0.20)
    sb, sb_n = BL.submitted_block_800(m, ref, block, np.random.default_rng(cell_seed(det, coll, cs, "submitted")), T, boxes=M_BOX)
    stats = {"agency_15pct": (ag15, None), "agency_20pct": (ag20, None), "wilson_800_boxes": (wl, wl_n),
             "cluster_robust_15pct": (cr15, None), "cluster_robust_20pct": (cr20, None), "submitted_block_800_boxes": (sb, sb_n)}
    for r0 in allr:
        for name, (s, nimg) in stats.items():
            acc = s >= r0
            row = dict(base, baseline=name, r0=r0, gap=round(R - r0, 4), orders=T, accept=float(acc.mean()),
                       median_images=float(np.median(nimg)) if nimg is not None else
                       float(np.ceil((0.15 if "15" in name else 0.20) * N - 1e-9)))
            if name == "wilson_800_boxes":
                row["share_orders_below_800_boxes"] = float((~wl_ok).mean())
            if R < r0:
                row["wrong_accept"] = int(acc.sum())
            basel.append(row)
    return cells, sens, plan, basel


if __name__ == "__main__":
    TAB, OUT = sys.argv[1], sys.argv[2]
    WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(f"{TAB}/*.parquet"))
    C, S, P, Bs = [], [], [], []
    with Pool(WORKERS) as pool:
        for i, (c, s, p, b) in enumerate(pool.imap_unordered(one_table, paths)):
            C += c; S += s; P += p; Bs += b
            print(f"{i + 1}/{len(paths)}", c[0]["detector"], c[0]["collection"], c[0]["class_set"], flush=True)
    for name, rows in (("cells", C), ("sensitivity", S), ("planning", P), ("baselines", Bs)):
        pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)
    cells = pd.DataFrame(C); n_need = min_orders_for_power()[0]
    wa = cells[cells.true_recall < cells.r0]; wd = cells[cells.true_recall > cells.r0]
    checks = dict(orders_per_cell=T, min_orders_for_power=n_need,
                  wrong_accept_cells=len(wa), wrong_accept_cells_rejecting_005=int((wa.p_exact_wrong_accept < 0.05).sum()),
                  max_wrong_accept_rate=float((wa.wrong_accept / wa.orders).max()) if len(wa) else None,
                  early_adapt_cells=len(wd), early_adapt_cells_rejecting_005=int((wd.p_exact_wrong_adapt < 0.05).sum()),
                  max_wrong_early_adapt_rate=float((wd.wrong_adapt_early / wd.orders).max()) if len(wd) else None,
                  invalid_any=float(cells.invalid.max()))
    json.dump(checks, open(f"{OUT}/checks.json", "w"), indent=1); print(checks)
