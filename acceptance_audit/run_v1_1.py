"""Corrected evaluation (v1.1): every analysis that uses the betting test, rerun with the boundary correction of
audit_core v1.1. Same tables, cells, seeds and sampling orders as v1 (run_full.py at tag acceptance-audit-freeze-v1).
Not rerun: the fixed-sample comparison rules (baselines.py, unchanged; they do not use the betting test) and the
registered baselines.

  python run_v1_1.py <tables dir> <out dir> [workers]

Outputs in <out dir>:
  cells.csv          main audit, 10,402 cells (as v1, plus labeling cost over ALL audits and stop shares by look)
  sensitivity.csv    B = 100, looks every 2.5%, clip 0.5, block sampling (accept test only); hardest-case and R 85 cells
  planning.csv       uncapped audit on the same cells
  noise.csv          auditor-error grid q = 0.05, 0.10, 0.20, 0.30; models miss_uniform and miss_unmatched
  v1_vs_v1_1.csv     main cells: v1 outcome shares (exact=False path) next to v1.1, for the change log
  orders/<table>.npz per-order outcome code and images labeled, main analysis (kept for later questions)
  checks.json        exact binomial checks, as in v1
  shards/<table>.json one file per finished table; a rerun skips finished tables (resumable)
Cell classes use exact rational comparison of true recall Sum(m)/Sum(ref) with r0 = p/10000."""
import sys, os, glob, json, numpy as np, pandas as pd
from fractions import Fraction
from multiprocessing import Pool
from audit_core import run_audits, cell_seed, look_points, exact_check, min_orders_for_power, exact_r0
import run_full as RF

T = 2000
OFFS = RF.OFFS; R85 = RF.R85; SWEEP = RF.SWEEP
QGRID = (0.05, 0.10, 0.20, 0.30)
CODES = {"accept": 1, "adapt_early": 2, "adapt_cap": 3, "invalid": 4, "undecided_uncapped": 5}


def classes(m, ref, r0):
    Rf = Fraction(int(m.sum()), int(ref.sum())); p, q = exact_r0(r0); rf = Fraction(p, q)
    return Rf < rf, Rf > rf, Rf == rf


def summarize(base, out, m, ref, r0, N):
    R = m.sum() / ref.sum()
    o = out["outcome"]; im = out["images"]; row = dict(base, r0=r0, gap=round(R - r0, 4), orders=len(o))
    for k in CODES:
        row[k] = float((o == k).mean())
    dec = np.isin(o, ["accept", "adapt_early"])
    # v1 columns (decided audits only), kept for comparison with the v1 release
    row["median_share_decided"] = float(np.median(im[dec]) / N) if dec.any() else np.nan
    row["p90_share_decided"] = float(np.quantile(im[dec], 0.9) / N) if dec.any() else np.nan
    row["median_images_decided"] = float(np.median(im[dec])) if dec.any() else np.nan
    # v1.1: labeling cost over every audit, whatever its outcome (cap and invalid included)
    sh = im / N
    row["mean_share_all"] = float(sh.mean()); row["median_share_all"] = float(np.median(sh))
    row["q25_share_all"] = float(np.quantile(sh, 0.25)); row["q75_share_all"] = float(np.quantile(sh, 0.75))
    for j, n in enumerate(out["looks"], 1):
        row[f"stopped_by_look{j}"] = float((dec & (im <= n)).mean())
    below, above, equal = classes(m, ref, r0)
    row["inadequate"] = bool(below); row["boundary_equal"] = bool(equal)
    if below or equal:            # accept-test null true
        k = int((o == "accept").sum()); row["wrong_accept"] = k; row["p_exact_wrong_accept"] = exact_check(k, len(o))
    if above or equal:            # adapt-test null true
        k = int((o == "adapt_early").sum()); row["wrong_adapt_early"] = k; row["p_exact_wrong_adapt"] = exact_check(k, len(o))
    return row


def one_table(path):
    name = os.path.basename(path)[:-8]
    det, coll, cs = name.split("__")
    df = pd.read_parquet(path); m = df.matched.to_numpy(float); ref = df.refs.to_numpy(float)
    block = df.block.fillna(df.file).astype(str).to_numpy(); N = len(df); R = m.sum() / ref.sum()
    base = dict(detector=det, collection=coll, class_set=cs, N=N, true_recall=R, refs=int(ref.sum()),
                max_refs=int(ref.max()), alerts=int(df.alerts.sum()), matched=int(m.sum()))
    rng = np.random.default_rng(cell_seed(det, coll, cs))
    full = np.argsort(rng.random((T, N)), 1).astype(np.int32)       # identical to v1
    hard = sorted({round(min(max(R + d, 0.01), 0.99), 4) for d in OFFS} | (set(R85) if cs == "crack" else set()))
    allr = sorted(set(hard) | set(SWEEP))
    cells, sens, plan, noise, comp = [], [], [], [], []
    oc = np.zeros((len(allr), T), np.uint8); oi = np.zeros((len(allr), T), np.uint16)
    for k, r0 in enumerate(allr):
        res = run_audits(m, ref, r0, full)
        cells.append(summarize(dict(base, analysis="main"), res, m, ref, r0, N))
        oc[k] = [CODES[x] for x in res["outcome"]]; oi[k] = res["images"].astype(np.uint16)
        old = run_audits(m, ref, r0, full, exact=False)["outcome"]
        comp.append(dict(detector=det, collection=coll, class_set=cs, r0=r0, true_recall=R,
                         **{f"v1_{x}": float((old == x).mean()) for x in ("accept", "adapt_early", "adapt_cap")},
                         **{f"v1_1_{x}": float((res["outcome"] == x).mean()) for x in ("accept", "adapt_early", "adapt_cap")},
                         orders_changed=int((old != res["outcome"]).sum())))
    os.makedirs(f"{OUT}/orders", exist_ok=True)
    np.savez_compressed(f"{OUT}/orders/{name}.npz", r0=np.array(allr), outcome=oc, images=oi, N=N)
    for r0 in hard:
        sens.append(summarize(dict(base, analysis="B100"), run_audits(m, ref, r0, full, B=100.0), m, ref, r0, N))
        sens.append(summarize(dict(base, analysis="looks_2.5pct"), run_audits(m, ref, r0, full, look=0.025), m, ref, r0, N))
        sens.append(summarize(dict(base, analysis="clip_0.5"), run_audits(m, ref, r0, full, clip=0.5), m, ref, r0, N))
        acc = RF.block_accept(m, ref, block, r0, np.random.default_rng(cell_seed(det, coll, cs, "block")))
        below, above, equal = classes(m, ref, r0)
        row = dict(base, analysis="block_pps_accept_only", r0=r0, gap=round(R - r0, 4), orders=T,
                   accept=float(acc.mean()), inadequate=bool(below))
        if below or equal:
            row["wrong_accept"] = int(acc.sum()); row["p_exact_wrong_accept"] = exact_check(int(acc.sum()), T)
        sens.append(row)
        plan.append(summarize(dict(base, analysis="uncapped"), run_audits(m, ref, r0, full, cap=None), m, ref, r0, N))
        for kind in ("miss_uniform", "miss_unmatched"):
            for q in QGRID:
                nrng = np.random.default_rng(cell_seed(det, coll, cs, kind, q, r0))
                o = run_audits(m, ref, r0, full, noise=(kind, q), rng=nrng)["outcome"]
                below, above, equal = classes(m, ref, r0)
                nrow = dict(detector=det, collection=coll, class_set=cs, true_recall=R, r0=r0, gap=round(R - r0, 4),
                            error_model=kind, q=q, accept=float((o == "accept").mean()),
                            adapt_early=float((o == "adapt_early").mean()), adapt_cap=float((o == "adapt_cap").mean()),
                            inadequate=bool(below))
                if below or equal:
                    k = int((o == "accept").sum()); nrow["wrong_accept"] = k; nrow["p_exact_wrong_accept"] = exact_check(k, T)
                noise.append(nrow)
    return cells, sens, plan, noise, comp


def _do(path):
    name = os.path.basename(path)[:-8]
    shard = f"{OUT}/shards/{name}.json"
    if os.path.exists(shard):
        return name, True
    res = one_table(path)
    tmp = shard + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(zip(("cells", "sensitivity", "planning", "noise", "v1_vs_v1_1"), res)), f, default=float)
    os.replace(tmp, shard)                       # a shard exists only when its table finished
    return name, False


def merge(out_dir, n_tables):
    acc = {k: [] for k in ("cells", "sensitivity", "planning", "noise", "v1_vs_v1_1")}
    shards = sorted(glob.glob(f"{out_dir}/shards/*.json"))
    for sh in shards:
        d = json.load(open(sh))
        for k in acc:
            acc[k] += d[k]
    for k, rows in acc.items():
        pd.DataFrame(rows).to_csv(f"{out_dir}/{k}.csv", index=False)
    cells = pd.DataFrame(acc["cells"])
    wa = cells[cells.wrong_accept.notna()]; wd = cells[cells.wrong_adapt_early.notna()]
    checks = dict(code_version="1.1", tables=len(shards), tables_expected=n_tables, orders_per_cell=T, cells=len(cells),
                  min_orders_for_power=min_orders_for_power()[0],
                  accept_null_true_cells=len(wa), boundary_equal_cells=int(cells.boundary_equal.sum()),
                  wrong_accept_cells_rejecting_005=int((wa.p_exact_wrong_accept < 0.05).sum()),
                  max_wrong_accept_rate=float((wa.wrong_accept / wa.orders).max()),
                  adapt_null_true_cells=len(wd),
                  early_adapt_cells_rejecting_005=int((wd.p_exact_wrong_adapt < 0.05).sum()),
                  max_wrong_early_adapt_rate=float((wd.wrong_adapt_early / wd.orders).max()),
                  invalid_any=float(cells.invalid.max()),
                  orders_changed_v1_to_v1_1=int(pd.DataFrame(acc["v1_vs_v1_1"]).orders_changed.sum()))
    json.dump(checks, open(f"{out_dir}/checks.json", "w"), indent=1); print(checks)


if __name__ == "__main__":
    TAB, OUT = sys.argv[1], sys.argv[2]
    WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    os.makedirs(f"{OUT}/shards", exist_ok=True)
    paths = sorted(glob.glob(f"{TAB}/*.parquet"), key=lambda p: -os.path.getsize(p))   # largest first
    with Pool(WORKERS) as pool:
        for i, (name, skipped) in enumerate(pool.imap_unordered(_do, paths)):
            print(f"{i + 1}/{len(paths)}", name, "(already done)" if skipped else "", flush=True)
    merge(OUT, len(paths))
