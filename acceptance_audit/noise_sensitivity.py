"""Auditor-error sensitivity (supplement), run after the pilot audit.
q = the auditors' measured miss rate in the pilot: share of released reference boxes (merged cracks, the pilot's
audited Ecuador images) with no auditor box at intersection over union >= 0.5, pooled over both auditors; and the
one-sided 95% upper confidence bound of that rate (Wilson). Two error models (audit_core.perturb):
  miss_uniform   : every reference box missed with probability q;
  miss_unmatched : only boxes the detector missed are missed, with probability q (inflates recall: worst case).
Applied to every table at the hardest-case cells and the R 85 levels, 2,000 orders, frozen audit otherwise.
  python noise_sensitivity.py <tables dir> <out csv> <q_measured> <q_upper> [workers]"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from audit_core import run_audits, cell_seed, exact_check
TAB, OUT, QM, QU = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else os.cpu_count(); T = 2000
OFFS = (-0.15, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.15)

def one(path):
    det, coll, cs = os.path.basename(path)[:-8].split("__")
    df = pd.read_parquet(path); m = df.matched.to_numpy(float); ref = df.refs.to_numpy(float); N = len(df); R = m.sum() / ref.sum()
    full = np.argsort(np.random.default_rng(cell_seed(det, coll, cs)).random((T, N)), 1).astype(np.int32)
    hard = sorted({round(min(max(R + d, 0.01), 0.99), 4) for d in OFFS} | ({0.33, 0.60, 0.85} if cs == "crack" else set()))
    rows = []
    for kind in ("miss_uniform", "miss_unmatched"):
        for qname, q in (("measured", QM), ("upper95", QU)):
            for r0 in hard:
                rng = np.random.default_rng(cell_seed(det, coll, cs, kind, qname, r0))
                o = run_audits(m, ref, r0, full, noise=(kind, q), rng=rng)["outcome"]
                row = dict(detector=det, collection=coll, class_set=cs, true_recall=R, r0=r0, gap=round(R - r0, 4),
                           error_model=kind, q_kind=qname, q=q, accept=float((o == "accept").mean()),
                           adapt_early=float((o == "adapt_early").mean()), adapt_cap=float((o == "adapt_cap").mean()))
                if R < r0:
                    k = int((o == "accept").sum()); row["wrong_accept"] = k; row["p_exact_wrong_accept"] = exact_check(k, T)
                rows.append(row)
    return rows

if __name__ == "__main__":
    with Pool(WORKERS) as p:
        rows = [r for rs in p.imap_unordered(one, sorted(glob.glob(f"{TAB}/*.parquet"))) for r in rs]
    pd.DataFrame(rows).to_csv(OUT, index=False); print(len(rows), "rows")
