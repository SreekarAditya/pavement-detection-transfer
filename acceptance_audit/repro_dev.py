"""Re-run the YOLOv12m development cells with the frozen code and compare with sim_dev2 (5 December)."""
import sys, glob, numpy as np, pandas as pd
from audit_core import run_audits, cell_seed, look_points
IN, DEV, OUT, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = []
for f in sorted(glob.glob(f"{IN}/yolo12m_seed0__*.parquet")):
    _, coll, cs = f.split("/")[-1][:-8].split("__")
    df = pd.read_parquet(f); m = df.matched.to_numpy(float); r = df.refs.to_numpy(float)
    N = len(df); R = m.sum() / r.sum()
    rng = np.random.default_rng(cell_seed("yolo12m_seed0", coll, cs))
    O = np.argsort(rng.random((T, N)), axis=1)[:, :look_points(N)[-1]]
    r0s = sorted({round(min(max(R + d, 0.01), 0.99), 4) for d in (-0.15, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.15)}
                 | ({0.33, 0.60, 0.85} if cs == "crack" else set()))
    for r0 in r0s:
        out = run_audits(m, r, r0, O)
        for o in ("accept", "adapt_early", "adapt_cap", "invalid"):
            rows.append(dict(collection=coll, class_set=cs, R_true=R, r0=r0, gap=round(R - r0, 3), outcome=o,
                             rate=float((out["outcome"] == o).mean())))
new = pd.DataFrame(rows); new.to_csv(OUT, index=False)
dev = pd.read_csv(DEV)
j = new.merge(dev[["collection", "class_set", "r0", "outcome", "rate"]], on=["collection", "class_set", "r0", "outcome"],
              how="left", suffixes=("_frozen", "_dev"))
j["diff"] = j.rate_frozen - j.rate_dev
print("cells:", j.groupby(["collection", "class_set", "r0"]).ngroups, "| max |diff|:", round(j["diff"].abs().max(), 4))
wrong_acc = new[(new.outcome == "accept") & (new.R_true < new.r0)].rate.max()
wrong_ada = new[(new.outcome == "adapt_early") & (new.R_true > new.r0)].rate.max()
print("max wrong-accept rate:", wrong_acc, "| max wrong early-adapt rate:", wrong_ada, "| invalid:", new[new.outcome=="invalid"].rate.max())
print(j.loc[j["diff"].abs().nlargest(8).index, ["collection", "class_set", "r0", "gap", "outcome", "rate_frozen", "rate_dev"]].to_string(index=False))
