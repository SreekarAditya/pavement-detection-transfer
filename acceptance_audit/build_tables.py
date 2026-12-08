"""Per-image tables for every detector x collection x class set: matched, reference and alert counts at the
label-free operating threshold (top floor(k N / 100) predictions of the class set over the N images, ranked and
matched by the locked pdt_core.QuotaRun; identical to the development harness). Usage:
  python build_tables.py <project root> <out dir>"""
import sys, os, numpy as np, pandas as pd
ROOT, OUT = sys.argv[1], sys.argv[2]
LOCK = f"{ROOT}/08_lock/root"
W = f"{ROOT}/06_pod_outputs/post_reg/revision/attempt_04/.control/mac-inputs/workspace"
sys.path.insert(0, f"{LOCK}/scripts")
from pdt_core import QuotaRun, quota_of
K = {"four": 152.49, "crack": 136.69, "pothole": 15.80}                       # registered alert targets
SETS = {"four": ([0, 1, 2, 3], None), "crack": ([0, 1, 2], {0: 0, 1: 0, 2: 0}), "pothole": ([3], None)}
OWN = [f"{a}_seed{s}" for a in ("yolov5s", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s") for s in (0, 42, 123)] \
      + ["yolo12n_seed0", "yolo12m_seed0"]
DB = ["rfdetr_nano", "rfdetr_small", "yolo26s", "yolo26m", "yolov8n", "yolov8s"]
FOUR = ["ecupdd", "ird", "svrdd"]; SEVEN = FOUR + ["hrp4k", "kent", "pdd2026", "rome"]
NEW = ["nrdd2024_georgia", "nrdd2024_turkiye"]
os.makedirs(OUT, exist_ok=True)
blocks = pd.read_csv(f"{LOCK}/s2/g4/blocks.csv")
blocks_new = pd.read_csv(f"{W}/phase_a/ext18/blocks.csv")

def tables(det, coll, P, L, files, bl, sets):
    for cs in sets:
        if os.path.exists(f"{OUT}/{det}__{coll}__{cs}.parquet"):
            continue
        classes, merge = SETS[cs]; N = len(files); q = quota_of(K[cs], N)
        qr = QuotaRun(P, L, files, classes, merge=merge, k_hint=K[cs])
        pw = np.ones(N, np.int64)[qr.img]; cw = np.cumsum(pw)
        full = cw <= q; jfull = np.bincount(qr.img[full], minlength=N)
        matched = qr.M[qr.off[:-1] + jfull].astype(np.int64)
        if len(cw) and cw[-1] > q:
            b = int(np.argmax(cw > q)); part = q - (int(cw[b - 1]) if b > 0 else 0)
            if part > 0:
                i = qr.img[b]; matched[i] += part * int(qr.M[qr.off[i] + jfull[i] + 1] - qr.M[qr.off[i] + jfull[i]]); jfull[i] += part
        df = pd.DataFrame({"file": files, "matched": matched, "refs": qr.nref, "alerts": jfull}).merge(bl[["file", "block"]], on="file", how="left")
        df.to_parquet(f"{OUT}/{det}__{coll}__{cs}.parquet")
        print(det, coll, cs, "N", N, "refs", int(df.refs.sum()), "recall", round(df.matched.sum() / max(df.refs.sum(), 1), 4),
              "max refs/img", int(df.refs.max()), "no block", int(df.block.isna().sum()), flush=True)

for coll in SEVEN:
    L = pd.read_parquet(f"{LOCK}/s2/g4/labels_final_{coll}.parquet"); bl = blocks[blocks.collection == coll]; files = sorted(bl.file)
    sets = ["four", "crack", "pothole"] if coll in FOUR else ["pothole"]
    for det in OWN:
        tables(det, coll, pd.read_parquet(f"{LOCK}/s2/s2a/sealed_ext/{coll}/{det}.parquet"), L, files, bl, sets)
    for det in DB:
        tables(det, coll, pd.read_parquet(f"{LOCK}/s2/s2b/sealed_b/{coll}/{det}.parquet"), L, files, bl, sets)
for coll in NEW:
    files = sorted(open(f"{W}/phase_a/ext18/{coll}/pool_final.txt").read().split())
    L = pd.concat([pd.read_parquet(f"{W}/phase_a/ext18/{coll}/open/labels_calibration.parquet"),
                   pd.read_parquet(f"{W}/phase_a/ext18/private/heldout_labels_{coll}.parquet")])
    bl = blocks_new[blocks_new.collection == coll]
    for det in OWN + DB:
        tables(det, coll, pd.read_parquet(f"{W}/inputs/09_B/pred18/{det}/{coll}.parquet"), L, files, bl, ["crack"])
