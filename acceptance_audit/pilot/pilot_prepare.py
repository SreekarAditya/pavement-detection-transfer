"""Prepare the pilot audit (run once, before the pilot; label-free except the self-check).
Writes to <project>/09_results/autcon_pilot/:
  order.json          drawing order (frozen procedure: simple random sampling without replacement, seeded),
                      look points, cap, queue of each auditor, trial images
  hidden/alerts.json  the detector's alert boxes per image at the label-free operating threshold
                      (DO NOT OPEN before the pilot ends: the auditors must not see the detector's boxes)
Self-check: matching the alert boxes against the released labels reproduces the frozen per-image table exactly.
Usage: python pilot_prepare.py <project root>"""
import sys, os, json, hashlib, numpy as np, pandas as pd
ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/05_scripts/autcon/frozen"); sys.path.insert(0, f"{ROOT}/08_lock/root/scripts")
from audit_core import cell_seed, look_points
from pdt_core import box_iou, n_matched, COLS
cfg = json.load(open(f"{HERE}/pilot_config.json"))
OUT = f"{ROOT}/09_results/autcon_pilot"; os.makedirs(f"{OUT}/hidden", exist_ok=True)
coll, det = cfg["collection"], cfg["detector"]
T = pd.read_parquet(f"{ROOT}/09_results/autcon_freeze/tables/{det}__{coll}__crack.parquet")   # frozen per-image table
files = list(T.file); N = len(files)
assert files == sorted(files)
P = pd.read_parquet(f"{ROOT}/08_lock/root/s2/s2a/sealed_ext/{coll}/{det}.parquet")
P = P[P.cls.isin([0, 1, 2])].copy()                                   # merged cracks: classes 0, 1, 2
alerts = {}
for f, g in P.groupby("file"):
    g = g.iloc[np.lexsort((g.y2.to_numpy(), g.x2.to_numpy(), g.y1.to_numpy(), g.x1.to_numpy(), -g.conf.to_numpy()))]
    alerts[f] = g[COLS].to_numpy()
nal = dict(zip(T.file, T.alerts))
alert_boxes = {f: (alerts[f][: int(nal[f])].round(3).tolist() if nal[f] > 0 else []) for f in files}
assert all(len(alert_boxes[f]) == nal[f] for f in files), "alert counts differ from the frozen table"
# self-check against the released labels (merged crack classes)
L = pd.read_parquet(f"{ROOT}/08_lock/root/s2/g4/labels_final_{coll}.parquet"); L = L[L.cls.isin([0, 1, 2])]
Lg = dict(tuple(L.groupby("file")))
bad = 0
for f, m_ref, r_ref in zip(T.file, T.matched, T.refs):
    lab = Lg.get(f); a = np.array(alert_boxes[f]).reshape(-1, 4)
    r = 0 if lab is None else len(lab)
    m = 0 if (lab is None or len(a) == 0) else n_matched(box_iou(lab[COLS].to_numpy(), a))
    bad += (m != m_ref) or (r != r_ref)
print("self-check: images whose matched or reference count differs from the frozen table:", bad, "of", N)
assert bad == 0
seed = cell_seed(*cfg["seed_keys"])
order = np.argsort(np.random.default_rng(seed).random((1, N)), 1)[0]      # same construction as run_full.py
looks = look_points(N)
S = cfg["shared_images"]; cap = looks[-1]
qa = list(range(S)) + [p for p in range(S, cap) if (p - S) % 2 == 0]
qb = list(range(S)) + [p for p in range(S, cap) if (p - S) % 2 == 1]
trial = list(range(N - cfg["trial_images"], N))
rec = dict(network=cfg["network"], detector=det, class_set=cfg["class_set"], N=N, seed=int(seed), seed_keys=cfg["seed_keys"],
           looks=looks, cap=cap, order=[files[i] for i in order], queue_A=qa, queue_B=qb, trial_positions=trial,
           full_label_recall_for_evaluation_only=round(float(T.matched.sum() / T.refs.sum()), 6))
json.dump(rec, open(f"{OUT}/order.json", "w"), indent=0)
json.dump(alert_boxes, open(f"{OUT}/hidden/alerts.json", "w"))
for p in ("order.json", "hidden/alerts.json"):
    print(p, hashlib.sha256(open(f"{OUT}/{p}", "rb").read()).hexdigest())
print("N", N, "seed", seed, "looks", looks, "queue A", len(qa), "queue B", len(qb))
