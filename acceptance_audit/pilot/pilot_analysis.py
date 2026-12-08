"""After the pilot: timing, agreement and the auditors' miss rate q for noise_sensitivity.py.
Usage: python pilot_analysis.py <project root>      (writes 09_results/autcon_pilot/pilot_summary.json)
Definitions (fixed before the pilot):
- seconds per image: active labeling time (paused time excluded), audit images only, per auditor and pooled.
- q: share of released reference boxes (merged cracks) on the auditor's audited images with no auditor box at
  intersection over union >= 0.5, pooled over both auditors (shared images count once per auditor); upper bound:
  one-sided 95% Wilson bound (z = 1.6449). These are the inputs of noise_sensitivity.py.
- agreement with released labels, both directions, one-to-one matching at 0.5 (locked pdt_core.n_matched):
  share of auditor boxes matched, share of released boxes matched.
- agreement between auditors on the shared images: one-to-one matches as a share of A's and of B's boxes.
- the decision for each requirement against the full-label recall (decision records)."""
import sys, os, json, glob, math, numpy as np, pandas as pd
ROOT = sys.argv[1]
sys.path.insert(0, f"{ROOT}/08_lock/root/scripts")
from pdt_core import box_iou, n_matched, COLS
OUT = os.environ.get("PILOT_OUT") or f"{ROOT}/09_results/autcon_pilot"
ORD = json.load(open(f"{OUT}/order.json"))
L = pd.read_parquet(f"{ROOT}/08_lock/root/s2/g4/labels_final_ecupdd.parquet"); L = L[L.cls.isin([0, 1, 2])]
Lg = {f: g[COLS].to_numpy() for f, g in L.groupby("file")}
labs = {a: {int(os.path.basename(p)[:4]): json.load(open(p)) for p in glob.glob(f"{OUT}/labels/audit/{a}/*.json")} for a in ("A", "B")}
def arr(b): return np.array(b, float).reshape(-1, 4)
def wilson_upper(k, n, z=1.6449):
    if n == 0: return None
    p = k / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c + r) / (1 + z * z / n)
out = {}
secs = {a: [r["seconds"] for r in labs[a].values()] for a in labs}
allsec = secs["A"] + secs["B"]
out["timing"] = {a: dict(images=len(secs[a]), median_seconds=float(np.median(secs[a])) if secs[a] else None,
                         mean_seconds=float(np.mean(secs[a])) if secs[a] else None, hours=round(sum(secs[a]) / 3600, 3)) for a in labs}
out["timing"]["pooled"] = dict(images=len(allsec), median_seconds=float(np.median(allsec)) if allsec else None,
                               mean_seconds=float(np.mean(allsec)) if allsec else None, hours=round(sum(allsec) / 3600, 3))
miss = tot = 0; am = ab = rm = rb = 0
for a in labs:
    for pos, r in labs[a].items():
        f = ORD["order"][pos]; ref = Lg.get(f, np.zeros((0, 4))); aud = arr(r["boxes"])
        tot += len(ref)
        if len(ref):
            miss += int((box_iou(ref, aud).max(1) < 0.5).sum()) if len(aud) else len(ref)
        k = n_matched(box_iou(ref, aud)) if (len(ref) and len(aud)) else 0
        am += k; ab += len(aud); rm += k; rb += len(ref)
out["miss_rate_q"] = dict(released_boxes=tot, missed=miss, q=miss / tot if tot else None, q_upper95_wilson=wilson_upper(miss, tot))
out["agreement_with_released"] = dict(auditor_boxes=ab, released_boxes=rb, matched=am,
                                      share_of_auditor_boxes=am / ab if ab else None, share_of_released_boxes=rm / rb if rb else None)
S = [p for p in labs["A"] if p in labs["B"]]
k = sum(n_matched(box_iou(arr(labs["A"][p]["boxes"]), arr(labs["B"][p]["boxes"]))) if (labs["A"][p]["n_boxes"] and labs["B"][p]["n_boxes"]) else 0 for p in S)
na = sum(labs["A"][p]["n_boxes"] for p in S); nb = sum(labs["B"][p]["n_boxes"] for p in S)
out["agreement_between_auditors"] = dict(shared_images=len(S), boxes_A=na, boxes_B=nb, matched=k,
                                         share_of_A=k / na if na else None, share_of_B=k / nb if nb else None)
if os.path.exists(f"{OUT}/decision_records.json"):
    recs = json.load(open(f"{OUT}/decision_records.json"))["records"]
    tr = ORD["full_label_recall_for_evaluation_only"]
    out["decisions"] = [dict(r0=r["requirement"]["recall"], outcome=r["outcome"], images_labeled=r["images_labeled"],
                             share=round(r["images_labeled"] / ORD["N"], 4), full_label_recall=tr,
                             correct=(r["outcome"] == "accept") == (tr >= r["requirement"]["recall"])) for r in recs]
json.dump(out, open(f"{OUT}/pilot_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
