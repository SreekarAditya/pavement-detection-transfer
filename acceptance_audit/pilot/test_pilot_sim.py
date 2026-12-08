"""End-to-end test of the pilot server: both auditors 'label' with the released labels (merged cracks) through the
HTTP interface; the tool's decisions must equal the frozen run_audits on the frozen per-image table in the same
drawing order. Run against a server started with PILOT_OUT pointing at a scratch copy.
Usage: python test_pilot_sim.py <project root> <port> <scratch dir>"""
import sys, json, urllib.request, numpy as np, pandas as pd
ROOT, PORT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, f"{ROOT}/05_scripts/autcon/frozen")
from audit_core import run_audits
U = f"http://127.0.0.1:{PORT}"
ORD = json.load(open(f"{OUT}/order.json")); cfg = json.load(open(f"{ROOT}/05_scripts/autcon/pilot/pilot_config.json"))
L = pd.read_parquet(f"{ROOT}/08_lock/root/s2/g4/labels_final_ecupdd.parquet"); L = L[L.cls.isin([0, 1, 2])]
Lg = {f: g[["x1", "y1", "x2", "y2"]].to_numpy().tolist() for f, g in L.groupby("file")}
def get(p): return json.loads(urllib.request.urlopen(U + p).read())
def post(d):
    req = urllib.request.Request(U + "/api/label", data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    try: return urllib.request.urlopen(req).status
    except urllib.error.HTTPError as e: return e.code
n_posted = {"A": 0, "B": 0}; done = {"A": False, "B": False}
for it in range(2000):
    for a in ("A", "B"):
        if done[a]: continue
        r = get(f"/api/next?auditor={a}&mode=audit")
        if r.get("done"):
            if "complete" in r["message"]: done[a] = True
            continue
        f = ORD["order"][r["pos"]]
        assert post(dict(auditor=a, mode="audit", pos=r["pos"], boxes=Lg.get(f, []), seconds=10, image_size=[1, 1])) == 200
        n_posted[a] += 1
    if all(done.values()): break
print("posted", n_posted, "done", done)
recs = json.load(open(f"{OUT}/decision_records.json"))["records"]
T = pd.read_parquet(f"{ROOT}/09_results/autcon_freeze/tables/yolo12m_seed0__ecupdd__crack.parquet").set_index("file")
m = T.loc[ORD["order"], "matched"].to_numpy(float); ref = T.loc[ORD["order"], "refs"].to_numpy(float)
ok = True
for rq, rec in zip(cfg["requirements"], recs):
    res = run_audits(m, ref, rq["r0"], np.arange(len(m))[None, :])
    exp = (str(res["outcome"][0]), int(res["images"][0])); got = (rec["outcome"], rec["images_labeled"])
    print("r0", rq["r0"], "expected", exp, "tool", got, "looks in record", len(rec["looks"]))
    ok &= exp == got
# a label in a completed batch cannot be changed
code = post(dict(auditor="A", mode="audit", pos=0, boxes=[], seconds=1))
print("overwrite inside a completed batch ->", code); ok &= code == 409
print("TEST", "PASS" if ok else "FAIL")
