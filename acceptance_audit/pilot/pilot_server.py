"""Pilot audit: labeling server and live test (localhost only). Usage, from the project root:
  /opt/anaconda3/bin/python3 05_scripts/autcon/pilot/pilot_server.py "$PWD"        then open http://127.0.0.1:8765
Each auditor opens the page on the same Mac (or the other auditor's browser on the same Mac), picks A or B, and labels.
The auditors never see the detector's boxes, the released labels or the test's wealth. After each completed batch
(5% of the network's images) the frozen tests run on the reference labels; the page only says whether to continue.
Labels, timings and decision records are written to <project>/09_results/autcon_pilot/."""
import sys, os, json, time, zipfile, threading, numpy as np
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
ROOT = sys.argv[1]; PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/05_scripts/autcon/frozen"); sys.path.insert(0, f"{ROOT}/08_lock/root/scripts")
from audit_core import run_audits, decision_record, B_DEFAULT, ALPHA
from pdt_core import box_iou, n_matched
cfg = json.load(open(f"{HERE}/pilot_config.json"))
OUT = os.environ.get("PILOT_OUT") or f"{ROOT}/09_results/autcon_pilot"   # PILOT_OUT: test runs only
ORD = json.load(open(f"{OUT}/order.json"))
N, LOOKS, CAP = ORD["N"], ORD["looks"], ORD["cap"]
FILES = ORD["order"]                                  # position -> file
ZIP = zipfile.ZipFile(f"{ROOT}/{cfg['image_archive']}")
LOCK = threading.Lock()
QUEUE = {"A": ORD["queue_A"], "B": ORD["queue_B"]}
TRIAL = ORD["trial_positions"]
SHARED = cfg["shared_images"]

def zip_name(f):  # ecupdd__EPDD__train__images__X -> EPDD/train/images/X
    return "/".join(f.split("__")[1:])

def label_path(mode, aud, pos):
    return f"{OUT}/labels/{mode}/{aud}/{pos:04d}.json"

def load(mode, aud, pos):
    p = label_path(mode, aud, pos)
    return json.load(open(p)) if os.path.exists(p) else None

def reference_auditor(pos):
    if pos < SHARED: return cfg["reference_auditor_for_shared_images"]
    return "A" if (pos - SHARED) % 2 == 0 else "B"

def state():
    """Stateless: recomputed from the saved files. Returns completed looks, per-requirement decision, stop flag."""
    alerts = json.load(open(f"{OUT}/hidden/alerts.json"))
    m = np.zeros(N); ref = np.zeros(N); labeled = 0
    for pos in range(CAP):
        lab = load("audit", reference_auditor(pos), pos)
        if lab is None: break
        a = np.array(alerts[FILES[pos]], float).reshape(-1, 4); b = np.array(lab["boxes"], float).reshape(-1, 4)
        idx = pos                                       # population index = position (orders below are the identity)
        ref[idx] = len(b); m[idx] = 0 if (len(a) == 0 or len(b) == 0) else n_matched(box_iou(b, a))
        labeled = pos + 1
    done_looks = [n for n in LOOKS if n <= labeled]
    n_done = done_looks[-1] if done_looks else 0
    orders = np.arange(N)[None, :]
    dec = []
    for rq in cfg["requirements"]:
        res = run_audits(m, ref, rq["r0"], orders)
        decided = res["outcome"][0] in ("accept", "adapt_early", "invalid") and res["images"][0] <= n_done
        if not decided and n_done == CAP: decided = True        # cap reached: adapt at cap
        dec.append(dict(r0=rq["r0"], decided=bool(decided), outcome=str(res["outcome"][0]) if decided else "continue",
                        images=int(res["images"][0]) if decided else None, res=res))
    stop = all(d["decided"] for d in dec)
    n_needed = max([d["images"] for d in dec]) if stop else None
    return dict(labeled_in_order=labeled, looks_done=done_looks, n_done=n_done, decisions=dec, stop=stop, n_needed=n_needed, m=m, ref=ref)

def write_records(st):
    recs = []
    for rq, d in zip(cfg["requirements"], st["decisions"]):
        r = decision_record(cfg["network"], cfg["detector"], cfg["class_set_text"],
                            f"merged-crack recall of at least {rq['r0']}", rq["source"], rq["r0"], N, d["res"], cfg["k_alerts_per_100_images"],
                            true_recall=ORD["full_label_recall_for_evaluation_only"])
        recs.append(r)
    json.dump(dict(written=time.strftime("%Y-%m-%d %H:%M:%S %z"), records=recs), open(f"{OUT}/decision_records.json", "w"), indent=1)

def next_pos(aud, mode):
    if mode == "trial":
        for p in TRIAL:
            if load("trial", aud, p) is None: return p, None
        return None, "Trial finished. Thank you."
    st = state()
    limit = st["n_needed"] if st["stop"] else CAP
    for p in QUEUE[aud]:
        if p < limit and load("audit", aud, p) is None:
            # shared images are always labeled by both auditors
            return p, None
    if st["stop"]:
        write_records(st)
        return None, "The audit has reached a decision for every requirement. Labeling is complete. Thank you."
    return None, "Your images for this batch are done. Wait for the other auditor, then press Refresh."

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)): body = json.dumps(body).encode()
        elif isinstance(body, str): body = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self.send(200, open(f"{HERE}/pilot_page.html", encoding="utf-8").read(), "text/html; charset=utf-8")
        if u.path == "/api/next":
            aud, mode = q.get("auditor"), q.get("mode", "audit")
            if aud not in ("A", "B") or mode not in ("audit", "trial"): return self.send(400, {"error": "bad auditor or mode"})
            with LOCK: p, msg = next_pos(aud, mode)
            if p is None: return self.send(200, {"done": True, "message": msg})
            mine = TRIAL if mode == "trial" else QUEUE[aud]
            k = mine.index(p) + 1
            return self.send(200, {"done": False, "pos": p, "count": k, "of": len(mine) if mode == "trial" else None,
                                   "shared": mode == "audit" and p < SHARED})
        if u.path == "/img":
            p = int(q["pos"]); return self.send(200, ZIP.read(zip_name(FILES[p])), "image/jpeg")
        if u.path == "/api/progress":
            with LOCK: st = state()
            return self.send(200, {"labeled_in_order": st["labeled_in_order"], "batches_done": len(st["looks_done"]),
                                   "batches_max": len(LOOKS), "stop": st["stop"]})
        return self.send(404, {"error": "not found"})
    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/label": return self.send(404, {"error": "not found"})
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        aud, mode, pos = d["auditor"], d["mode"], int(d["pos"])
        boxes = [[float(v) for v in b] for b in d["boxes"]]
        for b in boxes:
            if not (b[2] > b[0] and b[3] > b[1]): return self.send(400, {"error": "box with zero size"})
        with LOCK:
            if mode == "audit":
                if pos not in QUEUE[aud]: return self.send(400, {"error": "not this auditor's image"})
                st = state()
                if load("audit", aud, pos) is not None and pos < st["n_done"]:
                    return self.send(409, {"error": "this image is in a completed batch and cannot be changed"})
            os.makedirs(os.path.dirname(label_path(mode, aud, pos)), exist_ok=True)
            rec = dict(auditor=aud, mode=mode, position=pos, file=FILES[pos], boxes=boxes, n_boxes=len(boxes),
                       seconds=round(float(d["seconds"]), 2), paused_seconds=round(float(d.get("paused_seconds", 0)), 2),
                       image_size=d.get("image_size"), saved=time.strftime("%Y-%m-%d %H:%M:%S %z"))
            json.dump(rec, open(label_path(mode, aud, pos), "w"), indent=1)
        return self.send(200, {"saved": True})

if __name__ == "__main__":
    os.makedirs(f"{OUT}/labels", exist_ok=True)
    print(f"Pilot server for {cfg['network']}, {N} images, looks {LOOKS}. Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
