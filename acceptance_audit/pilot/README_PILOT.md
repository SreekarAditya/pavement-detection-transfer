# Pilot audit: run sheet

Setting (fixed in `pilot_config.json`): detector YOLOv12m (seed 0); Ecuador network (1,291 images); merged cracks; requirements 0.33, 0.60 and 0.85 (AASHTO R 85 levels, stated as an assumption). Frozen audit (`../frozen/audit_core.py`): risk limit 5%, looks after every 5% of the images (65, 130, 194 and 259 images), cap 20% (259 images). Drawing order: simple random sampling without replacement, seeded from (pilot, detector, collection, class set), built the same way as the full run (`order.json`, sha256 97fe532b…).

Auditors: A and B. Positions 1–50 of the order are labeled by both (agreement); A's labels are the reference there. After that, A labels the odd positions and B the even ones (A: 155 images, B: 154 images at most). The audit stops when all three requirements are decided, or at the cap.

## Before the pilot (once)

1. Commit the pilot files to the code repository, so that the procedure and the drawing order are fixed before any label exists (Terminal):
   ```
   cd <your clone of this repository>
   git add acceptance_audit/pilot
   git commit -m "Fix the pilot audit procedure and drawing order before labeling"
   git push origin main
   ```
2. Do **not** open `09_results/autcon_pilot/hidden/alerts.json` (the detector's boxes).

## Trial run (Thursday, about 15 minutes)

1. Terminal, from the project folder:
   ```
   cd <project folder>
   /opt/anaconda3/bin/python3 05_scripts/autcon/pilot/pilot_server.py "$PWD"
   ```
2. Open http://127.0.0.1:8765 in a browser. Press **Trial as A** (Sahasra: **Trial as B**, in a second browser window).
3. Label the 10 practice images (they are never part of the audit). Check that boxes draw where you drag, Enter saves, Z undoes, and the timer stops on pause.
4. Stop the server with Ctrl+C. Trial labels are kept apart in `09_results/autcon_pilot/labels/trial/`; tell me when done and I will check that the boxes land in the right place on the images.

## Pilot day (Friday)

1. Start the server as above. Each auditor opens http://127.0.0.1:8765 in their own browser window and picks A or B.
2. Label until the page says the audit is complete. Breaks: press **P**. The server can be stopped and restarted at any time; nothing is lost.
3. When the page says complete, stop the server and run:
   ```
   /opt/anaconda3/bin/python3 05_scripts/autcon/pilot/pilot_analysis.py "$PWD"
   ```
   It writes `09_results/autcon_pilot/pilot_summary.json` (timing, the miss rate q for the sensitivity analysis, agreement, decisions against the full-label recall). The decision records are in `decision_records.json`.

## Files

| File | Role |
| --- | --- |
| `pilot_config.json` | Setting, requirements and their sources, seed keys, assignment |
| `pilot_prepare.py` | Builds the drawing order and the hidden alert boxes; self-check against the frozen per-image table (0 of 1,291 images differ) |
| `pilot_server.py`, `pilot_page.html` | Labeling tool and live test (frozen `run_audits` and `decision_record`) |
| `pilot_analysis.py` | Timing, miss rate q and its Wilson upper bound, agreement, decisions |
| `test_pilot_sim.py` | End-to-end test: labels from the released annotations through the web interface reproduce the frozen audit's decisions exactly (passed 8 December: 0.33 adapt at cap, 259 images; 0.60 adapt early, 130; 0.85 adapt early, 65) |
| `LABELING_INSTRUCTIONS.md` | What to label and how |
