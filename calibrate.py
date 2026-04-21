"""
Step 2: Fit a linear regression from model raw outputs
        to ground truth MOS scores. Saves calibration.npy.

Run AFTER recompute_stats.py:
    python calibrate.py

Your CSV must have columns:
    videoname, TSV, B, SR, S, U, O
"""

import os, glob, csv
import numpy as np
from inference_model import predict

# ── CONFIG ─────────────────────────────────────────
VIDEO_DIR  = "calib"
LABELS_CSV = "labels.csv"
# ───────────────────────────────────────────────────

# Load ground truth
gt = {}
with open(LABELS_CSV) as f:
    reader = csv.DictReader(f)
    for row in reader:
        name = os.path.basename(row["videoname"].strip())
        gt[name] = [
            float(row["TSV"]), float(row["B"]),
            float(row["SR"]),  float(row["S"]),
            float(row["U"]),   float(row["O"])
        ]

print(f"Loaded {len(gt)} ground truth entries")

raw_attrs  = []
raw_mos    = []
true_attrs = []
true_mos   = []

videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
print(f"Found {len(videos)} videos\n")

for vpath in videos:
    name = os.path.basename(vpath)
    if name not in gt:
        print(f"  SKIP {name} — no ground truth")
        continue
    try:
        attrs, mos = predict(vpath)
        raw_attrs.append(attrs[0].tolist())
        raw_mos.append(float(mos))
        true_attrs.append(gt[name][:5])
        true_mos.append(gt[name][5])
        print(f"  OK  {name}  raw={mos:.1f}  true={gt[name][5]:.3f}")
    except Exception as e:
        print(f"  ERR {name}: {e}")

if len(raw_mos) < 2:
    print("\nNeed at least 2 matched videos. Exiting.")
    exit(1)

raw_attrs  = np.array(raw_attrs)
raw_mos    = np.array(raw_mos)
true_attrs = np.array(true_attrs)
true_mos   = np.array(true_mos)

def fit_linear(x, y):
    A       = np.vstack([x, np.ones_like(x)]).T
    (a, b), _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred    = a * x + b
    rmse    = np.sqrt(np.mean((pred - y) ** 2))
    pearson = float(np.corrcoef(pred, y)[0, 1])
    return float(a), float(b), float(rmse), pearson

calib      = {"attrs": [], "overall": None}
attr_names = ["TSV", "Brightness", "Specular", "Stability", "Utility"]

print("\n── Calibration fit ──────────────────────────────")
for i, name in enumerate(attr_names):
    a, b, rmse, r = fit_linear(raw_attrs[:, i], true_attrs[:, i])
    calib["attrs"].append({"a": a, "b": b})
    print(f"  {name:18s}  a={a:.2e}  b={b:.4f}  RMSE={rmse:.4f}  r={r:.3f}")

a, b, rmse, r = fit_linear(raw_mos, true_mos)
calib["overall"] = {"a": a, "b": b}
print(f"  {'Overall':18s}  a={a:.2e}  b={b:.4f}  RMSE={rmse:.4f}  r={r:.3f}")

# Sanity check: apply calibration to training videos
print("\n── Sanity check (first 5 videos) ────────────────")
for i in range(min(5, len(raw_mos))):
    pred = calib["overall"]["a"] * raw_mos[i] + calib["overall"]["b"]
    pred = np.clip(pred, 1.0, 5.0)
    print(f"  raw={raw_mos[i]:.1f}  predicted={pred:.3f}  true={true_mos[i]:.3f}")

np.save("calibration.npy", calib)
print(f"\n✅ Saved calibration.npy ({len(raw_mos)} videos used)")
print("   Restart the app to apply.")