"""
Step 1: Recompute mean.npy and std.npy using the FIXED
        768-dim SVD extraction that matches inference_model.py.

Run this BEFORE calibrate.py:
    python recompute_stats.py
    python calibrate.py

Then restart the app.
"""

import os, glob
import numpy as np
import cv2
import pywt

# ── CONFIG ─────────────────────────────────────────
VIDEO_DIR  = "calib"       # folder with your .mp4 files
N_FRAMES   = 32        # must match inference_model.py
# ───────────────────────────────────────────────────


def extract_svd(v, n_frames=N_FRAMES):
    cap = cv2.VideoCapture(v)
    L   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = set(
        np.linspace(0, max(L - 1, 1), n_frames)
          .astype(int).tolist()
    )
    feats = []
    i     = 0
    while True:
        r, f = cap.read()
        if not r:
            break
        if i in idx:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (128, 128))
            LL, (LH, HL, HH) = pywt.dwt2(g, 'haar')
            band_feats = []
            for b in [LL, LH, HL, HH]:
                U, S, V = np.linalg.svd(b, full_matrices=False)
                band_feats.append(np.max(U, axis=0))
                band_feats.append(S)
                band_feats.append(np.max(V, axis=0))
            feats.append(np.concatenate(band_feats))  # (768,)
        i += 1
    cap.release()
    if not feats:
        raise RuntimeError(f"No frames read from {v}")
    return np.mean(feats, axis=0)


videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
print(f"Found {len(videos)} videos\n")

all_feats = []
for vpath in videos:
    name = os.path.basename(vpath)
    try:
        feat = extract_svd(vpath)
        all_feats.append(feat)
        print(f"  OK  {name}  shape={feat.shape}")
    except Exception as e:
        print(f"  ERR {name}: {e}")

if not all_feats:
    print("No features extracted. Check VIDEO_DIR.")
    exit(1)

all_feats = np.stack(all_feats)          # (N, 768)
mean      = all_feats.mean(axis=0)       # (768,)
std       = all_feats.std(axis=0)        # (768,)

# Prevent division by zero for constant dimensions
std[std < 1e-8] = 1.0

np.save("mean.npy", mean)
np.save("std.npy",  std)

print(f"\n✅ Saved mean.npy and std.npy")
print(f"   Computed from {len(all_feats)} videos")
print(f"   Feature dim: {mean.shape[0]}")
print(f"   Mean range:  [{mean.min():.4f}, {mean.max():.4f}]")
print(f"   Std  range:  [{std.min():.4f},  {std.max():.4f}]")
print(f"\nNext: run  python calibrate.py")