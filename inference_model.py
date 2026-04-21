import torch
import torch.nn as nn
import timm
import numpy as np
import cv2
import pywt


# =============================
# MODEL
# =============================
class HybridNet(nn.Module):

    def __init__(self, svd_dim):

        super().__init__()

        self.cnn = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=False,
            num_classes=0
        )

        with torch.no_grad():
            dummy   = torch.zeros(1, 3, 224, 224)
            cnn_dim = self.cnn(dummy).shape[1]

        self.cnn_proj = nn.Linear(cnn_dim, 512)

        self.svd_proj = nn.Sequential(
            nn.Linear(svd_dim, 512),
            nn.GELU(),
            nn.Linear(512, 512)
        )

        self.fusion = nn.Sequential(
            nn.Linear(1024, 512),
            nn.GELU()
        )

        self.attr_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 512),
                nn.GELU(),
                nn.Linear(512, 1)
            ) for _ in range(5)
        ])

        self.overall = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )

    def forward(self, svd, frames):

        B, T, C, H, W = frames.shape
        frames = frames.view(B * T, C, H, W)

        cnn_feat = self.cnn(frames)
        cnn_feat = cnn_feat.view(B, T, -1).mean(1)
        cnn_feat = self.cnn_proj(cnn_feat)

        svd_feat = self.svd_proj(svd)

        fused = self.fusion(
            torch.cat([svd_feat, cnn_feat], dim=1)
        )

        attrs = torch.cat(
            [h(fused) for h in self.attr_heads], dim=1
        )

        overall = self.overall(fused).squeeze(-1)

        return attrs, overall


# =============================
# SVD EXTRACTION
# =============================
def extract_svd(v, n_frames=32):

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
                band_feats.append(np.max(U, axis=0))  # (64,)
                band_feats.append(S)                   # (64,)
                band_feats.append(np.max(V, axis=0))  # (64,)

            feats.append(np.concatenate(band_feats))  # (768,)

        i += 1

    cap.release()

    if not feats:
        raise RuntimeError(
            "No frames could be read from the video. "
            "Check the file is a valid MP4."
        )

    return np.mean(feats, axis=0)


# =============================
# FRAME SAMPLING
# =============================
def sample_frames(v, n=8):

    cap = cv2.VideoCapture(v)
    L   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = set(
        np.linspace(0, max(L - 1, 1), n)
          .astype(int).tolist()
    )

    fs = []; i = 0

    while True:
        r, f = cap.read()
        if not r:
            break
        if i in idx:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            f = cv2.resize(f, (224, 224))
            fs.append(f / 255.)
        i += 1

    cap.release()

    if not fs:
        raise RuntimeError("No frames could be sampled from the video.")

    while len(fs) < n:
        fs.append(fs[-1])

    fs = np.stack(fs).transpose(0, 3, 1, 2)
    return torch.tensor(fs).unsqueeze(0).float()


# =============================
# LOAD MODEL
# =============================
def load_model():

    mean    = np.load("mean.npy")
    std     = np.load("std.npy")
    svd_dim = len(mean)

    model = HybridNet(svd_dim)

    state = torch.load(
        "best_hybrid_trainCNN.pt",
        map_location=torch.device("cpu")
    )

    model.load_state_dict(state, strict=True)
    model.eval()

    return model, mean, std


# =============================
# RAW PREDICT
# Returns raw unnormalised model
# outputs — scaling is handled
# in app.py using calibration.
# =============================
def predict(v):

    model, mean, std = load_model()

    svd = extract_svd(v)
    svd = (svd - mean) / std
    svd = torch.tensor(svd).unsqueeze(0).float()

    frames = sample_frames(v)

    with torch.no_grad():
        attrs, overall = model(svd, frames)

    return attrs.numpy(), overall.item()


# =============================
# CALIBRATION HELPER
#
# Run this ONCE on a handful of
# your own videos to find the
# true min/max your model outputs.
#
# Usage:
#   from inference_model import calibrate
#   calibrate(["good.mp4","bad.mp4",...])
# =============================
def calibrate(video_paths):

    model, mean, std = load_model()
    all_mos   = []
    all_attrs = []

    for v in video_paths:
        try:
            svd = extract_svd(v)
            svd = (svd - mean) / std
            svd = torch.tensor(svd).unsqueeze(0).float()
            frames = sample_frames(v)
            with torch.no_grad():
                attrs, overall = model(svd, frames)
            all_mos.append(overall.item())
            all_attrs.extend(attrs.numpy()[0].tolist())
            print(f"  {v}: raw MOS = {overall.item():.2f}")
        except Exception as e:
            print(f"  {v}: FAILED — {e}")

    if all_mos:
        combined = all_mos + all_attrs
        print(f"\nRaw output range across all videos:")
        print(f"  min = {min(combined):.2f}")
        print(f"  max = {max(combined):.2f}")
        print(f"\nPaste these into CALIB_MIN / CALIB_MAX in app.py")