import streamlit as st
from inference_model import predict
from advisor import get_ai_suggestions, classify_score, ATTR_METADATA
import tempfile, time, os
import numpy as np

# ══════════════════════════════════════════════════
# CALIBRATION
# ══════════════════════════════════════════════════
CALIB_FILE = "calibration.npy"

def load_calibration():
    if os.path.exists(CALIB_FILE):
        return np.load(CALIB_FILE, allow_pickle=True).item()
    return None

def apply_calibration(calib, raw_attrs, raw_mos):
    if calib is None:
        attrs = [float(np.clip(v / 1000.0, 1.0, 5.0)) for v in raw_attrs]
        mos   = float(np.clip(raw_mos / 1000.0, 1.0, 5.0))
        return attrs, mos
    attrs = []
    for i, coef in enumerate(calib["attrs"]):
        val = coef["a"] * raw_attrs[i] + coef["b"]
        attrs.append(float(np.clip(val, 1.0, 5.0)))
    a, b = calib["overall"]["a"], calib["overall"]["b"]
    mos  = float(np.clip(a * raw_mos + b, 1.0, 5.0))
    return attrs, mos


# ══════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════
st.set_page_config(
    page_title="EndoQA Pro",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ══════════════════════════════════════════════════
# CSS — Medical precision meets editorial boldness
# Aesthetic: clinical dark, amber accents, mono type
# ══════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg:        #080c10;
    --bg2:       #0d1117;
    --bg3:       #131820;
    --border:    #1e2530;
    --border2:   #2a3444;
    --amber:     #f59e0b;
    --amber2:    #fbbf24;
    --amber-dim: #f59e0b22;
    --red:       #ef4444;
    --orange:    #f97316;
    --yellow:    #eab308;
    --green:     #22c55e;
    --teal:      #14b8a6;
    --blue:      #3b82f6;
    --text:      #e2e8f0;
    --text2:     #94a3b8;
    --text3:     #475569;
    --mono:      'DM Mono', monospace;
    --display:   'Syne', sans-serif;
    --body:      'DM Sans', sans-serif;
}

* { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: var(--body);
    background: var(--bg);
    color: var(--text);
}
.main .block-container {
    max-width: 1200px;
    padding: 0 2rem 4rem;
}

/* ── Scanline texture overlay ── */
body::before {
    content: '';
    position: fixed; inset: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0,0,0,0.03) 2px,
        rgba(0,0,0,0.03) 4px
    );
    pointer-events: none;
    z-index: 9999;
}

/* ── Header ── */
.endo-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2.5rem;
}
.endo-logo {
    display: flex; align-items: center; gap: 0.8rem;
}
.endo-logo-mark {
    width: 40px; height: 40px;
    background: var(--amber);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; font-weight: 800;
    color: #000; font-family: var(--display);
}
.endo-logo-text {
    font-family: var(--display);
    font-size: 1.3rem; font-weight: 800;
    letter-spacing: -0.02em; color: var(--text);
}
.endo-logo-sub {
    font-family: var(--mono);
    font-size: 0.65rem; color: var(--text3);
    letter-spacing: 0.12em; text-transform: uppercase;
    margin-top: -2px;
}
.header-badge {
    font-family: var(--mono);
    font-size: 0.7rem; color: var(--amber);
    border: 1px solid var(--amber);
    padding: 0.3rem 0.8rem; border-radius: 4px;
    letter-spacing: 0.08em;
    animation: pulse-border 2s ease-in-out infinite;
}
@keyframes pulse-border {
    0%,100% { border-color: var(--amber); }
    50% { border-color: transparent; }
}

/* ── Upload zone ── */
.upload-zone {
    border: 1px dashed var(--border2);
    border-radius: 12px;
    background: var(--bg2);
    padding: 3rem 2rem;
    text-align: center;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: var(--amber); }
.upload-icon { font-size: 2.5rem; margin-bottom: 1rem; }
.upload-title {
    font-family: var(--display);
    font-size: 1.1rem; font-weight: 700;
    color: var(--text); margin-bottom: 0.4rem;
}
.upload-sub {
    font-family: var(--mono);
    font-size: 0.75rem; color: var(--text3);
    letter-spacing: 0.05em;
}

/* ── Section label ── */
.section-label {
    font-family: var(--mono);
    font-size: 0.68rem; font-weight: 500;
    color: var(--amber);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border2), transparent);
}

/* ── Score grid ── */
.score-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.5rem;
}
.score-tile {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.1rem 0.9rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.2s;
}
.score-tile:hover {
    transform: translateY(-2px);
    border-color: var(--border2);
}
.score-tile::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 2px;
}
.tile-accent-red::before    { background: var(--red); }
.tile-accent-orange::before { background: var(--orange); }
.tile-accent-yellow::before { background: var(--yellow); }
.tile-accent-green::before  { background: var(--green); }
.tile-accent-teal::before   { background: var(--teal); }

.tile-key {
    font-family: var(--mono);
    font-size: 0.65rem; font-weight: 500;
    color: var(--text3);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.tile-score {
    font-family: var(--display);
    font-size: 2.1rem; font-weight: 800;
    line-height: 1;
    margin-bottom: 0.2rem;
}
.tile-label {
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.08em;
    font-weight: 500;
}
.tile-bar {
    margin-top: 0.8rem;
    height: 2px;
    background: var(--border);
    border-radius: 99px;
    overflow: hidden;
}
.tile-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 1s ease;
}
.tile-fullname {
    font-size: 0.68rem;
    color: var(--text3);
    margin-top: 0.4rem;
    line-height: 1.3;
}

/* ── MOS panel ── */
.mos-panel {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 2rem;
    display: flex;
    align-items: center;
    gap: 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.mos-panel::after {
    content: 'MOS';
    position: absolute; right: 1.5rem; top: 50%;
    transform: translateY(-50%);
    font-family: var(--display);
    font-size: 6rem; font-weight: 800;
    color: var(--border);
    pointer-events: none;
    line-height: 1;
}
.mos-number {
    font-family: var(--display);
    font-size: 4rem; font-weight: 800;
    line-height: 1;
}
.mos-denom {
    font-size: 1.5rem;
    color: var(--text3);
    font-weight: 400;
}
.mos-right { flex: 1; }
.mos-title {
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--text3);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.mos-rating {
    font-family: var(--display);
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 0.6rem;
}
.mos-stars { font-size: 1.2rem; letter-spacing: 0.1em; }
.mos-bar-bg {
    height: 4px;
    background: var(--border);
    border-radius: 99px;
    margin-top: 1rem;
    overflow: hidden;
}
.mos-bar-fill {
    height: 100%;
    border-radius: 99px;
}

/* ── AI Advisor panel ── */
.advisor-panel {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    margin-top: 1.5rem;
}
.advisor-header {
    background: linear-gradient(135deg, #0a1628, #0f1e38);
    border-bottom: 1px solid var(--border);
    padding: 1.2rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.advisor-title {
    font-family: var(--display);
    font-size: 1rem; font-weight: 700;
    color: var(--text);
    display: flex; align-items: center; gap: 0.6rem;
}
.advisor-title-icon {
    width: 28px; height: 28px;
    background: var(--amber);
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; color: #000;
}
.priority-pill {
    font-family: var(--mono);
    font-size: 0.65rem; font-weight: 500;
    padding: 0.25rem 0.7rem;
    border-radius: 4px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.advisor-body { padding: 1.5rem; }

/* Assessment summary */
.assessment-box {
    background: var(--bg3);
    border-left: 3px solid var(--amber);
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.2rem;
    margin-bottom: 1.5rem;
    font-size: 0.9rem;
    line-height: 1.7;
    color: var(--text2);
}
.pattern-box {
    background: var(--bg3);
    border-left: 3px solid var(--blue);
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.2rem;
    margin-bottom: 1.5rem;
    font-size: 0.85rem;
    line-height: 1.7;
    color: var(--text2);
    font-family: var(--mono);
}

/* Root cause cards */
.cause-card {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}
.cause-header {
    display: flex;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 1rem;
}
.cause-rank {
    font-family: var(--display);
    font-size: 1.8rem; font-weight: 800;
    color: var(--amber);
    line-height: 1; min-width: 2rem;
}
.cause-title {
    font-family: var(--display);
    font-size: 0.95rem; font-weight: 700;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.cause-affects {
    display: flex; gap: 0.3rem; flex-wrap: wrap;
}
.affect-tag {
    font-family: var(--mono);
    font-size: 0.6rem;
    padding: 0.15rem 0.5rem;
    border-radius: 3px;
    background: var(--amber-dim);
    color: var(--amber);
    border: 1px solid var(--amber)44;
    letter-spacing: 0.06em;
}
.confidence-tag {
    font-family: var(--mono);
    font-size: 0.6rem;
    padding: 0.15rem 0.5rem;
    border-radius: 3px;
    letter-spacing: 0.06em;
}

.fix-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.8rem;
    margin-top: 0.8rem;
}
.fix-box {
    background: var(--bg2);
    border-radius: 8px;
    padding: 0.9rem;
    border: 1px solid var(--border);
}
.fix-label {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--text3);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.fix-text {
    font-size: 0.82rem;
    color: var(--text2);
    line-height: 1.5;
}
.fix-improvement {
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--green);
    margin-top: 0.5rem;
}

/* Checklist */
.checklist {
    list-style: none;
    padding: 0; margin: 0;
}
.checklist li {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    padding: 0.7rem 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.85rem;
    color: var(--text2);
    line-height: 1.4;
}
.checklist li:last-child { border-bottom: none; }
.check-num {
    font-family: var(--mono);
    font-size: 0.65rem;
    color: var(--amber);
    background: var(--amber-dim);
    border: 1px solid var(--amber)44;
    border-radius: 4px;
    padding: 0.2rem 0.4rem;
    min-width: 1.8rem;
    text-align: center;
    margin-top: 0.1rem;
}
.check-time {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--text3);
    white-space: nowrap;
    margin-top: 0.2rem;
    margin-left: auto;
}

/* Re-eval box */
.reval-box {
    background: linear-gradient(135deg, #0a1f12, #0d2818);
    border: 1px solid #22c55e33;
    border-radius: 10px;
    padding: 1.2rem;
    font-size: 0.85rem;
    color: var(--text2);
    line-height: 1.7;
}
.reval-label {
    font-family: var(--mono);
    font-size: 0.65rem;
    color: var(--green);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}

/* Streamlit overrides */
.stButton > button {
    background: var(--amber) !important;
    color: #000 !important;
    font-family: var(--display) !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: var(--amber2) !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stFileUploader"] {
    background: var(--bg2);
    border: 1px dashed var(--border2);
    border-radius: 12px;
    padding: 1rem;
}

.timing-row {
    display: flex;
    justify-content: flex-end;
    gap: 0.5rem;
    margin-top: 0.5rem;
}
.timing-chip {
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--text3);
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.25rem 0.6rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════
def score_color(s):
    if s < 2.0: return "#ef4444"
    if s < 2.5: return "#f97316"
    if s < 3.2: return "#eab308"
    if s < 3.8: return "#22c55e"
    return              "#14b8a6"

def score_accent_class(s):
    if s < 2.0: return "tile-accent-red"
    if s < 2.5: return "tile-accent-orange"
    if s < 3.2: return "tile-accent-yellow"
    if s < 3.8: return "tile-accent-green"
    return              "tile-accent-teal"

def quality_label(s):
    if s < 2.0: return "CRITICAL"
    if s < 2.5: return "POOR"
    if s < 3.2: return "FAIR"
    if s < 3.8: return "GOOD"
    return              "EXCELLENT"

def stars(s):
    filled = round(s)
    return "★" * filled + "☆" * (5 - filled)

def priority_style(p):
    styles = {
        "CRITICAL": ("background:#ef444422;color:#ef4444;border:1px solid #ef444444", "🔴"),
        "HIGH":     ("background:#f9731622;color:#f97316;border:1px solid #f9731644", "🟠"),
        "MEDIUM":   ("background:#eab30822;color:#eab308;border:1px solid #eab30844", "🟡"),
        "LOW":      ("background:#22c55e22;color:#22c55e;border:1px solid #22c55e44", "🟢"),
    }
    return styles.get(p, styles["MEDIUM"])

def confidence_style(c):
    return {
        "high":   "background:#22c55e22;color:#22c55e",
        "medium": "background:#eab30822;color:#eab308",
        "low":    "background:#94a3b822;color:#94a3b8",
    }.get(c, "background:#94a3b822;color:#94a3b8")


# ══════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════
st.markdown("""
<div class="endo-header">
  <div class="endo-logo">
    <div class="endo-logo-mark">EQ</div>
    <div>
      <div class="endo-logo-text">EndoQA Pro</div>
      <div class="endo-logo-sub">Colonoscopy Quality Intelligence</div>
    </div>
  </div>
  <div class="header-badge">Smart-Analysis</div>
</div>
""", unsafe_allow_html=True)

calib = load_calibration()

# ══════════════════════════════════════════════════
# LAYOUT — two columns
# ══════════════════════════════════════════════════
col_upload, col_results = st.columns([1, 1.8], gap="large")

with col_upload:
    st.markdown('<div class="section-label">01 — INPUT</div>', unsafe_allow_html=True)

    up = st.file_uploader(
        "Upload colonoscopy video",
        type=["mp4"],
        label_visibility="collapsed"
    )

    if not up:
        st.markdown("""
        <div class="upload-zone">
          <div class="upload-icon">📹</div>
          <div class="upload-title">Drop your video here</div>
          <div class="upload-sub">MP4 format · colonoscopy recordings</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.video(up)

    st.markdown("<br>", unsafe_allow_html=True)

    run = st.button(
        "▶  Run Quality Assessment",
        disabled=(up is None),
        use_container_width=True
    )

    # Calibration status
    st.markdown("<br>", unsafe_allow_html=True)
    if calib:
        st.markdown(
            '<div style="font-family:\'DM Mono\',monospace;font-size:0.7rem;'
            'color:#22c55e;border:1px solid #22c55e33;border-radius:6px;'
            'padding:0.5rem 0.8rem;background:#22c55e11">'
            '✓ Calibration loaded</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div style="font-family:\'DM Mono\',monospace;font-size:0.7rem;'
            'color:#f97316;border:1px solid #f9731633;border-radius:6px;'
            'padding:0.5rem 0.8rem;background:#f9731611">'
            '⚠ No calibration — run calibrate.py</div>',
            unsafe_allow_html=True
        )


# ══════════════════════════════════════════════════
# RESULTS COLUMN
# ══════════════════════════════════════════════════
with col_results:
    st.markdown('<div class="section-label">02 — ANALYSIS</div>', unsafe_allow_html=True)

    if not up or not run:
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #1e2530;border-radius:12px;
             padding:3rem 2rem;text-align:center;color:#475569;">
          <div style="font-size:2rem;margin-bottom:1rem">📊</div>
          <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;
               color:#64748b;margin-bottom:0.4rem">Awaiting video input</div>
          <div style="font-family:'DM Mono',monospace;font-size:0.72rem;
               letter-spacing:0.08em">Upload a video and click Run</div>
        </div>
        """, unsafe_allow_html=True)

    if up and run:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as t:
            t.write(up.read())
            tmp_path = t.name

        video_name = up.name

        # ── Inference ──────────────────────────────
        t_infer_start = time.time()
        with st.spinner("Running quality assessment…"):
            try:
                attrs_raw, mos_raw = predict(tmp_path)
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()
        t_infer = time.time() - t_infer_start

        raw_attr_list = [float(attrs_raw[0][i]) for i in range(5)]
        attr_scores, mos_score = apply_calibration(calib, raw_attr_list, float(mos_raw))

        scores_dict = {
            "TSV": attr_scores[0],
            "B":   attr_scores[1],
            "SR":  attr_scores[2],
            "S":   attr_scores[3],
            "U":   attr_scores[4],
            "O":   mos_score,
        }

        attr_keys  = ["TSV", "B", "SR", "S", "U"]
        attr_names = ["Tissue Visibility", "Brightness",
                      "Specular Reflection", "Stability", "Utility"]

        # ── Score tiles ────────────────────────────
        tiles_html = '<div class="score-grid">'
        for key, name, sc in zip(attr_keys, attr_names, attr_scores):
            col   = score_color(sc)
            cls   = score_accent_class(sc)
            pct   = (sc - 1) / 4 * 100
            lbl   = quality_label(sc)
            tiles_html += f"""
            <div class="score-tile {cls}">
              <div class="tile-key">{key}</div>
              <div class="tile-score" style="color:{col}">{sc:.2f}</div>
              <div class="tile-label" style="color:{col}">{lbl}</div>
              <div class="tile-fullname">{name}</div>
              <div class="tile-bar">
                <div class="tile-bar-fill" style="width:{pct:.0f}%;background:{col}"></div>
              </div>
            </div>"""
        tiles_html += '</div>'
        st.markdown(tiles_html, unsafe_allow_html=True)

        # ── MOS panel ──────────────────────────────
        mos_col = score_color(mos_score)
        mos_pct = (mos_score - 1) / 4 * 100
        mos_lbl = quality_label(mos_score)

        st.markdown(f"""
        <div class="mos-panel">
          <div>
            <div class="mos-title">Overall MOS</div>
            <div class="mos-number" style="color:{mos_col}">
              {mos_score:.2f}<span class="mos-denom">/5</span>
            </div>
          </div>
          <div class="mos-right">
            <div class="mos-rating" style="color:{mos_col}">{mos_lbl}</div>
            <div class="mos-stars" style="color:{mos_col}">{stars(mos_score)}</div>
            <div class="mos-bar-bg">
              <div class="mos-bar-fill"
                   style="width:{mos_pct:.0f}%;background:{mos_col}"></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            f'<div class="timing-row">'
            f'<span class="timing-chip">⏱ inference {t_infer:.2f}s</span>'
            f'<span class="timing-chip">📁 {video_name}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── AI Advisor ─────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">03 — AI ADVISOR</div>',
                    unsafe_allow_html=True)

        t_ai_start = time.time()
        with st.spinner("AI agent analysing scores and generating recommendations…"):
            try:
                suggestions = get_ai_suggestions(scores_dict, video_name)
            except Exception as e:
                st.error(f"AI advisor failed: {e}")
                suggestions = None
        t_ai = time.time() - t_ai_start

        if suggestions:
            priority     = suggestions.get("priority_score", "MEDIUM")
            p_style, p_icon = priority_style(priority)

            # Advisor header
            st.markdown(f"""
            <div class="advisor-panel">
              <div class="advisor-header">
                <div class="advisor-title">
                  <div class="advisor-title-icon">🧠</div>
                  Clinical Improvement Recommendations
                </div>
                <span class="priority-pill" style="{p_style}">
                  {p_icon} {priority} PRIORITY
                </span>
              </div>
              <div class="advisor-body">
            """, unsafe_allow_html=True)

            # Overall assessment
            st.markdown(f"""
                <div class="assessment-box">
                  {suggestions.get("overall_assessment", "")}
                </div>
            """, unsafe_allow_html=True)

            # Pattern insight
            if suggestions.get("pattern_insight"):
                st.markdown(f"""
                <div class="pattern-box">
                  🔍 PATTERN: {suggestions["pattern_insight"]}
                </div>
                """, unsafe_allow_html=True)

            # Root causes
            causes = suggestions.get("root_causes", [])
            if causes:
                st.markdown(
                    '<div style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
                    'color:#f59e0b;letter-spacing:0.12em;text-transform:uppercase;'
                    'margin-bottom:0.8rem">Root Cause Analysis</div>',
                    unsafe_allow_html=True
                )
                for cause in causes:
                    affects_html = "".join(
                        f'<span class="affect-tag">{a}</span>'
                        for a in cause.get("affects", [])
                    )
                    conf = cause.get("confidence", "medium")
                    conf_style = confidence_style(conf)

                    st.markdown(f"""
                    <div class="cause-card">
                      <div class="cause-header">
                        <div class="cause-rank">#{cause.get("rank","")}</div>
                        <div style="flex:1">
                          <div class="cause-title">{cause.get("cause","")}</div>
                          <div class="cause-affects">
                            {affects_html}
                            <span class="confidence-tag" style="{conf_style}">
                              {conf} confidence
                            </span>
                          </div>
                        </div>
                      </div>
                      <div class="fix-grid">
                        <div class="fix-box">
                          <div class="fix-label">⚡ Immediate Fix (≤5 min)</div>
                          <div class="fix-text">{cause.get("immediate_fix","")}</div>
                        </div>
                        <div class="fix-box">
                          <div class="fix-label">🔧 Equipment / Protocol</div>
                          <div class="fix-text">{cause.get("medium_term_fix","")}</div>
                        </div>
                      </div>
                      <div class="fix-improvement">
                        ↑ Expected: {cause.get("expected_improvement","")}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Calibration checklist
            checklist = suggestions.get("calibration_checklist", [])
            if checklist:
                st.markdown(
                    '<div style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
                    'color:#f59e0b;letter-spacing:0.12em;text-transform:uppercase;'
                    'margin:1.2rem 0 0.8rem">Pre-Procedure Calibration Checklist</div>',
                    unsafe_allow_html=True
                )
                items_html = '<ul class="checklist">'
                for item in checklist:
                    items_html += f"""
                    <li>
                      <span class="check-num">{item.get("step","")}</span>
                      <span>{item.get("action","")}</span>
                      <span class="check-time">{item.get("takes","")}</span>
                    </li>"""
                items_html += '</ul>'
                st.markdown(items_html, unsafe_allow_html=True)

            # Re-evaluation protocol
            reval = suggestions.get("re_evaluation_protocol", "")
            if reval:
                st.markdown(
                    '<div style="font-family:\'DM Mono\',monospace;font-size:0.68rem;'
                    'color:#f59e0b;letter-spacing:0.12em;text-transform:uppercase;'
                    'margin:1.2rem 0 0.8rem">Re-Evaluation Protocol</div>',
                    unsafe_allow_html=True
                )
                st.markdown(f"""
                <div class="reval-box">
                  <div class="reval-label">✓ Follow-up protocol</div>
                  {reval}
                </div>
                """, unsafe_allow_html=True)

            st.markdown('</div></div>', unsafe_allow_html=True)

            st.markdown(
                f'<div class="timing-row">'
                f'<span class="timing-chip">🧠 AI advisor {t_ai:.1f}s</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        # Cleanup
        try:
            os.unlink(tmp_path)
        except Exception:
            pass