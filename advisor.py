"""
advisor.py — AI Agent using Google Gemini free tier.
New SDK: pip install google-genai
Key:     aistudio.google.com → Get API Key (free)
secrets: GEMINI_API_KEY = "AIza..."
"""

import json
import os
import streamlit as st
from google import genai
from google.genai import types


# ══════════════════════════════════════════════════
# CONFIGURE GEMINI (new google-genai SDK)
# ══════════════════════════════════════════════════
MODELS_TO_TRY = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

def _get_client() -> genai.Client:
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError(
            "No Gemini API key found. Add GEMINI_API_KEY to "
            ".streamlit/secrets.toml or set it as an env variable."
        )
    return genai.Client(api_key=key)


def _generate(client: genai.Client, prompt: str) -> str:
    """Try models in order until one succeeds."""
    errors = []

    # Prevent false-positive safety blocks on medical terminology
    safety_settings = [
        types.SafetySetting(
            category="HARM_CATEGORY_HARASSMENT",
            threshold="BLOCK_NONE"
        ),
        types.SafetySetting(
            category="HARM_CATEGORY_HATE_SPEECH",
            threshold="BLOCK_NONE"
        ),
        types.SafetySetting(
            category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
            threshold="BLOCK_NONE"
        ),
        types.SafetySetting(
            category="HARM_CATEGORY_DANGEROUS_CONTENT",
            threshold="BLOCK_NONE"
        ),
    ]

    config = types.GenerateContentConfig(
        temperature=0.3,
        max_output_tokens=2000,
        response_mime_type="application/json",  # Native JSON mode
        safety_settings=safety_settings,
    )

    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            return response.text.strip()
        except Exception as e:
            errors.append(f"{model_name}: {e}")
            continue

    raise RuntimeError("All Gemini models failed:\n" + "\n".join(errors))


# ══════════════════════════════════════════════════
# DOMAIN KNOWLEDGE
# ══════════════════════════════════════════════════
ATTR_METADATA = {
    "TSV": {
        "full_name": "Tissue Surface Visibility",
        "description": "Clarity and detail of the mucosal surface",
        "low_causes": [
            "lens contamination (mucus, debris, water droplets)",
            "insufficient insufflation causing mucosal folds to obscure tissue",
            "scope tip too close to tissue wall",
            "low-quality or aging scope optics",
            "incorrect white balance causing colour washout",
        ],
        "equipment_params": ["insufflation pressure", "scope distance",
                             "white balance", "lens cleaning"],
    },
    "B": {
        "full_name": "Brightness",
        "description": "Adequate and uniform illumination of the lumen",
        "low_causes": [
            "light source intensity set too low",
            "aging light source lamp nearing end of life",
            "fibre optic cable damage causing light loss",
            "auto-exposure not compensating for dark lumen",
            "scope tip buried in a fold reducing reflected light",
        ],
        "equipment_params": ["light source intensity", "lamp age",
                             "fibre bundle integrity", "auto-exposure settings"],
    },
    "SR": {
        "full_name": "Specular Reflection",
        "description": "Absence of blinding glare from fluid or tissue",
        "low_causes": [
            "excess water / irrigation fluid pooling on mucosa",
            "scope angle perpendicular to wet tissue surface",
            "over-insufflation stretching and flattening mucosa",
            "polarisation filter missing or degraded",
        ],
        "equipment_params": ["irrigation volume", "scope angle",
                             "insufflation level", "polarisation filter"],
    },
    "S": {
        "full_name": "Stability",
        "description": "Smoothness and steadiness of scope motion",
        "low_causes": [
            "patient discomfort causing involuntary movement",
            "inadequate sedation depth",
            "scope loop formation causing erratic tip movement",
            "endoscopist hand tremor or rapid withdrawal speed",
            "peristalsis not suppressed",
        ],
        "equipment_params": ["withdrawal speed", "sedation protocol",
                             "loop management", "antispasmodic use"],
    },
    "U": {
        "full_name": "Utility",
        "description": "Overall diagnostic usefulness of the frame content",
        "low_causes": [
            "excessive time with scope in lumen centre rather than hugging wall",
            "too-rapid withdrawal missing flat lesions",
            "poor retroflexion coverage",
            "blind spots in haustral folds not systematically examined",
        ],
        "equipment_params": ["withdrawal time", "systematic examination protocol",
                             "retroflexion technique"],
    },
}

SCORE_THRESHOLDS = {
    "critical":  2.0,
    "poor":      2.5,
    "fair":      3.2,
    "good":      3.8,
    "excellent": 5.0,
}

def classify_score(s):
    if s < SCORE_THRESHOLDS["critical"]: return "CRITICAL"
    if s < SCORE_THRESHOLDS["poor"]:     return "POOR"
    if s < SCORE_THRESHOLDS["fair"]:     return "FAIR"
    if s < SCORE_THRESHOLDS["good"]:     return "GOOD"
    return "EXCELLENT"


# ══════════════════════════════════════════════════
# PROMPT BUILDER
# ══════════════════════════════════════════════════
def build_agent_prompt(scores: dict, video_name: str = "uploaded video") -> str:

    score_summary  = []
    critical_attrs = []
    poor_attrs     = []

    for key, label in [("TSV", "Tissue Surface Visibility"),
                       ("B",   "Brightness"),
                       ("SR",  "Specular Reflection"),
                       ("S",   "Stability"),
                       ("U",   "Utility"),
                       ("O",   "Overall MOS")]:
        val = scores.get(key, 0)
        cls = classify_score(val)
        score_summary.append(f"  • {label:30s} {val:.2f}/5  [{cls}]")
        if key != "O":
            if cls == "CRITICAL": critical_attrs.append(key)
            elif cls == "POOR":   poor_attrs.append(key)

    score_block  = "\n".join(score_summary)
    weak_context = ""

    for key in (critical_attrs + poor_attrs):
        m          = ATTR_METADATA[key]
        causes_str = "\n".join(f"      - {c}" for c in m["low_causes"])
        params_str = ", ".join(m["equipment_params"])
        weak_context += f"""
  [{m['full_name']}] — Score: {scores.get(key, 0):.2f}
    Known causes of low scores:
{causes_str}
    Relevant parameters: {params_str}
"""

    return f"""You are an expert gastroenterology equipment technician and colonoscopy quality
improvement specialist with 20 years of experience. Analyse this AI quality
assessment report and provide precise, actionable, clinically grounded
recommendations to help the endoscopist improve video quality.

QUALITY ASSESSMENT REPORT: {video_name}
{score_block}

WEAK DIMENSION ANALYSIS:
{weak_context if weak_context else "  All dimensions within acceptable range."}

Follow this reasoning chain:

STEP 1 — DIAGNOSTIC INTERPRETATION
Analyse score patterns holistically. Are multiple low scores pointing to a
single root cause (e.g. lens contamination affects both TSV and Brightness)?

STEP 2 — ROOT CAUSE PRIORITISATION
Identify top 1-3 root causes ranked by impact on overall MOS.

STEP 3 — ACTIONABLE RECOMMENDATIONS
For each root cause provide:
  a) Immediate fix (under 5 minutes)
  b) Medium-term equipment/protocol change
  c) Expected score improvement

STEP 4 — CALIBRATION CHECKLIST
5-8 item pre-procedure checklist specific to the weaknesses found.

STEP 5 — RE-EVALUATION PROTOCOL
How to verify improvement and when to re-run the AI assessment.

Return a JSON object with this exact schema:
{{
  "overall_assessment": "<2-3 sentence summary>",
  "pattern_insight": "<what the score pattern reveals>",
  "root_causes": [
    {{
      "rank": 1,
      "cause": "<specific root cause>",
      "affects": ["TSV", "B"],
      "confidence": "high|medium|low",
      "immediate_fix": "<fix in 5 minutes>",
      "medium_term_fix": "<equipment or protocol change>",
      "expected_improvement": "<e.g. +0.4 to +0.8 on TSV>"
    }}
  ],
  "calibration_checklist": [
    {{ "step": 1, "action": "<item>", "takes": "<time>" }}
  ],
  "re_evaluation_protocol": "<paragraph on re-evaluation>",
  "priority_score": "LOW|MEDIUM|HIGH|CRITICAL"
}}"""


# ══════════════════════════════════════════════════
# MAIN AGENT ENTRY POINT
# ══════════════════════════════════════════════════
def get_ai_suggestions(scores: dict, video_name: str = "video") -> dict:

    client = _get_client()
    prompt = build_agent_prompt(scores, video_name)
    raw    = _generate(client, prompt)

    # Defensive strip of any accidental markdown fences
    if raw.startswith("```"):
        parts = raw.split("```")
        raw   = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "overall_assessment":     raw,
            "pattern_insight":        "",
            "root_causes":            [],
            "calibration_checklist":  [],
            "re_evaluation_protocol": "",
            "priority_score":         "MEDIUM",
        }