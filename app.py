"""
ATIS-XAI  ─  Aerial Traffic Intelligence System with Explainable AI
====================================================================
Final working version.  Run:  streamlit run app.py
"""

import os, sys, time, warnings, io, json
from pathlib import Path
from collections import Counter
from datetime import datetime

try:
    from algo_walkthrough import render_algo_walkthrough as _render_algo
    _ALGO_TAB_OK = True
except Exception:
    _ALGO_TAB_OK = False

try:
    from daa_algorithms import render_daa_algorithms as _render_daa
    _DAA_TAB_OK = True
except Exception:
    _DAA_TAB_OK = False

try:
    from algo_concepts import render_algo_concepts as _render_concepts
    _CONCEPTS_TAB_OK = True
except Exception:
    _CONCEPTS_TAB_OK = False

try:
    from multi_engine_collab import render_collab as _render_collab
    _COLLAB_OK = True
except Exception:
    _COLLAB_OK = False

import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from PIL import Image

from streamlit_ui import (
    render_sidebar_brand,
    render_engine_status_panel,
    render_cinematic_hero,
    render_home_dashboard,
    render_page_header,
    render_premium_react_embed,
    render_empty_state,
    render_footer,
)

# ── canvas patch (must come after st import) ──────────────────────────────────
try:
    import types
    from streamlit.elements.lib.image_utils import image_to_url as _orig_itu
    import streamlit.elements.image as _sim
    def _p_itu(image, width, clamp, channels, output_format, image_id):
        lc = types.SimpleNamespace(width=width)
        return _orig_itu(image, lc, clamp, channels, output_format, image_id)
    _sim.image_to_url = _p_itu
except Exception:
    pass

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env", override=True)
except ImportError:
    pass

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG + CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="ATIS-XAI", page_icon="🛰️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@100;200;300;400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://db.onlinewebfonts.com/c/2bf40ab72ea4897a3fd9b6e48b233a19?family=Garamond">
<style>
/* ── Base ─────────────────────────────────────────────────────────── */
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background: #010101 !important;
  background-image: none !important;
}
.main .block-container {
  max-width: 1300px !important;
  padding: 2rem 2rem 4rem !important;
}
[data-testid="stMainBlockContainer"] { background: transparent !important; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 1rem !important; }
/* ── Sidebar ──────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: rgba(6,6,6,0.97) !important;
  border-right: 1px solid rgba(255,255,255,0.05) !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  max-height: 100vh !important;
}
[data-testid="stSidebar"] > div:first-child {
  overflow-y: auto !important;
  overflow-x: hidden !important;
  max-height: 100vh !important;
}
[data-testid="stSidebar"] * { color: rgba(255,255,255,0.65) !important; word-wrap: break-word !important; overflow-wrap: break-word !important; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {
  white-space: normal !important;
  text-overflow: unset !important;
}
[data-testid="stSidebarNav"] a:hover { background: rgba(255,255,255,0.04) !important; }
/* ── Headings ─────────────────────────────────────────────────────────── */
h1 { font-family: 'Garamond','Times New Roman',serif !important; font-weight: 400 !important; font-size: 2.4rem !important; color: #fff !important; letter-spacing: -0.02em !important; line-height: 1.1 !important; margin-bottom: 0.25rem !important; }
h2 { font-family: 'Garamond','Times New Roman',serif !important; font-weight: 400 !important; font-size: 1.6rem !important; color: rgba(255,255,255,0.85) !important; letter-spacing: -0.01em !important; }
h3 { font-family: 'Geist', sans-serif !important; font-weight: 400 !important; font-size: 1rem !important; color: rgba(255,255,255,0.7) !important; letter-spacing: 0.08em !important; text-transform: uppercase !important; }
p, li, label { color: rgba(255,255,255,0.65) !important; font-weight: 300 !important; }
/* ── Tabs ─────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.025) !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 16px !important; padding: 5px !important; gap: 3px !important; backdrop-filter: blur(12px); }
.stTabs [data-baseweb="tab"] { color: rgba(255,255,255,0.32) !important; border-radius: 12px !important; padding: 6px 12px !important; font-size: 10px !important; font-weight: 400 !important; letter-spacing: 0.05em !important; text-transform: uppercase !important; border: 1px solid transparent !important; background: transparent !important; transition: all 0.2s !important; white-space: nowrap !important; overflow: visible !important; text-overflow: clip !important; }
.stTabs [aria-selected="true"] { background: rgba(255,255,255,0.08) !important; color: rgba(255,255,255,0.9) !important; border-color: rgba(255,255,255,0.12) !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"]    { display: none !important; }
/* ── Buttons ──────────────────────────────────────────────────────────── */
.stButton > button { background: rgba(255,255,255,0.01) !important; backdrop-filter: blur(4px) !important; -webkit-backdrop-filter: blur(4px) !important; border: none !important; border-radius: 14px !important; color: rgba(255,255,255,0.82) !important; font-family: 'Geist', sans-serif !important; font-size: 11px !important; font-weight: 400 !important; letter-spacing: 0.15em !important; text-transform: uppercase !important; padding: 10px 24px !important; position: relative !important; overflow: hidden !important; box-shadow: inset 0 1px 1px rgba(255,255,255,0.1) !important; transition: background 0.2s, box-shadow 0.2s !important; }
.stButton > button::before { content: ''; position: absolute; inset: 0; border-radius: inherit; padding: 1.2px; background: linear-gradient(180deg, rgba(255,255,255,0.4) 0%, rgba(255,255,255,0.12) 25%, rgba(255,255,255,0) 50%, rgba(255,255,255,0.12) 75%, rgba(255,255,255,0.4) 100%); -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0); -webkit-mask-composite: xor; mask-composite: exclude; pointer-events: none; }
.stButton > button:hover { background: rgba(255,255,255,0.05) !important; box-shadow: inset 0 1px 2px rgba(255,255,255,0.15) !important; }
.stButton > button:active { transform: scale(0.98) !important; }
.stButton > button[kind="primary"] { background: rgba(255,255,255,0.07) !important; color: #fff !important; }
/* ── Inputs & selects ─────────────────────────────────────────────────── */
.stTextInput input, .stTextArea textarea, .stNumberInput input { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 10px !important; color: rgba(255,255,255,0.8) !important; font-family: 'Geist', sans-serif !important; font-size: 13px !important; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color: rgba(255,255,255,0.2) !important; box-shadow: none !important; }
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 10px !important; color: rgba(255,255,255,0.8) !important; }
[data-baseweb="popover"], [data-baseweb="menu"] { background: rgba(14,14,14,0.97) !important; border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 12px !important; backdrop-filter: blur(20px) !important; }
[data-baseweb="option"]:hover { background: rgba(255,255,255,0.05) !important; }
[data-baseweb="option"][aria-selected="true"] { background: rgba(255,255,255,0.08) !important; }
/* ── Slider ───────────────────────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] { padding: 0 !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background: rgba(255,255,255,0.85) !important; border: 2px solid rgba(255,255,255,0.4) !important; }
.stSlider [data-baseweb="slider"] div[class="Track"] { background: rgba(255,255,255,0.08) !important; }
/* ── File uploader ────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] { background: rgba(255,255,255,0.02) !important; border: 1.5px dashed rgba(255,255,255,0.12) !important; border-radius: 16px !important; padding: 8px !important; transition: border-color 0.2s !important; }
[data-testid="stFileUploader"]:hover { border-color: rgba(255,255,255,0.28) !important; }
[data-testid="stFileUploader"] * { color: rgba(255,255,255,0.45) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { font-size: 13px !important; font-weight: 300 !important; }
/* ── Metrics ──────────────────────────────────────────────────────────── */
[data-testid="stMetric"] { background: rgba(255,255,255,0.025) !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 18px !important; padding: 18px 20px !important; backdrop-filter: blur(12px) !important; }
[data-testid="stMetricLabel"] { font-size: 10px !important; letter-spacing: 0.18em !important; text-transform: uppercase !important; color: rgba(255,255,255,0.3) !important; font-weight: 400 !important; }
[data-testid="stMetricValue"] { font-family: 'Geist', sans-serif !important; font-size: 1.8rem !important; font-weight: 300 !important; color: #fff !important; line-height: 1.2 !important; }
[data-testid="stMetricDelta"] { font-size: 11px !important; }
/* ── Expander ─────────────────────────────────────────────────────────── */
details { background: rgba(255,255,255,0.02) !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 16px !important; padding: 4px 8px !important; margin-bottom: 6px !important; }
details summary { color: rgba(255,255,255,0.65) !important; font-size: 13px !important; font-weight: 400 !important; padding: 10px 4px !important; cursor: pointer !important; }
details[open] { border-color: rgba(255,255,255,0.1) !important; }
/* ── DataFrame / tables ───────────────────────────────────────────────── */
[data-testid="stDataFrame"] { border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 14px !important; overflow: auto !important; min-width: 0 !important; }
.dvn-scroller { background: rgba(255,255,255,0.015) !important; overflow: auto !important; }
/* Show full content — no text clipping */
[data-testid="stDataFrame"] * { white-space: normal !important; overflow: visible !important; text-overflow: unset !important; }
/* ── Alerts / info boxes ──────────────────────────────────────────────── */
[data-testid="stAlert"] { background: rgba(255,255,255,0.03) !important; border-radius: 12px !important; border-left: 3px solid rgba(255,255,255,0.2) !important; color: rgba(255,255,255,0.65) !important; }
/* ── Scrollbar ────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 2px; }
/* ── Radio buttons ────────────────────────────────────────────────────── */
.stRadio [data-baseweb="radio"] { gap: 10px !important; }
.stRadio label { font-size: 13px !important; color: rgba(255,255,255,0.6) !important; }
/* ── Checkbox ─────────────────────────────────────────────────────────── */
.stCheckbox label { color: rgba(255,255,255,0.6) !important; font-size: 13px !important; }
/* ── Progress bar ─────────────────────────────────────────────────────── */
.stProgress > div > div { background: rgba(255,255,255,0.5) !important; border-radius: 2px !important; }
.stProgress > div { background: rgba(255,255,255,0.06) !important; border-radius: 2px !important; }
/* ── Spinner ──────────────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: rgba(255,255,255,0.7) !important; }
/* ── Divider ──────────────────────────────────────────────────────────── */
hr { border-color: rgba(255,255,255,0.06) !important; }
/* ── Plotly charts ────────────────────────────────────────────────────── */
.js-plotly-plot .plotly { background: transparent !important; }
/* ── Custom glass card helper (use via st.markdown) ──────────────────── */
.glass-card { background: rgba(255,255,255,0.025); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.07); border-radius: 20px; padding: 20px 24px; margin-bottom: 12px; }
.section-label { font-size: 10px !important; letter-spacing: 0.2em !important; text-transform: uppercase !important; color: rgba(255,255,255,0.3) !important; font-weight: 400 !important; font-family: 'Geist', sans-serif !important; }
.badge { display: inline-flex; align-items: center; padding: 2px 10px; border-radius: 999px; font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1); color: rgba(255,255,255,0.5); font-family: 'Geist', sans-serif; }
/* Legacy kcard / kval kept for backwards compat */
.kcard { background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.07); border-radius: 18px; padding: 18px; text-align: center; }
.kval { font-size: 26px; font-weight: 300; color: #fff; font-family: 'Geist', sans-serif; }
.klbl { font-size: 10px; color: rgba(255,255,255,0.3); margin-top: 4px; letter-spacing: 0.15em; text-transform: uppercase; }
.kexp { font-size: 10px; color: rgba(255,255,255,0.2); margin-top: 3px; font-style: italic; }
.status-ok   { color: rgba(160,255,180,0.8); font-weight: 500; }
.status-fail { color: rgba(255,100,100,0.75); font-weight: 500; }
/* ── Embedded hero / React iframe ─────────────────────────────────────── */
iframe { border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 16px !important; }
</style>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ENGINE STATUS CHECK (runs once)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def _check_engines():
    status = {}
    # OpenCV (always available)
    status["OpenCV"] = ("✅ Always ready", "green")
    # YOLO models (all variants via ultralytics)
    try:
        from ultralytics import YOLO
        status["YOLO Models"] = ("✅ Ready — YOLOv9e · YOLOv8s-VisDrone✈ · YOLO11x", "green")
    except ImportError:
        status["YOLO Models"] = ("❌ pip install ultralytics", "red")
    # Roboflow combined aerial ensemble
    key = os.getenv("ROBOFLOW_API_KEY", "")
    try:
        import requests  # noqa: F401
        rf_msg = "✅ Key found — 3-model ensemble" if key else "⚠️ Key missing in .env"
    except ImportError:
        rf_msg = "⚠️ Key + requests missing"
    status["Roboflow"] = (rf_msg, "green" if key else "orange")
    # Folium map
    try:
        import folium
        status["Map"] = ("✅ Ready", "green")
    except ImportError:
        status["Map"] = ("❌ pip install folium", "red")
    # TomTom
    tt = os.getenv("TOMTOM_API_KEY", "")
    status["TomTom"] = ("✅ Key found" if tt else "⚠️ Key missing (optional)", "green" if tt else "orange")
    return status

ENGINE_STATUS = _check_engines()


@st.cache_resource
def _warm_detection_models():
    try:
        from detection_engines import warm_models
        warm_models()
    except Exception:
        pass
    return True


_warm_detection_models()


def _engine_options():
    """
    Engine choices — 6 max, always in this order:

    1. Smart Auto     — auto-picks best engine per image (always shown)
    2. OpenCV         — offline CPU detector, pure top-down only
    3. AerialFusion   — altitude-agnostic: VisDrone YOLO + OpenCV fused (★ best all-round)
    4. VisDrone-L     — YOLOv8l-VisDrone for satellite/high-alt (accurate but slower)
    5. YOLOv9e        — best standard YOLO for oblique / near-ground drone
    6. Roboflow       — cloud 3-model aerial ensemble (API key active)
       └ fallback → YOLO11x (offline flagship) when no Roboflow key
    """
    yolo_ok = ENGINE_STATUS["YOLO Models"][1] == "green"
    rf_ok   = ENGINE_STATUS["Roboflow"][1] == "green"

    opts = [
        "🎯 Smart Auto — auto-picks best engine per image",
        "OpenCV — offline CPU, works on any aerial image",
    ]
    if yolo_ok:
        opts += [
            "🌍 AerialFusion — altitude-agnostic VisDrone+OpenCV fusion (★ any altitude)",
            "✈ VisDrone-L — YOLOv8l aerial-trained, high accuracy (satellite / high-alt drone)",
            "YOLOv9e — best standard YOLO (oblique / near-ground drone)",
        ]
    if rf_ok:
        opts.append("☁ Roboflow — 3-model cloud aerial ensemble (API key active)")
    elif yolo_ok:
        opts.append("YOLO11x — flagship offline model (mAP50 54.7)")
    return opts


ENGINE_OPTS = _engine_options()


def _apply_pending_advice():
    """Apply advisor values before sidebar widgets render (Streamlit requirement)."""
    pending = st.session_state.pop("_pending_advice", None)
    if not pending:
        return
    for k in ("sl_conf", "sl_vpx", "sl_nms", "sl_engine"):
        st.session_state.pop(k, None)
    st.session_state["sl_conf"] = float(pending["confidence"])
    st.session_state["sl_vpx"] = int(pending["vehicle_px"])
    st.session_state["sl_nms"] = float(pending["nms"])
    if pending.get("engine") in ENGINE_OPTS:
        st.session_state["sl_engine"] = pending["engine"]
    # Stamp current engine so the engine-change auto-apply doesn't overwrite these
    st.session_state["_prev_engine"] = st.session_state.get("sl_engine", "")


_apply_pending_advice()

# Slider defaults (updated when user applies image-based recommendations)
for _k, _v in [("sl_conf", 0.25), ("sl_vpx", 0), ("sl_nms", 0.40)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v
if "sl_engine" not in st.session_state or st.session_state["sl_engine"] not in ENGINE_OPTS:
    st.session_state["sl_engine"] = ENGINE_OPTS[0]  # Smart Auto by default

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    render_sidebar_brand()
    st.divider()
    render_engine_status_panel(ENGINE_STATUS)

    with st.expander("📋 All Models Reference", expanded=False):
        st.markdown(
            "<div style='font-size:10px;color:#8af;line-height:1.8'>"
            "<b>YOLO (COCO-trained — oblique/near-ground)</b><br>"
            "YOLOv8n · YOLOv8m · YOLOv8l · YOLOv8x<br>"
            "YOLOv9c · YOLOv9e<br>"
            "YOLO11m · YOLO11l · YOLO11x<br><br>"
            "<b>VisDrone-trained (nadir/aerial ✈)</b><br>"
            "YOLOv8n-VisDrone  (3.2M params)<br>"
            "YOLOv8s-VisDrone  (11.2M params)<br>"
            "YOLOv8m-VisDrone  (25.9M params)<br>"
            "YOLOv8l-VisDrone  (43.7M params) ← VisDrone-L<br>"
            "YOLOv8x-VisDrone  (68.2M params)<br><br>"
            "<b>Roboflow Cloud (5 models ☁)</b><br>"
            "aerial-empll/1           — satellite nadir<br>"
            "vizdrone-detection/1     — multi-class drone<br>"
            "visdrone-video/1         — sequential footage<br>"
            "satellite-imagery/1      — very high altitude<br>"
            "cars-detection-gzdnf/1   — dense parking<br>"
            "</div>",
            unsafe_allow_html=True,
        )
    st.divider()

    st.markdown("### 🔑 API Keys")
    with st.expander("Edit keys", expanded=False):
        RF_KEY  = st.text_input("Roboflow API key", value=os.getenv("ROBOFLOW_API_KEY",""), type="password",
                                help="Enables combined 3-model aerial ensemble (aerial-empll + VisDrone × 2)")
        OW_KEY  = st.text_input("OpenWeather", value=os.getenv("OPENWEATHER_API_KEY",""), type="password")
        TT_KEY  = st.text_input("TomTom (optional)", value=os.getenv("TOMTOM_API_KEY",""), type="password")

    st.divider()
    st.markdown("### ⚙️ Detection")

    ENGINE = st.radio("Engine", ENGINE_OPTS, key="sl_engine")

    # ── Auto-apply engine defaults when user switches engines ──────────────────
    from parameter_advisor import get_engine_defaults, engine_sidebar_hint
    _edef = get_engine_defaults(ENGINE)
    if st.session_state.get("_prev_engine", "") != ENGINE:
        st.session_state["sl_conf"]      = float(_edef["conf"])
        st.session_state["sl_vpx"]       = int(_edef["vpx"])
        st.session_state["sl_nms"]       = float(_edef["nms"])
        st.session_state["_prev_engine"] = ENGINE
    with st.expander(
        f"📐 {ENGINE.split('—')[0].strip().replace('⭐ ','').replace('⚡ ','')} defaults",
        expanded=True,
    ):
        clo, chi = _edef["conf_range"]
        st.markdown(
            f"<div style='font-size:12px;color:#aab;line-height:1.7'>"
            f"<b>Conf</b>: <code>{_edef['conf']:.2f}</code>"
            f" <span style='color:#667'>(range {clo:.2f}–{chi:.2f})</span><br>"
            f"<b>Vehicle px</b>: {_edef['vpx_guide']}<br>"
            f"<b>NMS</b>: <code>{_edef['nms']:.2f}</code><br>"
            f"<span style='color:#889'>{_edef['notes']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("↩ Restore engine defaults", use_container_width=True, key="btn_eng_defaults"):
            st.session_state["sl_conf"] = float(_edef["conf"])
            st.session_state["sl_vpx"]  = int(_edef["vpx"])
            st.session_state["sl_nms"]  = float(_edef["nms"])
            st.rerun()

    # ── Per-image-type guide + models used ────────────────────────────────────
    from parameter_advisor import get_engine_image_guide
    _guide = get_engine_image_guide(ENGINE)
    if _guide:
        with st.expander("🖼️ Settings by image type", expanded=False):
            st.markdown(
                f"<div style='font-size:11px;color:#8af;line-height:1.6;white-space:pre-wrap'>"
                f"{_guide['description']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown("**Image type → recommended settings**")
            for img_type, cfg in _guide["image_types"].items():
                st.markdown(
                    f"<div style='font-size:11px;color:#ccd;padding:4px 0;border-top:1px solid rgba(255,255,255,0.05)'>"
                    f"<b>{img_type}</b><br>"
                    f"Conf <code>{cfg['conf']}</code> · NMS <code>{cfg['nms']}</code> · VPX <code>{cfg['vpx']}</code><br>"
                    f"<span style='color:#889'>{cfg['tip']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if _guide.get("models_used"):
                st.markdown("**Models / datasets used**")
                for m in _guide["models_used"]:
                    st.markdown(
                        f"<div style='font-size:10px;color:#7a9;font-family:monospace'>{m}</div>",
                        unsafe_allow_html=True,
                    )

    # Defaults live in session_state (set above). Passing value= + key= triggers Streamlit warnings.
    CONF   = st.slider("Min confidence", 0.10, 0.90, step=0.05, key="sl_conf",
                       help="Lower = more detections but more false positives")
    VPX    = st.slider("Vehicle size px (0=auto)", 0, 120, step=1, key="sl_vpx",
                       help="Set to ~20 for satellite, ~40 for 100m drone, 0 for auto-detect")
    NMS    = st.slider("NMS overlap threshold", 0.10, 0.70, step=0.05, key="sl_nms",
                       help="Controls merging of overlapping boxes. Lower = fewer merged boxes")

    # Show compact hint when image-based advice is available
    adv = st.session_state.get("param_advice")
    if adv and st.session_state.get("img_bgr") is not None:
        with st.expander("🎯 Image-tuned settings active", expanded=False):
            st.caption(adv["summary"].replace("**", ""))
            for ex in adv["explanations"]:
                cur = st.session_state.get(
                    {"Min confidence": "sl_conf", "Vehicle size (px)": "sl_vpx",
                     "NMS overlap": "sl_nms", "Engine": "sl_engine"}.get(ex["param"], ""),
                    "—")
                st.markdown(f"**{ex['param']}** → `{ex['display']}`")

    st.divider()
    st.markdown("### 📍 Map")
    MAP_LAT  = st.number_input("Latitude",  value=12.9716, format="%.5f")
    MAP_LON  = st.number_input("Longitude", value=77.5946, format="%.5f")
    MAP_ZOOM = st.slider("Zoom", 14, 20, 18)
    LAT_SPAN = st.number_input("Lat span °", value=0.002, format="%.4f")
    LON_SPAN = st.number_input("Lon span °", value=0.003, format="%.4f")

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for k, v in [("dets",[]),("img_bgr",None),("fname","image"),
             ("batch",[]),("scene",""),("weather",None),("param_advice",None)]:
    if k not in st.session_state: st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# CORE DETECTION
# ══════════════════════════════════════════════════════════════════════════════
def _limit_image(img_bgr, max_dim=1280):
    h, w = img_bgr.shape[:2]
    if max(h, w) <= max_dim:
        return img_bgr
    s = max_dim / max(h, w)
    return cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def run_detection(img_bgr):
    """
    Route detection to the correct backend based on the sidebar ENGINE selection.
    All engines return: (dets, info_dict, elapsed_ms, scene_desc_str)

    YOLO warnings (version mismatch, model load failure) are captured from
    the warnings module and shown as st.warning in the UI.
    """
    import warnings as _warnings
    from detection_engines import (
        detect_opencv, detect_yolo, detect_yolo_ensemble,
        detect_roboflow, detect_ensemble, detect_smart_auto,
        detect_aerial_fusion,
        preprocess_for_detection,
    )
    img_bgr = preprocess_for_detection(_limit_image(img_bgr))
    vpx  = float(VPX) if VPX > 0 else None
    t0   = time.perf_counter()
    dets = []
    info: dict = {}
    desc = ""
    yolo_warn: list = []

    eng = ENGINE  # sidebar selection string

    # Capture warnings emitted by detect_yolo / _load_yolo
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")

        if "Smart Auto" in eng or eng.startswith("🎯"):
            dets, info, desc = detect_smart_auto(
                img_bgr, RF_KEY, vpx, CONF, NMS,
            )
            info = {k: v for k, v in info.items() if not str(k).startswith("_")}
        elif "⭐ Ensemble" in eng or (eng.startswith("⭐") and "Ensemble" in eng):
            dets, info = detect_ensemble(img_bgr, RF_KEY, vpx, CONF, NMS)
        elif "YOLO-Ensemble" in eng or "⚡ YOLO-Ensemble" in eng:
            dets = detect_yolo_ensemble(img_bgr, CONF, ["YOLOv8m", "YOLOv9c"])
            info = {"YOLO-Ensemble": len(dets)}
        elif "Roboflow" in eng:
            if not RF_KEY:
                st.error("Roboflow engine requires an API key — add it in the sidebar under 🔑 API Keys.")
                dets = []; info = {}
            else:
                dets, rf_meta = detect_roboflow(img_bgr, RF_KEY, CONF, NMS)
                info = {"Roboflow (3-model)": len(dets), **rf_meta}
        elif "OpenCV" in eng:
            dets = detect_opencv(img_bgr, vpx, min_score=CONF * 0.75)
            info = {"OpenCV": len(dets)}
        # ── AerialFusion — altitude-agnostic VisDrone+OpenCV fusion ──────────
        elif "AerialFusion" in eng:
            dets, info, _tier = detect_aerial_fusion(img_bgr, vpx, CONF, NMS, fast=True)
            desc = f"Altitude tier: {_tier}"
        # ── VisDrone-L dedicated option ───────────────────────────────────────
        elif "VisDrone-L" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8l-VisDrone", tile=False, fast=True)
            info = {"YOLOv8l-VisDrone": len(dets)}
        # ── Individual VisDrone variants (accessible from compare / direct) ───
        elif "YOLOv8x-VisDrone" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8x-VisDrone", tile=False, fast=True)
            info = {"YOLOv8x-VisDrone": len(dets)}
        elif "YOLOv8l-VisDrone" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8l-VisDrone", tile=False, fast=True)
            info = {"YOLOv8l-VisDrone": len(dets)}
        elif "YOLOv8m-VisDrone" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8m-VisDrone", tile=False, fast=True)
            info = {"YOLOv8m-VisDrone": len(dets)}
        elif "YOLOv8n-VisDrone" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8n-VisDrone", tile=False, fast=True)
            info = {"YOLOv8n-VisDrone": len(dets)}
        elif "YOLOv8s-VisDrone" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8s-VisDrone", tile=False, fast=True)
            info = {"YOLOv8s-VisDrone": len(dets)}
        elif "YOLOv8x" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8x", tile=False, fast=True)
            info = {"YOLOv8x": len(dets)}
        elif "YOLOv8l" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8l", tile=False, fast=True)
            info = {"YOLOv8l": len(dets)}
        elif "YOLOv8m" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8m", tile=False, fast=True)
            info = {"YOLOv8m": len(dets)}
        elif "YOLOv8n" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv8n", tile=False, fast=True)
            info = {"YOLOv8n": len(dets)}
        elif "YOLOv9e" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv9e", tile=False, fast=True)
            info = {"YOLOv9e": len(dets)}
        elif "YOLOv9c" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLOv9c", tile=False, fast=True)
            info = {"YOLOv9c": len(dets)}
        elif "YOLO11x" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLO11x", tile=False, fast=True)
            info = {"YOLO11x": len(dets)}
        elif "YOLO11l" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLO11l", tile=False, fast=True)
            info = {"YOLO11l": len(dets)}
        elif "YOLO11m" in eng:
            dets = detect_yolo(img_bgr, CONF, variant="YOLO11m", tile=False, fast=True)
            info = {"YOLO11m": len(dets)}
        else:
            dets = detect_opencv(img_bgr, vpx)
            info = {"OpenCV": len(dets)}

        yolo_warn = [str(w.message) for w in caught]

    # Surface any YOLO load/inference errors to the user
    for w in yolo_warn:
        st.warning(f"⚠️ YOLO: {w}")

    # YOLO returns 0 → auto-fallback to OpenCV, then explain
    is_yolo_eng    = any(k.startswith("YOLO") for k in info)
    is_visdrone    = "VisDrone" in eng
    is_coco_yolo   = is_yolo_eng and not is_visdrone
    if is_yolo_eng and len(dets) == 0 and not yolo_warn:
        fallback = detect_opencv(img_bgr, vpx, min_score=0.15)
        eng_name = eng.split("—")[0].strip().replace("✈ ", "")
        if fallback:
            dets = fallback
            info = {"OpenCV (auto-fallback)": len(dets)}
            if is_coco_yolo:
                st.warning(
                    f"**{eng_name} found 0 vehicles** — COCO-trained YOLO doesn't recognise "
                    "top-down car rooftops. Automatically ran **OpenCV** instead and found "
                    f"**{len(dets)} vehicles**. "
                    "For pure aerial, try **✈ YOLOv8n-VisDrone** or **✈ YOLOv8s-VisDrone** "
                    "(aerial-trained) or add a Roboflow key for the cloud ensemble."
                )
            else:
                st.warning(
                    f"**{eng_name} found 0 vehicles** — VisDrone model loaded but found nothing. "
                    "Automatically ran **OpenCV** instead and found "
                    f"**{len(dets)} vehicles**. "
                    "Try lowering the confidence slider or using **⭐ Ensemble**."
                )
        else:
            if is_coco_yolo:
                st.info(
                    f"**{eng_name} and OpenCV both found 0 vehicles.** "
                    "COCO-trained YOLO cannot see car rooftops from directly above — this is expected. "
                    "Switch to **✈ YOLOv8n-VisDrone** or **✈ YOLOv8s-VisDrone** (aerial-trained) "
                    "or add a Roboflow API key (sidebar → 🔑) for cloud aerial detection."
                )
            else:
                st.info(
                    f"**{eng_name} and OpenCV both found 0 vehicles.** "
                    "Try a lower confidence threshold or **⭐ Ensemble** mode."
                )

    # Zero-detection recovery: cascade retry before giving up
    if len(dets) == 0 and "Smart Auto" not in eng:
        retry_dets, retry_info, retry_desc = detect_smart_auto(
            img_bgr, RF_KEY, vpx, max(0.10, CONF - 0.08), NMS,
        )
        if retry_dets:
            dets = retry_dets
            info = {k: v for k, v in retry_info.items() if not str(k).startswith("_")}
            desc = retry_desc
            st.warning(
                f"Primary engine found 0 — **Smart Auto recovery** found "
                f"**{len(dets)} vehicles**. Consider switching to **🎯 Smart Auto**."
            )

    dets = [d for d in dets if d.get("confidence", 0) >= max(0.08, CONF * 0.85)]
    ms   = (time.perf_counter() - t0) * 1000
    return dets, info, ms, desc


def kcard(val, label, explain="", color="#5bf"):
    return (f'<div class="kcard"><div class="kval" style="color:{color}">{val}</div>'
            f'<div class="klbl">{label}</div>'
            f'<div class="kexp">{explain}</div></div>')


def bgr_to_pil(b): return Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
def count_labels(d): return Counter(x.get("label","vehicle") for x in d)


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
T0, T1, T2, T3, T4, T5, T6, T7, T8, T9 = st.tabs([
    "🏠 Home",
    "🔍 Detect Vehicles",
    "📦 Batch Analysis",
    "🗺️  Map View",
    "📈 Traffic Forecast",
    "🌤️  Weather Impact",
    "📊 Model Results",
    "🔬 Algorithm Walkthrough",
    "📚 DAA Algorithms",
    "📖 Algorithm Concepts",
])

# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 0 — HOME
# └─────────────────────────────────────────────────────────────────────────────
with T0:
    render_cinematic_hero()
    render_home_dashboard(ENGINE_STATUS)
    with st.expander("🚀 Premium React Dashboard (full UI)", expanded=False):
        render_premium_react_embed()

# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 1 — DETECT VEHICLES
# └─────────────────────────────────────────────────────────────────────────────
with T1:
    render_page_header(
        "Detect",
        "Upload an Aerial Image → Detect Vehicles",
        "Smart Auto picks the best engine and tuned sliders. Compare engines or run batch analysis from other tabs.",
    )

    up = st.file_uploader("📁 Upload image (JPG, PNG, TIFF, BMP)",
                          type=["jpg","jpeg","png","bmp","tiff","tif","webp"])

    # ── Sample scene shortcut ──────────────────────────────────────────────────
    _pending_sample = st.session_state.pop("_pending_sample_bgr", None)
    _pending_sample_name = st.session_state.pop("_pending_sample_name", "sample.png")

    if up or _pending_sample is not None:
        if up is not None:
            raw = np.frombuffer(up.read(), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            _up_name = up.name
        else:
            img = _pending_sample
            _up_name = _pending_sample_name

        # ── Guard: corrupted/unsupported image ────────────────────────────────
        if img is None:
            st.error(
                f"❌ **Could not decode '{_up_name}'.**  "
                "The file may be corrupted, truncated, or in an unsupported format.  "
                "Try re-saving as a standard JPG or PNG and upload again."
            )
            st.stop()

        H, W = img.shape[:2]

        # Guard: minimum usable size
        if H < 32 or W < 32:
            st.error(f"❌ Image is too small ({W}×{H} px). Minimum is 32×32 px.")
            st.stop()

        # Guard: 4-channel PNG (RGBA) → drop alpha
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        st.session_state.update({"img_bgr": img, "fname": _up_name})

        # ── Dynamic parameter advisor (recomputes every upload / rerun) ───────
        from parameter_advisor import analyse_image
        advice = analyse_image(img, ENGINE_OPTS, RF_KEY, run_probe=False)
        st.session_state["param_advice"] = advice

        # Auto-apply ML recommendations once per new upload (detection waits for button)
        blob_len = len(raw) if up is not None else int(img.nbytes)
        upload_id = f"{_up_name}_{W}x{H}_{blob_len}"
        if st.session_state.get("_last_upload_id") != upload_id:
            st.session_state["_last_upload_id"] = upload_id
            st.session_state["dets"] = []
            st.session_state["scene"] = ""
            st.session_state.pop("engine_board", None)
            st.session_state["_pending_advice"] = {
                "confidence": advice["confidence"],
                "vehicle_px": advice["vehicle_px"],
                "nms": advice["nms"],
                "engine": advice["engine"],
            }
            st.rerun()

        col_left, col_right = st.columns([3, 1])

        with col_right:
            st.markdown(f"📄 **{_up_name}**  •  {W}×{H} px")

            st.markdown("#### 🎯 Smart Parameter Advisor")
            st.caption("Analyses your image and recommends **one best engine** plus tuned sliders.")
            st.markdown(advice["summary"])

            m = advice["metrics"]
            st.markdown(
                f"<div style='background:#121f38;border-radius:8px;padding:10px;font-size:12px;color:#aab'>"
                f"Brightness <b>{m['brightness']}</b> · Contrast <b>{m['contrast']}</b> · "
                f"Sharpness <b>{m['sharpness']}</b> · Est. vehicle <b>{advice['vpx_auto']} px</b>"
                f"</div>", unsafe_allow_html=True)

            for ex in advice["explanations"]:
                param_key = {
                    "Vehicle size (px)": "sl_vpx",
                    "Min confidence": "sl_conf",
                    "NMS overlap": "sl_nms",
                    "Engine": "sl_engine",
                }[ex["param"]]
                current = st.session_state.get(param_key, "—")
                if param_key == "sl_engine":
                    em = "\u2014"
                    cur_disp = str(current).split(em)[0].split(" - ")[0].strip()[:24]
                    rec_disp = ex["display"][:24]
                    match = cur_disp == rec_disp or str(current) == str(ex["value"])
                elif param_key == "sl_conf":
                    cur_disp = f"{float(current):.2f}"
                    match = abs(float(current) - float(ex["value"])) < 0.001
                elif param_key == "sl_nms":
                    cur_disp = f"{float(current):.2f}"
                    match = abs(float(current) - float(ex["value"])) < 0.001
                else:
                    cur_disp = "Auto" if current == 0 else str(current)
                    match = int(current) == int(ex["value"])
                icon = "✅" if match else "💡"
                with st.expander(f"{icon} {ex['param']}: **{ex['display']}**", expanded=not match):
                    st.markdown(ex["reason"])
                    if not match:
                        st.caption(f"Sidebar now: `{cur_disp}`")

            if st.button("⚡ Apply all recommendations", type="primary", use_container_width=True):
                st.session_state["_pending_advice"] = {
                    "confidence": advice["confidence"],
                    "vehicle_px": advice["vehicle_px"],
                    "nms": advice["nms"],
                    "engine": advice["engine"],
                }
                st.rerun()

            st.markdown("---")
            st.caption(f"Scene: {advice['scene_desc']}")
            st.caption(f"Lighting: {advice['lighting_note']}")
            if advice.get("probe_counts"):
                st.markdown("**Live probe** (downscaled preview):")
                pc_cols = st.columns(min(3, len(advice["probe_counts"])))
                for i, (k, v) in enumerate(advice["probe_counts"].items()):
                    with pc_cols[i % len(pc_cols)]:
                        st.metric(k, v)
            if advice.get("probe_scores"):
                best = max(advice["probe_scores"].items(), key=lambda x: x[1], default=None)
                if best and best[1] > 0:
                    st.caption(f"Best probe score: **{best[0]}** ({best[1]:.2f})")
            for note in advice.get("probe_notes", []):
                st.caption(f"Note: {note}")

            go_btn = st.button("🚀 Detect Vehicles", type="primary", use_container_width=True)

            # Triggered by leaderboard "Use winning engine + run detection"
            if st.session_state.pop("_auto_detect", False):
                go_btn = True

            if go_btn:
                with st.spinner(f"Running {ENGINE}…"):
                    dets, info, ms, desc = run_detection(img)
                st.session_state.update({"dets": dets, "scene": desc})

                if desc and "Smart Auto" in desc:
                    st.info(desc.replace("**", ""))

                if len(dets) == 0:
                    st.error("""
**0 vehicles detected.** Try these fixes (in order):
1. Switch to **⭐ Ensemble — merge ALL engines** (most reliable)
2. Lower **Min confidence** to `0.15`
3. Try **Roboflow VisDrone — vizdrone-detection/1**
4. For OpenCV: set **Vehicle size px** to ~20 (satellite) or ~40 (drone)
5. Click **🏆 Compare ALL engines** to see which wins on your image
""")
                else:
                    st.success(f"✅ {len(dets)} vehicles found in {ms:.0f} ms")
                for src, cnt in info.items():
                    if src.startswith("_"):
                        continue
                    st.caption(f"{src}: {cnt} raw → merged into {len(dets)} final")

            st.markdown("---")
            cmp_btn = st.button("🏆 Compare ALL engines (fast benchmark)", use_container_width=True,
                                help="Benchmarks 4 aerial engines in parallel (~5–12 s).")
            if cmp_btn:
                from detection_engines import compare_engines
                with st.spinner("Benchmarking aerial engines… (usually 5–12 s)"):
                    board = compare_engines(
                        _limit_image(img),
                        confidence=CONF,
                        vehicle_px=float(VPX) if VPX > 0 else None,
                        roboflow_key=RF_KEY,
                        iou_thresh=NMS,
                    )
                st.session_state["engine_board"] = board

        dets = st.session_state["dets"]

        with col_left:
            from detection_engines import draw_detections
            annotated = draw_detections(img, dets, show_conf=True)
            pil_ann   = bgr_to_pil(annotated)

            # Try canvas editor; fall back to plain image
            try:
                from streamlit_drawable_canvas import st_canvas
                COLOR_MAP = {"car":"#50ff50","van":"#ffc800","truck":"#5050ff",
                             "bus":"#00c8c8","motorcycle":"#ff64c8","vehicle":"#aaa"}
                MAX_W = 700
                scale = min(MAX_W / W, 1.0)
                cW, cH = int(W*scale), int(H*scale)
                bg = bgr_to_pil(img).resize((cW, cH))
                rects = [{
                    "type":"rect",
                    "left": int(d["x1"]*scale), "top": int(d["y1"]*scale),
                    "width": max(4,int((d["x2"]-d["x1"])*scale)),
                    "height": max(4,int((d["y2"]-d["y1"])*scale)),
                    "fill":"rgba(255,255,255,0.05)",
                    "stroke": COLOR_MAP.get(d.get("label","vehicle"),"#aaa"),
                    "strokeWidth":2,
                } for d in dets]
                st.caption("✏️ Draw new boxes | Select + Delete to remove")
                res = st_canvas(fill_color="rgba(0,255,0,0.08)",
                                stroke_width=2, stroke_color="#50ff50",
                                background_image=bg, update_streamlit=True,
                                height=cH, width=cW, drawing_mode="rect",
                                initial_drawing={"version":"4.4.0","objects":rects},
                                key="canvas")
                if res.json_data:
                    objs = res.json_data.get("objects",[])
                    if len(objs) != len(dets):
                        new = [{"x1":o["left"]/scale,"y1":o["top"]/scale,
                                "x2":(o["left"]+o["width"])/scale,
                                "y2":(o["top"]+o["height"])/scale,
                                "label":"car","confidence":1.0,"source":"Manual"}
                               for o in objs if o.get("type")=="rect"]
                        st.session_state["dets"] = new
                        dets = new
            except ImportError:
                st.image(pil_ann, use_container_width=True,
                         caption="Detected vehicles (install streamlit-drawable-canvas for editable boxes)")

        if st.session_state.get("scene"):
            st.info(f"📝 **Scene note:** {st.session_state['scene']}")

        # ── ENGINE COMPARISON LEADERBOARD ─────────────────────────────────────
        board = st.session_state.get("engine_board")
        if board:
            st.markdown("---")
            st.markdown("## 🏆 Engine Comparison — which detector wins on this image?")
            st.caption(
                "Each engine is benchmarked on a 1280px canvas with an adaptive confidence sweep "
                "(centred on your slider). Quality score = avg_confidence × log(count+1), "
                "penalised for floods (>80 / >200 detections). **best_conf** = winning threshold."
            )

            usable = [r for r in board if r.get("status") in ("ok", "empty")]
            best = next((r for r in board if r.get("count", 0) > 0), None)
            if best:
                st.success(
                    f"🥇 **Best for this image: {best['engine']}** — "
                    f"{best['count']} vehicles at avg confidence {best['avg_conf']:.2f} "
                    f"in {best['time_ms']:.0f} ms (best conf {best['settings'].get('best_conf', '—')})."
                )
                # Map compare_engines() short name → sidebar ENGINE option string
                eng_map = {
                    "Smart Auto":   "Smart Auto",
                    "OpenCV":       "OpenCV",
                    "AerialFusion": "AerialFusion",
                    "VisDrone-L":   "VisDrone-L",
                    "YOLOv8l-VisDrone": "VisDrone-L",
                    "YOLOv9e":      "YOLOv9e",
                    "YOLO11x":      "YOLO11x",
                    "Roboflow":     "Roboflow",
                }
                target = next(
                    (o for o in ENGINE_OPTS if eng_map.get(best["engine"], best["engine"]) in o),
                    ENGINE_OPTS[0],
                )
                bc = best["settings"].get("best_conf", CONF)
                if st.button("✅ Use winning engine + run detection", type="primary"):
                    st.session_state["sl_engine"] = target
                    st.session_state["sl_conf"] = float(bc) if bc != "—" else CONF
                    st.session_state["_prev_engine"] = target
                    st.session_state["_auto_detect"] = True
                    st.rerun()
            else:
                st.warning("No engine detected vehicles. See per-engine notes below to fix keys/settings.")

            # Summary table
            import pandas as pd
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}
            status_txt = {"ok": "✓ ran", "empty": "0 found", "error": "✗ error", "no_key": "no key"}
            rows = []
            for r in board:
                st_cell = status_txt.get(r.get("status"), r.get("status", ""))
                rank = r.get("rank", 0)
                rows.append({
                    "Rank": medal.get(rank, f"#{rank}" if rank else "—"),
                    "Engine": r.get("engine", ""),
                    "Vehicles": r.get("count", 0),
                    "Best conf": r.get("settings", {}).get("best_conf", "—"),
                    "Avg conf": f"{r['avg_conf']:.2f}" if r.get("count") else "—",
                    "Time (ms)": f"{r.get('time_ms', 0):.0f}",
                    "Score": f"{r.get('score', 0):.2f}",
                    "Status": st_cell,
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Count comparison bar chart
            bar = go.Figure(go.Bar(
                x=[r["engine"] for r in board],
                y=[r["count"] for r in board],
                marker_color=["#f2c94c" if r.get("rank") == 1 else "#0e8fcb" for r in board],
                text=[r["count"] for r in board], textposition="outside",
            ))
            bar.update_layout(height=240, paper_bgcolor="#0d1b2e", plot_bgcolor="#121f38",
                              font_color="#ccd", margin=dict(l=40, r=20, t=20, b=40),
                              yaxis_title="Vehicles detected")
            st.plotly_chart(bar, use_container_width=True)

            # Per-engine detail cards
            for r in board:
                rank = r.get("rank", 0)
                badge = medal.get(rank, f"#{rank}" if rank else "—")
                head = (f"{badge} **{r.get('engine', '')}** — {r.get('count', 0)} vehicles "
                        f"· avg conf {r.get('avg_conf', 0):.2f} · {r.get('time_ms', 0):.0f} ms")
                with st.expander(head, expanded=(rank == 1)):
                    setng = "  ·  ".join(f"**{k}** = `{v}`" for k, v in r.get("settings", {}).items())
                    st.markdown(f"**Settings used:** {setng}")
                    if r.get("labels"):
                        mix = ", ".join(f"{v} {k}" for k, v in sorted(
                            r["labels"].items(), key=lambda x: -x[1]))
                        st.markdown(f"**Vehicle mix:** {mix}")
                    if r.get("explanation"):
                        st.markdown(f"**How it works:** {r['explanation']}")
                    if r.get("status") == "error" and r.get("error"):
                        st.error(r["error"])
                    elif r.get("status") == "no_key":
                        st.info(f"{r.get('engine', '')} was skipped — add its API key in the sidebar to include it.")
                    elif r.get("status") == "empty":
                        st.warning(f"{r.get('engine', '')} ran successfully but found 0 vehicles with current settings.")
                    if r.get("scene"):
                        st.caption(f"Scene: {r['scene']}")
                    # Preview of this engine's boxes
                    if r["dets"]:
                        from detection_engines import draw_detections as _dd
                        st.image(bgr_to_pil(_dd(_limit_image(img), r["dets"], show_conf=True)),
                                 use_container_width=True,
                                 caption=f"{r['engine']} detections")

            with st.expander("➕ More detection engines you can add"):
                st.markdown("""
- **SAHI (Slicing Aided Hyper Inference)** — slices large images into tiles before running YOLO. Huge accuracy boost for tiny vehicles in 4K aerial photos. `pip install sahi`
- **RT-DETR (Ultralytics)** — transformer detector, drop-in like YOLO (`RTDETR('rtdetr-l.pt')`). Often better than YOLOv8l on dense traffic scenes.
- **VisDrone/DOTA fine-tuned weights** — download YOLO weights already fine-tuned on aerial datasets so the model recognises top-down cars. Fixes the "0 detections on satellite" problem.
- **Detectron2 / Faster R-CNN (Meta)** — high-accuracy two-stage detector; heavier but excellent on small objects in large images.
- **Grounding DINO + SAM** — open-vocabulary detection ("find all cars") with no fine-tuning required; works on unusual or unlabelled imagery.
- **YOLOv10 / YOLO-World** — one-shot detectors that need zero training on new classes; faster post-processing due to NMS-free heads.
- **Azure AI Vision / AWS Rekognition** — cloud APIs for scenarios where latency and cost are acceptable.
""")

        # ── KPI CARDS ─────────────────────────────────────────────────────────
        if dets:
            lbl = count_labels(dets)
            c1,c2,c3,c4,c5 = st.columns(5)
            cards = [
                (str(len(dets)), "Total Vehicles", "All detections above confidence threshold", "#5bf"),
                (str(lbl.get("car",0)), "Cars", "Standard passenger vehicles", "#50ff50"),
                (str(lbl.get("van",0)), "Vans", "Larger box-shaped vehicles", "#ffc800"),
                (str(lbl.get("truck",0)), "Trucks", "Heavy goods vehicles", "#5050ff"),
                (str(lbl.get("bus",0)+lbl.get("motorcycle",0)), "Bus + Moto", "Buses & motorcycles", "#00c8c8"),
            ]
            for col, (val, label, exp, color) in zip([c1,c2,c3,c4,c5], cards):
                with col: st.markdown(kcard(val, label, exp, color), unsafe_allow_html=True)

            # ── Confidence chart ───────────────────────────────────────────────
            st.markdown("---")
            ccol1, ccol2 = st.columns(2)
            with ccol1:
                st.markdown("#### 📊 Confidence Distribution")
                st.caption("Each bar = number of vehicles detected at that confidence level. Higher bars on the right = high-confidence detections.")
                fig = go.Figure(go.Histogram(
                    x=[d["confidence"] for d in dets], nbinsx=20,
                    marker_color="#0e8fcb", opacity=0.85))
                fig.update_layout(height=220, paper_bgcolor="#0d1b2e",
                    plot_bgcolor="#121f38", font_color="#ccd",
                    xaxis_title="Confidence (0=uncertain, 1=certain)",
                    yaxis_title="Count",
                    margin=dict(l=40,r=20,t=20,b=40))
                st.plotly_chart(fig, use_container_width=True)

            with ccol2:
                st.markdown("#### 🗂️ Vehicle Type Mix")
                st.caption("Pie chart of detected vehicle types. Most aerial images show mostly cars.")
                lbl_data = {k:v for k,v in lbl.items() if v > 0}
                if lbl_data:
                    fig2 = go.Figure(go.Pie(
                        labels=list(lbl_data.keys()),
                        values=list(lbl_data.values()),
                        hole=0.35,
                        marker_colors=["#50ff50","#ffc800","#5050ff","#00c8c8","#ff64c8"],
                    ))
                    fig2.update_layout(height=220, paper_bgcolor="#0d1b2e",
                        font_color="#ccd", margin=dict(l=20,r=20,t=10,b=10),
                        showlegend=True)
                    st.plotly_chart(fig2, use_container_width=True)

            # ── Zone heatmap ───────────────────────────────────────────────────
            st.markdown("#### 🔥 Vehicle Density by Zone")
            st.caption("Image split into 4 quadrants. TL=Top-Left, TR=Top-Right, BL=Bottom-Left, BR=Bottom-Right. Useful for identifying congested areas.")
            zones = {"TL":0,"TR":0,"BL":0,"BR":0}
            for d in dets:
                cx,cy = (d["x1"]+d["x2"])/2,(d["y1"]+d["y2"])/2
                zones["TL" if cx<W/2 and cy<H/2 else "TR" if cx>=W/2 and cy<H/2
                       else "BL" if cx<W/2 else "BR"] += 1
            fig3 = go.Figure(go.Bar(
                x=list(zones.keys()), y=list(zones.values()),
                marker_color=["#0e8fcb","#1a9fcb","#0e7fcb","#0e5fcb"],
                text=list(zones.values()), textposition="outside"))
            fig3.update_layout(height=240, paper_bgcolor="#0d1b2e",
                plot_bgcolor="#121f38", font_color="#ccd",
                yaxis_title="Vehicle count",
                margin=dict(l=40,r=20,t=20,b=40))
            st.plotly_chart(fig3, use_container_width=True)

            # ── Export ─────────────────────────────────────────────────────────
            st.markdown("#### 💾 Export Results")
            from export_utils import detections_to_csv, annotated_image_to_bytes, detections_to_json
            e1,e2,e3 = st.columns(3)
            with e1:
                st.download_button("📥 CSV",
                    detections_to_csv(dets, _up_name),
                    f"detections_{datetime.now():%H%M%S}.csv","text/csv",
                    use_container_width=True)
            with e2:
                st.download_button("🖼️ Annotated Image",
                    annotated_image_to_bytes(draw_detections(img, dets, show_conf=True)),
                    f"annotated_{datetime.now():%H%M%S}.png","image/png",
                    use_container_width=True)
            with e3:
                st.download_button("📋 JSON",
                    detections_to_json(dets, {"image": _up_name,
                        "engine":ENGINE,"timestamp":datetime.now().isoformat()}),
                    f"detections_{datetime.now():%H%M%S}.json","application/json",
                    use_container_width=True)

            # ── Raw detections table ───────────────────────────────────────────
            with st.expander("📋 Full detection table"):
                import pandas as pd
                st.caption("Each row = one vehicle. x1,y1 = top-left corner. x2,y2 = bottom-right. All in pixels.")
                st.dataframe(pd.DataFrame([{
                    "Index": i+1,
                    "Label": d["label"],
                    "Confidence (%)": f"{d['confidence']*100:.1f}",
                    "x1 (px)": int(d["x1"]), "y1 (px)": int(d["y1"]),
                    "x2 (px)": int(d["x2"]), "y2 (px)": int(d["y2"]),
                    "Width (px)": int(d["x2"]-d["x1"]),
                    "Height (px)": int(d["y2"]-d["y1"]),
                    "Engine": d.get("source","OpenCV"),
                } for i,d in enumerate(dets)]), use_container_width=True, hide_index=True)
    else:
        st.info("👆 Upload an image above to get started.")
        st.markdown("""
**What images work best:**
| Image Type | Description | Vehicle Size Setting |
|---|---|---|
| Google Maps satellite (zoom 18+) | High zoom, cars 8-15px | Set slider to 12 |
| Drone at 150-300m height | Medium altitude | Set to 20-25 |
| Drone at 50-100m height | Low altitude, cars large | Leave at 0 (auto) |
| Parking lot / traffic cam | Ground-level bird view | Set to 50-70 |

**Quick engine guide:**
- **Smart Auto** — tries all engines, returns the best-scoring result automatically
- **OpenCV** — 100% offline CPU; works for any altitude but no deep learning
- **🌍 AerialFusion** ★ — estimates altitude from the image, picks the right VisDrone model tier, fuses with OpenCV. Works at **any altitude** — satellite, 400m, 100m, 50m drone
- **✈ VisDrone-L** — YOLOv8l aerial-trained, highest accuracy for satellite/high-altitude. Slower than fusion but max recall
- **YOLOv9e** — best standard YOLO for oblique/near-ground; COCO-trained so rooftop recall is lower
- **YOLO11x / Roboflow** — flagship offline or 3-model cloud ensemble (requires API key)
""")
        # ── Engine × image-type reference table ──────────────────────────────
        st.markdown("---")
        st.markdown("#### 📐 Which engine for which image?")
        import pandas as pd
        _guide = pd.DataFrame([
            ["🛰️ Satellite / Google Maps",    "🌍 AerialFusion",  "0.13–0.18", "0 (auto)", "0.42", "Picks YOLOv8l-VisDrone for tiny blobs; fused with OpenCV."],
            ["🚁 High-alt drone (>200 m)",    "🌍 AerialFusion",  "0.14–0.18", "0 (auto)", "0.42", "Selects YOLOv8m-VisDrone tier automatically."],
            ["📡 Medium-alt drone (50–200 m)","🌍 AerialFusion",  "0.18–0.24", "0 (auto)", "0.40", "Selects YOLOv8s-VisDrone tier + OpenCV merge."],
            ["✈️ Oblique drone (<50 m)",       "YOLOv9e",          "0.22–0.28", "0 (auto)", "0.38", "Side-visible cars match COCO training. YOLOv9e mAP50 55.1."],
            ["🅿️ Dense parking lot",           "🌍 AerialFusion",  "0.16–0.20", "35–50",    "0.32", "VisDrone van/car classes + OpenCV; tight NMS for packed rows."],
            ["🚗 Sparse parking / road",       "✈ VisDrone-L",     "0.26–0.35", "40–55",    "0.48", "Large VisDrone model; high conf avoids hits on empty pavement."],
            ["🛣️ Highway / motorway",          "YOLOv9e",          "0.25–0.30", "0 (auto)", "0.40", "GELAN arch handles vehicle length & speed blur."],
            ["🌙 Low-light / fog / rain",      "🌍 AerialFusion",  "0.11–0.15", "0 (auto)", "0.42", "OpenCV CLAHE pre-process + VisDrone dual result."],
            ["🌿 Rural / fully offline",       "OpenCV",           "0.28–0.38", "12–20",    "0.50", "Zero network needed. Set VPX to car size."],
            ["🎯 Best accuracy (any altitude)","✈ VisDrone-L",     "0.14–0.20", "0 (auto)", "0.38", "YOLOv8l aerial-trained (43.7M params). Slowest but highest recall."],
        ], columns=["Image Type", "Best Engine", "Conf", "VPX (px)", "NMS", "Why"])
        st.dataframe(_guide, use_container_width=True, hide_index=True)

        # ── Sample Test Images ────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🧪 Quick Test — Synthetic Aerial Scenes")
        st.markdown(
            "No real drone image? Use one of these **procedurally-generated** scenes "
            "to instantly test any detection engine. Each scene mimics a real altitude / "
            "scene type with labelled vehicle sizes so you know which engine to expect."
        )
        try:
            from sample_images import SAMPLE_SCENES
            cols = st.columns(len(SAMPLE_SCENES))
            for col, scene in zip(cols, SAMPLE_SCENES):
                with col:
                    # Generate thumbnail
                    _thumb_bgr = scene["fn"]()
                    import cv2 as _cv2
                    _thumb_rgb = _cv2.cvtColor(_thumb_bgr, _cv2.COLOR_BGR2RGB)
                    st.image(_thumb_rgb, use_container_width=True, caption=scene["name"])
                    st.markdown(
                        f"<div style='font-size:10px;color:#89a;line-height:1.5'>"
                        f"<b>Best engine:</b> {scene['engine_hint']}<br>"
                        f"<b>Conf hint:</b> {scene['conf_hint']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    with st.expander("ℹ️ About", expanded=False):
                        st.caption(scene["desc"])
                    if st.button(f"▶ Test this scene", key=f"samp_{scene['key']}",
                                 use_container_width=True):
                        _img_bgr = scene["fn"]()
                        st.session_state["_pending_sample_bgr"] = _img_bgr
                        st.session_state["_pending_sample_name"] = f"sample_{scene['key']}.png"
                        st.session_state["dets"] = []
                        st.session_state["scene"] = ""
                        st.rerun()
        except Exception as _se:
            st.warning(f"Sample images unavailable: {_se}")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 2 — BATCH ANALYSIS
# └─────────────────────────────────────────────────────────────────────────────
with T2:
    st.markdown("## 📦 Batch Analysis — Process Multiple Images")
    st.markdown("Upload multiple aerial images at once. Get a count of vehicles in each image, and a comparison chart.")

    files = st.file_uploader("Upload images (multiple)",
                             type=["jpg","jpeg","png","bmp","tiff","webp"],
                             accept_multiple_files=True)
    if files:
        if st.button(f"🚀 Process All {len(files)} Images", type="primary"):
            results = []
            prog = st.progress(0)
            for i, f in enumerate(files):
                prog.progress((i+1)/len(files), text=f"Processing {f.name}…")
                raw = np.frombuffer(f.read(), np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if img is None: continue
                dets, _, ms, _ = run_detection(img)
                lbl = count_labels(dets)
                results.append({"filename": f.name, "total": len(dets),
                    "cars": lbl.get("car",0), "vans": lbl.get("van",0),
                    "trucks": lbl.get("truck",0), "buses": lbl.get("bus",0),
                    "motorcycles": lbl.get("motorcycle",0), "time_ms": ms,
                    "engine": ENGINE})
            st.session_state["batch"] = results
            prog.empty()
            st.success(f"✅ Done — {len(results)} images processed")

    if st.session_state["batch"]:
        import pandas as pd
        from export_utils import batch_results_to_csv, detections_to_excel
        results = st.session_state["batch"]
        df = pd.DataFrame(results)

        st.markdown("### Results — What Each Column Means")
        st.caption("**total** = all vehicles. **cars/vans/trucks** = breakdown by type. **time_ms** = how long detection took in milliseconds.")
        st.dataframe(df, use_container_width=True, height=280)

        b1,b2,b3,b4 = st.columns(4)
        tots = [r["total"] for r in results]
        with b1: st.markdown(kcard(len(results),"Images Processed","Total files analysed"), unsafe_allow_html=True)
        with b2: st.markdown(kcard(sum(tots),"Total Vehicles","Across all images"), unsafe_allow_html=True)
        with b3: st.markdown(kcard(f"{np.mean(tots):.1f}","Average per Image","Mean vehicle count"), unsafe_allow_html=True)
        with b4: st.markdown(kcard(f"{max(tots)}","Peak Count","Busiest single image"), unsafe_allow_html=True)

        fig = go.Figure()
        names = [r["filename"][:16] for r in results]
        for key, col in [("cars","#50ff50"),("vans","#ffc800"),
                         ("trucks","#5050ff"),("buses","#00c8c8")]:
            vals = [r[key] for r in results]
            if any(v > 0 for v in vals):
                fig.add_trace(go.Bar(name=key.title(), x=names, y=vals, marker_color=col))
        fig.update_layout(barmode="stack",
            title="Vehicle counts per image — stacked by type",
            height=360, paper_bgcolor="#0d1b2e", plot_bgcolor="#121f38",
            font_color="#ccd", margin=dict(l=20,r=20,t=40,b=80),
            xaxis_tickangle=-35, yaxis_title="Vehicle count")
        st.plotly_chart(fig, use_container_width=True)

        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            st.download_button("📥 Detection CSV", batch_results_to_csv(results),
                f"batch_{datetime.now():%H%M%S}.csv","text/csv",use_container_width=True)
        with bc2:
            summary = {"total_images":len(results),"total_vehicles":sum(tots),
                       "avg_per_image":np.mean(tots),"engine":ENGINE,
                       "total_time_ms":sum(r["time_ms"] for r in results)}
            st.download_button("📊 Detection Excel",
                detections_to_excel(results, summary),
                f"batch_{datetime.now():%H%M%S}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True)
        with bc3:
            from export_utils import batch_to_forecast_csv
            wx_data = st.session_state.get("weather")
            st.download_button(
                "📈 Forecast CSV",
                batch_to_forecast_csv(results, wx_data),
                f"forecast_{datetime.now():%H%M%S}.csv",
                "text/csv",
                use_container_width=True,
                help="Traffic-forecast-ready CSV with all BTTP model variables: density, rain_mm, temp_c, humidity, wind_ms, hour_sin/cos, dayofweek_sin/cos, incident_flag, noise. Upload this directly in the 📈 Traffic Forecast tab.",
            )

        st.info(
            "💡 **Forecast CSV** contains all variables required by the Traffic Forecast tab — "
            "density, timestamps, weather features, and cyclical time encodings. "
            "Download it, then go to **📈 Traffic Forecast → Upload my own traffic CSV** and upload it directly."
        )

    elif not files:
        st.info("👆 Upload multiple images above then click Process.")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 3 — MAP VIEW
# └─────────────────────────────────────────────────────────────────────────────
with T3:
    st.markdown("## 🗺️ Interactive Map View")
    st.markdown("Places detected vehicles on an interactive map. Each coloured dot/box = one vehicle at its GPS location.")

    # ── Geocode helper (Nominatim OSM, no API key needed) ─────────────────────
    def _geocode(query: str):
        """Return (lat, lon, display_name) or (None, None, None)."""
        try:
            import requests as _req
            r = _req.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json", "limit": 1, "addressdetails": 1},
                headers={"User-Agent": "ATIS-XAI/1.0"},
                timeout=8,
            )
            data = r.json()
            if data:
                return float(data[0]["lat"]), float(data[0]["lon"]), data[0].get("display_name", query)
        except Exception:
            pass
        return None, None, None

    mc1, mc2 = st.columns([2,1])
    with mc2:
        map_up = st.file_uploader("Image for map (or uses Tab 1 result)",
                                  type=["jpg","jpeg","png","bmp","tiff"], key="mup")

        st.markdown("#### 📍 Set Map Location")
        st.markdown(
            "<div style='font-size:11px;color:#89a;margin-bottom:6px'>"
            "Search by city, address, road name, or PIN/ZIP code — "
            "or enter coordinates directly below."
            "</div>",
            unsafe_allow_html=True,
        )

        loc_query = st.text_input(
            "City / Place / Road / Pincode",
            placeholder="e.g. MG Road Bangalore, 560001, Connaught Place Delhi",
            key="map_loc_query",
        )
        if st.button("📍 Find Location", use_container_width=True, key="map_geocode_btn"):
            if loc_query.strip():
                with st.spinner("Looking up location…"):
                    _glat, _glon, _gname = _geocode(loc_query.strip())
                if _glat is not None:
                    st.session_state["_map_lat"] = _glat
                    st.session_state["_map_lon"] = _glon
                    st.success(f"📍 Found: {_gname[:80]}")
                else:
                    st.error("Location not found. Try a different spelling or use coordinates below.")
            else:
                st.warning("Enter a city, road, or PIN code first.")

        # Seed coordinate inputs from geocode result (or sidebar defaults)
        _def_lat = st.session_state.get("_map_lat", MAP_LAT)
        _def_lon = st.session_state.get("_map_lon", MAP_LON)

        st.markdown("<div style='font-size:11px;color:#667;margin-top:6px'>Or enter coordinates manually:</div>",
                    unsafe_allow_html=True)
        lat_v = st.number_input("Latitude",  value=_def_lat, format="%.5f", key="mlat2")
        lon_v = st.number_input("Longitude", value=_def_lon, format="%.5f", key="mlon2")

        use_exif = st.checkbox("Auto-read GPS from image EXIF", value=True)
        if use_exif and map_up:
            from map_view import get_exif_gps
            _img_bytes_for_gps = map_up.read()
            gps = get_exif_gps(_img_bytes_for_gps)
            if gps:
                lat_v, lon_v = gps
                st.success(f"📡 GPS found: {lat_v:.5f}°, {lon_v:.5f}°")
            else:
                st.warning(
                    "No GPS EXIF found in this image.\n\n"
                    "**To embed GPS:** Use a DJI/Parrot/Autel drone (auto-embeds GPS), "
                    "or tag your image with a tool like GeoSetter / ExifTool before uploading.\n\n"
                    "Using manual coordinates above instead."
                )
            map_up.seek(0)

        show_wx = st.checkbox("Weather overlay", value=True)
        gen = st.button("🗺️ Generate Map", type="primary", use_container_width=True)

    with mc1:
        if gen:
            if map_up:
                map_up.seek(0)
                raw = np.frombuffer(map_up.read(), np.uint8)
                mimg = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            elif st.session_state["img_bgr"] is not None:
                mimg = st.session_state["img_bgr"]
            else:
                mimg = np.zeros((400,600,3), dtype=np.uint8)

            mdets = st.session_state["dets"]
            if not mdets and mimg is not None:
                with st.spinner("Detecting vehicles for map…"):
                    mdets, _, _, _ = run_detection(mimg)

            wx = None
            if show_wx and OW_KEY:
                from weather_service import get_weather_by_coords
                wx = get_weather_by_coords(lat_v, lon_v, OW_KEY)

            from map_view import make_detection_map, map_to_html
            Hm, Wm = mimg.shape[:2]
            fmap = make_detection_map(lat=lat_v, lon=lon_v, detections=mdets,
                                      img_width=Wm, img_height=Hm,
                                      img_lat_span=LAT_SPAN, img_lon_span=LON_SPAN,
                                      zoom_start=MAP_ZOOM, weather=wx)
            import streamlit.components.v1 as components
            components.html(map_to_html(fmap), height=520)
            st.caption(f"📍 Centre: {lat_v:.5f}°, {lon_v:.5f}  |  {len(mdets)} vehicles  "
                       f"|  Green=car  Yellow=van  Blue=truck  |  OSM + Esri satellite")
        else:
            st.info("Configure coordinates on the right then click **Generate Map**.\n\n"
                    "Tip: If your drone image has GPS embedded (DJI, Parrot drones), "
                    "tick 'Auto-read GPS from EXIF' and the map will auto-position.")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 4 — TRAFFIC FORECAST
# └─────────────────────────────────────────────────────────────────────────────
with T4:
    st.markdown("## 📈 Traffic Density Forecast")
    st.markdown("""
**What this does:** Predicts traffic congestion for the next N × 10 minutes.
**How it works:** The BTTP model (BiLSTM + Transformer + Physics ODE) trains on your data,
then forecasts future density values. A density of **0 = empty road**, **1 = gridlock**.

**Metric explanations:**
- **MAE** (Mean Absolute Error) — average prediction error. 0.10 means predictions are off by ±0.10 density units on average. Lower is better.
- **RMSE** (Root Mean Square Error) — similar to MAE but penalises large errors more. Lower is better.
- **R²** (R-squared) — how much variance the model explains. 1.0 = perfect, 0.0 = useless, negative = worse than guessing the mean. Higher is better.
""")

    src = st.radio("Data source", [
        "🧪 Use synthetic demo data (always works)",
        "📂 Upload my own traffic CSV",
        "🔴 Live TomTom data (requires API key)",
    ], horizontal=True)

    fc_col1, fc_col2 = st.columns([2,1])
    with fc_col2:
        fsteps = st.slider("Forecast steps (×10 min)", 1, 48, 6,
                          help="How many 10-minute intervals to predict into the future")
        fsplit = st.slider("Training data %", 50, 90, 75,
                          help="What % of data is used to train. The rest tests accuracy.")
        if st.session_state["dets"]:
            live_n = len(st.session_state["dets"])
            st.metric("🚗 Live aerial count", f"{live_n} vehicles",
                      help="This number feeds into the aerial feature of the predictor")
            use_live = st.checkbox("Use aerial count as model input", value=True)
        else:
            live_n, use_live = 0, False
        run_fc = st.button("📈 Run Forecast", type="primary", use_container_width=True)

    with fc_col1:
        df_t = None

        if "synthetic" in src:
            from traffic_service import generate_synthetic_traffic
            df_t = generate_synthetic_traffic(seed=42,
                vehicle_count_override=float(live_n) if use_live and live_n else None)
            st.caption(f"📊 Synthetic data: {len(df_t)} rows, 4-day simulation, 10-minute resolution")
            st.line_chart(df_t["density"].values[:200], height=120, use_container_width=True)
            st.caption("Preview of density values (first 200 samples). Y-axis: 0=clear road, 1=gridlock")

        elif "CSV" in src:
            cf = st.file_uploader("Upload CSV with 'density' column (0–1 values)",
                                  type=["csv","txt"], key="tcsv")
            st.markdown("""
**CSV format required:**
```
density,timestamp,vehicle_count,rain_mm
0.23,2024-01-01 08:00,12,0
0.45,2024-01-01 08:10,21,0
...
```
Minimum: just a `density` column with values between 0 and 1.
""")
            if cf:
                from traffic_service import load_csv, validate_csv_schema
                try:
                    df_t = load_csv(cf.read())
                    rep  = validate_csv_schema(df_t)
                    for iss in rep["issues"]:   st.error(f"❌ {iss}")
                    for w   in rep["warnings"]: st.warning(f"⚠️ {w}")
                    if rep["ok"]:
                        st.success(f"✅ Loaded {rep['rows']} rows | Columns: {', '.join(rep['cols'])}")
                        st.line_chart(df_t["density"].values[:300], height=120)
                except ValueError as e:
                    st.error(str(e))

        else:  # TomTom live
            from traffic_service import get_tomtom_flow, generate_synthetic_traffic
            ll1, ll2 = st.columns(2)
            ll_lat = ll1.number_input("Lat", value=MAP_LAT, key="fclat", format="%.5f")
            ll_lon = ll2.number_input("Lon", value=MAP_LON, key="fclon", format="%.5f")
            if TT_KEY:
                flow = get_tomtom_flow(ll_lat, ll_lon, TT_KEY)
                if flow and "error" not in flow:
                    st.metric("Live congestion", f"{flow['density']:.3f}",
                              help="0.0 = free flow  |  1.0 = complete gridlock")
                    st.caption(f"Current speed: {flow['current_speed']} km/h  "
                               f"|  Free-flow speed: {flow['free_flow_speed']} km/h  "
                               f"|  Confidence: {flow['confidence']:.0%}")
                    df_t = generate_synthetic_traffic(seed=42)
                    df_t.loc[len(df_t)-1, "density"] = flow["density"]
                else:
                    st.warning("TomTom error — switching to synthetic data")
                    df_t = generate_synthetic_traffic(seed=42)
            else:
                st.warning("⚠️ No TomTom key — using synthetic data. Add key in sidebar.")
                df_t = generate_synthetic_traffic(seed=42)

        if run_fc and df_t is not None:
            from traffic_service import df_to_feature_array
            sys.path.insert(0, str(Path(__file__).parent))
            from demo.numpy_bttp import NumpyBTTP

            density = df_t["density"].values
            feats   = df_to_feature_array(df_t)
            n       = len(density)
            split   = int(n * fsplit / 100)
            X_tr, y_tr = feats[:split], density[:split]
            X_te, y_te = feats[split:], density[split:]

            with st.spinner("Training BTTP model on your data… (10–30 seconds)"):
                model = NumpyBTTP(input_dim=feats.shape[1])
                model.fit(X_tr, y_tr)
                preds = model.predict(X_te)

            mae  = float(np.mean(np.abs(preds - y_te)))
            rmse = float(np.sqrt(np.mean((preds - y_te)**2)))
            r2   = float(1 - np.sum((preds-y_te)**2) / (np.sum((y_te-y_te.mean())**2)+1e-9))
            future = model.predict(feats[-fsteps:])

            r2_quality = "Excellent" if r2 > 0.7 else "Good" if r2 > 0.5 else "Fair" if r2 > 0.3 else "Poor"
            m1,m2,m3 = st.columns(3)
            m1.markdown(kcard(f"{mae:.4f}","MAE","Avg error per prediction (lower=better)","#ffc800"), unsafe_allow_html=True)
            m2.markdown(kcard(f"{rmse:.4f}","RMSE","Penalises big errors more (lower=better)","#ff8c42"), unsafe_allow_html=True)
            m3.markdown(kcard(f"{r2:.3f}","R² Score",f"Variance explained — {r2_quality}","#50ff50" if r2>0.5 else "#ff5050"), unsafe_allow_html=True)

            # Forecast chart
            fig = go.Figure()
            hs = max(0, split-80)
            fig.add_trace(go.Scatter(x=list(range(hs,split)), y=density[hs:split].tolist(),
                name="Actual (training data)", line=dict(color="#50ff50",width=1.5),
                mode="lines"))
            fig.add_trace(go.Scatter(x=list(range(split,split+len(y_te))), y=y_te.tolist(),
                name="Actual (test data)", line=dict(color="#ffc800",width=1.5,dash="dot")))
            fig.add_trace(go.Scatter(x=list(range(split,split+len(preds))), y=preds.tolist(),
                name="BTTP Model Prediction", line=dict(color="#0e8fcb",width=2)))
            fig.add_trace(go.Scatter(x=list(range(n,n+fsteps)), y=future.tolist(),
                name=f"Future forecast (+{fsteps}×10 min)",
                line=dict(color="#ff6464",width=2,dash="dash"), mode="lines+markers",
                marker=dict(size=6)))
            fig.add_vrect(x0=split, x1=split+len(y_te),
                fillcolor="#0e8fcb", opacity=0.06, line_width=0,
                annotation_text="← test zone →", annotation_position="top left")
            fig.update_layout(
                title="Traffic Density: History → Prediction → Future Forecast",
                height=400, paper_bgcolor="#0d1b2e", plot_bgcolor="#121f38",
                font_color="#ccd", yaxis_range=[0,1.1], yaxis_title="Density (0=clear, 1=gridlock)",
                xaxis_title="Time step (each step = 10 minutes)",
                margin=dict(l=50,r=20,t=50,b=50))
            st.plotly_chart(fig, use_container_width=True)

            # Feature importance
            st.markdown("#### 🔍 Which Features Drive Predictions?")
            st.caption("Feature importance = how much prediction accuracy drops when that feature is removed. Higher bar = more important.")
            base_mae = float(np.mean(np.abs(model.predict(X_te) - y_te)))
            rng = np.random.default_rng(0)
            imp = []
            for fi in range(feats.shape[1]):
                Xp = X_te.copy()
                Xp[:,fi] = rng.permutation(Xp[:,fi])
                imp.append(float(np.mean(np.abs(model.predict(Xp) - y_te))) - base_mae)
            labels16 = ["Lag 1 (prev step)","Lag 2","Lag 3",
                        "24h ago density","48h ago density",
                        "Aerial count 1","Aerial count 2",
                        "Rain (mm)","Rain lagged",
                        "Time of day (sin)","Time of day (cos)",
                        "Day of week (sin)","Day of week (cos)",
                        "Time index","Incident flag","Noise"]
            imp_arr = np.array(imp)
            ord_ = np.argsort(imp_arr)
            fig2 = go.Figure(go.Bar(
                y=[labels16[i] for i in ord_],
                x=[imp_arr[i] for i in ord_],
                orientation="h",
                marker_color=["#50ff50" if v>0 else "#ff5050" for v in [imp_arr[i] for i in ord_]],
            ))
            fig2.update_layout(height=380, paper_bgcolor="#0d1b2e", plot_bgcolor="#121f38",
                font_color="#ccd", xaxis_title="Importance (positive = hurts model when removed)",
                margin=dict(l=160,r=20,t=20,b=40))
            st.plotly_chart(fig2, use_container_width=True)


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 5 — WEATHER
# └─────────────────────────────────────────────────────────────────────────────
with T5:
    st.markdown("## 🌤️ Weather Impact on Detection & Traffic Forecast")
    st.markdown(
        "Live weather conditions affect how well aerial cameras detect vehicles, "
        "and how the traffic forecast model should weight its predictions. "
        "Fetch real weather below and see exactly how it adjusts detection and forecast parameters."
    )

    from weather_service import get_weather_by_city, get_weather_by_coords, get_weather_forecast
    wc1, wc2 = st.columns([1, 1])
    with wc1:
        st.markdown("#### Fetch Live Weather")
        city = st.text_input("City name", placeholder="e.g. Bangalore, London, New York")
        wlat = st.number_input("or Latitude",  value=MAP_LAT, key="wlat2", format="%.5f")
        wlon = st.number_input("   Longitude", value=MAP_LON, key="wlon2", format="%.5f")
        fw = st.button("🌡️ Fetch Live Weather", type="primary", use_container_width=True)

    with wc2:
        if fw:
            w = get_weather_by_city(city.strip(), OW_KEY) if city.strip() else \
                get_weather_by_coords(wlat, wlon, OW_KEY)
            st.session_state["weather"] = w

        w = st.session_state["weather"]
        if w:
            if w.get("error") and not w.get("city"):
                st.error(f"Weather API error: {w['error']}")
            else:
                st.markdown(f"#### {w.get('icon','🌡️')} {w.get('city', 'Current')} — Live Conditions")
                col_a, col_b = st.columns(2)
                col_a.metric("🌡️ Temperature", f"{w['temp_c']:.1f} °C")
                col_b.metric("💧 Humidity", f"{w['humidity_pct']} %")
                col_c, col_d = st.columns(2)
                col_c.metric("💨 Wind Speed", f"{w['wind_speed_ms']} m/s")
                col_d.metric("☁️ Cloud Cover", f"{w['clouds_pct']} %")
                if w.get("rain_1h_mm"):
                    st.metric("🌧️ Rain (1 h)", f"{w['rain_1h_mm']:.1f} mm")

                color  = w.get("detection_color", "gray")
                impact = w.get("detection_impact", "Unknown")
                delta  = w.get("accuracy_delta", 0)
                _clr   = "#50ff50" if color == "green" else "#ffc800" if color == "orange" else "#ff6464"
                st.markdown(
                    f"<div class='glass-card' style='text-align:center;padding:14px'>"
                    f"<div class='section-label'>Detection Quality</div>"
                    f"<div style='font-size:22px;font-weight:300;color:{_clr};margin:6px 0'>{impact}</div>"
                    f"<div style='font-size:12px;color:#89a'>Estimated accuracy change: "
                    f"<b style='color:{_clr}'>{delta:+d}%</b></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Condition:** {w['icon']} {w['condition'].title()}")
        else:
            st.info("Enter a city name or coordinates above and click **Fetch Live Weather**.")

    # ── Weather → Detection & Forecast Reference Table ─────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Weather Conditions → Detection Accuracy & Traffic Forecast Impact")
    st.markdown(
        "This table shows how different weather conditions affect aerial vehicle detection "
        "and what adjustments the traffic forecast model should make."
    )

    import pandas as _pd
    _wtab = _pd.DataFrame([
        # Rain
        {
            "Condition":          "☀️ Clear / Sunny",
            "Typical Values":     "Rain 0 mm · Wind < 5 m/s",
            "Detection Effect":   "Best visibility — full accuracy",
            "Accuracy Δ":        "+0%",
            "Forecast Impact":    "Normal traffic patterns. Model uses base density.",
            "Recommended Action": "Default settings. Conf 0.18–0.25.",
        },
        {
            "Condition":          "🌤️ Partly Cloudy",
            "Typical Values":     "Cloud 30–60% · Wind < 8 m/s",
            "Detection Effect":   "Slight shadow/glare patches — minimal impact",
            "Accuracy Δ":        "−2%",
            "Forecast Impact":    "No adjustment needed.",
            "Recommended Action": "Default settings.",
        },
        {
            "Condition":          "☁️ Overcast",
            "Typical Values":     "Cloud > 80% · No rain",
            "Detection Effect":   "Flat even lighting — reduces glare. Good for detection.",
            "Accuracy Δ":        "+3%",
            "Forecast Impact":    "Slightly higher traffic (commuters avoid heat). +2% density.",
            "Recommended Action": "Lower conf to 0.15 to catch more vehicles in flat light.",
        },
        {
            "Condition":          "🌦️ Light Rain",
            "Typical Values":     "Rain 0.1–2.5 mm/h · Wet roads",
            "Detection Effect":   "Glare & reflections on wet asphalt — some false positives",
            "Accuracy Δ":        "−8%",
            "Forecast Impact":    "Slight slowdown. Raise rain_mm in BTTP input. +5% density expected.",
            "Recommended Action": "Lower NMS to 0.35 (reject reflection boxes). Raise conf to 0.22.",
        },
        {
            "Condition":          "🌧️ Moderate Rain",
            "Typical Values":     "Rain 2.5–7.5 mm/h",
            "Detection Effect":   "Significant contrast reduction. Vehicles blur with background.",
            "Accuracy Δ":        "−18%",
            "Forecast Impact":    "Congestion likely. rain_mm = measured value. +12% density.",
            "Recommended Action": "Use AerialFusion (CLAHE pre-processing helps). Conf 0.15–0.18.",
        },
        {
            "Condition":          "⛈️ Heavy Rain / Storm",
            "Typical Values":     "Rain > 7.5 mm/h · Thunder",
            "Detection Effect":   "Very poor visibility. Detection accuracy severely degraded.",
            "Accuracy Δ":        "−35%",
            "Forecast Impact":    "Major disruption. Set incident_flag = 1 in forecast CSV.",
            "Recommended Action": "Use Roboflow (cloud ensemble most robust). Conf 0.12–0.15.",
        },
        {
            "Condition":          "🌫️ Fog / Mist",
            "Typical Values":     "Visibility < 1 km · Humidity > 90%",
            "Detection Effect":   "Vehicles partially obscured. Edges indistinct.",
            "Accuracy Δ":        "−25%",
            "Forecast Impact":    "Heavy slowdown. Density peaks. incident_flag = 1.",
            "Recommended Action": "AerialFusion CLAHE helps cut through fog. Conf 0.12.",
        },
        {
            "Condition":          "💨 High Wind",
            "Typical Values":     "Wind > 10 m/s",
            "Detection Effect":   "Drone image shake / blur — reduces sharpness",
            "Accuracy Δ":        "−10%",
            "Forecast Impact":    "Bridges / exposed roads may close. +8% density on alternates.",
            "Recommended Action": "Set VPX slider higher (vehicles appear larger/blurred). Conf 0.20.",
        },
        {
            "Condition":          "❄️ Snow / Ice",
            "Typical Values":     "Temp < 0°C · Snow cover",
            "Detection Effect":   "White ground = no contrast. Vehicles nearly invisible from above.",
            "Accuracy Δ":        "−40%",
            "Forecast Impact":    "Major slowdown. Density near 1.0. incident_flag = 1.",
            "Recommended Action": "Use Roboflow aerial-empll (trained on multi-climate). Conf 0.10–0.12.",
        },
        {
            "Condition":          "🌡️ Extreme Heat (>40°C)",
            "Typical Values":     "Temp > 40°C · Haze",
            "Detection Effect":   "Heat shimmer / haze — similar to fog for aerial cameras",
            "Accuracy Δ":        "−12%",
            "Forecast Impact":    "Afternoon lull then evening surge. Use hourly sin/cos features.",
            "Recommended Action": "AerialFusion (handles haze via CLAHE). Conf 0.16–0.20.",
        },
        {
            "Condition":          "🌙 Night / Low Light",
            "Typical Values":     "Luminance < 50 lux",
            "Detection Effect":   "Thermal / IR cameras needed. RGB models fail without lights.",
            "Accuracy Δ":        "−50%",
            "Forecast Impact":    "Night traffic usually low density (0.1–0.3) except events.",
            "Recommended Action": "OpenCV with low threshold (0.10) or Roboflow. Add night hint.",
        },
    ])
    st.dataframe(
        _wtab,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Condition":          st.column_config.TextColumn("Condition",          width=150),
            "Typical Values":     st.column_config.TextColumn("Typical Values",     width=170),
            "Detection Effect":   st.column_config.TextColumn("Detection Effect",   width=240),
            "Accuracy Δ":        st.column_config.TextColumn("Accuracy Δ",         width=80),
            "Forecast Impact":    st.column_config.TextColumn("Forecast Impact",    width=260),
            "Recommended Action": st.column_config.TextColumn("Recommended Action", width=230),
        },
    )

    # ── Quick rules ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔑 Quick Rules for Traffic Forecast Input")
    st.markdown("""
| Weather Variable | What to set in Forecast CSV |
|---|---|
| **rain_mm** | Measured rainfall in mm/h (0 if clear) |
| **temp_c** | Current air temperature in °C |
| **humidity** | Relative humidity as a fraction 0–1 (e.g. 0.75 for 75%) |
| **wind_ms** | Wind speed in m/s |
| **incident_flag** | Set to **1** for heavy rain, snow, fog, storm, or major accident |
| **noise** | Leave at 0 or small random value (auto-generated in batch export) |
| **hour_sin / hour_cos** | Cyclic encoding of hour — auto-computed from timestamp in batch export |
| **density** | vehicle_count / 150 (capped at 1.0) — auto-computed in batch export |

> **Tip:** Use the **📈 Forecast CSV** download button in the Batch tab — it auto-fills all weather
> variables from the live weather data fetched here, saving you manual entry.
""")

    # ── Detailed weather impact on BTTP forecast ──────────────────────────────
    with st.expander("📈 How weather variables affect BTTP model predictions", expanded=False):
        st.markdown("""
The **BTTP model** (BiLSTM + Transformer + Physics ODE) uses weather as input features:

**Rain (rain_mm):**
- Every 1 mm/h of rain adds ~3–5% to predicted density (vehicles slow down, roads fill up)
- Above 5 mm/h the model activates a congestion multiplier derived from the Physics ODE component
- Heavy rain (>7.5 mm/h) nearly always triggers incident_flag = 1 internally

**Temperature (temp_c):**
- < 5°C: +5% density (slower driving, more cautious)
- 20–30°C: optimal, baseline density
- > 38°C: +8% density in afternoon (heat-related slowdowns, more AC stops)

**Humidity (0–1 scale):**
- > 0.85: model expects reduced average speed, slightly higher density
- Combined with high temp: heat index effect amplified

**Wind (wind_ms):**
- > 8 m/s: +4% density on major roads (lateral instability for trucks/buses)
- > 15 m/s: model expects lane closures on exposed segments

**Time features (hour_sin / hour_cos):**
- Allow the model to distinguish morning rush (7–9h), midday lull, evening rush (17–19h), and night
- Always derived from the timestamp — the batch export does this automatically

**incident_flag:**
- Multiplies the base density prediction by 1.5× (representing abnormal conditions)
- Set to 1 during any severe weather event, road accident, or public event
""")

    if not w:
        st.info(
            "**No live weather loaded yet.** Fetch weather above to see your current location's "
            "exact impact values filled in automatically."
        )


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 6 — MODEL RESULTS
# └─────────────────────────────────────────────────────────────────────────────
with T6:
    st.markdown("## 📊 Session Results")
    st.markdown("Summary of detections performed in this session.")

    batch  = st.session_state.get("batch", [])
    scene  = st.session_state.get("scene", "")
    single = st.session_state.get("detections", [])

    if not batch and not single:
        st.info("No results yet — run a detection or batch analysis first.")
    else:
        if single:
            st.markdown("### Last Single-Image Detection")
            st.metric("Vehicles detected", len(single))
            if scene:
                st.image(scene, caption="Annotated image", use_container_width=True)

        if batch:
            st.markdown("### Batch Results")
            results = batch
            tots = [r["total"] for r in results]
            b1, b2, b3, b4 = st.columns(4)
            with b1: st.markdown(kcard(len(results), "Images Processed", "Total files analysed"), unsafe_allow_html=True)
            with b2: st.markdown(kcard(sum(tots), "Total Vehicles", "Across all images"), unsafe_allow_html=True)
            with b3: st.markdown(kcard(f"{np.mean(tots):.1f}", "Average per Image", "Mean vehicle count"), unsafe_allow_html=True)
            with b4: st.markdown(kcard(f"{max(tots)}", "Peak Count", "Busiest single image"), unsafe_allow_html=True)

            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

    # ── Multi-engine collaboration explainer ──────────────────────────────────
    st.markdown("---")
    if _COLLAB_OK:
        _render_collab()
    else:
        st.info("multi_engine_collab.py not found — place it alongside app.py.")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 7 — ALGORITHM WALKTHROUGH
# └─────────────────────────────────────────────────────────────────────────────
with T7:
    if _ALGO_TAB_OK:
        _render_algo()
    else:
        st.warning("algo_walkthrough.py not found or failed to import.")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 8 — DAA ALGORITHMS
# └─────────────────────────────────────────────────────────────────────────────
with T8:
    if _DAA_TAB_OK:
        _render_daa()
    else:
        st.warning("daa_algorithms.py not found or failed to import.")


# ┌─────────────────────────────────────────────────────────────────────────────
# │  TAB 9 — ALGORITHM CONCEPTS
# └─────────────────────────────────────────────────────────────────────────────
with T9:
    if _CONCEPTS_TAB_OK:
        _render_concepts()
    else:
        st.warning("algo_concepts.py not found or failed to import.")

render_footer()
