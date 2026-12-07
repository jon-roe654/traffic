"""Premium UI components for the ATIS-XAI Streamlit dashboard."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERO_VIDEO_URL = (
    "https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/"
    "hf_20260619_191346_9d19d66e-86a4-47f7-8dc6-712c1788c3b2.mp4"
)
HERO_DIST = Path(__file__).parent / "hero" / "dist" / "index.html"


def render_sidebar_brand() -> None:
    st.markdown(
        """
<div style="padding:4px 0 12px">
  <p style="font-family:'Garamond','Times New Roman',serif;
     font-size:22px;font-weight:300;color:#fff;letter-spacing:0.28em;
     text-transform:uppercase;margin:0 0 4px">ATIS·XAI</p>
  <p class="section-label" style="margin:0">Aerial Traffic Intelligence</p>
  <p style="font-size:10px;color:rgba(255,255,255,0.2);letter-spacing:0.14em;
     text-transform:uppercase;margin:6px 0 0">Explainable AI · v2.0</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_engine_status_panel(engine_status: dict) -> None:
    st.markdown('<p class="section-label" style="margin:0 0 10px">Engine Status</p>',
                unsafe_allow_html=True)
    for eng, (msg, col) in engine_status.items():
        icon_color = (
            "rgba(160,255,180,0.85)" if col == "green"
            else "rgba(255,200,80,0.85)" if col == "orange"
            else "rgba(255,120,120,0.85)"
        )
        st.markdown(
            f'<div class="glass-card" style="padding:10px 14px;margin-bottom:6px">'
            f'<span style="color:{icon_color};font-size:11px;letter-spacing:0.08em">'
            f'{msg[:2]}</span> '
            f'<span style="color:rgba(255,255,255,0.75);font-size:12px;font-weight:400">'
            f'{eng}</span><br>'
            f'<span style="color:rgba(255,255,255,0.35);font-size:10px">'
            f'{msg[2:].strip()}</span></div>',
            unsafe_allow_html=True,
        )


def render_page_header(section: str, title: str, subtitle: str = "") -> None:
    sub = (
        f'<p style="color:rgba(255,255,255,0.4);font-size:14px;font-weight:300;'
        f'margin:8px 0 0;line-height:1.6">{subtitle}</p>'
        if subtitle else ""
    )
    st.markdown(
        f'<div style="margin:0 0 20px">'
        f'<p class="section-label">{section}</p>'
        f'<h2 style="font-family:\'Garamond\',\'Times New Roman\',serif;'
        f'font-size:clamp(1.6rem,3vw,2.2rem);font-weight:300;color:#fff;'
        f'letter-spacing:-0.02em;margin:0;line-height:1.15">{title}</h2>'
        f'{sub}</div>',
        unsafe_allow_html=True,
    )


def render_cinematic_hero(height: int = 520) -> None:
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<link rel="stylesheet" href="https://db.onlinewebfonts.com/c/2bf40ab72ea4897a3fd9b6e48b233a19?family=Garamond"/>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#010101;font-family:'Geist',-apple-system,sans-serif;
  overflow:hidden;height:{height}px}}
.hero{{position:relative;width:100%;height:{height}px;overflow:hidden}}
video{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center}}
.overlay{{position:absolute;inset:0;background:linear-gradient(
  180deg,rgba(1,1,1,0.35) 0%,rgba(1,1,1,0.15) 40%,rgba(1,1,1,0.75) 100%)}}
.content{{position:relative;z-index:2;height:100%;display:flex;flex-direction:column;
  align-items:center;justify-content:center;text-align:center;padding:0 24px}}
.label{{font-size:10px;letter-spacing:0.35em;text-transform:uppercase;
  color:rgba(255,255,255,0.35);margin-bottom:20px;
  animation:fadeUp 0.8s ease 0.2s both}}
h1{{font-family:'Garamond','Times New Roman',serif;font-weight:400;color:#fff;
  line-height:1.06;letter-spacing:-0.02em;font-size:clamp(2.2rem,6vw,4.5rem);margin-bottom:20px}}
.line{{display:block;overflow:hidden}}
.char{{display:inline-block;opacity:0;animation:charIn 0.5s ease forwards}}
.sub{{color:rgba(255,255,255,0.62);font-weight:300;font-size:clamp(0.85rem,2vw,1.05rem);
  line-height:1.65;max-width:420px;margin-bottom:28px;
  animation:fadeUp 0.8s ease 1.4s both}}
.cta{{display:inline-flex;gap:12px;flex-wrap:wrap;justify-content:center;
  animation:fadeUp 0.8s ease 1.8s both}}
.liquid-glass{{
  background:rgba(255,255,255,0.02);backdrop-filter:blur(4px);-webkit-backdrop-filter:blur(4px);
  border:none;border-radius:999px;padding:14px 28px;color:rgba(255,255,255,0.88);
  font-size:10px;letter-spacing:0.2em;text-transform:uppercase;font-weight:400;
  box-shadow:inset 0 1px 1px rgba(255,255,255,0.1);position:relative;overflow:hidden}}
.liquid-glass::before{{
  content:'';position:absolute;inset:0;border-radius:inherit;padding:1.4px;
  background:linear-gradient(180deg,rgba(255,255,255,0.45) 0%,rgba(255,255,255,0.15) 20%,
    rgba(255,255,255,0) 40%,rgba(255,255,255,0) 60%,rgba(255,255,255,0.15) 80%,
    rgba(255,255,255,0.45) 100%);
  -webkit-mask:linear-gradient(#fff 0 0) content-box,linear-gradient(#fff 0 0);
  -webkit-mask-composite:xor;mask-composite:exclude;pointer-events:none}}
.ghost{{border:1px solid rgba(255,255,255,0.12);border-radius:999px;padding:14px 28px;
  color:rgba(255,255,255,0.45);font-size:10px;letter-spacing:0.2em;text-transform:uppercase}}
@keyframes fadeUp{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:none}}}}
@keyframes charIn{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:none}}}}
</style>
</head>
<body>
<div class="hero">
  <video src="{HERO_VIDEO_URL}" autoplay muted loop playsinline></video>
  <div class="overlay"></div>
  <div class="content">
    <p class="label">Aerial Traffic Intelligence System</p>
    <h1 id="headline"></h1>
    <p class="sub">Explainable AI for aerial vehicle detection.<br/>
    Multi-engine fusion, altitude-aware, fully interpretable.</p>
    <div class="cta">
      <span class="liquid-glass">Begin Detection</span>
      <span class="ghost">Explore Algorithms</span>
    </div>
  </div>
</div>
<script>
const lines=["WITNESS THE","HIDDEN REALM"];
const h=document.getElementById("headline");
let delay=0;
lines.forEach((line,li)=>{{
  const row=document.createElement("span");
  row.className="line";
  row.style.display="block";
  line.split("").forEach((c,i)=>{{
    const s=document.createElement("span");
    s.className="char";
    s.textContent=c===" "?"\\u00a0":c;
    s.style.animationDelay=(delay+i*0.07)+"s";
    row.appendChild(s);
  }});
  h.appendChild(row);
  delay+=line.length*0.07+0.15;
}});
</script>
</body>
</html>
"""
    components.html(html, height=height, scrolling=False)


def render_home_dashboard(engine_status: dict) -> None:
    yolo_ok = engine_status.get("YOLO Models", ("", "red"))[1] == "green"
    rf_ok = engine_status.get("Roboflow", ("", "red"))[1] == "green"
    map_ok = engine_status.get("Map", ("", "red"))[1] == "green"

    stats = [
        ("Engines", "6+", "Smart Auto · OpenCV · Fusion"),
        ("YOLO", "Ready" if yolo_ok else "Install", "VisDrone · v9 · v11"),
        ("Cloud", "Live" if rf_ok else "Optional", "Roboflow ensemble"),
        ("Map", "Ready" if map_ok else "Folium", "Interactive geospatial"),
    ]
    cols = st.columns(4)
    for col, (label, value, sub) in zip(cols, stats):
        with col:
            st.markdown(
                f'<div class="glass-card" style="text-align:center;padding:18px 12px">'
                f'<p class="section-label">{label}</p>'
                f'<p style="font-size:1.75rem;font-weight:300;color:#fff;margin:6px 0">{value}</p>'
                f'<p style="font-size:10px;color:rgba(255,255,255,0.28)">{sub}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<p class="section-label" style="margin:24px 0 12px">Quick Start</p>',
                unsafe_allow_html=True)
    cards = [
        ("Detect Vehicles", "Upload any aerial image. Smart Auto picks the best engine and tuned sliders.", "Tab → Detect"),
        ("Compare Engines", "Benchmark 4–5 aerial engines on your image with a live leaderboard.", "Tab → Detect"),
        ("Batch Analysis", "Process up to 20 images with progress tracking and CSV export.", "Tab → Batch"),
        ("Algorithm Walkthrough", "Step-by-step visual breakdown of the AerialFusion pipeline.", "Tab → Walkthrough"),
    ]
    r1 = st.columns(2)
    for i, (title, desc, tab_hint) in enumerate(cards[:2]):
        with r1[i]:
            st.markdown(
                f'<div class="glass-card" style="min-height:130px">'
                f'<p style="color:rgba(255,255,255,0.85);font-size:14px;font-weight:400;margin-bottom:8px">{title}</p>'
                f'<p style="color:rgba(255,255,255,0.38);font-size:12px;line-height:1.65;margin-bottom:12px">{desc}</p>'
                f'<span class="badge">{tab_hint}</span></div>',
                unsafe_allow_html=True,
            )
    r2 = st.columns(2)
    for i, (title, desc, tab_hint) in enumerate(cards[2:]):
        with r2[i]:
            st.markdown(
                f'<div class="glass-card" style="min-height:130px">'
                f'<p style="color:rgba(255,255,255,0.85);font-size:14px;font-weight:400;margin-bottom:8px">{title}</p>'
                f'<p style="color:rgba(255,255,255,0.38);font-size:12px;line-height:1.65;margin-bottom:12px">{desc}</p>'
                f'<span class="badge">{tab_hint}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
<div class="glass-card" style="margin-top:16px">
  <p class="section-label" style="margin-bottom:10px">AerialFusion Pipeline</p>
  <p style="font-size:12px;color:rgba(255,255,255,0.45);line-height:1.8">
  Image → MSER · Sobel · HSV · Top-Hat · YOLO (altitude-aware) → NMS Fusion → SAHI → Annotated output
  </p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_premium_react_embed(height: int = 720) -> bool:
    """Embed built React dashboard if hero/dist exists."""
    if not HERO_DIST.is_file():
        st.info(
            "Premium React UI not built yet. Run `cd hero && npm install && npm run build` "
            "to enable the full cinematic dashboard embed."
        )
        return False
    html = HERO_DIST.read_text(encoding="utf-8")
    components.html(html, height=height, scrolling=True)
    return True


def render_empty_state(title: str, message: str, icon: str = "◇") -> None:
    st.markdown(
        f'<div class="glass-card" style="text-align:center;padding:48px 24px;margin:24px 0">'
        f'<p style="font-size:28px;color:rgba(255,255,255,0.15);margin-bottom:12px">{icon}</p>'
        f'<p style="color:rgba(255,255,255,0.75);font-size:16px;font-weight:400;margin-bottom:8px">{title}</p>'
        f'<p style="color:rgba(255,255,255,0.35);font-size:13px;max-width:420px;margin:0 auto;line-height:1.6">'
        f'{message}</p></div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
<div style="margin-top:48px;padding:20px 0 8px;border-top:1px solid rgba(255,255,255,0.06);
  text-align:center">
  <p style="font-size:10px;letter-spacing:0.22em;text-transform:uppercase;
     color:rgba(255,255,255,0.2);margin:0">ATIS-XAI · Aerial Traffic Intelligence with Explainable AI</p>
  <p style="font-size:10px;color:rgba(255,255,255,0.12);margin:6px 0 0">
  Streamlit dashboard · Multi-engine detection · Research demo ready
  </p>
</div>
""",
        unsafe_allow_html=True,
    )


def api_keys_configured() -> dict[str, bool]:
    return {
        "roboflow": bool(os.getenv("ROBOFLOW_API_KEY", "").strip()),
        "openweather": bool(os.getenv("OPENWEATHER_API_KEY", "").strip()),
        "tomtom": bool(os.getenv("TOMTOM_API_KEY", "").strip()),
    }
