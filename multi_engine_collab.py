"""
multi_engine_collab.py  —  ATIS-XAI
=====================================
Render an interactive explainer showing how all detection engines
share intermediate results and fuse them for higher accuracy.
"""
import streamlit as st


def render_collab():
    st.markdown("## 🔗 Multi-Engine Collaboration — How Engines Work Together")

    st.markdown("""
    The system doesn't rely on a single detector. Every engine shares
    its raw detections with a central **fusion layer** that merges,
    de-duplicates, and confidence-boosts boxes that are agreed upon by
    multiple engines. This is called **Weighted NMS ensembling**.
    """)

    # ── Pipeline diagram (HTML / CSS) ────────────────────────────────────────
    DIAGRAM = """
<style>
.collab-wrap {
    font-family: 'Geist', monospace;
    background: rgba(255,255,255,0.02);
    border-radius: 12px;
    padding: 24px;
    color: #ccd;
    overflow-x: auto;
}
.collab-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 10px 0;
    flex-wrap: wrap;
}
.eng-box {
    background: rgba(14,143,203,0.15);
    border: 1px solid rgba(14,143,203,0.45);
    border-radius: 8px;
    padding: 10px 14px;
    min-width: 160px;
    font-size: 12px;
    text-align: center;
}
.eng-box b { color: #5bf; font-size: 13px; }
.eng-box .tag { font-size: 10px; color: #88a; margin-top: 4px; }
.arrow {
    font-size: 22px;
    color: rgba(14,143,203,0.7);
    flex-shrink: 0;
}
.fuse-box {
    background: rgba(80,255,80,0.08);
    border: 1px solid rgba(80,255,80,0.35);
    border-radius: 10px;
    padding: 14px 20px;
    font-size: 12px;
    min-width: 220px;
    text-align: center;
}
.fuse-box b { color: #5f5; font-size: 14px; }
.out-box {
    background: rgba(255,200,0,0.08);
    border: 1px solid rgba(255,200,0,0.4);
    border-radius: 10px;
    padding: 14px 20px;
    font-size: 13px;
    min-width: 200px;
    text-align: center;
    color: #ffd;
}
.out-box b { color: #fc0; }
.stage-label {
    font-size: 10px;
    color: #556;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 16px 0 4px 0;
}
.conf-badge {
    display: inline-block;
    background: rgba(14,143,203,0.25);
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 10px;
    margin-top: 4px;
    color: #8df;
}
</style>

<div class="collab-wrap">

  <p class="stage-label">Stage 1 — Image Input</p>
  <div class="collab-row">
    <div class="eng-box">
      <b>📸 Input Image</b>
      <div class="tag">Any aerial / drone / satellite photo</div>
      <div class="tag">JPEG · PNG · TIFF · WebP</div>
    </div>
    <div class="arrow">→</div>
    <div class="eng-box">
      <b>🔬 Pre-processing</b>
      <div class="tag">CLAHE contrast enhancement</div>
      <div class="tag">Unsharp mask · Tile slicing</div>
    </div>
  </div>

  <p class="stage-label">Stage 2 — Parallel Detection (each engine runs independently)</p>
  <div class="collab-row">
    <div class="eng-box">
      <b>🖥️ OpenCV</b>
      <div class="tag">Blob/contour analysis</div>
      <div class="tag">CPU only · always available</div>
      <div class="conf-badge">Begins at conf 0.10</div>
    </div>
    <div class="eng-box">
      <b>🌍 AerialFusion</b>
      <div class="tag">VisDrone YOLO + OpenCV</div>
      <div class="tag">Altitude-adaptive tier selection</div>
      <div class="conf-badge">Begins at conf 0.18</div>
    </div>
    <div class="eng-box">
      <b>✈ VisDrone-L</b>
      <div class="tag">YOLOv8l · 43.7M params</div>
      <div class="tag">VisDrone-DET 2019 trained</div>
      <div class="conf-badge">Begins at conf 0.15</div>
    </div>
    <div class="eng-box">
      <b>🎯 YOLOv9e</b>
      <div class="tag">COCO-trained · GELAN arch</div>
      <div class="tag">mAP50 = 55.1</div>
      <div class="conf-badge">Begins at conf 0.22</div>
    </div>
    <div class="eng-box">
      <b>☁ Roboflow</b>
      <div class="tag">5-model cloud ensemble</div>
      <div class="tag">aerial-empll + VisDrone × 4</div>
      <div class="conf-badge">Begins at conf 0.18</div>
    </div>
  </div>

  <p class="stage-label">Stage 3 — Intermediate result sharing (all engines contribute boxes)</p>
  <div class="collab-row">
    <div class="eng-box" style="flex:1">
      <b>📦 OpenCV raw boxes</b>
      <div class="tag">contour-level, no class label</div>
    </div>
    <div class="eng-box" style="flex:1">
      <b>📦 AerialFusion boxes</b>
      <div class="tag">VisDrone class labels + alt tier</div>
    </div>
    <div class="eng-box" style="flex:1">
      <b>📦 VisDrone-L boxes</b>
      <div class="tag">fine-grained aerial classes</div>
    </div>
    <div class="eng-box" style="flex:1">
      <b>📦 YOLOv9e boxes</b>
      <div class="tag">COCO vehicle classes</div>
    </div>
    <div class="eng-box" style="flex:1">
      <b>📦 Roboflow boxes</b>
      <div class="tag">5-model weighted vote</div>
    </div>
  </div>

  <div class="collab-row">
    <div style="width:100%; text-align:center; font-size:26px; color:rgba(80,255,80,0.6)">↓ all boxes pooled into one list ↓</div>
  </div>

  <p class="stage-label">Stage 4 — Weighted NMS Fusion</p>
  <div class="collab-row">
    <div class="fuse-box" style="flex:1">
      <b>⚖️ Weighted NMS Engine</b><br>
      <span style="font-size:11px;color:#9c9">
        1. Sort boxes by confidence<br>
        2. For each surviving box, check all sources<br>
        3. If N engines agree: <b>conf × (1 + 0.07×N)</b><br>
        4. Suppress overlapping boxes (IoU > NMS threshold)<br>
        5. Label assigned by highest-confidence engine
      </span>
    </div>
    <div class="arrow" style="font-size:30px">→</div>
    <div class="out-box">
      <b>✅ Fused Detections</b><br>
      <span style="font-size:11px">
        • Duplicates removed<br>
        • Multi-engine boxes boosted<br>
        • Single boxes kept at base conf<br>
        • Final labels per vehicle<br>
        <span style="color:#fc0">+7% conf per additional engine agreement</span>
      </span>
    </div>
  </div>

  <p class="stage-label">Stage 5 — Output</p>
  <div class="collab-row">
    <div class="eng-box">
      <b>🗺️ Map overlay</b>
      <div class="tag">GPS-tagged detections</div>
    </div>
    <div class="eng-box">
      <b>📊 KPI cards</b>
      <div class="tag">Count by type</div>
    </div>
    <div class="eng-box">
      <b>📈 Forecast CSV</b>
      <div class="tag">BTTP time-series input</div>
    </div>
    <div class="eng-box">
      <b>📥 Export</b>
      <div class="tag">CSV · Excel · JSON · PNG</div>
    </div>
  </div>

</div>
"""
    st.markdown(DIAGRAM, unsafe_allow_html=True)

    # ── Confidence boost table ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### ⚖️ How the +7% Confidence Boost Works")
    st.markdown("""
When multiple engines independently detect the same vehicle, the fused confidence
is boosted according to how many engines agree:
""")
    import pandas as pd
    boost_df = pd.DataFrame([
        {"Engines agreeing": 1, "Raw conf": "0.40", "Fused conf": "0.40", "Boost": "None (base)"},
        {"Engines agreeing": 2, "Raw conf": "0.40", "Fused conf": "0.43", "Boost": "+7%"},
        {"Engines agreeing": 3, "Raw conf": "0.40", "Fused conf": "0.46", "Boost": "+15%"},
        {"Engines agreeing": 4, "Raw conf": "0.40", "Fused conf": "0.49", "Boost": "+22%"},
        {"Engines agreeing": 5, "Raw conf": "0.40", "Fused conf": "0.53", "Boost": "+32%"},
    ])
    st.dataframe(boost_df, use_container_width=True, hide_index=True)
    st.caption(
        "Formula: fused_conf = raw_conf × (1 + 0.07 × (N−1))  where N = number of engines that agree."
    )

    # ── Why multiple engines ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 Why Multiple Engines? (Evaluator FAQ)")

    with st.expander("Q: Can't one good model handle everything?", expanded=True):
        st.markdown("""
No single model is best at all altitudes and scene types:

- **COCO-trained YOLO (YOLOv9e, YOLO11x)** — trained on side-view cars at street level. Fails on top-down (nadir) views because the training dataset has no car-rooftop images.
- **VisDrone models (YOLOv8l-VisDrone)** — trained specifically on aerial drone imagery from the VisDrone-DET 2019 benchmark. Excellent for 50–300 m nadir views. Struggles with street-level oblique angles.
- **OpenCV blob analysis** — zero-dependency CPU method. Works at any altitude but has no semantic class labelling and misses vehicles with low contrast backgrounds.
- **Roboflow 5-model ensemble** — cloud inference on 5 domain-specific aerial models. Highest satellite recall but requires internet + API key.
- **AerialFusion** — estimates altitude from blob statistics and selects the right VisDrone tier automatically; fuses with OpenCV for robustness. Best general-purpose choice.

By running them in parallel and fusing their boxes, we get the recall of all models with fewer false positives than any single model alone.
""")

    with st.expander("Q: How does sharing happen during detection?"):
        st.markdown("""
**Intermediate sharing** occurs at three points:

1. **Preprocessing** — all engines receive the same CLAHE-enhanced, tile-split image. No engine has an unfair head start.
2. **Parallel inference** — each engine runs in its own thread (up to 35-second timeout). Results are written to a shared list thread-safely.
3. **Post-processing (Weighted NMS)** — once all engines finish, every bounding box from every source is pooled. Weighted NMS then:
   - Groups boxes with IoU ≥ 0.45 as "same vehicle"
   - Assigns the winning box the average position, weighted by confidence
   - Applies the +7% boost per additional agreeing engine
   - Returns a single, deduplicated list

This means OpenCV's blob might refine a Roboflow box's edges, or a VisDrone detection validates a low-confidence Roboflow result — increasing the final score above the confidence threshold it might not have passed alone.
""")

    with st.expander("Q: What is Smart Auto?"):
        st.markdown("""
**Smart Auto** is the meta-engine. It:

1. Runs a fast *probe* on a 320px thumbnail using 3–4 engines simultaneously (< 1 s total)
2. Selects the engine that found the most plausible detections (using a quality score = avg_conf × log(count+1))
3. Re-runs only the winning engine at full resolution
4. Falls back to the full Weighted NMS fusion if the winning engine finds < 2 vehicles

This gives near-ensemble quality at roughly 2–3× single-engine latency instead of the 5× overhead of always running every engine.
""")

    with st.expander("Q: Where is the code?"):
        st.markdown("""
| File | What it does |
|---|---|
| `detection_engines.py` | All engines: `detect_opencv`, `detect_yolo`, `detect_roboflow`, `detect_aerial_fusion`, `detect_ensemble`, `detect_smart_auto` |
| `detection_engines.py → weighted_nms()` | Box fusion + confidence boosting |
| `detection_engines.py → compare_engines()` | Benchmark all engines on a single image |
| `parameter_advisor.py` | Image analysis → engine + slider recommendation |
| `export_utils.py → batch_to_forecast_csv()` | Convert fused results to BTTP forecast format |
""")
