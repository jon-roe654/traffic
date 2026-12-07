"""
algo_walkthrough.py  —  ATIS-XAI Algorithm Walkthrough
=======================================================
Renders a complete, visual, step-by-step explanation of every detection
algorithm used in ATIS-XAI, wired into the main app as Tab 7.

Import and call:
    from algo_walkthrough import render_algo_walkthrough
    with T7:
        render_algo_walkthrough()
"""

import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _to_pil_bgr(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _to_pil_gray(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(gray.astype(np.uint8))


def _load(uploaded_file):
    """Return (img_bgr, img_pil) from a Streamlit uploaded file."""
    img_bytes = uploaded_file.read()
    img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    if img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    return img_bgr, img_pil


def _complexity(time_c: str, space_c: str, note: str = ""):
    cols = st.columns([1, 1, 2] if note else [1, 1])
    cols[0].metric("⏱ Time Complexity", time_c)
    cols[1].metric("💾 Space Complexity", space_c)
    if note:
        cols[2].info(note)


def _header(icon: str, num: int, title: str, subtitle: str):
    st.markdown(
        f"<h4 style='margin-bottom:2px'>{icon} Algorithm {num} — {title}</h4>"
        f"<p style='color:#8899cc;margin-top:0;font-size:13px'>{subtitle}</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 1 — MSER
# ══════════════════════════════════════════════════════════════════════════════

def _section_mser(img_bgr: np.ndarray):
    with st.expander("🔵 Algorithm 1 — MSER: Maximally Stable Extremal Regions", expanded=True):

        _header("🔵", 1, "MSER", "Finds stable blobs at every brightness level simultaneously")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**What it does**

MSER scans through every possible brightness threshold (0 → 255) and tracks which
connected pixel regions stay roughly the *same size* across many consecutive thresholds.
Those "stable" regions correspond to real objects — vehicles, road markings, shadows.

**Why it's better than simple thresholding**

| Approach | Problem |
|---|---|
| Global threshold (e.g. > 128) | Fails in shadows or bright patches |
| Adaptive threshold | Needs a fixed window size |
| **MSER** | Scans ALL thresholds — works under any lighting |

MSER is also **rotation-invariant** and **scale-aware**, making it ideal for aerial
images where vehicles appear at any angle and size depending on altitude.

**Step by step**
1. Convert to grayscale
2. Sort all pixels by intensity — O(n log n)
3. Sweep threshold 0→255; at each step, merge pixels into connected components
4. A component is "stable" if its area barely changes across consecutive thresholds
5. Output: bounding boxes of all stable blobs → vehicle candidates
            """)
            _complexity("O(n log n)", "O(n)",
                        "n = total pixels; the log factor comes from sorting pixel intensities")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mser = cv2.MSER_create(5, 20, 1200, 0.25)
        regions, _ = mser.detectRegions(gray)

        vis_boxes = img_bgr.copy()
        hull_mask = np.zeros(gray.shape, dtype=np.uint8)
        for pts in regions:
            x, y, w, h = cv2.boundingRect(pts)
            cv2.rectangle(vis_boxes, (x, y), (x + w, y + h), (0, 230, 80), 1)
            hull = cv2.convexHull(pts.reshape(-1, 1, 2))
            cv2.fillPoly(hull_mask, [hull], 255)

        with col_vis:
            st.image(_to_pil_gray(gray), caption="Input: Grayscale", use_container_width=True)
            st.image(_to_pil_bgr(vis_boxes),
                     caption=f"MSER output: {len(regions)} stable regions (green boxes)",
                     use_container_width=True)
            st.image(_to_pil_gray(hull_mask),
                     caption="Blob mask: white = detected stable regions",
                     use_container_width=True)

        st.success(f"**{len(regions)} stable regions** found — each is a vehicle candidate passed to later stages.")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 2 — GRADIENT / SOBEL / CANNY
# ══════════════════════════════════════════════════════════════════════════════

def _section_gradient(img_bgr: np.ndarray):
    with st.expander("🔴 Algorithm 2 — Sobel Gradient + Canny Edge Detection"):

        _header("🔴", 2, "Sobel + Canny", "Detects vehicle outlines through rapid pixel intensity change")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**What it does**

Computes how fast pixel brightness changes in the X and Y directions.
Vehicles have sharp contrast edges against roads. High gradient = edge = vehicle boundary.

**Two-stage approach**

- **Sobel operator** — applies a 3×3 kernel to measure gradient in each direction,
  then combines them into a gradient *magnitude* map.
- **Canny** — refines Sobel: (1) suppresses non-maximum pixels to give 1-pixel-thin edges,
  (2) hysteresis links weak edges to strong ones, eliminating noise.

**Why Canny > plain Sobel?**

Sobel alone gives thick, noisy edges. Canny's double-threshold keeps only edges connected
to strong gradients — dramatically cleaner, fewer false positives from road texture.

**Sobel kernels:**
```
Kx = [[-1, 0, +1],    Ky = [[-1, -2, -1],
      [-2, 0, +2],          [ 0,  0,  0],
      [-1, 0, +1]]          [+1, +2, +1]]
Magnitude = sqrt(Kx² + Ky²)
```
            """)
            _complexity("O(H×W)", "O(H×W)", "One kernel convolution per pixel — highly parallelisable on GPU")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.normalize(np.sqrt(sx**2 + sy**2), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        edges = cv2.Canny(blurred, 50, 150)

        with col_vis:
            st.image(_to_pil_gray(blurred), caption="Step 1: Gaussian blur (5×5) — removes noise", use_container_width=True)
            st.image(_to_pil_gray(mag), caption="Step 2: Sobel gradient magnitude — brighter = sharper edge", use_container_width=True)
            st.image(_to_pil_gray(edges), caption="Step 3: Canny edges — 1-pixel-thin, clean", use_container_width=True)

        st.info("**Interpretation:** White lines = edges. Dense white = vehicle boundary. Noise-free road texture is suppressed.")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 3 — HSV SATURATION SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def _section_saturation(img_bgr: np.ndarray):
    with st.expander("🟡 Algorithm 3 — HSV Colour Space + Saturation Segmentation"):

        _header("🟡", 3, "HSV Saturation", "Separates colourful vehicles from grey roads")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**What it does**

Converts the image from BGR to **HSV** (Hue / Saturation / Value).
The Saturation channel measures *colour purity* — how much colour vs grey.

Vehicles (painted metal, glass) → high saturation.
Roads (asphalt, concrete) → low saturation.

**Why HSV over RGB thresholding?**

In RGB, a blue car looks completely different in shade vs sunlight — the numbers
change with brightness. In HSV, **saturation and brightness are separate channels**.
Thresholding just the Saturation channel detects colourful objects regardless of
how bright or dark the scene is.

| Channel | Captures |
|---|---|
| H (Hue) | Colour type (red, blue, green…) |
| **S (Saturation)** | Colour purity ← we use this |
| V (Value) | Brightness |
            """)
            _complexity("O(H×W)", "O(H×W)", "Per-pixel 3-channel transform — constant time per pixel")

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        _, sat_mask = cv2.threshold(s_ch, 40, 255, cv2.THRESH_BINARY)
        s_color = cv2.applyColorMap(s_ch, cv2.COLORMAP_VIRIDIS)

        with col_vis:
            st.image(_to_pil_bgr(s_color), caption="Saturation channel (blue=low, yellow=high)", use_container_width=True)
            st.image(_to_pil_gray(v_ch), caption="Value (Brightness) channel", use_container_width=True)
            st.image(_to_pil_gray(sat_mask), caption="Saturation mask (threshold > 40) — white = likely vehicles", use_container_width=True)

        st.info("White pixels = high-saturation areas = vehicle bodies, road markings. Low-saturation grey roads are black (filtered out).")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 4 — TOP-HAT / BLACK-HAT
# ══════════════════════════════════════════════════════════════════════════════

def _section_tophat(img_bgr: np.ndarray):
    with st.expander("🟠 Algorithm 4 — Morphological Top-hat & Black-hat Transform"):

        _header("🟠", 4, "Top-hat / Black-hat", "Highlights vehicles smaller than the structuring element")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**What it does**

Uses a morphological structuring element (e.g. 15×15px ellipse) as a "probe":

- **Top-hat** = Original − Morphological Opening
  → reveals *bright* objects smaller than the probe (white cars on dark roads)
- **Black-hat** = Morphological Closing − Original
  → reveals *dark* objects smaller than the probe (dark cars on bright roads)

Running both covers all vehicle/road colour combinations.

**Why morphological transforms for aerial?**

At high altitude, vehicles are 5–30px wide. Simple blur/threshold destroys them.
Top-hat/Black-hat act as a **spatial frequency filter**: they isolate objects whose
size matches the probe — exactly what aerial vehicles look like.

**Why better than plain threshold?**

A global threshold needs to know if vehicles are lighter or darker than roads — which
changes with location, time, and altitude. Morphological transforms are self-adaptive:
they compare each region to its local neighbourhood.
            """)
            _complexity("O(H×W×k²)", "O(H×W)", "k = kernel size (15px); cheaper than it looks — runs in O(H×W) with sliding window tricks")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        tophat = cv2.normalize(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k15), None, 0, 255, cv2.NORM_MINMAX)
        blackhat = cv2.normalize(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k15), None, 0, 255, cv2.NORM_MINMAX)
        combined = cv2.addWeighted(tophat, 0.5, blackhat, 0.5, 0)

        with col_vis:
            st.image(_to_pil_gray(tophat.astype(np.uint8)),
                     caption="Top-hat: bright vehicles on dark roads", use_container_width=True)
            st.image(_to_pil_gray(blackhat.astype(np.uint8)),
                     caption="Black-hat: dark vehicles on bright roads", use_container_width=True)
            st.image(_to_pil_gray(combined.astype(np.uint8)),
                     caption="Combined (50/50) — catches all vehicle colours", use_container_width=True)

        st.success("**Running both** top-hat and black-hat ensures vehicles are found regardless of whether they appear lighter or darker than the surrounding road.")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 5 — CLAHE + ADAPTIVE THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════

def _section_adaptive_thresh(img_bgr: np.ndarray):
    with st.expander("🟤 Algorithm 5 — CLAHE + Adaptive Local Thresholding"):

        _header("🟤", 5, "CLAHE + Adaptive Threshold", "Shadow-robust segmentation with local contrast enhancement")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**Two-stage pipeline**

**Stage 1 — CLAHE** (Contrast Limited Adaptive Histogram Equalisation)
- Divides the image into 8×8 tiles
- Equalises the histogram *locally* in each tile
- Clips gain to prevent noise amplification
- Result: uniform contrast everywhere, even in shadows

**Stage 2 — Adaptive Gaussian Threshold**
- Instead of one global threshold, computes a local threshold for each pixel
  as the weighted Gaussian mean of its 11×11 neighbourhood
- Pixel is "foreground" if it is significantly darker/brighter than its neighbours
- Completely immune to global brightness differences

**Why better than global threshold?**

An aerial image can have bright sunlit asphalt AND deep shadow in the same frame.
One global threshold (e.g. > 128) fails in both extremes simultaneously.
Adaptive threshold adjusts per-neighbourhood — every part of the image is
optimally segmented regardless of overall lighting.
            """)
            _complexity("O(H×W)", "O(H×W)", "Sliding Gaussian window is separable — efficient O(H×W) implementation")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        _, global_t = cv2.threshold(enhanced, 128, 255, cv2.THRESH_BINARY_INV)
        adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY_INV, 11, 2)
        cleaned = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        with col_vis:
            st.image(_to_pil_gray(gray), caption="Before CLAHE", use_container_width=True)
            st.image(_to_pil_gray(enhanced), caption="After CLAHE — local contrast equalised", use_container_width=True)
            st.image(_to_pil_gray(global_t),
                     caption="Global threshold (128) — shadow areas fail", use_container_width=True)
            st.image(_to_pil_gray(cleaned),
                     caption="Adaptive threshold — handles shadows correctly", use_container_width=True)

        st.success("**Key insight:** CLAHE fixes contrast; adaptive threshold fixes segmentation. Together they make the pipeline lighting-independent.")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 6 — NMS
# ══════════════════════════════════════════════════════════════════════════════

def _section_nms(img_bgr: np.ndarray):
    with st.expander("⚪ Algorithm 6 — Non-Maximum Suppression (NMS) + IoU"):

        _header("⚪", 6, "NMS + IoU", "Turns hundreds of raw boxes into one clean box per vehicle")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**The problem**

Each of the 5 OpenCV passes + YOLO anchors can fire multiple times on the same vehicle,
producing 10–50 overlapping boxes for a single car.

**IoU (Intersection over Union)**

Measures how much two boxes overlap:
```
IoU(A, B) = Area(A ∩ B) / Area(A ∪ B)
```
- IoU = 1.0 → identical boxes
- IoU = 0.0 → no overlap
- IoU > 0.45 → same vehicle (suppress the lower-confidence one)

**NMS algorithm (greedy)**
1. Sort all boxes by confidence score — O(n log n)
2. Take highest-confidence box → keep it
3. Remove all boxes with IoU > threshold with the kept box — O(n) per box
4. Repeat until no boxes remain — O(n²) worst case

**Why NMS is essential**

Without NMS: count says 47 vehicles, true count is 8.
With NMS: correct count, clean visualisation, no duplicates.
NMS is a *greedy* algorithm — not globally optimal, but O(n log n + n²)
is far better than an exact solver's exponential complexity.
            """)
            _complexity("O(n log n + n²)", "O(n)", "n = number of raw detections; in practice n < 200 so n² is fast")

        H, W = img_bgr.shape[:2]
        np.random.seed(99)
        # Generate three clusters of overlapping boxes
        clusters = [(W//5, H//4, 60, 40), (W//2, H//3, 55, 38), (3*W//4, H//2, 65, 45)]
        raw_boxes, raw_scores = [], []
        for cx, cy, bw, bh in clusters:
            for _ in range(9):
                jx, jy = np.random.randint(-22, 22), np.random.randint(-15, 15)
                sw, sh = np.random.randint(-8, 8), np.random.randint(-6, 6)
                x1 = max(0, cx + jx - (bw + sw) // 2)
                y1 = max(0, cy + jy - (bh + sh) // 2)
                raw_boxes.append([x1, y1, max(20, bw + sw), max(14, bh + sh)])
                raw_scores.append(float(np.random.uniform(0.45, 0.96)))

        vis_before = img_bgr.copy()
        for x, y, w, h in raw_boxes:
            cv2.rectangle(vis_before, (x, y), (x + w, y + h), (0, 60, 255), 1)
        cv2.putText(vis_before, f"{len(raw_boxes)} raw boxes", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 60, 255), 2)

        idxs = cv2.dnn.NMSBoxes(raw_boxes, raw_scores, 0.3, 0.45)
        vis_after = img_bgr.copy()
        n_kept = 0
        if len(idxs) > 0:
            for i in idxs.flatten():
                x, y, w, h = raw_boxes[i]
                cv2.rectangle(vis_after, (x, y), (x + w, y + h), (30, 220, 30), 2)
                n_kept += 1
        cv2.putText(vis_after, f"{n_kept} after NMS", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 220, 30), 2)

        with col_vis:
            st.image(_to_pil_bgr(vis_before),
                     caption=f"Before NMS: {len(raw_boxes)} overlapping boxes (red)", use_container_width=True)
            st.image(_to_pil_bgr(vis_after),
                     caption=f"After NMS: {n_kept} clean detections (green)", use_container_width=True)

        st.info(f"**NMS reduced {len(raw_boxes)} raw boxes → {n_kept} final boxes** — {len(raw_boxes) - n_kept} duplicates eliminated.")


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 7 — SAHI TILING
# ══════════════════════════════════════════════════════════════════════════════

def _section_sahi(img_bgr: np.ndarray):
    with st.expander("🔷 Algorithm 7 — SAHI Sliced Inference (Tiling Strategy)"):

        _header("🔷", 7, "SAHI Tiling", "Zooms in on tiny vehicles that YOLO's feature maps would miss")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**The problem with full-image YOLO on aerial images**

YOLO downsamples the input by 32× through its convolutional layers.
A 640×640 image becomes a 20×20 feature map.
One feature cell = 32×32px → a 6px vehicle becomes sub-pixel → completely invisible.

**SAHI solution: slice then detect**

1. Divide the image into overlapping tiles (e.g. 416×416px)
2. Run YOLO independently on each tile
3. Merge all results from all tiles with NMS

A 6px vehicle in the full image = ~30px in a tile → fully visible to YOLO.

**Why 20% overlap between tiles?**

A vehicle sitting on a tile boundary gets cut off and detected poorly from
both sides. 20% overlap ensures every vehicle appears fully inside at least
one tile. Duplicate detections from overlapping areas are removed by NMS.

**Adaptive tiling in ATIS-XAI:**
- Image < 1200px: single 800px tile (fast)
- Image > 1200px: dual 416+800px passes (thorough)
            """)
            _complexity("O(T × YOLO_cost)", "O(tile_W × tile_H)", "T = tile count; tiles run sequentially (or in parallel with threading)")

        H, W = img_bgr.shape[:2]
        tile_size = 416
        stride = int(tile_size * 0.8)
        COLORS = [(255, 80, 0), (0, 180, 255), (200, 0, 200), (0, 200, 80), (255, 200, 0), (100, 255, 200)]

        ys = list(range(0, max(1, H - tile_size + 1), stride))
        xs = list(range(0, max(1, W - tile_size + 1), stride))
        if not ys or ys[-1] + tile_size < H:
            ys.append(max(0, H - tile_size))
        if not xs or xs[-1] + tile_size < W:
            xs.append(max(0, W - tile_size))
        ys, xs = sorted(set(ys)), sorted(set(xs))

        vis = img_bgr.copy()
        tc = 0
        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                col = COLORS[tc % len(COLORS)]
                x2, y2 = min(x + tile_size, W), min(y + tile_size, H)
                cv2.rectangle(vis, (x, y), (x2, y2), col, 2)
                cv2.putText(vis, f"T{tc+1}", (x + 5, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                tc += 1

        with col_vis:
            st.image(_to_pil_bgr(img_bgr), caption="Original image", use_container_width=True)
            st.image(_to_pil_bgr(vis),
                     caption=f"Tile grid: {tc} tiles × {tile_size}px (20% overlap, each colour = one tile)",
                     use_container_width=True)

        st.code(
            f"Image: {W}×{H}px  |  Tile: {tile_size}px  |  Stride: {stride}px (80%)\n"
            f"Columns: {len(xs)}  |  Rows: {len(ys)}  |  Total tiles: {tc}\n"
            f"Each tile → 1 YOLO pass → results merged with NMS",
            language="text",
        )


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 8 — AERIALFUSION ALTITUDE ESTIMATION
# ══════════════════════════════════════════════════════════════════════════════

def _section_aerial_fusion(img_bgr: np.ndarray):
    with st.expander("🌍 Algorithm 8 — AerialFusion: Automatic Altitude Detection"):

        _header("🌍", 8, "AerialFusion", "Estimates camera altitude from blob sizes and selects the right YOLO model")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**The altitude problem**

- **Satellite (600m+)**: vehicles = 3–8px → need YOLOv8l-VisDrone (43.7M params, high accuracy)
- **High drone (200–400m)**: vehicles = 8–15px → YOLOv8m-VisDrone
- **Mid drone (50–200m)**: vehicles = 15–50px → YOLOv8s-VisDrone
- **Low drone (<50m)**: vehicles = 50–150px → YOLOv8n-VisDrone (fast, light)

Manual selection forces users to know their camera altitude — unrealistic in practice.

**AerialFusion algorithm**

1. Run MSER on the image to find all blob candidates
2. Compute bounding box area for each blob
3. Take the **30th-percentile area** (ignores large background regions, focuses on small objects)
4. Compute `median_side = sqrt(p30_area)` — typical vehicle pixel size
5. Classify tier:
   - ≤ 11px → `satellite` → YOLOv8l-VisDrone
   - ≤ 20px → `high_drone` → YOLOv8m-VisDrone
   - ≤ 38px → `mid_drone` → YOLOv8s-VisDrone
   - > 38px → `low_drone` → YOLOv8n-VisDrone
6. Run OpenCV 6-pass + selected VisDrone YOLO → fuse with NMS
            """)
            _complexity("O(n log n) MSER + O(1) tier lookup", "O(n) blobs",
                        "Full fusion: O(n log n) blobs + O(T×YOLO) tiling + O(k²) NMS")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mser = cv2.MSER_create(5, 10, 800, 0.25)
        regions, _ = mser.detectRegions(gray)

        areas = [cv2.boundingRect(pts)[2] * cv2.boundingRect(pts)[3] for pts in regions]
        vis = img_bgr.copy()
        tier_name, model, median_side = "unknown", "—", 0.0

        if areas:
            p30 = float(np.percentile(areas, 30))
            median_side = float(np.sqrt(p30))
            if median_side <= 11:
                tier_name, model = "satellite", "YOLOv8l-VisDrone (43.7M params)"
                tc = (60, 60, 255)
            elif median_side <= 20:
                tier_name, model = "high_drone", "YOLOv8m-VisDrone (25.9M params)"
                tc = (60, 165, 255)
            elif median_side <= 38:
                tier_name, model = "mid_drone", "YOLOv8s-VisDrone (11.2M params)"
                tc = (60, 210, 60)
            else:
                tier_name, model = "low_drone", "YOLOv8n-VisDrone (3.2M params)"
                tc = (255, 120, 60)

            for pts in regions:
                x, y, w, h = cv2.boundingRect(pts)
                if w * h <= p30 * 4:
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 240, 240), 1)

            cv2.putText(vis, f"Tier: {tier_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, tc, 2)
            cv2.putText(vis, f"Median blob side: {median_side:.1f}px", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 200), 1)
            cv2.putText(vis, f"Model: {model}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 230, 200), 1)

        with col_vis:
            st.image(_to_pil_bgr(img_bgr), caption="Original", use_container_width=True)
            st.image(_to_pil_bgr(vis),
                     caption="MSER vehicle-sized blobs (cyan) + altitude tier label",
                     use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Detected Tier", tier_name)
        col2.metric("Median Blob Side", f"{median_side:.1f}px")
        col3.metric("MSER Blobs", str(len(regions)))

        st.markdown("""
| Median blob (px) | Altitude tier | Auto-selected model | Reason |
|---|---|---|---|
| ≤ 11px | Satellite (600m+) | YOLOv8l-VisDrone | Tiny objects need maximum model capacity |
| ≤ 20px | High drone (200–400m) | YOLOv8m-VisDrone | Balanced accuracy/speed |
| ≤ 38px | Mid drone (50–200m) | YOLOv8s-VisDrone | Vehicles large enough for smaller model |
| > 38px | Low drone (<50m) | YOLOv8n-VisDrone | Large objects; speed matters more |
        """)


# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 9 — YOLO OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

def _section_yolo(img_bgr: np.ndarray):
    with st.expander("🤖 Algorithm 9 — YOLO Deep Learning Detector (VisDrone)"):

        _header("🤖", 9, "YOLOv8 / YOLOv9 (VisDrone-trained)", "Single-pass convolutional neural network with aerial-domain training")

        col_exp, col_vis = st.columns([1, 1])

        with col_exp:
            st.markdown("""
**What it does**

YOLO (You Only Look Once) passes the image through a deep CNN *once* and simultaneously
predicts bounding boxes and class labels for every region of the image.

**Architecture layers**

| Component | Role | Complexity |
|---|---|---|
| Backbone (CSPDarknet) | Extracts feature maps | O(H×W) per layer |
| Neck (FPN/PAN) | Fuses multi-scale features | O(H×W) |
| Head | Predicts boxes + class per grid cell | O(grid²) |

**Why single-pass is fast**

Traditional sliding window: run a classifier on *every pixel position* at every scale.
YOLO: one forward pass → predictions everywhere simultaneously.
For 640×640 input: YOLO ≈ 1 pass vs. ~400 classifier calls for sliding window.

**Why VisDrone training matters**

COCO dataset: 65% side-view cars photographed at ground level.
A COCO-trained model looking at top-down aerial cars sees unfamiliar shapes → misses 60–90%.

VisDrone-DET 2019: 10,209 drone images at 20–400m altitude.
ATIS-XAI uses `hf://mshamrai/yolov8X-visdrone` — the full n/s/m/l/x ladder.

**VisDrone class IDs used in ATIS-XAI:**
`[2=bicycle, 3=car, 4=van, 5=truck, 6=tricycle, 8=bus, 9=motor]`
Using COCO IDs (car=2) with VisDrone weights → zero detections!
            """)
            _complexity("O(1) passes", "O(params)", "Params range: 3.2M (YOLOv8n) → 68.2M (YOLOv8x)")

        # Draw a visual YOLO grid over the image
        H, W = img_bgr.shape[:2]
        grid_rows, grid_cols = 8, 8
        cell_h, cell_w = H // grid_rows, W // grid_cols
        vis = img_bgr.copy()
        overlay = vis.copy()

        # Draw grid
        for r in range(grid_rows + 1):
            cv2.line(overlay, (0, r * cell_h), (W, r * cell_h), (60, 120, 200), 1)
        for c in range(grid_cols + 1):
            cv2.line(overlay, (c * cell_w, 0), (c * cell_w, H), (60, 120, 200), 1)
        vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

        # Fake detections on a few cells
        fake_cells = [(2, 2), (5, 3), (1, 5), (6, 6), (3, 1)]
        for gc, gr in fake_cells:
            cx = gc * cell_w + cell_w // 2
            cy = gr * cell_h + cell_h // 2
            bw, bh = int(cell_w * 1.2), int(cell_h * 1.1)
            cv2.rectangle(vis, (cx - bw//2, cy - bh//2), (cx + bw//2, cy + bh//2), (30, 220, 30), 2)
            cv2.circle(vis, (cx, cy), 3, (0, 230, 255), -1)
            cv2.putText(vis, "car", (cx - bw//2 + 3, cy - bh//2 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 220, 30), 1)

        cv2.putText(vis, f"YOLO {grid_rows}x{grid_cols} grid ({grid_rows*grid_cols} cells)",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1)

        with col_vis:
            st.image(_to_pil_bgr(vis),
                     caption=f"YOLO spatial grid: each cell predicts boxes + class probabilities.\nGreen = detections, cyan dots = cell centres.",
                     use_container_width=True)

        st.info("**In ATIS-XAI:** VisDrone YOLO runs after SAHI tiling. Results are fused with OpenCV 6-pass via NMS to combine deep learning precision with classical recall.")


# ══════════════════════════════════════════════════════════════════════════════
#  COMPLEXITY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def _complexity_table():
    st.markdown("---")
    st.markdown("## 📊 Algorithm Complexity Summary")
    st.markdown("""
| # | Algorithm | Time Complexity | Space | Parallelisable | Role |
|---|---|---|---|---|---|
| 1 | MSER | O(n log n) | O(n) | Partial | Blob candidate generation |
| 2 | Sobel + Canny | O(H×W) | O(H×W) | ✅ GPU | Edge-based detection |
| 3 | HSV Saturation | O(H×W) | O(H×W) | ✅ GPU | Colour-based segmentation |
| 4 | Top-hat / Black-hat | O(H×W×k²) | O(H×W) | ✅ | Small object highlighting |
| 5 | CLAHE + Adaptive Thresh | O(H×W) | O(H×W) | ✅ | Shadow-robust segmentation |
| 6 | NMS + IoU | O(n log n + n²) | O(n) | ❌ Sequential | Box deduplication |
| 7 | SAHI Tiling | O(T × YOLO) | O(tile) | ✅ Parallel tiles | Tiny object zoom-in |
| 8 | AerialFusion Altitude Est. | O(n log n) | O(n) | Partial | Auto model selection |
| 9 | YOLO CNN Forward Pass | O(1) network pass | O(params) | ✅ GPU-critical | Primary DL detector |

*n = pixel count, H×W = image dimensions, k = morphological kernel size, T = tile count*
    """)


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE FLOWCHART
# ══════════════════════════════════════════════════════════════════════════════

def _pipeline_overview():
    st.markdown("## 🗺️ Complete Detection Pipeline")
    st.code("""
INPUT IMAGE (any altitude, any size)
    │
    ├──► [8] MSER Altitude Estimator  O(n log n)  ──► tier: satellite / high_drone / mid_drone / low_drone
    │              │                                        │
    │              └─────────────────────────────────────────
    │                                                       ▼
    ├──► [1] MSER blob detection      O(n log n)  ──► candidate regions
    ├──► [2] Sobel + Canny edges      O(H×W)      ──► edge candidates
    ├──► [3] HSV saturation mask      O(H×W)      ──► colour candidates
    ├──► [4] Top-hat / Black-hat      O(H×W×k²)   ──► contrast candidates
    ├──► [5] CLAHE + Adaptive thresh  O(H×W)      ──► shadow-robust candidates
    │
    ├──► [7] SAHI tiling              O(T)        ──► tiles for YOLO
    │              │
    │              ▼
    └──► [9] VisDrone YOLO (tier-selected model)  ──► deep learning detections
                   │
    ┌──────────────┴────────────────────────────────┐
    │         ALL DETECTIONS COMBINED               │
    └──────────────────────────────────────────────┘
                   │
    ──► [6] NMS (IoU > 0.45 suppression)  O(n log n + n²)
                   │
              FINAL OUTPUT ──► Streamlit UI (count, boxes, confidence)
    """, language="text")

    st.caption(
        "Classical CV (1–5) provides **recall** — catches edge cases under unusual lighting. "
        "VisDrone YOLO (9) provides **precision** — semantic understanding of vehicle shapes. "
        "NMS (6) merges both worlds cleanly."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def render_algo_walkthrough():
    st.markdown("## 🔬 Algorithm Walkthrough")
    st.markdown(
        "Every algorithm used in ATIS-XAI — explained step by step with live visual outputs "
        "on your uploaded image, complexity analysis, and clear reasoning for why each algorithm "
        "was chosen over simpler alternatives.",
        unsafe_allow_html=False,
    )

    uploaded = st.file_uploader(
        "Upload an aerial image to see live algorithm outputs",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        key="tab7_algo_walkthrough_upload",
    )

    if uploaded is None:
        st.info(
            "👆 Upload any aerial image above — satellite, drone, or traffic camera — "
            "to see each algorithm's intermediate results on your image."
        )
        _complexity_table()
        _pipeline_overview()
        return

    img_bgr, img_pil = _load(uploaded)
    H, W = img_bgr.shape[:2]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Width", f"{W} px")
    c2.metric("Height", f"{H} px")
    c3.metric("Megapixels", f"{W * H / 1e6:.2f}")
    c4.metric("Colour Space", "BGR → various")

    st.image(img_pil, caption="Uploaded image — all algorithm outputs below use this image", use_container_width=True)
    st.divider()

    _section_mser(img_bgr)
    _section_gradient(img_bgr)
    _section_saturation(img_bgr)
    _section_tophat(img_bgr)
    _section_adaptive_thresh(img_bgr)
    _section_nms(img_bgr)
    _section_sahi(img_bgr)
    _section_aerial_fusion(img_bgr)
    _section_yolo(img_bgr)

    st.divider()
    _complexity_table()
    _pipeline_overview()
