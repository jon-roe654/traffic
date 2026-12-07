"""
Aerial Vehicle Detector  --  pure OpenCV, no ML, minimal CPU
=============================================================
Adaptive multi-pass detector that scales to any aerial image altitude/zoom.
~5-25 ms per 1 MP image.

Vehicle pixel size is auto-estimated from image dimensions (assumes a typical
drone / maps view covering ~200 m).  Override with ``vehicle_px`` when you know
the Ground Sample Distance.

Usage
-----
    from detect_aerial_vehicles import detect_vehicles

    boxes, labels, confs = detect_vehicles("image.jpg")              # auto
    boxes, labels, confs = detect_vehicles("image.jpg", vehicle_px=20)  # forced
    boxes, labels, confs, dbg = detect_vehicles("image.jpg", debug=True)
"""

import cv2
import numpy as np
from pathlib import Path

_REF_VPX = 40   # reference vehicle px for which defaults were tuned

DEFAULT_PARAMS = dict(
    vehicle_px        = None,   # None = auto-estimate from image size
    mser_delta        = 5,
    mser_max_var      = 0.25,
    grad_thresh       = 55,     # lowered: catches fainter vehicles
    sat_thresh        = 22,     # lowered: catches less-saturated vehicles
    min_aspect        = 0.25,   # wider: catches boxy top-down views
    max_aspect        = 4.0,    # wider: catches elongated trucks
    min_patch_std     = 5,      # lowered: allows uniform-color rooftops (white/silver satellite vehicles)
    min_fill_ratio    = 0.35,   # lowered: allows less-solid contours
    border_margin     = 2,
    nms_thresh        = 0.32,
    van_area_rel      = 1.8,
    truck_area_rel    = 3.0,
    # Lowered from 0.28 → 0.18 — the scoring function is conservative;
    # 0.28 was throwing away real vehicles in satellite/low-contrast images.
    min_vehicle_score = 0.18,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _estimate_vehicle_px(H, W):
    """
    Estimate vehicle size in pixels from image dimensions.
    High-res images (satellite, >2MP) → small vehicles (~10-20px).
    Medium (drone, ~1MP) → ~30px.
    Low-res / near-ground → ~50px.
    """
    diag = float(np.sqrt(H * H + W * W))
    pixels = H * W
    if pixels > 4_000_000:   # >4MP: likely satellite / high-alt
        return float(np.clip(diag * (12.0 / 1200.0), 7, 25))
    elif pixels > 1_000_000: # 1-4MP: medium drone
        return float(np.clip(diag * (22.0 / 1200.0), 15, 50))
    else:                    # <1MP: near-ground / resized
        return float(np.clip(diag * (40.0 / 1200.0), 20, 100))


def _scale_params(p, vpx):
    car_area = vpx * vpx * 0.55
    s = dict(p)
    s["_vpx"]           = vpx
    s["mser_min_area"]  = max(12,  int(car_area * 0.30))
    s["mser_max_area"]  = max(200, int(car_area * 4.5))   # tighter cap
    s["min_area"]       = max(12,  int(car_area * 0.30))
    s["max_area"]       = max(200, int(car_area * 4.5))
    s["close_w"]        = max(5,   int(vpx * 1.4))
    s["close_h"]        = max(3,   int(vpx * 0.75))
    s["van_area_thr"]   = car_area * s["van_area_rel"]
    s["truck_area_thr"] = car_area * s["truck_area_rel"]
    return s


def _nms(boxes, scores, thresh):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep  = []
    while order.size > 0:
        i = order[0]; keep.append(int(i))
        if order.size == 1: break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < thresh]
    return keep


def _classify(area, p):
    if area >= p["truck_area_thr"]: return "truck"
    if area >= p["van_area_thr"]:   return "van"
    return "car"


def _solidity(cnt):
    hull = cv2.convexHull(cnt)
    return cv2.contourArea(cnt) / (cv2.contourArea(hull) + 1e-6)


def _score_box(gray, mag, edge_hi, box, p):
    """
    Vehicle-likeness in [0,1] combining size, aspect, local contrast and edge
    density.  This is the returned *confidence*, so it is a real, comparable
    signal (unlike the old solidity placeholder) — letting the confidence
    slider actually suppress false positives.
    """
    x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    area = float(w * h)

    car_area = p["_vpx"] * p["_vpx"] * 0.55
    ratio = area / (car_area + 1e-6)
    # log-gaussian: peaks at expected car area, tolerant across ~0.3x-4x
    size_score = float(np.exp(-0.5 * (np.log(ratio + 1e-6) / 0.95) ** 2))

    asp = max(w, h) / float(min(w, h))          # >= 1.0
    if asp <= 3.2:
        aspect_score = float(np.clip(1.0 - 0.18 * abs(asp - 1.9), 0.45, 1.0))
    else:
        aspect_score = float(np.clip(1.0 - (asp - 3.2) * 0.3, 0.0, 0.45))

    patch = gray[y1:y2, x1:x2]
    std = float(patch.std()) if patch.size else 0.0
    contrast_score = float(np.clip(std / 42.0, 0.0, 1.0))

    epatch = edge_hi[y1:y2, x1:x2]
    edge_frac = float(np.mean(epatch)) if epatch.size else 0.0
    edge_score = float(np.clip(edge_frac / 0.22, 0.0, 1.0))

    score = (0.32 * size_score + 0.20 * aspect_score +
             0.28 * contrast_score + 0.20 * edge_score)
    return float(np.clip(score, 0.0, 1.0))


def _filter_contours(contours, W, H, p):
    mg = p["border_margin"]
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (p["min_area"] <= area <= p["max_area"]):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        asp = w / (h + 1e-6)
        if not (p["min_aspect"] <= asp <= p["max_aspect"]):
            continue
        if x <= mg or y <= mg or x + w >= W - mg or y + h >= H - mg:
            continue
        cnt_area = cv2.contourArea(cnt)
        if cnt_area / (w * h + 1e-6) < p.get("min_fill_ratio", 0.38):
            continue
        score = float(np.clip(_solidity(cnt), 0.50, 0.99))
        out.append([x, y, x + w, y + h, score])
    return out


# ── detection passes ──────────────────────────────────────────────────────────

def _pass_mser(gray, p):
    """Primary: MSER threshold-stable blob detector."""
    mser = cv2.MSER_create(
        p["mser_delta"], p["mser_min_area"], p["mser_max_area"], p["mser_max_var"]
    )
    _, bboxes = mser.detectRegions(gray)
    H, W = gray.shape
    mg = p["border_margin"]
    out = []
    for (x, y, w, h) in bboxes:
        area = w * h
        asp  = w / (h + 1e-6)
        if not (p["min_area"] <= area <= p["max_area"]): continue
        if not (p["min_aspect"] <= asp <= p["max_aspect"]): continue
        if x <= mg or y <= mg or x + w >= W - mg or y + h >= H - mg: continue
        score = float(np.clip(area / (p["max_area"] + 1e-6), 0.50, 0.95))
        out.append([x, y, x + w, y + h, score])
    return out


def _pass_gradient(gray, p):
    """Sobel edges -> morphological close -> contours."""
    vpx   = p["_vpx"]
    blur_k = max(3, int(vpx * 0.12) | 1)
    L  = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    sx = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(sx ** 2 + sy ** 2)
    nz = gm[gm > 0]
    auto = float(np.percentile(nz, 85)) if len(nz) > 0 else 50.0
    # Adaptive threshold: use image's own gradient scale, capped to avoid
    # being too aggressive on high-contrast scenes.
    # Old formula  max(grad_thresh, auto*0.6) was floored at 55 even on
    # satellite images where gradients are all < 30 — nothing got through.
    thresh = float(np.clip(auto * 0.55, 10.0, float(p["grad_thresh"])))
    edge = (gm > thresh).astype(np.uint8) * 255
    cw = max(3, p["close_w"]); ch = max(3, p["close_h"])
    kc = cv2.getStructuringElement(cv2.MORPH_RECT, (cw, ch))
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    filled = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kc)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ko)
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _filter_contours(cnts, gray.shape[1], gray.shape[0], p)


def _pass_saturation(img_bgr, p):
    """Coloured vehicles via HSV saturation (supplementary pass)."""
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] > p["sat_thresh"]).astype(np.uint8) * 255
    kc_sz = max(3, int(p["_vpx"] * 0.18) | 1)
    kc = cv2.getStructuringElement(cv2.MORPH_RECT, (kc_sz, kc_sz))
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _filter_contours(cnts, img_bgr.shape[1], img_bgr.shape[0], p)


def _pass_bright_dark(img_bgr, p):
    """Bright-white + very-dark vehicle bodies (fallback for low-saturation scenes)."""
    hsv    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bright = (hsv[:, :, 2] > 200).astype(np.uint8) * 255
    dark   = (hsv[:, :, 2] < 50).astype(np.uint8)  * 255
    mask   = cv2.bitwise_or(bright, dark)
    kc_sz  = max(3, int(p["_vpx"] * 0.15) | 1)
    kc = cv2.getStructuringElement(cv2.MORPH_RECT, (kc_sz, kc_sz))
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ko)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _filter_contours(cnts, img_bgr.shape[1], img_bgr.shape[0], p)


def _pass_tophat(gray_eq, p):
    """
    Morphological top-hat + black-hat  — matched filter for vehicle-sized blobs.

    top-hat  = image − erosion(image, kernel)
             → isolates BRIGHT compact objects on DARK background
               (white/silver cars on dark asphalt, concrete)
    black-hat = dilation(image, kernel) − image
             → isolates DARK compact objects on BRIGHT background
               (dark vehicles on light concrete, sand, snow)

    The elliptical structuring element is sized to match the expected vehicle so
    only blobs close to that size pass through — a true matched filter.
    This is the best single addition for satellite/high-alt drone detection where
    vehicles appear as small, locally-anomalous brightness blobs.
    """
    vpx = p["_vpx"]
    # Kernel slightly larger than one vehicle so the full car body fits inside
    kw = max(5, int(vpx * 1.7) | 1)
    kh = max(5, int(vpx * 1.1) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))

    results = []
    tophat   = cv2.morphologyEx(gray_eq, cv2.MORPH_TOPHAT,   kernel)
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)

    for morph in [tophat, blackhat]:
        mx = int(morph.max())
        if mx < 6:          # image is flat at this scale — nothing to find
            continue
        thr = max(6, int(mx * 0.09))   # 9% of peak: catches faint vehicles
        _, binary = cv2.threshold(morph, thr, 255, cv2.THRESH_BINARY)

        # Close small intra-vehicle gaps (e.g. windshield gap in a car body)
        cw = max(3, int(vpx * 0.80)); ch_k = max(3, int(vpx * 0.48))
        kc = cv2.getStructuringElement(cv2.MORPH_RECT, (cw, ch_k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kc)

        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results += _filter_contours(cnts, gray_eq.shape[1], gray_eq.shape[0], p)

    return results


def _pass_adaptive_local(gray_eq, p):
    """
    Adaptive Gaussian thresholding at two block sizes.

    Vehicles are almost always locally brighter or darker than their immediate
    surroundings.  Adaptive thresholding finds those local anomalies regardless
    of absolute pixel intensity — so it works at any lighting / exposure level.
    Two block sizes (tight and loose) cover vehicles at slightly different
    apparent sizes without a full multi-scale sweep.
    """
    vpx = p["_vpx"]
    results = []

    for block_mult in [2.5, 4.5]:
        block = max(11, int(vpx * block_mult) | 1)  # must be odd

        for offset in [-5, 5]:
            try:
                thresh = cv2.adaptiveThreshold(
                    gray_eq, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    block, offset,
                )
                cw = max(3, int(vpx * 0.70))
                ch_k = max(3, int(vpx * 0.42))
                kc = cv2.getStructuringElement(cv2.MORPH_RECT, (cw, ch_k))
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kc)
                cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                results += _filter_contours(cnts, gray_eq.shape[1], gray_eq.shape[0], p)
            except Exception:
                continue

    return results


# ── texture filter ────────────────────────────────────────────────────────────

def _texture_filter(boxes, labels, confs, gray, min_std):
    if min_std <= 0 or len(boxes) == 0:
        return boxes, labels, confs

    def _filter(std_thr):
        keep = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            patch = gray[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            if patch.size > 0 and float(patch.std()) >= std_thr:
                keep.append(i)
        return boxes[keep], [labels[i] for i in keep], confs[keep]

    filtered = _filter(min_std)
    # If too aggressive, relax slightly to recover real vehicles in uniform lighting
    if len(filtered[0]) < max(2, len(boxes) // 8) and min_std > 9:
        filtered = _filter(min_std * 0.72)
    return filtered


# ── public API ────────────────────────────────────────────────────────────────

def detect_vehicles(image_input, params=None, vehicle_px=None, debug=False):
    """
    Detect vehicles in any aerial / drone / satellite image.

    Parameters
    ----------
    image_input : str | Path | np.ndarray (BGR)
    params      : dict  -- override DEFAULT_PARAMS keys
    vehicle_px  : float | None
        Expected vehicle long-axis in pixels.  None = auto-estimate.
        Typical ranges:
            satellite hi-res  :  8-15
            drone high-alt    : 15-30
            drone medium-alt  : 30-50
            drone low-alt     : 50-100
            parking-lot cam   : 40-80
    debug       : bool  -- if True returns (boxes, labels, confs, dbg_img)
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    if vehicle_px is not None:
        p["vehicle_px"] = float(vehicle_px)

    # Load image
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise FileNotFoundError(f"Cannot open: {image_input}")
    else:
        img = image_input.copy()

    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Auto-scale all size-dependent parameters
    vpx = p["vehicle_px"] if p["vehicle_px"] is not None else _estimate_vehicle_px(H, W)
    p   = _scale_params(p, vpx)

    # CLAHE: normalise contrast (helps dim / over-exposed images)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # Gradient magnitude + a strong-edge mask, computed once and reused by the
    # per-box vehicle-likeness scorer below.
    _sx = cv2.Sobel(gray_eq.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    _sy = cv2.Sobel(gray_eq.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(_sx * _sx + _sy * _sy)
    _nz = mag[mag > 0]
    _edge_thr = float(np.percentile(_nz, 80)) if _nz.size else 0.0
    edge_hi = (mag > _edge_thr).astype(np.float32)

    # ── Pass 1: MSER (primary) ────────────────────────────────────────────────
    candidates = _pass_mser(gray_eq, p)

    # ── Pass 2: gradient-fill (catches strong-edge vehicles MSER misses) ──────
    candidates += _pass_gradient(gray_eq, p)

    # ── Pass 3: saturation (colourful vehicles) ───────────────────────────────
    candidates += _pass_saturation(img, p)

    # ── Pass 4: bright/dark (always — catches white/black vehicles MSER misses) ──
    candidates += _pass_bright_dark(img, p)

    # ── Pass 5: top-hat / black-hat matched filter (best for satellite/nadir) ──
    # Finds vehicle-sized brightness anomalies — works regardless of absolute
    # intensity, so it catches vehicles on ANY background (asphalt/concrete/sand).
    candidates += _pass_tophat(gray_eq, p)

    # ── Pass 6: adaptive local threshold (robust to uneven illumination) ──────
    candidates += _pass_adaptive_local(gray_eq, p)

    if not candidates:
        empty = np.zeros((0, 4), dtype=np.float32)
        if debug:
            return empty, [], np.zeros(0), _annotate(img.copy(), [], [], np.zeros(0), vpx)
        return empty, [], np.zeros(0)

    boxes_all  = np.array([[c[0], c[1], c[2], c[3]] for c in candidates], dtype=np.float32)
    scores_all = np.array([c[4] for c in candidates], dtype=np.float32)

    # NMS
    keep   = _nms(boxes_all, scores_all, p["nms_thresh"])
    boxes  = boxes_all[keep]

    # Re-score every surviving box with the vehicle-likeness model and drop the
    # ones that don't look like vehicles. This is where most false positives
    # (road markings, roof edges, tree clumps) get removed.
    if len(boxes) > 0:
        confs = np.array([_score_box(gray_eq, mag, edge_hi, b, p) for b in boxes],
                         dtype=np.float32)
        # Use value from params dict (DEFAULT_PARAMS default = 0.18)
        min_score = float(p.get("min_vehicle_score", 0.18))
        keep2 = np.where(confs >= min_score)[0]
        # Safety net: if scoring drops everything, keep the top candidates so
        # the user sees something rather than a blank result.
        # We return up to 12 boxes — the confidence values are honest so the
        # user can always tighten the slider to suppress low-confidence ones.
        if keep2.size == 0 and confs.size > 0:
            keep2 = confs.argsort()[::-1][:max(1, min(12, confs.size))]
        boxes = boxes[keep2]
        confs = confs[keep2]
    else:
        confs = np.zeros(0, dtype=np.float32)

    areas  = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else np.zeros(0)
    labels = [_classify(a, p) for a in areas]

    # Light texture backstop for any remaining flat patches.
    boxes, labels, confs = _texture_filter(boxes, labels, confs, gray, p["min_patch_std"])

    if debug:
        dbg = _annotate(img.copy(), boxes, labels, confs, vpx)
        return boxes, labels, confs, dbg

    return boxes, labels, confs


def _annotate(img, boxes, labels, confs, vpx):
    COL = {"car": (80, 255, 80), "van": (255, 200, 0), "truck": (80, 80, 255)}
    for box, lbl, conf in zip(boxes, labels, confs):
        x1, y1, x2, y2 = map(int, box)
        c = COL.get(lbl, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, f"{lbl} {conf:.2f}", (x1, max(y1 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, c, 1, cv2.LINE_AA)
    txt = f"{len(boxes)} vehicles  vpx={vpx:.0f}"
    cv2.rectangle(img, (4, 4), (len(txt) * 8 + 8, 24), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ── Multi-scale entry point ───────────────────────────────────────────────────

def detect_vehicles_multiscale(image_input, vehicle_px=None, min_score=0.18, debug=False):
    """
    Run detect_vehicles at multiple vehicle-pixel scales and merge via NMS.

    This is the preferred entry point for the app because it works at any
    altitude — satellite (vehicles ~8 px), medium drone (~30 px), near-ground
    (~60 px) — without needing the user to know their GSD.

    Parameters
    ----------
    image_input : str | Path | np.ndarray (BGR)
    vehicle_px  : float | None
        If given, skips multi-scale and uses a single fixed scale.
    min_score   : float
        Vehicle-likeness threshold passed to each single-scale run.
    debug       : bool
        If True, returns (boxes, labels, confs, debug_img) using the last
        scale's annotated image for inspection.
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise FileNotFoundError(f"Cannot open: {image_input}")
    else:
        img = np.asarray(image_input)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img = img.copy()

    p_override = {"min_vehicle_score": min_score}

    if vehicle_px is not None:
        # Single fixed scale — honour explicit caller choice
        return detect_vehicles(img, params=p_override, vehicle_px=float(vehicle_px), debug=debug)

    H, W = img.shape[:2]
    max_dim = max(H, W)

    # Scale ladder: covers satellite (≈8px vehicles) through near-ground (≈80px)
    # Wider spread gives better recall at the cost of a few extra NMS cycles.
    if max_dim >= 2000:
        scales = [7, 12, 20, 35, 55]
    elif max_dim >= 1000:
        scales = [10, 18, 30, 50]
    elif max_dim >= 500:
        scales = [15, 28, 50, 80]
    else:
        scales = [20, 40, 70]

    all_boxes:  list = []
    all_labels: list = []
    all_confs:  list = []
    last_debug = None

    for vpx in scales:
        try:
            result = detect_vehicles(img, params=p_override, vehicle_px=float(vpx),
                                     debug=debug)
            if debug:
                b, l, c, dbg_img = result
                last_debug = dbg_img
            else:
                b, l, c = result
            if len(b) > 0:
                all_boxes.extend(b.tolist())
                all_labels.extend(list(l))
                all_confs.extend(c.tolist())
        except Exception:
            continue

    empty = np.empty((0, 4), dtype=np.float32)
    empty_c = np.array([], dtype=np.float32)

    # ── Guaranteed-fallback: if ALL scales returned 0 boxes, retry with a very
    # permissive score threshold.  This ensures we always surface *something*
    # on any real image — the user can then raise confidence to filter.
    if not all_boxes:
        fallback_params = {"min_vehicle_score": 0.05, "min_patch_std": 0}
        for vpx in scales:
            try:
                result = detect_vehicles(img, params=fallback_params,
                                         vehicle_px=float(vpx), debug=False)
                b, l, c = result
                if len(b) > 0:
                    all_boxes.extend(b.tolist())
                    all_labels.extend(list(l))
                    all_confs.extend(c.tolist())
            except Exception:
                continue

    if not all_boxes:
        if debug:
            return empty, [], empty_c, last_debug
        return empty, [], empty_c

    boxes_arr = np.array(all_boxes, dtype=np.float32)
    confs_arr = np.array(all_confs, dtype=np.float32)
    keep = _nms(boxes_arr, confs_arr, thresh=0.28)  # tighter: avoids merging distinct vehicles

    if not keep:
        if debug:
            return empty, [], empty_c, last_debug
        return empty, [], empty_c

    fb = boxes_arr[keep]
    fl = [all_labels[i] for i in keep]
    fc = confs_arr[keep]

    # Sort descending by confidence
    order = fc.argsort()[::-1]
    fb, fl, fc = fb[order], [fl[i] for i in order], fc[order]

    if debug:
        return fb, fl, fc, last_debug
    return fb, fl, fc


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from collections import Counter
    path    = sys.argv[1] if len(sys.argv) > 1 else "results/figures/demo_input.png"
    vpx_arg = float(sys.argv[2]) if len(sys.argv) > 2 else None
    boxes, labels, confs, dbg = detect_vehicles(path, vehicle_px=vpx_arg, debug=True)
    print(f"\nDetected {len(boxes)} vehicles: {dict(Counter(labels))}")
    out = str(Path(path).stem) + "_detected.png"
    cv2.imwrite(out, dbg)
    print(f"Saved overlay -> {out}")
