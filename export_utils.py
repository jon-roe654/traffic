"""
export_utils.py
===============
Export detection results to CSV, Excel, and annotated image.
"""

import io
import csv
import json
import numpy as np
import cv2
from datetime import datetime
from typing import Optional


def detections_to_csv(detections: list, image_name: str = "image") -> bytes:
    """Export detection list to CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=[
        "image", "index", "label", "confidence", "source",
        "x1", "y1", "x2", "y2", "width_px", "height_px", "area_px2"
    ])
    writer.writeheader()
    for i, d in enumerate(detections):
        writer.writerow({
            "image":      image_name,
            "index":      i + 1,
            "label":      d.get("label", "vehicle"),
            "confidence": f"{d.get('confidence', 0):.4f}",
            "source":     d.get("source", ""),
            "x1":         f"{d['x1']:.1f}",
            "y1":         f"{d['y1']:.1f}",
            "x2":         f"{d['x2']:.1f}",
            "y2":         f"{d['y2']:.1f}",
            "width_px":   f"{d['x2'] - d['x1']:.1f}",
            "height_px":  f"{d['y2'] - d['y1']:.1f}",
            "area_px2":   f"{(d['x2']-d['x1'])*(d['y2']-d['y1']):.0f}",
        })
    return buf.getvalue().encode()


def batch_results_to_csv(results: list) -> bytes:
    """
    Export batch analysis results — basic detection summary CSV.
    results: list of {filename, total, cars, vans, trucks, buses,
                       motorcycles, time_ms, engine}
    """
    buf = io.StringIO()
    fieldnames = ["filename", "total", "cars", "vans", "trucks",
                  "buses", "motorcycles", "processing_ms", "engine", "timestamp"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for r in results:
        writer.writerow({
            "filename":      r.get("filename", ""),
            "total":         r.get("total", 0),
            "cars":          r.get("cars", 0),
            "vans":          r.get("vans", 0),
            "trucks":        r.get("trucks", 0),
            "buses":         r.get("buses", 0),
            "motorcycles":   r.get("motorcycles", 0),
            "processing_ms": f"{r.get('time_ms', 0):.0f}",
            "engine":        r.get("engine", ""),
            "timestamp":     ts,
        })
    return buf.getvalue().encode()


def batch_to_forecast_csv(results: list, weather: Optional[dict] = None) -> bytes:
    """
    Export batch results as a traffic-forecast-compatible CSV.

    All columns required by the BTTP traffic forecast model:
      density          — normalised vehicle count (0–1 scale)
      timestamp        — ISO datetime (10-minute intervals)
      vehicle_count    — raw vehicle count from detection
      rain_mm          — precipitation (from weather if available, else 0)
      temp_c           — temperature °C (from weather, else 20)
      humidity         — relative humidity 0–1 (from weather, else 0.5)
      wind_ms          — wind speed m/s (from weather, else 0)
      hour_sin         — sin encoding of hour-of-day
      hour_cos         — cos encoding of hour-of-day
      dayofweek_sin    — sin encoding of weekday (0=Mon … 6=Sun)
      dayofweek_cos    — cos encoding of weekday
      incident_flag    — 1 if vehicle count is abnormally high (>2σ), else 0
      noise            — small Gaussian noise (model training regulariser)
      cars, vans, trucks, buses, motorcycles — vehicle-type breakdown

    density is computed as vehicle_count / max_vehicle_count (capped at 1.0).
    The max can be overridden with the MAX_VEHICLES constant below.
    """
    import math as _math

    MAX_VEHICLES = 150   # tweak if your scenes have more vehicles
    now = datetime.now()
    counts = [r.get("total", 0) for r in results]
    mean_c = float(np.mean(counts)) if counts else 0.0
    std_c  = float(np.std(counts))  if counts else 1.0

    # Weather defaults
    rain  = float(weather.get("rain_1h_mm", 0)) if weather else 0.0
    temp  = float(weather.get("temp_c", 20))     if weather else 20.0
    hum   = float(weather.get("humidity_pct", 50)) / 100 if weather else 0.5
    wind  = float(weather.get("wind_speed_ms", 0)) if weather else 0.0

    buf = io.StringIO()
    fieldnames = [
        "density", "timestamp", "vehicle_count",
        "rain_mm", "temp_c", "humidity", "wind_ms",
        "hour_sin", "hour_cos", "dayofweek_sin", "dayofweek_cos",
        "incident_flag", "noise",
        "cars", "vans", "trucks", "buses", "motorcycles",
        "filename", "engine",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    rng = np.random.default_rng(42)
    for i, r in enumerate(results):
        # Stagger timestamps at 10-minute intervals
        ts = now.replace(second=0, microsecond=0)
        ts = ts.replace(minute=(ts.minute // 10) * 10)
        from datetime import timedelta
        ts = ts + timedelta(minutes=10 * i)

        n      = r.get("total", 0)
        dn     = min(1.0, n / max(1, MAX_VEHICLES))
        h      = ts.hour
        dow    = ts.weekday()
        inc    = 1 if (std_c > 0 and n > mean_c + 2 * std_c) else 0
        noise  = float(rng.normal(0, 0.005))

        writer.writerow({
            "density":       f"{dn:.4f}",
            "timestamp":     ts.strftime("%Y-%m-%d %H:%M:%S"),
            "vehicle_count": n,
            "rain_mm":       f"{rain:.2f}",
            "temp_c":        f"{temp:.1f}",
            "humidity":      f"{hum:.3f}",
            "wind_ms":       f"{wind:.2f}",
            "hour_sin":      f"{_math.sin(2 * _math.pi * h / 24):.4f}",
            "hour_cos":      f"{_math.cos(2 * _math.pi * h / 24):.4f}",
            "dayofweek_sin": f"{_math.sin(2 * _math.pi * dow / 7):.4f}",
            "dayofweek_cos": f"{_math.cos(2 * _math.pi * dow / 7):.4f}",
            "incident_flag": inc,
            "noise":         f"{noise:.6f}",
            "cars":          r.get("cars", 0),
            "vans":          r.get("vans", 0),
            "trucks":        r.get("trucks", 0),
            "buses":         r.get("buses", 0),
            "motorcycles":   r.get("motorcycles", 0),
            "filename":      r.get("filename", ""),
            "engine":        r.get("engine", ""),
        })
    return buf.getvalue().encode()


def detections_to_excel(results: list, summary: dict) -> bytes:
    """
    Export batch results + per-image detections to Excel (.xlsx).
    results: batch result dicts (one row per image)
    summary: overall stats dict
    """
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        # Fallback: return CSV
        return batch_results_to_csv(results)

    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"

    # ── Header style helpers ───────────────────────────────────────────────────
    HDR_FILL  = PatternFill("solid", fgColor="0D1B3E")
    HDR_FONT  = Font(color="FFFFFF", bold=True)
    CTR_ALIGN = Alignment(horizontal="center")
    THIN = Side(style="thin", color="D0D8E8")
    BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

    def _hdr(ws, row, cols):
        for c, val in enumerate(cols, 1):
            cell = ws.cell(row=row, column=c, value=val)
            cell.fill = HDR_FILL
            cell.font = HDR_FONT
            cell.alignment = CTR_ALIGN
            cell.border = BOX

    def _row(ws, row, vals):
        for c, val in enumerate(vals, 1):
            cell = ws.cell(row=row, column=c, value=val)
            cell.alignment = CTR_ALIGN
            cell.border = BOX

    # ── Summary sheet ─────────────────────────────────────────────────────────
    ws_sum.append([])
    ws_sum["A1"] = "ATIS-XAI  — Batch Detection Summary"
    ws_sum["A1"].font = Font(bold=True, size=14, color="0D1B3E")
    ws_sum["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws_sum["A2"].font = Font(italic=True, color="888888")
    ws_sum.append([])

    sum_headers = ["Metric", "Value"]
    _hdr(ws_sum, 4, sum_headers)
    sum_data = [
        ("Total images processed", summary.get("total_images", len(results))),
        ("Total vehicles detected", summary.get("total_vehicles", sum(r.get("total",0) for r in results))),
        ("Average per image",       f"{summary.get('avg_per_image', 0):.1f}"),
        ("Detection engine",        summary.get("engine", "")),
        ("Processing time total",   f"{summary.get('total_time_ms', 0):.0f} ms"),
    ]
    for i, (k, v) in enumerate(sum_data, 5):
        _row(ws_sum, i, [k, v])
    ws_sum.column_dimensions["A"].width = 28
    ws_sum.column_dimensions["B"].width = 20

    # ── Per-image results sheet ────────────────────────────────────────────────
    ws_det = wb.create_sheet("Detections")
    headers = ["#", "Filename", "Total", "Cars", "Vans", "Trucks",
               "Buses", "Motorcycles", "Time (ms)", "Engine"]
    _hdr(ws_det, 1, headers)
    for i, r in enumerate(results, 2):
        _row(ws_det, i, [
            i - 1,
            r.get("filename", ""),
            r.get("total", 0),
            r.get("cars", 0),
            r.get("vans", 0),
            r.get("trucks", 0),
            r.get("buses", 0),
            r.get("motorcycles", 0),
            f"{r.get('time_ms', 0):.0f}",
            r.get("engine", ""),
        ])
    for col in range(1, len(headers) + 1):
        ws_det.column_dimensions[get_column_letter(col)].width = 14
    ws_det.column_dimensions["B"].width = 30

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def annotated_image_to_bytes(img_bgr: np.ndarray, fmt: str = "PNG") -> bytes:
    """Encode annotated BGR image to PNG/JPEG bytes for st.download_button."""
    ext = ".jpg" if fmt.upper() == "JPEG" else ".png"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise ValueError("Image encoding failed")
    return buf.tobytes()


def detections_to_json(detections: list, meta: dict) -> bytes:
    """Export detections as structured JSON."""
    payload = {
        "metadata":   meta,
        "count":      len(detections),
        "detections": [
            {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}
            for d in detections
        ],
    }
    return json.dumps(payload, indent=2).encode()
