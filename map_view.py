"""
map_view.py
===========
Folium map generation — no API key needed, uses OpenStreetMap tiles.
Creates interactive HTML maps with detection overlays.
"""

import folium
import numpy as np
from typing import Optional


# ── Colour palette (matches detection_engines.py) ─────────────────────────────
LABEL_COLORS_HEX = {
    "car":        "#50ff50",
    "van":        "#ffc800",
    "truck":      "#5050ff",
    "bus":        "#00c8c8",
    "motorcycle": "#ff64c8",
    "vehicle":    "#b4b4b4",
}


def make_detection_map(
    lat: float,
    lon: float,
    detections: list,
    img_width: int,
    img_height: int,
    img_lat_span: float = 0.002,   # degrees: ~220m at equator
    img_lon_span: float = 0.003,
    zoom_start: int = 18,
    weather: Optional[dict] = None,
) -> folium.Map:
    """
    Create a Folium map centred at (lat, lon) with vehicle detections overlaid.

    Parameters
    ----------
    lat, lon        : GPS centre of the aerial image
    detections      : list of {x1,y1,x2,y2,label,confidence} dicts
    img_width/height: pixel dimensions of the source image
    img_lat_span    : degrees of latitude the image covers (north-south)
    img_lon_span    : degrees of longitude the image covers (east-west)
    zoom_start      : initial Folium zoom level (17-19 for drone, 15-16 for satellite)
    weather         : optional dict from weather_service.get_weather_by_coords()
    """
    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Add satellite basemap option
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/"
              "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite",
        overlay=False,
        control=True,
    ).add_to(m)

    # Image footprint rectangle
    half_lat = img_lat_span / 2
    half_lon = img_lon_span / 2
    img_bounds = [
        [lat - half_lat, lon - half_lon],
        [lat + half_lat, lon + half_lon],
    ]
    folium.Rectangle(
        bounds=img_bounds,
        color="#0e8fcb",
        weight=2,
        fill=True,
        fill_color="#0e8fcb",
        fill_opacity=0.05,
        tooltip="Aerial image coverage",
    ).add_to(m)

    # Vehicle detection overlays
    det_group = folium.FeatureGroup(name=f"Vehicles ({len(detections)} detected)")
    for d in detections:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        label = d.get("label", "vehicle")
        conf  = d.get("confidence", 0.5)
        src   = d.get("source", "OpenCV")
        color = LABEL_COLORS_HEX.get(label, "#b4b4b4")

        # Convert pixel coords → lat/lon
        def px_to_ll(px, py):
            frac_x = px / img_width
            frac_y = py / img_height
            det_lon = (lon - half_lon) + frac_x * img_lon_span
            det_lat = (lat + half_lat) - frac_y * img_lat_span
            return det_lat, det_lon

        corners = [
            px_to_ll(x1, y1),
            px_to_ll(x2, y1),
            px_to_ll(x2, y2),
            px_to_ll(x1, y2),
            px_to_ll(x1, y1),
        ]
        folium.PolyLine(
            locations=corners,
            color=color,
            weight=2,
            opacity=0.85,
            tooltip=f"{label} ({conf:.0%}) — {src}",
        ).add_to(det_group)

        # Centre marker
        cy_lat, cy_lon = px_to_ll((x1+x2)/2, (y1+y2)/2)
        folium.CircleMarker(
            location=[cy_lat, cy_lon],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(
                f"<b>{label.title()}</b><br>"
                f"Confidence: {conf:.0%}<br>"
                f"Source: {src}<br>"
                f"Pixel: ({int(x1)},{int(y1)})→({int(x2)},{int(y2)})",
                max_width=200,
            ),
        ).add_to(det_group)

    det_group.add_to(m)

    # Weather overlay (if provided)
    if weather and not weather.get("error"):
        wg = folium.FeatureGroup(name="Weather")
        icon_html = (
            f"<div style='font-size:28px; line-height:1;'>{weather['icon']}</div>"
            f"<div style='font-size:11px; background:rgba(0,0,0,0.6); "
            f"color:white; padding:4px 6px; border-radius:4px;'>"
            f"{weather['temp_c']:.1f}°C<br>{weather['condition'].title()}<br>"
            f"💧{weather['humidity_pct']}%  💨{weather['wind_speed_ms']:.1f}m/s"
            f"</div>"
        )
        folium.Marker(
            location=[lat + half_lat * 1.5, lon + half_lon * 1.5],
            icon=folium.DivIcon(html=icon_html, icon_size=(120, 80)),
            popup=f"Detection quality: {weather['detection_impact']}",
        ).add_to(wg)
        wg.add_to(m)

    # Centre marker
    folium.Marker(
        location=[lat, lon],
        popup=f"Image centre<br>{lat:.5f}, {lon:.5f}",
        icon=folium.Icon(color="blue", icon="camera", prefix="fa"),
        tooltip="Image centre",
    ).add_to(m)

    # Count summary in top-right
    from collections import Counter
    label_counts = Counter(d.get("label", "vehicle") for d in detections)
    label_lines = "".join(
        "<span style='color:{}'>\u25a0</span> {}: {}<br>".format(
            LABEL_COLORS_HEX.get(k, "#fff"), k.title(), v
        )
        for k, v in sorted(label_counts.items())
    )
    summary_html = (
        "<div style='position:relative; background:rgba(13,27,62,0.88); "
        "color:white; padding:10px 14px; border-radius:8px; "
        "font-family:monospace; font-size:13px; min-width:140px;'>"
        f"<b>🚗 Detections: {len(detections)}</b><br>"
        + label_lines
        + "</div>"
    )
    m.get_root().html.add_child(folium.Element(
        f"<div style='position:fixed; top:80px; right:10px; z-index:9999;'>"
        f"{summary_html}</div>"
    ))

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def map_to_html(fmap: folium.Map) -> str:
    """Return map as HTML string for st.components.v1.html()."""
    return fmap._repr_html_()


def get_exif_gps(img_bytes: bytes) -> Optional[tuple]:
    """
    Extract GPS coordinates from image EXIF data.
    Supports JPEG, TIFF, PNG (with tEXt GPS), and DJI/Parrot drone images.
    Returns (lat, lon) as floats, or None if no GPS data found.

    Handles:
    • Standard EXIF GPSInfo tag (JPEG/TIFF) via PIL.getexif()
    • Legacy PIL._getexif() fallback
    • IFDRational values from newer PIL versions
    • DJI XMP GPS metadata embedded in JPEGs
    • piexif library fallback for edge-case encodings
    """
    import io
    from PIL import Image
    from PIL.ExifTags import TAGS, GPSTAGS

    def _to_deg(vals):
        """Convert (degrees, minutes, seconds) to decimal degrees."""
        try:
            d, m, s = vals
            # Handle IFDRational, Fraction, tuple (num, den), and plain float
            def _f(v):
                if hasattr(v, 'numerator'):
                    return float(v.numerator) / float(v.denominator) if v.denominator else 0.0
                if isinstance(v, tuple) and len(v) == 2:
                    return float(v[0]) / float(v[1]) if v[1] else 0.0
                return float(v)
            return _f(d) + _f(m) / 60.0 + _f(s) / 3600.0
        except Exception:
            return None

    def _parse_gps_dict(gps: dict):
        lat_vals = gps.get("GPSLatitude") or gps.get(2)
        lon_vals = gps.get("GPSLongitude") or gps.get(4)
        lat_ref  = str(gps.get("GPSLatitudeRef") or gps.get(1) or "N")
        lon_ref  = str(gps.get("GPSLongitudeRef") or gps.get(3) or "E")
        if lat_vals is None or lon_vals is None:
            return None
        lat = _to_deg(lat_vals)
        lon = _to_deg(lon_vals)
        if lat is None or lon is None:
            return None
        if lat_ref.strip().upper() == "S":
            lat = -lat
        if lon_ref.strip().upper() == "W":
            lon = -lon
        # Sanity check
        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return None
        if lat == 0.0 and lon == 0.0:
            return None
        return round(lat, 6), round(lon, 6)

    # ── Strategy 1: PIL.getexif() (modern PIL ≥ 7.0) ─────────────────────────
    try:
        img = Image.open(io.BytesIO(img_bytes))
        exif_data = img.getexif()
        if exif_data:
            # GPS IFD tag = 34853
            gps_ifd = exif_data.get_ifd(34853)
            if gps_ifd:
                gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
                result = _parse_gps_dict(gps)
                if result:
                    return result
    except Exception:
        pass

    # ── Strategy 2: Legacy PIL._getexif() ─────────────────────────────────────
    try:
        img = Image.open(io.BytesIO(img_bytes))
        exif_raw = img._getexif()  # type: ignore[attr-defined]
        if exif_raw:
            exif = {TAGS.get(k, k): v for k, v in exif_raw.items()}
            gps_info = exif.get("GPSInfo")
            if isinstance(gps_info, dict):
                gps = {GPSTAGS.get(k, k): v for k, v in gps_info.items()}
                result = _parse_gps_dict(gps)
                if result:
                    return result
    except Exception:
        pass

    # ── Strategy 3: piexif fallback ───────────────────────────────────────────
    try:
        import piexif
        exif_dict = piexif.load(img_bytes)
        gps_raw = exif_dict.get("GPS", {})
        if gps_raw:
            result = _parse_gps_dict(gps_raw)
            if result:
                return result
    except Exception:
        pass

    # ── Strategy 4: DJI XMP metadata scan (text search in raw bytes) ─────────
    try:
        # DJI drones embed GPS as: <drone-dji:GpsLatitude>28.123456</drone-dji:GpsLatitude>
        raw_text = img_bytes.decode("latin-1", errors="ignore")
        import re
        lat_m = re.search(r'GpsLatitude[^>]*>([+-]?\d+\.?\d*)<', raw_text, re.IGNORECASE)
        lon_m = re.search(r'GpsLongitude[^>]*>([+-]?\d+\.?\d*)<', raw_text, re.IGNORECASE)
        if lat_m and lon_m:
            lat, lon = float(lat_m.group(1)), float(lon_m.group(1))
            if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat != 0 or lon != 0):
                return round(lat, 6), round(lon, 6)
        # Also try standard XMP: <exif:GPSLatitude>28,7.41N</exif:GPSLatitude>
        lat_m2 = re.search(r'GPSLatitude[^>]*>([^<]+)<', raw_text, re.IGNORECASE)
        lon_m2 = re.search(r'GPSLongitude[^>]*>([^<]+)<', raw_text, re.IGNORECASE)
        if lat_m2 and lon_m2:
            def _dms_str_to_deg(s: str) -> Optional[float]:
                s = s.strip()
                # Format: "28,7.41N" or "28/1,7410000/1000000,0/1N"
                ref = s[-1].upper() if s and s[-1].upper() in "NSEW" else "N"
                s = s.rstrip("NSEWnsew").strip()
                parts = re.split(r'[,\s]+', s)
                try:
                    nums = []
                    for p in parts:
                        if '/' in p:
                            n, d = p.split('/')
                            nums.append(float(n) / float(d) if float(d) else 0.0)
                        else:
                            nums.append(float(p))
                    while len(nums) < 3:
                        nums.append(0.0)
                    val = nums[0] + nums[1] / 60.0 + nums[2] / 3600.0
                    return -val if ref in "SW" else val
                except Exception:
                    return None
            lat = _dms_str_to_deg(lat_m2.group(1))
            lon = _dms_str_to_deg(lon_m2.group(1))
            if lat is not None and lon is not None:
                if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat != 0 or lon != 0):
                    return round(lat, 6), round(lon, 6)
    except Exception:
        pass

    return None
