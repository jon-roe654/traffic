"""
traffic_service.py
==================
Traffic data ingestion from:
  1. User-uploaded CSV  (primary)
  2. TomTom Flow API    (optional, free tier at developer.tomtom.com)
  3. Simulated baseline (always available, no API key)

Feeds the BTTP predictor in app.py.
"""

import numpy as np
import pandas as pd
import requests
from typing import Optional
import io


# ── CSV loader ─────────────────────────────────────────────────────────────────
EXPECTED_COLS = {
    "required": ["density"],     # 0-1 float, traffic congestion density
    "optional": ["timestamp", "vehicle_count", "speed_kmh",
                 "rain_mm", "temp_c", "incident", "weather_code"],
}


def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Load user-uploaded traffic CSV.
    Required: at least a 'density' column (float 0-1).
    Returns a cleaned DataFrame sorted by timestamp (if present).
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Cannot parse CSV: {e}")

    # Case-insensitive column normalisation
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Try to find density column by name or common aliases
    for alias in ["density", "congestion", "occupancy", "load", "flow_rate"]:
        if alias in df.columns:
            if alias != "density":
                df = df.rename(columns={alias: "density"})
            break
    else:
        # If no density column, try to compute it from vehicle_count
        if "vehicle_count" in df.columns:
            max_v = df["vehicle_count"].max() or 1
            df["density"] = (df["vehicle_count"] / max_v).clip(0, 1)
        else:
            raise ValueError(
                "CSV must contain a 'density' column (0–1 float) or 'vehicle_count'."
            )

    df["density"] = pd.to_numeric(df["density"], errors="coerce").clip(0, 1)
    df = df.dropna(subset=["density"])

    # Sort by timestamp if present
    for ts_col in ["timestamp", "time", "datetime", "date_time"]:
        if ts_col in df.columns:
            try:
                df[ts_col] = pd.to_datetime(df[ts_col])
                df = df.sort_values(ts_col).reset_index(drop=True)
            except Exception:
                pass
            break

    return df


def df_to_feature_array(df: pd.DataFrame) -> np.ndarray:
    """
    Convert a traffic DataFrame to the 16-dim feature array expected by BTTP.
    Returns shape (N, 16).
    """
    N = len(df)
    density = df["density"].values

    # Optional columns (fall back to zeros)
    def _col(name, default=0.0):
        return df[name].values if name in df.columns else np.full(N, default)

    rain     = _col("rain_mm")
    temp     = (_col("temp_c", 20) - 20) / 30
    incident = _col("incident", 0)
    speed    = (_col("speed_kmh", 60) / 130).clip(0, 1)

    # Time index (0→1 over the dataset)
    t = np.linspace(0, 1, N)

    features = []
    for i in range(N):
        lag1 = density[max(0, i-1)]
        lag2 = density[max(0, i-2)]
        lag3 = density[max(0, i-3)]
        s24  = density[max(0, i-144)]   # 24h if 10-min resolution
        s48  = density[max(0, i-288)]
        # Aerial proxy: density itself as a normalised count estimate
        aerial1 = density[i]
        aerial2 = min(density[i] * 1.05, 1.0)
        # Weather features
        rain1  = float(rain[i]) / 10
        rain2  = rain1 * 0.9
        # Temporal encodings (sin/cos of daily + weekly cycle)
        daily  = t[i] * 2 * np.pi
        weekly = t[i] * 2 * np.pi / 7
        sin_d, cos_d = np.sin(daily), np.cos(daily)
        sin_w, cos_w = np.sin(weekly), np.cos(weekly)
        tod    = t[i]
        inc    = float(incident[i])
        noise  = float(np.random.randn() * 0.01)
        features.append([lag1, lag2, lag3, s24, s48,
                          aerial1, aerial2, rain1, rain2,
                          sin_d, cos_d, sin_w, cos_w,
                          tod, inc, noise])
    return np.array(features, dtype=np.float32)


# ── TomTom Traffic (optional) ─────────────────────────────────────────────────
def get_tomtom_flow(lat: float, lon: float, api_key: str, zoom: int = 10) -> Optional[dict]:
    """
    TomTom Traffic Flow API — free tier: 2,500 daily transactions.
    Get key at: https://developer.tomtom.com
    Returns normalised density 0-1 and raw speed data.
    """
    if not api_key:
        return None
    url = (
        f"https://api.tomtom.com/traffic/services/4/flowSegmentData/"
        f"relative0/{zoom}/json"
    )
    try:
        r = requests.get(
            url,
            params={"key": api_key, "point": f"{lat},{lon}"},
            timeout=8,
        )
        r.raise_for_status()
        data = r.json().get("flowSegmentData", {})
        current_speed = data.get("currentSpeed", 0)
        free_flow     = data.get("freeFlowSpeed", 1) or 1
        density = 1.0 - min(current_speed / free_flow, 1.0)
        return {
            "density":         round(float(density), 3),
            "current_speed":   current_speed,
            "free_flow_speed": free_flow,
            "confidence":      data.get("confidence", 0.5),
            "road_closure":    data.get("roadClosure", False),
            "source":          "TomTom",
        }
    except Exception as e:
        return {"error": str(e), "source": "TomTom"}


# ── Synthetic baseline (always available) ─────────────────────────────────────
def generate_synthetic_traffic(
    n_samples: int = 480,
    seed: int = 42,
    vehicle_count_override: Optional[float] = None,
) -> pd.DataFrame:
    """
    Generate a realistic 4-day synthetic traffic dataset (10-min resolution).
    Used when no real data is available.
    """
    rng = np.random.default_rng(seed)
    t   = np.linspace(0, 4 * 24, n_samples)  # hours

    # Base daily cycle: peaks at 8 AM and 5 PM
    base = (
        0.30 * np.sin(2 * np.pi * (t - 8)  / 24) +
        0.25 * np.sin(2 * np.pi * (t - 17) / 24) +
        0.10 * np.sin(4 * np.pi *  t        / 24)
    )
    base = (base - base.min()) / (base.max() - base.min())

    # Random incidents (3 per day)
    incident = np.zeros(n_samples)
    for _ in range(12):
        idx = rng.integers(20, n_samples - 20)
        incident[max(0, idx-3):idx+6] = 1

    # Rain events
    rain = np.zeros(n_samples)
    for _ in range(4):
        start = rng.integers(0, n_samples - 30)
        rain[start:start + rng.integers(10, 30)] = rng.uniform(2, 15)

    # Aerial vehicle count (correlated with density)
    if vehicle_count_override is not None:
        aerial = np.full(n_samples, vehicle_count_override / 100)
    else:
        aerial = base * 0.8 + rng.uniform(-0.05, 0.05, n_samples)

    density = np.clip(base + incident * 0.25 + rain / 80 + rng.normal(0, 0.03, n_samples), 0, 1)

    df = pd.DataFrame({
        "density":       density,
        "vehicle_count": (aerial * 80).clip(0, 80).astype(int),
        "rain_mm":       rain,
        "incident":      incident.astype(int),
        "temp_c":        20 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, n_samples),
    })
    return df


# ── Validation helpers ─────────────────────────────────────────────────────────
def validate_csv_schema(df: pd.DataFrame) -> dict:
    """Check CSV quality and return a report dict."""
    issues   = []
    warnings = []

    n = len(df)
    if n < 30:
        issues.append(f"Only {n} rows — need at least 30 for training.")
    elif n < 100:
        warnings.append(f"{n} rows is low; 300+ recommended for best accuracy.")

    d = df["density"]
    if d.isna().sum() > 0:
        issues.append(f"{d.isna().sum()} NaN values in density column.")
    if d.max() > 1.0 + 1e-6:
        warnings.append("Density values exceed 1.0 — will be clipped to [0, 1].")
    if d.min() < 0 - 1e-6:
        warnings.append("Negative density values found — will be clipped to 0.")

    # Check for suspiciously flat data
    if d.std() < 0.02:
        warnings.append("Density column has very low variance — data may be constant.")

    return {
        "rows":          n,
        "cols":          list(df.columns),
        "issues":        issues,
        "warnings":      warnings,
        "ok":            len(issues) == 0,
    }
