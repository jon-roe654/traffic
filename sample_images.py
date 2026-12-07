"""
sample_images.py  —  ATIS-XAI
==============================
Generate synthetic aerial test images for engine validation.
No real data needed — images are procedurally generated to mimic
different altitude and scene types, making it easy to demo any engine
without requiring actual drone/satellite imagery.
"""
import cv2
import numpy as np
from typing import Tuple


# ── Colour palette ────────────────────────────────────────────────────────────
CAR_COLORS = [
    (50,  50,  50),   # dark grey
    (180, 180, 180),  # silver
    (30,  50, 160),   # blue
    (160, 30,  30),   # red
    (30, 140,  30),   # green
    (200, 160,  20),  # yellow/gold
    (255, 255, 255),  # white
    (80,  40,  10),   # brown
]

ROAD_COLOR   = (80, 82, 85)
ASPHALT_VAR  = 8
GRASS_COLOR  = (55, 110, 45)
ROOF_COLOR   = (140, 100, 65)
MARKING_COLOR = (220, 220, 220)


def _add_noise(img: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _draw_car_nadir(
    img: np.ndarray,
    cx: int, cy: int,
    w: int, h: int,
    color: Tuple[int, int, int],
    angle: float = 0.0,
) -> None:
    """Draw a top-down car silhouette (rectangle with rounded ends + windscreen lines)."""
    rng = np.random.default_rng(abs(cx + cy))
    # Main body
    rect_pts = np.array([
        [-w//2, -h//2], [w//2, -h//2],
        [w//2,  h//2],  [-w//2,  h//2],
    ], np.float32)
    theta = np.radians(angle)
    rot   = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta),  np.cos(theta)]], np.float32)
    rotated = (rot @ rect_pts.T).T + np.array([cx, cy], np.float32)
    cv2.fillPoly(img, [rotated.astype(np.int32)], color)

    # Windscreen sheen (slightly lighter stripe at one end)
    shine = tuple(min(255, c + 40) for c in color)
    ws_pts = np.array([
        [-w//2, -h//2], [w//2, -h//2],
        [w//2,  -h//4], [-w//2, -h//4],
    ], np.float32)
    ws_rot = (rot @ ws_pts.T).T + np.array([cx, cy], np.float32)
    cv2.fillPoly(img, [ws_rot.astype(np.int32)], shine)


def _draw_lane_markings(img: np.ndarray, y: int, w: int) -> None:
    """Draw dashed centre-line lane markings on a road strip."""
    dash, gap = 20, 15
    x = 0
    while x < w:
        cv2.line(img, (x, y), (min(x + dash, w - 1), y), MARKING_COLOR, 1)
        x += dash + gap


def make_satellite_scene(
    width: int = 512, height: int = 512,
    n_cars: int = 14,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate a satellite nadir view (~500 m AGL).
    Vehicles appear as tiny 8–14 px rectangles.
    Scene: urban block with road grid, cars, and building rooftops.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), GRASS_COLOR, np.uint8)

    # Road grid
    road_w = 30
    for x in [width // 4, width // 2, 3 * width // 4]:
        cv2.rectangle(img, (x - road_w // 2, 0), (x + road_w // 2, height), ROAD_COLOR, -1)
    for y in [height // 4, height // 2, 3 * height // 4]:
        cv2.rectangle(img, (0, y - road_w // 2), (width, y + road_w // 2), ROAD_COLOR, -1)

    # Building rooftops (grey rectangles between roads)
    for bx in [width // 8, 3 * width // 8, 5 * width // 8, 7 * width // 8]:
        for by in [height // 8, 3 * height // 8, 5 * height // 8, 7 * height // 8]:
            bw = rng.integers(28, 55)
            bh = rng.integers(28, 55)
            shade = int(rng.integers(100, 160))
            cv2.rectangle(img,
                (bx - bw // 2, by - bh // 2),
                (bx + bw // 2, by + bh // 2),
                (shade, shade - 10, shade - 20), -1)

    # Tiny cars on roads
    road_xs = [width // 4, width // 2, 3 * width // 4]
    road_ys = [height // 4, height // 2, 3 * height // 4]
    placed = 0
    attempts = 0
    while placed < n_cars and attempts < 300:
        attempts += 1
        if rng.random() < 0.6:
            rx = int(rng.choice(road_xs))
            ry = int(rng.integers(5, height - 5))
            car_w, car_h, angle = 6, 12, 90.0
        else:
            rx = int(rng.integers(5, width - 5))
            ry = int(rng.choice(road_ys))
            car_w, car_h, angle = 12, 6, 0.0
        color = CAR_COLORS[rng.integers(0, len(CAR_COLORS))]
        _draw_car_nadir(img, rx, ry, car_w, car_h, color, angle)
        placed += 1

    img = _add_noise(img, sigma=4)
    cv2.putText(img, "SATELLITE VIEW  ~500m AGL",
                (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)
    return img


def make_drone_scene(
    width: int = 640, height: int = 480,
    altitude: str = "high",  # "high" | "mid" | "low"
    n_cars: int = 12,
    seed: int = 7,
) -> np.ndarray:
    """
    Simulate a nadir drone view.
    altitude:
      high  (~300 m): vehicles ~18–24 px
      mid   (~100 m): vehicles ~28–40 px
      low   (~30 m):  vehicles ~45–65 px
    """
    rng   = np.random.default_rng(seed)
    scale = {"high": 1.0, "mid": 1.7, "low": 2.8}[altitude]
    img   = np.full((height, width, 3), (60, 115, 50), np.uint8)  # green ground

    # Horizontal road
    road_top = height // 2 - 30
    road_bot = height // 2 + 30
    cv2.rectangle(img, (0, road_top), (width, road_bot), ROAD_COLOR, -1)
    _draw_lane_markings(img, (road_top + road_bot) // 2, width)

    # Parking area on left side
    park_r = (5, 5, width // 3, road_top - 5)
    cv2.rectangle(img, (park_r[0], park_r[1]), (park_r[2], park_r[3]),
                  (75, 77, 80), -1)
    for px in range(park_r[0] + 10, park_r[2] - 10, 30):
        cv2.line(img, (px, park_r[1]), (px, park_r[3] - 1), MARKING_COLOR, 1)

    car_w = int(12 * scale); car_h = int(22 * scale)

    placed = 0
    for i in range(n_cars):
        if rng.random() < 0.4:
            # Car on road
            cx = int(rng.integers(car_h, width - car_h))
            lane_offset = rng.choice([-15, 15])
            cy = height // 2 + lane_offset
            angle = rng.uniform(-5, 5)
        elif rng.random() < 0.5:
            # Car in parking lot
            px_c = int(rng.integers(park_r[0] + car_w, park_r[2] - car_w))
            py_c = int(rng.integers(park_r[1] + car_h, park_r[3] - car_h))
            cx, cy, angle = px_c, py_c, 90.0
        else:
            cx = int(rng.integers(width // 2, width - car_h))
            cy = int(rng.integers(road_bot + car_h, height - car_h))
            angle = rng.uniform(0, 360)

        color = CAR_COLORS[rng.integers(0, len(CAR_COLORS))]
        _draw_car_nadir(img, cx, cy, car_w, car_h, color, angle)
        placed += 1

    img = _add_noise(img, sigma=3)
    label = {"high": "HIGH-ALT DRONE  ~300m", "mid": "MID-ALT DRONE  ~100m",
             "low": "LOW-ALT DRONE  ~30m"}[altitude]
    cv2.putText(img, label, (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.36, (200, 200, 200), 1)
    return img


def make_parking_scene(
    width: int = 640, height: int = 480,
    n_cars: int = 20,
    seed: int = 13,
) -> np.ndarray:
    """
    Simulate a parking-lot top-down view (~20–40 m AGL).
    Vehicles are ~45–60 px and clearly visible.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (82, 84, 87), np.uint8)  # asphalt

    # Parking lane markings
    for y in range(30, height - 30, 65):
        cv2.line(img, (0, y), (width, y), MARKING_COLOR, 1)
    for x in range(40, width - 40, 45):
        cv2.line(img, (x, 30), (x, height - 30), MARKING_COLOR, 1)

    car_w, car_h = 30, 55
    placed = 0
    for lane_y in range(55, height - 55, 65):
        for slot_x in range(60, width - 60, 45):
            if placed >= n_cars:
                break
            if rng.random() < 0.75:  # ~75% occupancy
                color = CAR_COLORS[rng.integers(0, len(CAR_COLORS))]
                jitter_x = int(rng.integers(-3, 4))
                jitter_y = int(rng.integers(-3, 4))
                angle = float(rng.integers(-3, 4))
                _draw_car_nadir(img, slot_x + jitter_x, lane_y + jitter_y,
                                car_w, car_h, color, angle)
                placed += 1

    img = _add_noise(img, sigma=4)
    cv2.putText(img, "PARKING LOT  ~30m AGL",
                (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)
    return img


def make_highway_scene(
    width: int = 640, height: int = 360,
    n_cars: int = 10,
    seed: int = 99,
) -> np.ndarray:
    """
    Simulate an oblique highway/motorway view (~50–80 m AGL).
    Cars visible from slight angle — best for COCO-trained YOLO.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), GRASS_COLOR, np.uint8)

    # Multi-lane highway (3 lanes)
    road_top = height // 4
    road_bot = 3 * height // 4
    cv2.rectangle(img, (0, road_top), (width, road_bot), ROAD_COLOR, -1)
    lane_h = (road_bot - road_top) // 3
    for i in range(1, 3):
        y = road_top + i * lane_h
        _draw_lane_markings(img, y, width)

    car_w, car_h = 22, 48

    for _ in range(n_cars):
        lane = rng.integers(0, 3)
        lane_y = road_top + lane * lane_h + lane_h // 2
        cx = int(rng.integers(car_h, width - car_h))
        cy = int(lane_y + rng.integers(-6, 7))
        color = CAR_COLORS[rng.integers(0, len(CAR_COLORS))]
        _draw_car_nadir(img, cx, cy, car_w, car_h, color, angle=rng.uniform(-3, 3))

    img = _add_noise(img, sigma=3)
    cv2.putText(img, "HIGHWAY  ~60m AGL (oblique)",
                (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)
    return img


# ── Scene catalogue for the UI ─────────────────────────────────────────────────
SAMPLE_SCENES = [
    {
        "name":   "🛰️ Satellite  (~500m AGL)",
        "key":    "satellite",
        "fn":     lambda: make_satellite_scene(512, 512, n_cars=14, seed=42),
        "engine_hint": "Roboflow or AerialFusion (VisDrone-L)",
        "conf_hint":   "0.12–0.18",
        "desc":   "Urban block seen from 500 m. Vehicles are 8–14 px blobs. "
                  "COCO-trained YOLO cannot see these — use Roboflow or VisDrone models.",
    },
    {
        "name":   "✈ High-Alt Drone  (~300m AGL)",
        "key":    "high_drone",
        "fn":     lambda: make_drone_scene(640, 480, altitude="high", n_cars=12, seed=7),
        "engine_hint": "AerialFusion or VisDrone-L",
        "conf_hint":   "0.15–0.20",
        "desc":   "Drone at 300 m. Vehicles are ~18–24 px. VisDrone models handle this well.",
    },
    {
        "name":   "🚁 Mid-Alt Drone  (~100m AGL)",
        "key":    "mid_drone",
        "fn":     lambda: make_drone_scene(640, 480, altitude="mid", n_cars=12, seed=17),
        "engine_hint": "AerialFusion or Smart Auto",
        "conf_hint":   "0.18–0.22",
        "desc":   "Drone at 100 m. Vehicles ~28–40 px. Most engines work here.",
    },
    {
        "name":   "🅿️ Parking Lot  (~30m AGL)",
        "key":    "parking",
        "fn":     lambda: make_parking_scene(640, 480, n_cars=20, seed=13),
        "engine_hint": "OpenCV or Roboflow",
        "conf_hint":   "0.20–0.25",
        "desc":   "Dense parking lot from 30 m. Cars ~45–60 px. OpenCV excels here.",
    },
    {
        "name":   "🛣️ Highway  (~60m, oblique)",
        "key":    "highway",
        "fn":     lambda: make_highway_scene(640, 360, n_cars=10, seed=99),
        "engine_hint": "YOLOv9e or YOLO11x (COCO models)",
        "conf_hint":   "0.22–0.30",
        "desc":   "Oblique highway. Car sides partially visible — COCO YOLO works here.",
    },
]
