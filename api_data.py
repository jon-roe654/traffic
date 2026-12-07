"""Static and demo data served by the ATIS-XAI FastAPI backend."""

from __future__ import annotations

PAGES = [
    {
        "id": "dashboard",
        "path": "/",
        "hash": "#/",
        "label": "Dashboard",
        "section": "Overview",
        "description": "Mission control — API status, stats, and quick navigation to every feature.",
        "api": None,
    },
    {
        "id": "detect",
        "path": "/detect",
        "hash": "#/detect",
        "label": "Detect",
        "section": "Detection",
        "description": "Single-image aerial vehicle detection with bounding boxes and confidence scores.",
        "api": "POST /api/detect",
    },
    {
        "id": "batch",
        "path": "/batch",
        "hash": "#/batch",
        "label": "Batch",
        "section": "Detection",
        "description": "Process up to 20 images with progress tracking and JSON export.",
        "api": "POST /api/batch",
    },
    {
        "id": "map",
        "path": "/map",
        "hash": "#/map",
        "label": "Map View",
        "section": "Spatial",
        "description": "Interactive geospatial clusters with density heatmap layers.",
        "api": "GET /api/map/clusters",
    },
    {
        "id": "forecast",
        "path": "/forecast",
        "hash": "#/forecast",
        "label": "Forecast",
        "section": "Temporal",
        "description": "24-hour and weekly traffic density forecasts with uncertainty bands.",
        "api": "GET /api/forecast",
    },
    {
        "id": "weather",
        "path": "/weather",
        "hash": "#/weather",
        "label": "Weather",
        "section": "Environmental",
        "description": "Weather impact on detection accuracy — live API or demo conditions.",
        "api": "GET /api/weather/impact",
    },
    {
        "id": "results",
        "path": "/results",
        "hash": "#/results",
        "label": "Results",
        "section": "Benchmarks",
        "description": "Side-by-side model comparison — mAP, precision, recall, F1, FPS.",
        "api": "GET /api/results/benchmarks",
    },
    {
        "id": "algorithms",
        "path": "/algorithms",
        "hash": "#/algorithms",
        "label": "Algorithms",
        "section": "Explainability",
        "description": "Step-by-step breakdown of the AerialFusion detection pipeline.",
        "api": "GET /api/algorithms",
    },
    {
        "id": "daa",
        "path": "/daa",
        "hash": "#/daa",
        "label": "DAA",
        "section": "Education",
        "description": "Interactive algorithm demos — Merge Sort, BFS, Dijkstra, Knapsack, N-Queens.",
        "api": "GET /api/daa",
    },
]

MAP_CLUSTERS = [
    {"id": 1, "x": 22, "y": 18, "count": 34, "label": "Zone A — Highway N1", "density": "High"},
    {"id": 2, "x": 55, "y": 35, "count": 18, "label": "Zone B — Ring Road", "density": "Medium"},
    {"id": 3, "x": 38, "y": 62, "count": 52, "label": "Zone C — City Centre", "density": "High"},
    {"id": 4, "x": 75, "y": 25, "count": 9, "label": "Zone D — Industrial", "density": "Low"},
    {"id": 5, "x": 65, "y": 72, "count": 27, "label": "Zone E — Suburbs", "density": "Medium"},
    {"id": 6, "x": 12, "y": 55, "count": 6, "label": "Zone F — Rural", "density": "Low"},
]

MAP_LAYERS = ["Satellite", "Road", "Heatmap", "Night"]

DAY_BASE = [4, 3, 3, 2, 3, 8, 22, 35, 40, 34, 28, 25, 26, 28, 32, 38, 42, 36, 24, 16, 10, 7, 5, 4]

FORECAST_METRICS = [
    {"label": "MAE", "value": "3.2", "unit": "veh/h", "note": "Mean Absolute Error"},
    {"label": "RMSE", "value": "4.7", "unit": "veh/h", "note": "Root Mean Sq. Error"},
    {"label": "R²", "value": "0.94", "unit": "", "note": "Coefficient of Det."},
    {"label": "MAPE", "value": "8.3", "unit": "%", "note": "Mean Abs. % Error"},
]

WEATHER_CONDITIONS = [
    {"label": "Clear Sky", "impact": 0, "desc": "Optimal lighting. All detection passes perform at peak accuracy.", "temp": "24°C", "vis": "10 km", "icon": "clear"},
    {"label": "Rain", "impact": -35, "desc": "Water droplets scatter light and blur vehicle edges. Confidence drops.", "temp": "16°C", "vis": "2 km", "icon": "rain"},
    {"label": "Fog / Haze", "impact": -42, "desc": "Dense aerosol absorption severely reduces contrast. MSER cues almost lost.", "temp": "12°C", "vis": "0.3 km", "icon": "fog"},
    {"label": "Snow", "impact": -40, "desc": "White ground camouflage blends with vehicles. False-negative rate rises.", "temp": "-3°C", "vis": "1 km", "icon": "snow"},
    {"label": "Overcast", "impact": -12, "desc": "Diffuse lighting removes strong shadows. Slight edge-detection reduction.", "temp": "18°C", "vis": "8 km", "icon": "overcast"},
    {"label": "Heat Shimmer", "impact": -18, "desc": "Thermal convection distorts pixel values. HOG features become unreliable.", "temp": "42°C", "vis": "6 km", "icon": "heat"},
]

WEATHER_SUMMARY = [
    {"label": "Best Accuracy", "value": "Clear Sky", "sub": "baseline"},
    {"label": "Worst Condition", "value": "Fog / Haze", "sub": "-42%"},
    {"label": "Avg Degradation", "value": "-24.5%", "sub": "across all"},
]

BENCHMARK_MODELS = [
    {"name": "OpenCV", "mAP": 0.52, "precision": 0.61, "recall": 0.49, "f1": 0.54, "fps": 28.3, "size": "—"},
    {"name": "YOLOv8n", "mAP": 0.64, "precision": 0.71, "recall": 0.62, "f1": 0.66, "fps": 42.1, "size": "3.2M"},
    {"name": "YOLOv8s", "mAP": 0.71, "precision": 0.77, "recall": 0.69, "f1": 0.73, "fps": 31.4, "size": "11M"},
    {"name": "YOLOv8m", "mAP": 0.76, "precision": 0.81, "recall": 0.74, "f1": 0.77, "fps": 19.8, "size": "26M"},
    {"name": "YOLOv8l", "mAP": 0.79, "precision": 0.84, "recall": 0.77, "f1": 0.80, "fps": 12.5, "size": "44M"},
    {"name": "AerialFusion", "mAP": 0.83, "precision": 0.87, "recall": 0.81, "f1": 0.84, "fps": 8.2, "size": "~79M"},
]

ALGORITHMS = [
    {
        "id": "mser",
        "badge": "Blob Detection",
        "time_complexity": "O(n log n)",
        "space_complexity": "O(n)",
        "title": "MSER — Maximally Stable Extremal Regions",
        "why": "Finds regions stable across intensity thresholds — perfect for aerial vehicles as small high-contrast blobs.",
        "steps": [
            "Sort all pixels by intensity",
            "Build union-find tree connecting neighbours",
            "Track component area as threshold sweeps",
            "Mark regions where dA/dΘ is minimal",
            "Filter by min/max area and max-variation",
        ],
    },
    {
        "id": "edge",
        "badge": "Gradient Analysis",
        "time_complexity": "O(n)",
        "space_complexity": "O(n)",
        "title": "Sobel + Canny — Edge Detection",
        "why": "Vehicles have sharp rectangular silhouettes. Sobel computes intensity gradients; Canny hysteresis produces thin edge chains.",
        "steps": [
            "Apply Gaussian blur (5×5) to suppress noise",
            "Convolve with Sobel kernel",
            "Compute gradient magnitude",
            "Non-maximum suppression",
            "Hysteresis thresholding",
        ],
    },
    {
        "id": "sat",
        "badge": "Colour Space",
        "time_complexity": "O(n)",
        "space_complexity": "O(n)",
        "title": "HSV Saturation Masking",
        "why": "Roads are grey/brown with near-zero saturation. Vehicles have higher chroma.",
        "steps": [
            "Convert BGR frame to HSV",
            "Extract the S channel",
            "Threshold: mask = S > 40",
            "Morphological closing",
            "Connected-component analysis",
        ],
    },
    {
        "id": "tophat",
        "badge": "Morphological",
        "time_complexity": "O(n·k²)",
        "space_complexity": "O(k²)",
        "title": "Top-Hat & Black-Hat Morphology",
        "why": "Top-hat highlights small bright objects on dark roads. Black-hat finds dark vehicles on bright surfaces.",
        "steps": [
            "Define structuring element (ellipse, 15×15)",
            "Top-hat: T = I − opening(I)",
            "Black-hat: BH = closing(I) − I",
            "Combine: result = T + BH",
            "Threshold and label components",
        ],
    },
    {
        "id": "nms",
        "badge": "Box Filtering",
        "time_complexity": "O(n²)",
        "space_complexity": "O(n)",
        "title": "Non-Maximum Suppression",
        "why": "All detectors produce overlapping boxes per vehicle. NMS keeps highest-confidence boxes.",
        "steps": [
            "Sort all boxes by confidence",
            "Pick top box; add to final detections",
            "Compute IoU of remaining boxes",
            "Discard boxes where IoU > 0.45",
            "Repeat until no boxes remain",
        ],
    },
    {
        "id": "sahi",
        "badge": "Tiling Strategy",
        "time_complexity": "O(n·tiles)",
        "space_complexity": "O(tile)",
        "title": "SAHI — Sliced Inference",
        "why": "SAHI tiles high-resolution images into overlapping crops, runs YOLO on each, merges via global NMS.",
        "steps": [
            "Divide image into overlapping tiles",
            "Run YOLO on every tile",
            "Offset boxes by tile origin",
            "Merge all tile detections",
            "Apply global NMS",
        ],
    },
]

DAA_ALGORITHMS = [
    {"id": "merge_sort", "title": "Merge Sort", "category": "Sorting", "complexity": "O(n log n)"},
    {"id": "bfs", "title": "Breadth-First Search", "category": "Graph", "complexity": "O(V + E)"},
    {"id": "dijkstra", "title": "Dijkstra's Algorithm", "category": "Graph", "complexity": "O((V+E) log V)"},
    {"id": "knapsack", "title": "0/1 Knapsack", "category": "Dynamic Programming", "complexity": "O(nW)"},
    {"id": "n_queens", "title": "N-Queens", "category": "Backtracking", "complexity": "O(n!)"},
]


def build_hourly_forecast():
    return [
        {
            "hour": f"{h:02d}:00",
            "actual": max(0, v),
            "predicted": max(0, v - 1 if h % 3 == 0 else v),
            "upper": v + 8,
            "lower": max(0, v - 6),
        }
        for h, v in enumerate(DAY_BASE)
    ]


def build_weekly_forecast():
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    vehicles = [280, 310, 295, 320, 360, 180, 120]
    forecast = [285, 305, 300, 315, 355, 190, 115]
    return [
        {"day": d, "vehicles": vehicles[i], "forecast": forecast[i]}
        for i, d in enumerate(days)
    ]
