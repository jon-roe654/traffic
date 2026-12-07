# ATIS-XAI — Aerial Traffic Intelligence System with Explainable AI

Vehicle detection, traffic forecasting and explainability for aerial / drone imagery, served through an interactive Streamlit app, a FastAPI backend, and a React front end.

## Features

- **Multi-engine vehicle detection**: YOLO (v8 / v9 / v11), Roboflow models and workflows, Gemini Vision, and classical CV fallbacks, plus multi-engine collaboration
- **Parameter advisor**: suggests confidence and size settings per image
- **Traffic forecasting**: BTTP model with baselines (`prediction/`)
- **Explainable AI**: Grad-CAM and SHAP (`xai/`)
- **Preprocessing & feature engineering**: illumination correction, augmentation, missing-value handling, spatial / temporal / statistical features
- **Research modules** (`innovations/`): neural ODE, TDA-GNN, causal discovery, spiking NN, Riemannian and information-theoretic methods, DA-MAML, SDE diffusion
- **Extras**: batch analysis, interactive map view, live weather and traffic data, algorithm walkthroughs, CSV / Excel export

## Project structure

```
app.py                  Streamlit app (main entry point)
api.py                  FastAPI backend
detection_engines.py    Detection engines
detect_aerial_vehicles.py
parameter_advisor.py
config/                 Dataset / model / training configs
detection/              Detection models (DCBAM, feature extractor)
prediction/             Forecasting models, training, evaluation
preprocessing/          Image and data preprocessing
feature_engineering/    Feature pipeline
xai/                    Grad-CAM, SHAP
visualization/          Dashboard and heatmaps
innovations/            Experimental research modules
demo/                   NumPy BTTP demo
hero/                   React + Vite + Tailwind front end
```

## Setup

```bash
git clone https://github.com/jon-roe654/traffic.git
cd traffic
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### API keys

Copy `.env.example` to `.env` and add your own keys. All of them are optional, and the related features are skipped if a key is missing.

| Variable | Used for |
|---|---|
| `ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID` | Roboflow detection |
| `ROBOFLOW_WORKSPACE`, `ROBOFLOW_WORKFLOW_ID`, `ROBOFLOW_WORKFLOW_CLASSES` | Roboflow workflow engine |
| `GEMINI_API_KEY` | Gemini Vision engine |
| `OPENWEATHER_API_KEY` | Weather tab |
| `TOMTOM_API_KEY` | Live traffic data |

### Model weights

YOLO weights (`*.pt`) are not stored in this repo. Ultralytics downloads them automatically on first use (for example, `yolov8n.pt` or `yolo11n.pt`).

## Run

```bash
# Streamlit app → http://localhost:8501
streamlit run app.py

# REST API
uvicorn api:app --reload

# Forecasting demo (NumPy only)
python run_demo_numpy.py

# Front end
cd hero
npm install
npm run dev
```

### Docker

```bash
docker compose up --build
```

## Tips

- **0 vehicles detected?** Lower *Min confidence* to about 0.15 in the sidebar, set *Vehicle size px* to 30 (or 0 for auto), or switch to a YOLO engine.
- `results/` and `runs/` are generated locally and are not tracked in the repo.
