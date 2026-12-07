# ATIS-XAI — Install & Run in 3 Steps

## Step 1 — Install everything (copy-paste into terminal)

```bash
pip install streamlit plotly opencv-python-headless numpy pandas scikit-learn pillow requests folium python-dotenv openpyxl ultralytics google-generativeai streamlit-drawable-canvas reportlab
```

## Step 2 — Run the app

```bash
streamlit run app.py
```

App opens at **http://localhost:8501**

## Step 3 — Generate the PDF documentation

```bash
python generate_docs_pdf.py
```

PDF saved as `ATIS-XAI_Documentation.pdf` in this folder.

---

## What each tab does

| Tab | What to do |
|-----|-----------|
| 🔍 Detect Vehicles | Upload any aerial image → click "Detect Vehicles" |
| 📦 Batch Analysis | Upload multiple images → "Process All" → compare counts |
| 🗺️ Map View | Click "Generate Map" → see vehicles on interactive map |
| 📈 Traffic Forecast | Select "Synthetic demo data" → "Run Forecast" → chart appears |
| 🌤️ Weather | Type "Bangalore" → "Fetch Live Weather" |
| 📊 Model Results | All 3 sub-tabs show pre-computed IEEE results — no action needed |

## If you get 0 vehicles detected

1. Make sure YOLOv8 is installed: `pip install ultralytics`
2. In the sidebar, lower **Min confidence** to `0.15`
3. Set **Vehicle size px** to `30` (or `0` for auto)
4. Switch engine to **YOLOv8 — deep learning** in the sidebar radio buttons

## API Keys already in .env

| Key | Status |
|-----|--------|
| OpenWeather | ✅ Already set |
| Gemini Vision | ✅ Already set |
| Roboflow | ✅ Already set |
| TomTom Traffic | ✅ Already set |

## Deploying on Cursor

1. Open Cursor → File → Open Folder → select the `traffic/` folder
2. Press **Ctrl+`** to open terminal
3. Run the pip install command above
4. Run `streamlit run app.py`
5. Click "Open in Browser" when Cursor prompts

**If Cursor shows an error:** Press Ctrl+L, paste the error, type "fix this"
