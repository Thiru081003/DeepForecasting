# TimeSeries_Project — Stage 5: Deployment & Demo

## Files
- stage5_save_and_infer.py  : Save/Load + inference helpers
- app_fastapi.py            : FastAPI service exposing /predict
- app_streamlit.py          : Streamlit demo UI for manual testing
- Dockerfile                : Containerize the API
- requirements.txt          : Python dependencies

## Quick start (local)
1. Install deps:
   pip install -r requirements.txt
2. Start API:
   python app_fastapi.py
3. (Optional) Start demo UI:
   streamlit run app_streamlit.py

## Docker
docker build -t ts-attention-api .
docker run -p 8000:8000 ts-attention-api

## Monitoring & notes
- Expose /health and /version endpoints
- Log inference latency and prediction errors
- Save model with versioned filename and document hyperparameters for reproducibility
