# 🌲 Forest Fire Prediction System

A production-ready machine learning system that predicts the likelihood of forest fires based on environmental and meteorological data.

## 🚀 Features
- Trained on dataset with temperature, humidity, rainfall, and wind speed.
- Random Forest model optimized for accuracy and speed.
- FastAPI-based REST API for real-time predictions.

## 🧠 Model Pipeline
1. Preprocessing and feature engineering
2. Model training using RandomForestClassifier
3. Model persistence with joblib
4. REST API deployment via FastAPI

## 🧩 API Usage
### Run locally
```bash
uvicorn app:app --reload
```

### Example API Call
POST `/predict`
```json
{
  "latitude": 7.1,
  "longitude": 5.2,
  "temperature_c": 32.5,
  "humidity_pct": 45,
  "wind_kph": 10,
  "rain_mm": 0.5,
  "pressure_hpa": 1012,
  "soil_moisture": 0.15,
  "fwi": 15.2,
  "days_since_rain": 7,
  "vegetation_index": 0.6
}
```

Response:
```json
{"fire_risk": true}
```

## 🧱 Folder Structure
```
forest_fire_project/
│
├── forest_fire_prediction.py
├── app.py
├── requirements.txt
├── README.md
└── model/
```

## 🏁 Deployment
- Dockerize using a simple Dockerfile.
- Host on AWS, GCP, or Azure.
- CI/CD setup using GitHub Actions.

## 👨‍💻 Author
DeeThePytor — 2025