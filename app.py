from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Forest Fire Prediction API", description="Predicts forest fire risk from environmental data")

model = joblib.load('model/forest_fire_model.joblib')

@app.get("/")
def root():
    return {"message": "Forest Fire Prediction API is running"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    return {"fire_risk": bool(prediction)}