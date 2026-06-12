from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import numpy as np

app = FastAPI(
    title="Precision Agriculture Yield Predictor",
    description="Predicts crop yield based on environmental and agronomic inputs. "
                "Designed to integrate with John Deere Operations Center field data models.",
    version="1.0.0"
)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

class YieldInput(BaseModel):
    rainfall_mm: float = Field(..., ge=0, description="Annual rainfall in mm")
    soil_ph: float = Field(..., ge=4.0, le=9.0, description="Soil pH (4.0–9.0)")
    fertilizer_kg_ha: float = Field(..., ge=0, description="Fertilizer applied in kg/hectare")
    planting_density: float = Field(..., ge=1, description="Plants per square meter")

class YieldOutput(BaseModel):
    predicted_yield_kg_ha: float
    confidence_note: str

@app.get("/")
def root():
    return {"status": "online", "model": "LinearRegression v1.0"}

@app.post("/predict", response_model=YieldOutput)
def predict_yield(data: YieldInput):
    features = np.array([[
        data.rainfall_mm,
        data.soil_ph,
        data.fertilizer_kg_ha,
        data.planting_density
    ]])
    prediction = model.predict(features)[0]
    return YieldOutput(
        predicted_yield_kg_ha=round(float(prediction), 2),
        confidence_note="Linear regression on agronomic variables. Designed for integration with JD Operations Center field telemetry."
    )