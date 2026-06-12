# Precision Agriculture Yield Predictor

A FastAPI microservice that predicts crop yield (kg/hectare) from agronomic inputs
using linear regression. Designed to mirror the data model used in John Deere's
Operations Center field telemetry pipeline.

## Inputs
| Feature | Unit | Description |
|---|---|---|
| rainfall_mm | mm | Annual rainfall |
| soil_ph | 4.0–9.0 | Soil acidity |
| fertilizer_kg_ha | kg/ha | Fertilizer applied |
| planting_density | plants/m² | Crop density |

## Run locally
pip install -r requirements.txt
python train.py
uvicorn main:app --reload

## API
POST /predict → returns predicted_yield_kg_ha

## Design note
Built to mirror John Deere Operations Center's field data schema.
Next iteration: swap synthetic training data for USDA NASS crop statistics
and add a confidence interval via sklearn's prediction standard error.
