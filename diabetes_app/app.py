from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import pickle
import numpy as np

# Load saved preprocessor & model
with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

# FastAPI app
app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
async def predict(data: dict):
    values = [[
        data["Pregnancies"], data["Glucose"], data["BloodPressure"],
        data["SkinThickness"], data["Insulin"], data["BMI"],
        data["DiabetesPedigreeFunction"], data["Age"]
    ]]
    values_scaled = preprocessor.transform(values)
    prediction = model.predict(values_scaled)[0]
    return {"prediction": int(prediction)}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
