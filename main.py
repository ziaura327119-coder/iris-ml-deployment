
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(
    title="Iris ML Prediction API",
    description="Machine Learning Model Deployment",
    version="1.0"
)

# Load trained model
model = joblib.load("model.pkl")


class FlowerData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {
        "message": "Machine Learning API is running!"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: FlowerData):

    input_data = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(input_data)

    return {
        "prediction": str(prediction[0])
    }
