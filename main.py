from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib

app = FastAPI(
    title="Iris ML Prediction API",
    description="Machine Learning Model Deployment",
    version="1.0",
)

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "model.pkl")


class FlowerData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Iris Species Predictor</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 440px;
                margin: 48px auto;
                padding: 0 16px;
                color: #111827;
            }
            h2 {
                margin-bottom: 16px;
            }
            label {
                display: block;
                font-size: 0.9rem;
                margin-top: 10px;
            }
            input {
                width: 100%;
                padding: 8px 10px;
                margin-top: 4px;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                box-sizing: border-box;
            }
            button {
                width: 100%;
                padding: 10px;
                margin-top: 16px;
                background: #2563eb;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                font-size: 1rem;
                cursor: pointer;
            }
            button:hover {
                background: #1d4ed8;
            }
            #result {
                margin-top: 18px;
                padding: 12px;
                border-radius: 6px;
                background: #f3f4f6;
                font-weight: bold;
                min-height: 20px;
            }
        </style>
    </head>
    <body>
        <h2>Iris Species Predictor</h2>
        <form id="predictForm">
            <label for="sepal_length">Sepal Length (cm)</label>
            <input type="number" step="any" id="sepal_length" name="sepal_length" value="5.1" required>

            <label for="sepal_width">Sepal Width (cm)</label>
            <input type="number" step="any" id="sepal_width" name="sepal_width" value="3.5" required>

            <label for="petal_length">Petal Length (cm)</label>
            <input type="number" step="any" id="petal_length" name="petal_length" value="1.4" required>

            <label for="petal_width">Petal Width (cm)</label>
            <input type="number" step="any" id="petal_width" name="petal_width" value="0.2" required>

            <button type="submit">Predict</button>
        </form>
        <div id="result">Enter values and click Predict.</div>

        <script>
            const form = document.getElementById("predictForm");
            const resultEl = document.getElementById("result");

            form.addEventListener("submit", async (e) => {
                e.preventDefault();
                resultEl.textContent = "Predicting...";

                const payload = {
                    sepal_length: parseFloat(document.getElementById("sepal_length").value),
                    sepal_width: parseFloat(document.getElementById("sepal_width").value),
                    petal_length: parseFloat(document.getElementById("petal_length").value),
                    petal_width: parseFloat(document.getElementById("petal_width").value)
                };

                try {
                    const res = await fetch("/predict", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    });
                    if (!res.ok) {
                        throw new Error("Request failed with status " + res.status);
                    }
                    const data = await res.json();
                    resultEl.textContent = "Prediction: " + data.prediction;
                } catch (err) {
                    resultEl.textContent = "Error: " + err.message;
                }
            });
        </script>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: FlowerData):
    input_data = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]]
    prediction = model.predict(input_data)
    return {"prediction": str(prediction[0])}
```[cite: 3]
