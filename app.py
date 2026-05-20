from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load trained model
model = joblib.load("model.pkl")

EXPECTED_COLUMNS = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "stops",
    "duration",
    "days_left"
]

# Serve frontend
@app.route("/")
def home():
    return send_file("index.html")

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        # Validate fields
        for col in EXPECTED_COLUMNS:
            if col not in data:
                return jsonify({
                    "error": f"Missing field: {col}"
                }), 400

        # Convert numeric fields
        data["duration"] = float(data["duration"])
        data["days_left"] = int(data["days_left"])

        # DataFrame
        df = pd.DataFrame([data])

        # Predict
        prediction = model.predict(df)[0]

        return jsonify({
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )