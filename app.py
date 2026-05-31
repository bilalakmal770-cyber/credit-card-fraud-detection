from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/best_fraud_model.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")

features = preprocessor["features"]
amount_scaler = preprocessor["amount_scaler"]
time_scaler = preprocessor["time_scaler"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict")
def predict_page():
    return render_template("predict.html")

@app.route("/performance")
def performance():
    return render_template("performance.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        row = {}

        for feature in features:
            row[feature] = float(data.get(feature, 0))

        input_df = pd.DataFrame([row])

        if "Amount" in input_df.columns:
            input_df["Amount"] = amount_scaler.transform(input_df[["Amount"]])

        if "Time" in input_df.columns:
            input_df["Time"] = time_scaler.transform(input_df[["Time"]])

        input_df = input_df[features]

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1]) * 100

        return jsonify({
            "success": True,
            "prediction": prediction,
            "result": "Fraudulent Transaction" if prediction == 1 else "Legitimate Transaction",
            "probability": round(probability, 2)
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(debug=True)