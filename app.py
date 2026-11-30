import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the saved model artifact
artifact = joblib.load("online_shoppers_purchase_intention_pipeline.joblib")
pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
custom_threshold = artifact.get("threshold", 0.35)  # Default fallback

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Handle requests coming from either HTML forms or JSON API payloads
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()
        
        # Prepare input data mirroring feature_columns exactly
        input_data = {}
        for col in feature_columns:
            val = data.get(col)
            # Parse numeric types explicitly
            if col in ['Administrative', 'Informational', 'ProductRelated', 'OperatingSystems', 'Browser', 'Region', 'TrafficType']:
                input_data[col] = int(val) if val is not None else 0
            elif col in ['Administrative_Duration', 'Informational_Duration', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'SpecialDay']:
                input_data[col] = float(val) if val is not None else 0.0
            elif col == 'Weekend':
                input_data[col] = str(val).lower() == 'true'
            else:
                input_data[col] = val
        
        df_input = pd.DataFrame([input_data])
        
        # Generate predicted probability and determine classification class based on threshold
        probability = float(pipeline.predict_proba(df_input)[0, 1])
        prediction = 1 if probability >= custom_threshold else 0
        prediction_text = "Purchase likely" if prediction == 1 else "No purchase predicted"
        
        if request.is_json:
            return jsonify({
                "prediction": prediction,
                "probability": probability,
                "decision_threshold_used": custom_threshold
            })
        
        return render_template("index.html", 
                               prediction_text=prediction_text, 
                               probability=f"{probability:.1%}")
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/schema", methods=["GET"])
def schema():
    # Returns the required schema definitions for API validation
    return jsonify({
        "features": feature_columns,
        "target": "Revenue",
        "decision_threshold": custom_threshold
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
