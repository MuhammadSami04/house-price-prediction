from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

# Get the directory of the current script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

model = None
scaler = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    print("✓ Loaded model and scaler successfully.")
except Exception as e:
    print(f"⚠️ Failed to load model or scaler: {e}")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")

    try:
        # Load model and scaler from the correct path
        model_path = os.path.join(BASE_DIR, "model.pkl")
        scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
        
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        
        # Collect data from form
        data = np.array([[
            float(request.form.get("MedInc")),
            float(request.form.get("HouseAge")),
            float(request.form.get("AveRooms")),
            float(request.form.get("AveBedrms")),
            float(request.form.get("Population")),
            float(request.form.get("AveOccup")),
            float(request.form.get("Latitude")),
            float(request.form.get("Longitude")),
        ]])
        
        # Scale and predict
        data_scaled = scaler.transform(data)
        prediction = model.predict(data_scaled)[0]
        
        # Format prediction in PKR (Pakistani Rupees)
        formatted_price = f"Rs. {prediction:,.0f}"
        
        return render_template("index.html", prediction=formatted_price)
    except FileNotFoundError as e:
        return render_template("index.html", prediction=f"❌ Error: Model files not found. Please train the model first.")
    except Exception as e:
        return render_template("index.html", prediction=f"❌ Error: {str(e)}")

if __name__ == "__main__":
    print("🚀 Pakistan House Price Predictor")
    print(f"📁 Working directory: {BASE_DIR}")
    print("🌐 Starting server at http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)