import os
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# 1. Initialize the Flask app
app = Flask(__name__)
@app.route('/')
def home():
    return "CogniFlow Cybersecurity API is active and running! Send POST requests to /predict to analyze network traffic."
CORS(app)

# 2. Load the "Saved" AI files (Make sure these names match your .pkl files!)
# We do this OUTSIDE the function so it only loads once, making it fast.
try:
    model = joblib.load('cyber_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("AI Model and Scaler loaded successfully!")
except Exception as e:
    print(f"Error loading model files: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from Postman or Dashboard
        data = request.get_json()
        
        # Convert the list of 41 features into the right shape for the AI
        features = np.array(data['features']).reshape(1, -1)
        
        # Transform the data using the saved scaler
        features_scaled = scaler.transform(features)
        
        # Get the prediction (0 or 1)
        prediction = model.predict(features_scaled)
        
        # Convert to the True/False format you want for your report
        threat_status = bool(prediction[0] == 1)
        
        return jsonify({"Threat_Detected": threat_status})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# 3. Cloud-Specific Start Command
if __name__ == "__main__":
    # Google Cloud Run tells the app which port to use via an environment variable
    # If it can't find one, it defaults to 8080
    port = int(os.environ.get("PORT", 8080))
    app.run(debug=False, host="0.0.0.0", port=port)