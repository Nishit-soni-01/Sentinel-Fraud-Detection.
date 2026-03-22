import joblib
import os
import numpy as np

def predict_transaction(data):
    # Load model from the models folder
    model_path = os.path.join('models', 'fraud_model.pkl')
    
    if not os.path.exists(model_path):
        return "❌ Error: Model file not found. Run train.py first."
    
    model = joblib.load(model_path)
    
    # Reshape data for a single prediction
    prediction = model.predict(data.reshape(1, -1))
    probability = model.predict_proba(data.reshape(1, -1))[0][1]
    
    result = "🚩 FRAUD DETECTED" if probability > 0.22 else "🟢 TRANSACTION CLEARED"
    return f"{result} (Risk Score: {probability:.2f})"

if __name__ == "__main__":
    # Simulate a new transaction (20 random features)
    new_data = np.random.rand(20)
    print(f"Testing Sentinel-AI Inference...")
    print(predict_transaction(new_data))