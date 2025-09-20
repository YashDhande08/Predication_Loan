from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)
CORS(app)

# Global variables for model and scaler
model = None
scaler = None

def load_model():
    """Load the trained model and scaler"""
    global model, scaler
    
    # Load the cleaned data to retrain the model (since we don't have saved model files)
    try:
        df = pd.read_csv('Loan-Predication/Loan_cleaned_data.csv')
        
        # Prepare features and target
        X = df[['Dependents', 'Education', 'Self_Employed', 'Credit_History', 'ApplicantIncome', 'CoapplicantIncome']]
        y = df['Loan_Status']
        
        # Split the data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Train the model with best hyperparameters from your notebook
        model = LogisticRegression(C=100, penalty='l1', solver='liblinear', random_state=42)
        model.fit(X_train_scaled, y_train)
        
        print("Model loaded and trained successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

@app.route('/')
def home():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make loan prediction"""
    try:
        # Get data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['dependents', 'education', 'self_employed', 'credit_history', 'applicant_income', 'coapplicant_income']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Extract features
        features = np.array([[
            data['dependents'],
            data['education'],
            data['self_employed'],
            data['credit_history'],
            data['applicant_income'],
            data['coapplicant_income']
        ]])
        
        # Scale the features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Get confidence score
        confidence = max(prediction_proba) * 100
        
        # Return result
        result = {
            'prediction': int(prediction),
            'prediction_text': 'Approved' if prediction == 1 else 'Rejected',
            'confidence': round(confidence, 2),
            'probability_approved': round(prediction_proba[1] * 100, 2),
            'probability_rejected': round(prediction_proba[0] * 100, 2)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        print("Failed to load model. Exiting...")
