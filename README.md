# Loan Prediction System

A machine learning-powered web application that predicts loan approval based on applicant information using a trained Logistic Regression model.

## Features

- **Real-time Prediction**: Get instant loan approval predictions
- **Modern UI**: Beautiful, responsive web interface
- **High Accuracy**: Trained model with 82.7% accuracy
- **Detailed Results**: Shows confidence scores and probability breakdowns
- **Easy Deployment**: Ready for Railway deployment

## Model Details

- **Algorithm**: Logistic Regression with optimized hyperparameters
- **Features**: 6 key financial and personal indicators
- **Accuracy**: 82.7% on test data
- **Best Parameters**: C=100, penalty='l1', solver='liblinear'

## Input Features

1. **Dependents**: Number of dependents (0-3)
2. **Education**: Graduate (1) or Not Graduate (0)
3. **Self Employed**: Yes (1) or No (0)
4. **Credit History**: Has credit history (1) or No credit history (0)
5. **Applicant Income**: Monthly income in ₹
6. **Co-applicant Income**: Co-applicant's monthly income in ₹

## API Endpoints

- `GET /` - Main application interface
- `POST /api/predict` - Make loan prediction
- `GET /api/health` - Health check

## Local Development

1. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:

   ```bash
   python app.py
   ```

3. **Access the Application**:
   Open http://localhost:5000 in your browser

## Railway Deployment

1. **Connect to Railway**:

   - Install Railway CLI: `npm install -g @railway/cli`
   - Login: `railway login`
   - Initialize: `railway init`

2. **Deploy**:

   ```bash
   railway up
   ```

3. **Environment Variables**:
   - Railway automatically sets the PORT environment variable
   - No additional configuration required

## Project Structure

```
├── app.py                 # Flask application
├── requirements.txt       # Python dependencies
├── Procfile              # Railway deployment config
├── railway.json          # Railway specific configuration
├── runtime.txt           # Python version specification
├── templates/
│   └── index.html        # Frontend interface
└── Loan-Predication/     # Original ML project
    ├── Loan_cleaned_data.csv
    ├── Model_Training.ipynb
    └── Loan_EDA.ipynb
```

## Technology Stack

- **Backend**: Flask, scikit-learn, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Deployment**: Railway, Gunicorn
- **ML**: Logistic Regression, StandardScaler

## Performance Metrics

- **Training Accuracy**: 82.5%
- **Test Accuracy**: 82.7%
- **Precision**: 89% (Class 0), 81% (Class 1)
- **Recall**: 50% (Class 0), 97% (Class 1)
- **F1-Score**: 64% (Class 0), 89% (Class 1)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.
