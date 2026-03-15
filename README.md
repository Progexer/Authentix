# AI-Based Multi-Platform Social Media Fake & Impersonation Account Detection System

## Overview
An AI-powered web application that detects fake, bot, and impersonation accounts across Instagram, Facebook, and Twitter using machine learning and rule-based behavioral analysis.

## Features
- Multi-platform support: Instagram, Facebook, Twitter/X
- Separate ML models per platform (Random Forest / Gradient Boosting)
- Rule-based suspicion scoring with platform-specific formulas
- Trust score + classification (Real / Suspicious / Fake)
- Detailed reasons for each prediction
- Beautiful glassmorphism web UI

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the web app
cd web_app
python app.py

# 4. Open browser at http://localhost:5000
```

## Project Structure

```
fake_account_detector/
│
├── datasets/              # Platform-specific CSV datasets
├── models/                # Trained .pkl model files
├── src/
│   ├── preprocessing/     # Data cleaning & encoding
│   ├── feature_engineering/ # Platform-specific feature extraction
│   ├── training/          # Model training pipeline
│   └── prediction/        # Prediction & scoring logic
│
├── web_app/
│   ├── app.py             # Flask application
│   └── templates/         # HTML pages (login, signup, dashboard)
│
├── utils/                 # Helpers and sample data generator
├── requirements.txt
└── README.md
```

## Training Models

```python
# Place your CSV datasets in the datasets/ folder, then:
import pandas as pd
from src.preprocessing.preprocessor import preprocess_instagram
from src.training.trainer import train_model

df = pd.read_csv('datasets/instagram.csv')
df_clean = preprocess_instagram(df)
metrics = train_model('instagram', df_clean)
print(metrics)
```

## Score Interpretation

| Score Range | Classification |
|-------------|---------------|
| 0.0 – 0.3   | ✅ Real Account |
| 0.3 – 0.6   | ⚠️ Suspicious   |
| 0.6 – 1.0   | ❌ Fake Account |

## Technologies

- **Backend**: Python, Flask
- **ML**: Scikit-Learn (RandomForest, GradientBoosting, LogisticRegression)
- **Data**: Pandas, NumPy
- **Frontend**: HTML5, CSS3 (Glassmorphism), Vanilla JS
- **Model Storage**: Joblib
