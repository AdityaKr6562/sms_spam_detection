# SMS Spam Detection ML Project

## Overview
A machine learning project to detect spam in SMS messages using scikit-learn. Achieves ~97% accuracy on UCI dataset.

## Setup
1. `cd sms_spam_detection`
2. `python -m venv env`
3. `env\\Scripts\\activate` (Windows)
4. `pip install -r requirements.txt`
5. Download data: `python src/data.py` (saves to data/spam.csv)
6. Train model: `python train.py`

## Usage
- Predict single SMS: `python src/predict.py "Your SMS here"`
- EDA: `jupyter notebook notebooks/01_eda_and_baseline.ipynb`
- Demo app: `streamlit run app.py`
- Tests: `pytest tests/`

## Model
- Preprocessing: TF-IDF + NLTK stopwords
- Classifier: Logistic Regression (baseline), SVM (advanced)
- Metrics: Accuracy, F1, Confusion Matrix
