import pytest
import sys
sys.path.append('src')
import joblib
from data import get_vectors, load_and_preprocess
from model import train_and_evaluate

def test_accuracy():
    df = load_and_preprocess('data/spam.csv')
    X_train, X_test, y_train, y_test, _ = get_vectors(df)
    _, acc = train_and_evaluate(X_train, X_test, y_train, y_test, 'lr')
    assert acc > 0.90, f'Accuracy {acc} < 0.90'

def test_model_load():
    # Assumes model saved
    try:
        joblib.load('models/spam_classifier.joblib')
    except FileNotFoundError:
        pytest.skip('Model not trained yet')
