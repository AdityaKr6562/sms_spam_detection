from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def train_and_evaluate(X_train, X_test, y_train, y_test, model_type='lr'):
    """Train model and evaluate."""
    if model_type == 'lr':
        model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    elif model_type == 'svm':
        model = SVC(random_state=42, probability=True, class_weight='balanced')
    else:
        raise ValueError('model_type must be lr or svm')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {acc:.4f}')
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    os.makedirs('models', exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_type.upper()} Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('models/confusion_matrix.png')
    plt.close()
    
    return model, acc

def save_model(model, vectorizer, path='models/spam_classifier.joblib'):
    """Save model and vectorizer."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({'model': model, 'vectorizer': vectorizer}, path)
    print(f'Model saved to {path}')

import os

if __name__ == '__main__':
    pass
