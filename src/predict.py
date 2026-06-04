import sys
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def predict_sms(text, model_path='models/spam_classifier.joblib'):
    """Predict if SMS is spam."""
    if not os.path.exists(model_path):
        print('Model not found. Run python train.py first.')
        return
    
    data = joblib.load(model_path)
    model = data['model']
    vectorizer = data['vectorizer']
    
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0]
    
    label = 'Spam' if pred == 1 else 'Ham'
    print(f'Prediction: {label} (Spam prob: {prob[1]:.2%})')

if __name__ == '__main__':
    if len(sys.argv) > 1:
        predict_sms(' '.join(sys.argv[1:]))
    else:
        predict_sms("Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's")
