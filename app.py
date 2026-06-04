import streamlit as st
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# ✅ SAME CLEANING AS TRAINING (IMPORTANT)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join([
        word for word in text.split()
        if word not in stop_words and len(word) > 2
    ])
    return text


@st.cache_resource
def load_model():
    model_path = 'models/spam_classifier.joblib'
    if os.path.exists(model_path):
        data = joblib.load(model_path)
        return data['model'], data['vectorizer']
    return None, None


st.title('SMS Spam Detector')

sms_input = st.text_area('Enter SMS message:', height=200)

if st.button('Predict'):
    if sms_input:
        model, vectorizer = load_model()

        if model is None:
            st.error('Model not found. Run `python train.py` first!')
        else:
            # ✅ CLEAN BEFORE PREDICT
            text_clean = clean_text(sms_input)

            text_vec = vectorizer.transform([text_clean])

            pred = model.predict(text_vec)[0]
            prob = model.predict_proba(text_vec)[0]

            # ✅ Slightly bias toward spam (optional improvement)
            spam_prob = prob[1]
            if spam_prob > 0.4:
                pred = 1

            label = '🔴 Spam' if pred == 1 else '🟢 Ham'
            st.success(label)

            col1, col2 = st.columns(2)
            with col1:
                st.metric('Spam Probability', f'{prob[1]:.1%}')
            with col2:
                st.metric('Ham Probability', f'{prob[0]:.1%}')

    else:
        st.warning('Please enter a message.')

st.info('💡 Train the model first with `python train.py`')