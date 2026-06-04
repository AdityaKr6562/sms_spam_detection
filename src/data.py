import os
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
import zipfile
import re

# Download NLTK data
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def download_dataset():
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
    zip_path = 'data/smsspamcollection.zip'
    csv_path = 'data/spam.csv'

    os.makedirs('data', exist_ok=True)

    if not os.path.exists(csv_path):
        print('Downloading dataset...')
        response = requests.get(url)
        with open(zip_path, 'wb') as f:
            f.write(response.content)

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data/')

        os.rename('data/SMSSpamCollection', csv_path)
        os.remove(zip_path)
        print('Dataset saved to data/spam.csv')

    return csv_path


def load_and_preprocess(csv_path):
    df = pd.read_csv(
        csv_path,
        encoding='latin-1',
        sep='\t',
        header=None,
        names=['label', 'message']
    )

    # Convert labels
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Remove NaNs
    df = df.dropna()

    # Text cleaning
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = ' '.join([word for word in text.split() if word not in stop_words and len(word) > 2])
        return text

    df['message_clean'] = df['message'].apply(clean_text)

    # Remove empty rows
    df = df[df['message_clean'].str.len() > 0]

    return df


def get_vectors(df, test_size=0.2):
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

    X = vectorizer.fit_transform(df['message_clean'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    return X_train, X_test, y_train, y_test, vectorizer


if __name__ == '__main__':
    path = download_dataset()
    df = load_and_preprocess(path)
    print(df.head())
    print(df['label'].value_counts())