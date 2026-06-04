import sys
sys.path.append('src')

from src.data import download_dataset, load_and_preprocess, get_vectors
from src.model import train_and_evaluate, save_model

if __name__ == '__main__':
    print('Preparing data...')
    
    csv_path = download_dataset()
    df = load_and_preprocess(csv_path)

    print("Dataset shape:", df.shape)
    print("Label distribution:\n", df['label'].value_counts())

    print('Vectorizing...')
    X_train, X_test, y_train, y_test, vectorizer = get_vectors(df)

    print('Training Logistic Regression...')
    lr_model, lr_acc = train_and_evaluate(X_train, X_test, y_train, y_test, 'lr')

    print('Training SVM...')
    svm_model, svm_acc = train_and_evaluate(X_train, X_test, y_train, y_test, 'svm')

    # Save best model
    best_model = lr_model if lr_acc > svm_acc else svm_model
    save_model(best_model, vectorizer)

    print('Training complete!')
    print('Best accuracy:', max(lr_acc, svm_acc))