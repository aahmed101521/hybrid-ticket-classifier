import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
from sentence_transformers import SentenceTransformer
from data_loader import load_support_data

def train_bert_model():
    print("loading data...")
    df = load_support_data()
    
    print("Download BERT model...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Reading senteces and coverting them to embeddings...")
    X_embeddings = embedder.encode(df['log_message'].tolist(), show_progress_bar=True)
    y_labels = df['target_label'].tolist()
    
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X_embeddings, y_labels, test_size=0.2, random_state=42)
    
    print("Training Logistic Regression model on BERT embeddings...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    accuracy = clf.score(X_test, y_test)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("Saving model...")
    joblib.dump(clf, 'ticket_classifier.joblib')
    print("Model saved as 'ticket_classifier.joblib'")
    
if __name__ == "__main__":
    train_bert_model()    