import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
import warnings

# Import our custom engines
from processor_regex import classify_with_regex
from processor_llm import classify_with_llm

warnings.filterwarnings("ignore")

print("Loading AI Models for Batch Processing...")
bert_model = joblib.load('ticket_classifier.joblib')
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def get_category(ticket_message):
    """The silent version of our traffic cop for bulk processing."""
    # 1. Regex Fast Lane
    regex_result = classify_with_regex(ticket_message)
    if regex_result: 
        return regex_result
    
    # 2. BERT Smart Lane
    embedding = embedder.encode([ticket_message])
    bert_prediction = bert_model.predict(embedding)[0]
    confidence = max(bert_model.predict_proba(embedding)[0])
    if confidence > 0.60: 
        return bert_prediction
    
    # 3. LLM Fallback Lane
    llm_hint = f"Hint: Might be '{bert_prediction}'. Message: {ticket_message}"
    return classify_with_llm(llm_hint)

def process_csv(input_file, output_file):
    print(f"\nReading {input_file}...")
    df = pd.read_csv(input_file)
    
    print("Classifying tickets (this may take a moment)...")
    # This is the magic line. It runs our AI pipeline on every single row.
    df['predicted_category'] = df['log_message'].apply(get_category)
    
    df.to_csv(output_file, index=False)
    print(f"✅ Success! Saved all results to {output_file}")

if __name__ == "__main__":
    # We tell it to read our input file and create a new output file
    process_csv("input_tickets.csv", "output_tickets.csv")