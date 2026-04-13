import joblib
from sentence_transformers import SentenceTransformer
import warnings
# Hide some annoying warnings that PyTorch throws
warnings.filterwarnings("ignore")

# Import our custom modules!
from processor_regex import classify_with_regex
from processor_llm import classify_with_llm

print("Loading Machine Learning Brains...")
# Load the model we trained in Step 4
bert_model = joblib.load('ticket_classifier.joblib')
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def route_ticket(ticket_message):
    print(f"\n🎟️ New Ticket: '{ticket_message}'")
    
    # --- LANE 1: THE FAST LANE (Regex) ---
    regex_result = classify_with_regex(ticket_message)
    if regex_result:
        return f"✅ Category: {regex_result} (Routed via: Fast Lane / Regex)"
        
    # --- LANE 2: THE SMART LANE (BERT) ---
    # Convert text to math
    embedding = embedder.encode([ticket_message])
    
    # Get the predicted category AND the model's confidence
    bert_prediction = bert_model.predict(embedding)[0]
    bert_probabilities = bert_model.predict_proba(embedding)[0]
    confidence = max(bert_probabilities)
    
    # If the model is more than 60% sure, we trust it.
    if confidence > 0.60:
        return f"✅ Category: {bert_prediction} (Routed via: Smart Lane / BERT | Confidence: {confidence:.2f})"
        
    # --- LANE 3: THE FALLBACK LANE (Local LLM) ---
    print(f"⚠️ BERT is confused (Confidence: {confidence:.2f}). Sending to local LLM...")
    
    # We update the prompt to include the BERT prediction as a hint, 
    # helping to prevent the "frustrating technical issue" hallucination!
    llm_hint_message = f"Hint: This might be related to '{bert_prediction}'. \nOriginal Message: {ticket_message}"
    llm_result = classify_with_llm(llm_hint_message)
    
    return f"✅ Category: {llm_result} (Routed via: Fallback Lane / Local LLM)"


if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 HYBRID CLASSIFICATION SYSTEM ONLINE")
    print("="*50)
    
    test_tickets = [
        "I need to speak to a human right now.",            # Should hit Regex
        "Where can I find my invoice from last month?",     # Should hit BERT
        "Can I pay with Apple Pay?",                        # Should hit BERT
        "My screen is flashing purple and making walrus noises!" # Should hit LLM
    ]
    
    for ticket in test_tickets:
        result = route_ticket(ticket)
        print(result)