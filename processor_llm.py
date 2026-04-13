import ollama

def classify_with_llm(log_message):
    """
    Our Fallback Lane! Uses your local Llama 3.2 to reason about confusing tickets.
    """
    
    # We give the AI very strict instructions on how to behave
    prompt = f"""
    You are an expert IT Customer Support routing assistant.
    Classify the following customer message into ONE specific category.
    If you cannot figure out a specific category, return 'unclassified'.
    
    DO NOT provide any explanations, preambles, or conversational text. 
    ONLY return the category name.
    
    Customer Message: "{log_message}"
    """
    
    try:
        # We call your local Ollama instance
        response = ollama.chat(model='llama3.2', messages=[
            {
                'role': 'user',
                'content': prompt,
            },
        ])
        
        # Extract just the text answer from the AI's response
        label = response['message']['content'].strip().lower()
        return label
        
    except Exception as e:
        print(f"Local LLM Error: {e}\n(Make sure the Ollama app is running in the background!)")
        return "unclassified"

if __name__ == "__main__":
    print("--- Testing the Local LLM Fallback Lane ---")
    
    weird_ticket = "My computer is making a sound like a dying walrus and the screen is flashing purple. What do I do?"
    
    print(f"Message: '{weird_ticket}'")
    print("Thinking locally...")
    
    result = classify_with_llm(weird_ticket)
    print(f"--> LLM Classified as: {result}")