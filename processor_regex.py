import re

def classify_with_regex(log_message):
    """
    Our Fast Lane! Checks for obvious patterns using Regular Expressions.
    Returns the category if found, otherwise returns None.
    """
    
    # We create a pattern using the words you found (and a couple of synonyms)
    # The \b means "word boundary", so it matches exactly "human", not "humanity"
    # The | symbol means "OR"
    
    human_pattern = r"\b(human|someone|somebody|person|operator|agent)\b"
    
    # re.search scans the whole sentence to see if our pattern exists inside it
    # re.IGNORECASE ensures we catch "Human", "HUMAN", or "human"
    
    if re.search(human_pattern, log_message, re.IGNORECASE):
        return 'contact_human_agent'
    
    # We could add more patterns here later for other obvious categories!
    # e.g., if re.search(r"\b(password|reset)\b", log_message): return "password_reset"

    # If the sentence doesn't match our fast-lane rules, we return None.
    # This tells our system: "I don't know, send this to the Machine Learning model!"
    return None
    
if __name__ == "__main__":
    # Let's test our Fast Lane to make sure it works!
    test_messages = [
        "I want to speak to a human please.",
        "How do I reset my password?",             # Should return None
        "Can I talk to somebody?",
        "Where is my invoice?",                    # Should return None
        "you are not helpful, get me an operator"
    ]
    
    print("--- Testing the Regex Fast Lane ---\n")
    for msg in test_messages:
        result = classify_with_regex(msg)
        print(f"Message: '{msg}'\n--> Classified as: {result}\n")    