import pandas as pd
from data_loader import load_support_data
    
    
def run_analysis():
    # 1. load the data
    df = load_support_data()
    
    print("}n--- Top 5 most Common Ticket Categories ---")
    print(df['target_label'].value_counts().head(5))
    
    # 2 check Regex patterns
    category_to_check = 'contact_human_agent'
    
    print(f"\n--- 10 Examples for '{category_to_check}' ---")
    examples = df[df['target_label'] == category_to_check]['log_message'].head(10)
    
    for msg in examples:
        print(f"- {msg}")

if __name__ == "__main__":
    run_analysis()
    
        
    