import pandas as pd
from datasets import load_dataset

def load_support_data(num_samples = 5000):
    """
    Downloads and prepares customer support dataset,
    Returns as pandas dataframe

    """
    
    print("Downloading dataset...")
    dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
    print("Dataset downloaded.")

    # Convert into pandas dataframe
    df = pd.DataFrame(dataset)
    
    df = df[['instruction', 'intent']]
    df.rename(columns={'instruction': 'log_message', 'intent': 'target_label'}, inplace=True)
    
    # sample the dataset to the specified number of samples
    df = df.sample(num_samples, random_state=42).reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = load_support_data()
    print("\n✅ Dataset Loaded Successfully!")
    print("Here are the first 5 rows:")
    print(df.head())
    print(f"\nTotal unique categories to classify: {df['target_label'].nunique()}")