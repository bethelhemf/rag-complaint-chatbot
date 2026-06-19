import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string

def load_and_summarize(file_path):
    print("--- Loading Dataset ---")
    # Using low_memory=False to handle mixed types in large CFPB datasets
    df = pd.read_csv(file_path, low_memory=False)
    print(f"Total records loaded: {len(df)}")
    return df

def perform_eda(df):
    print("\n--- Performing EDA ---")
    
    # 1. Distribution of Complaints across products
    plt.figure(figsize=(10, 6))
    sns.countplot(y='Product', data=df, order=df['Product'].value_counts().index)
    plt.title('Distribution of Complaints by Product')
    plt.tight_layout()
    plt.savefig('notebooks/product_distribution.png')
    
    # 2. Check for missing narratives
    missing_narratives = df['Consumer complaint narrative'].isna().sum()
    print(f"Complaints without narratives: {missing_narratives}")
    
    # 3. Analyze Narrative Lengths
    df_with_narrative = df[df['Consumer complaint narrative'].notna()].copy()
    df_with_narrative['narrative_length'] = df_with_narrative['Consumer complaint narrative'].apply(lambda x: len(str(x).split()))
    
    plt.figure(figsize=(10, 6))
    sns.histplot(df_with_narrative['narrative_length'], bins=50, kde=True)
    plt.title('Distribution of Narrative Word Counts')
    plt.xlabel('Word Count')
    plt.savefig('notebooks/narrative_length_dist.png')
    
    print(f"Average narrative length: {df_with_narrative['narrative_length'].mean():.2f} words")
    return df_with_narrative

def filter_data(df):
    print("\n--- Filtering Data ---")
    # Define targets based on CrediTrust offerings
    # Note: CFPB labels might vary slightly (e.g., "Credit card or prepaid card")
    target_products = [
        'Credit card', 'Credit card or prepaid card', 
        'Payday loan, title loan, or personal loan', 'Consumer Loan',
        'Checking or savings account', 'Savings account',
        'Money transfer, virtual currency, or money service'
    ]
    
    filtered_df = df[df['Product'].isin(target_products)].copy()
    
    # Map to simplified categories for CrediTrust
    mapping = {
        'Credit card': 'Credit Card',
        'Credit card or prepaid card': 'Credit Card',
        'Payday loan, title loan, or personal loan': 'Personal Loan',
        'Consumer Loan': 'Personal Loan',
        'Checking or savings account': 'Savings Account',
        'Savings account': 'Savings Account',
        'Money transfer, virtual currency, or money service': 'Money Transfer'
    }
    filtered_df['product_category'] = filtered_df['Product'].map(mapping)
    
    # Drop rows without narratives
    filtered_df = filtered_df[filtered_df['Consumer complaint narrative'].notna()]
    print(f"Records after filtering and removing null narratives: {len(filtered_df)}")
    
    return filtered_df

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove boilerplate "I am writing to file..." (common in CFPB)
    text = re.sub(r'i am writing to file a complaint regarding|to whom it may concern', '', text)
    # Remove special characters and numbers (optional, keeping some punctuation for context is often better for RAG)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = " ".join(text.split())
    return text

def preprocess_pipeline(input_path, output_path):
    df = load_and_summarize(input_path)
    df_eda = perform_eda(df)
    filtered_df = filter_data(df_eda)
    
    print("\n--- Cleaning Narratives ---")
    filtered_df['cleaned_narrative'] = filtered_df['Consumer complaint narrative'].apply(clean_text)
    
    # Save the processed data
    filtered_df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    return filtered_df

