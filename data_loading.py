# shopping_behavior_analysis/data_loading.py

import pandas as pd
import numpy as np

def load_and_explore_data():
    """Load and explore the shopping behavior dataset"""
    
    # Load the dataset
    df = pd.read_csv('shopping_behavior_updated.csv')
    
    print("=== DATASET EXPLORATION ===")
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    
    print("\n=== BASIC INFO ===")
    print(df.info())
    
    print("\n=== FIRST 5 ROWS ===")
    print(df.head())
    
    print("\n=== MISSING VALUES ===")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])
    
    print("\n=== TARGET VARIABLE DISTRIBUTION ===")
    print(df['Subscription Status'].value_counts())
    
    print("\n=== NUMERICAL STATISTICS ===")
    print(df.describe())
    
    return df

# Execute the function
if __name__ == "__main__":
    df = load_and_explore_data()