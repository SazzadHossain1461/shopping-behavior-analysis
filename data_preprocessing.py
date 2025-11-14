# shopping_behavior_analysis/data_preprocessing.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(df):
    """
    Preprocess the shopping behavior data for machine learning
    """
    df_processed = df.copy()
    
    # Drop Customer ID as it's not useful for prediction
    if 'Customer ID' in df_processed.columns:
        df_processed = df_processed.drop('Customer ID', axis=1)
    
    # Define categorical columns
    categorical_columns = [
        'Gender', 'Item Purchased', 'Category', 'Location', 'Size', 
        'Color', 'Season', 'Subscription Status', 'Discount Applied',
        'Payment Method', 'Frequency of Purchases'
    ]
    
    # Label encoding for categorical variables
    label_encoders = {}
    for col in categorical_columns:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
    
    return df_processed, label_encoders

def prepare_features_target(df_processed):
    """
    Prepare features and target variable for modeling
    """
    # Define target variable - predicting Subscription Status
    X = df_processed.drop('Subscription Status', axis=1)
    y = df_processed['Subscription Status']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set shape: {X_train_scaled.shape}")
    print(f"Test set shape: {X_test_scaled.shape}")
    print(f"Class distribution in training: {np.bincount(y_train)}")
    print(f"Class distribution in test: {np.bincount(y_test)}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

# Execute preprocessing
if __name__ == "__main__":
    from data_loading import load_and_explore_data
    
    df = load_and_explore_data()
    df_processed, label_encoders = preprocess_data(df)
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = prepare_features_target(df_processed)