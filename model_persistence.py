# shopping_behavior_analysis/model_persistence.py

import tensorflow as tf
from tensorflow import keras
import joblib
import pandas as pd
import numpy as np
import os

def save_all_models(dnn_model, rl_optimizer, scaler, label_encoders, feature_names):
    """Save all models and preprocessing objects"""
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    print("Saving models and preprocessing objects...")
    
    # Save DNN model
    dnn_model.save('models/shopping_behavior_dnn_model.h5')
    
    # Save RL policy network
    rl_optimizer.policy_network.save('models/rl_policy_network.h5')
    
    # Save preprocessing objects
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    
    # Save feature names
    with open('models/feature_names.txt', 'w') as f:
        for name in feature_names:
            f.write(name + '\n')
    
    print("All models and objects saved successfully!")
    print("Saved files:")
    print("- shopping_behavior_dnn_model.h5")
    print("- rl_policy_network.h5") 
    print("- scaler.pkl")
    print("- label_encoders.pkl")
    print("- feature_names.txt")

def load_models():
    """Load saved models and preprocessing objects"""
    
    print("Loading models and preprocessing objects...")
    
    # Load DNN model
    dnn_model = keras.models.load_model('models/shopping_behavior_dnn_model.h5')
    
    # Load RL policy network
    rl_policy_network = keras.models.load_model('models/rl_policy_network.h5')
    
    # Load preprocessing objects
    scaler = joblib.load('models/scaler.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    
    # Load feature names
    with open('models/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f]
    
    # Create a simple object to mimic RLOptimizer for prediction
    class SimpleRLOptimizer:
        def __init__(self, supervised_model, policy_network):
            self.supervised_model = supervised_model
            self.policy_network = policy_network
        
        def hybrid_prediction(self, state, alpha=0.7):
            state = np.array(state).reshape(1, -1)
            supervised_pred = self.supervised_model.predict(state, verbose=0)[0]
            rl_pred = self.policy_network.predict(state, verbose=0)[0]
            hybrid_pred = alpha * supervised_pred + (1 - alpha) * rl_pred
            return np.argmax(hybrid_pred), hybrid_pred
    
    rl_optimizer = SimpleRLOptimizer(dnn_model, rl_policy_network)
    
    print("All models loaded successfully!")
    
    return dnn_model, rl_optimizer, scaler, label_encoders, feature_names

def predict_new_customer(dnn_model, rl_optimizer, scaler, label_encoders, customer_data, use_hybrid=True):
    """
    Predict subscription status for new customer data
    """
    # Create DataFrame from customer data
    customer_df = pd.DataFrame([customer_data])
    
    # Apply same preprocessing as training
    for col in label_encoders:
        if col in customer_df.columns and col != 'Subscription Status':
            # Handle unseen labels
            try:
                customer_df[col] = label_encoders[col].transform(customer_df[col].astype(str))
            except ValueError:
                # If label not seen during training, use default value (0)
                customer_df[col] = 0
    
    # Ensure all expected columns are present
    expected_columns = [col for col in label_encoders.keys() if col != 'Subscription Status']
    for col in expected_columns:
        if col not in customer_df.columns:
            customer_df[col] = 0  # Default value
    
    # Reorder columns to match training
    customer_df = customer_df[expected_columns]
    
    # Scale features
    customer_scaled = scaler.transform(customer_df)
    
    if use_hybrid:
        # Use hybrid model
        prediction, confidence = rl_optimizer.hybrid_prediction(customer_scaled[0])
    else:
        # Use only supervised model
        pred_probs = dnn_model.predict(customer_scaled, verbose=0)[0]
        prediction = np.argmax(pred_probs)
        confidence = np.max(pred_probs)
    
    # Convert back to original label
    subscription_status = label_encoders['Subscription Status'].inverse_transform([prediction])[0]
    
    return subscription_status, confidence, prediction

# Example usage and testing
if __name__ == "__main__":
    # Example customer data
    example_customer = {
        'Age': 35,
        'Gender': 'Male',
        'Item Purchased': 'Blouse', 
        'Category': 'Clothing',
        'Purchase Amount (USD)': 50,
        'Location': 'California',
        'Size': 'M',
        'Color': 'Blue',
        'Season': 'Winter',
        'Review Rating': 4.0,
        'Discount Applied': 'Yes',
        'Previous Purchases': 20,
        'Payment Method': 'Credit Card',
        'Frequency of Purchases': 'Monthly'
    }
    
    print("Example Prediction:")
    print(f"Customer Data: {example_customer}")
    
    # In practice, you would load pre-trained models
    # For demonstration, showing the function call
    try:
        # This would work if models are saved and loaded
        dnn_model, rl_optimizer, scaler, label_encoders, feature_names = load_models()
        subscription, confidence, pred_num = predict_new_customer(
            dnn_model, rl_optimizer, scaler, label_encoders, example_customer
        )
        print(f"Predicted Subscription Status: {subscription}")
        print(f"Confidence: {confidence:.4f}")
    except Exception as e:
        print(f"Models not found or error loading: {e}")
        print("Please train and save models first.")