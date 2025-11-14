# shopping_behavior_analysis/model_evaluation.py

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate_all_models(rl_optimizer, X_test, y_test, alpha=0.7):
    """
    Evaluate all models: Supervised DNN, RL Policy, and Hybrid
    """
    hybrid_predictions = []
    hybrid_confidences = []
    supervised_predictions = []
    rl_predictions = []
    
    supervised_correct = 0
    hybrid_correct = 0
    rl_correct = 0
    
    print("Evaluating all models...")
    
    for i, (state, true_label) in enumerate(zip(X_test, y_test)):
        # Supervised prediction
        supervised_pred = rl_optimizer.supervised_model.predict(state.reshape(1, -1), verbose=0)[0]
        supervised_action = np.argmax(supervised_pred)
        supervised_predictions.append(supervised_action)
        
        if supervised_action == true_label:
            supervised_correct += 1
        
        # RL prediction
        rl_pred = rl_optimizer.policy_network.predict(state.reshape(1, -1), verbose=0)[0]
        rl_action = np.argmax(rl_pred)
        rl_predictions.append(rl_action)
        
        if rl_action == true_label:
            rl_correct += 1
        
        # Hybrid prediction
        hybrid_action, hybrid_conf = rl_optimizer.hybrid_prediction(state, alpha)
        hybrid_predictions.append(hybrid_action)
        hybrid_confidences.append(np.max(hybrid_conf))
        
        if hybrid_action == true_label:
            hybrid_correct += 1
    
    # Calculate accuracies
    supervised_accuracy = supervised_correct / len(X_test)
    rl_accuracy = rl_correct / len(X_test)
    hybrid_accuracy = hybrid_correct / len(X_test)
    
    print(f"\n=== MODEL PERFORMANCE COMPARISON ===")
    print(f"Supervised DNN Accuracy: {supervised_accuracy:.4f}")
    print(f"RL Policy Accuracy: {rl_accuracy:.4f}")
    print(f"Hybrid Model Accuracy: {hybrid_accuracy:.4f}")
    
    return (supervised_accuracy, rl_accuracy, hybrid_accuracy, 
            hybrid_predictions, hybrid_confidences, 
            supervised_predictions, rl_predictions)

class AdaptiveHybridModel:
    """
    Adaptive Hybrid Model that dynamically adjusts between supervised and RL
    """
    def __init__(self, supervised_model, rl_optimizer):
        self.supervised_model = supervised_model
        self.rl_optimizer = rl_optimizer
        self.alpha_history = []
    
    def predict_with_confidence(self, X, initial_alpha=0.7):
        predictions = []
        confidences = []
        alphas_used = []
        
        for state in X:
            state = state.reshape(1, -1)
            
            # Get predictions from both models
            supervised_pred = self.supervised_model.predict(state, verbose=0)[0]
            rl_pred = self.rl_optimizer.policy_network.predict(state, verbose=0)[0]
            
            # Calculate confidence scores
            supervised_confidence = np.max(supervised_pred)
            rl_confidence = np.max(rl_pred)
            
            # Adaptive alpha based on confidence difference
            confidence_diff = supervised_confidence - rl_confidence
            adaptive_alpha = 0.5 + 0.5 * np.tanh(confidence_diff)
            
            # Combine predictions
            hybrid_pred = adaptive_alpha * supervised_pred + (1 - adaptive_alpha) * rl_pred
            final_pred = np.argmax(hybrid_pred)
            final_confidence = np.max(hybrid_pred)
            
            predictions.append(final_pred)
            confidences.append(final_confidence)
            alphas_used.append(adaptive_alpha)
            
            self.alpha_history.append(adaptive_alpha)
        
        return np.array(predictions), np.array(confidences), np.array(alphas_used)

# Execute evaluation
if __name__ == "__main__":
    from rl_optimizer import RLOptimizer, train_rl_component
    from dnn_model import create_dnn_model, compile_and_train_dnn
    from data_preprocessing import preprocess_data, prepare_features_target
    from data_loading import load_and_explore_data
    
    # Load and prepare data
    df = load_and_explore_data()
    df_processed, label_encoders = preprocess_data(df)
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = prepare_features_target(df_processed)
    
    # Train models
    input_dim = X_train_scaled.shape[1]
    dnn_model = create_dnn_model(input_dim)
    history, trained_dnn = compile_and_train_dnn(dnn_model, X_train_scaled, y_train, X_test_scaled, y_test, epochs=50)
    
    rl_optimizer = RLOptimizer(trained_dnn, input_dim)
    rl_rewards = train_rl_component(rl_optimizer, X_train_scaled, y_train, episodes=100)
    
    # Evaluate all models
    sup_acc, rl_acc, hyb_acc, hyb_preds, hyb_confs, sup_preds, rl_preds = evaluate_all_models(
        rl_optimizer, X_test_scaled, y_test
    )
    
    # Test adaptive hybrid model
    adaptive_model = AdaptiveHybridModel(trained_dnn, rl_optimizer)
    adaptive_preds, adaptive_confs, adaptive_alphas = adaptive_model.predict_with_confidence(X_test_scaled)
    adaptive_accuracy = accuracy_score(y_test, adaptive_preds)
    
    print(f"\nAdaptive Hybrid Model Accuracy: {adaptive_accuracy:.4f}")
    
    # Final comparison
    print(f"\n=== FINAL MODEL COMPARISON ===")
    print(f"Supervised DNN: {sup_acc:.4f}")
    print(f"Basic Hybrid: {hyb_acc:.4f}")
    print(f"Adaptive Hybrid: {adaptive_accuracy:.4f}")