# shopping_behavior_analysis/visualization.py

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.inspection import permutation_importance

def create_comprehensive_visualizations(history, rl_optimizer, X_test, y_test, 
                                    hybrid_preds, hybrid_confs, feature_names):
    """Create comprehensive visualizations for model analysis"""
    
    plt.figure(figsize=(20, 15))
    
    # Plot 1: DNN Training History
    plt.subplot(3, 4, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('DNN Training History', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Model Comparison
    plt.subplot(3, 4, 2)
    models = ['Supervised\nDNN', 'RL\nPolicy', 'Hybrid\nModel']
    
    # Calculate actual accuracies
    from sklearn.metrics import accuracy_score
    supervised_preds = np.argmax(rl_optimizer.supervised_model.predict(X_test, verbose=0), axis=1)
    rl_preds = np.argmax(rl_optimizer.policy_network.predict(X_test, verbose=0), axis=1)
    
    sup_acc = accuracy_score(y_test, supervised_preds)
    rl_acc = accuracy_score(y_test, rl_preds)
    hyb_acc = accuracy_score(y_test, hybrid_preds)
    
    accuracies = [sup_acc, rl_acc, hyb_acc]
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    bars = plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black')
    plt.title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Confusion Matrix for Hybrid Model
    plt.subplot(3, 4, 3)
    cm = confusion_matrix(y_test, hybrid_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Sub', 'Sub'], 
                yticklabels=['No Sub', 'Sub'])
    plt.title('Hybrid Model Confusion Matrix', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # Plot 4: Feature Importance
    plt.subplot(3, 4, 4)
    
    # Calculate permutation importance
    perm_importance = permutation_importance(
        rl_optimizer.supervised_model, X_test, y_test, n_repeats=5, random_state=42
    )
    
    feature_importance = perm_importance.importances_mean
    top_features = 8
    top_indices = np.argsort(feature_importance)[-top_features:]
    
    plt.barh(range(top_features), feature_importance[top_indices], 
             color='skyblue', edgecolor='black')
    plt.yticks(range(top_features), [feature_names[i] for i in top_indices])
    plt.title('Top Feature Importances', fontsize=12, fontweight='bold')
    plt.xlabel('Importance Score')
    
    # Plot 5: Prediction Confidence Distribution
    plt.subplot(3, 4, 5)
    plt.hist(hybrid_confs, bins=20, alpha=0.7, color='purple', edgecolor='black')
    plt.title('Prediction Confidence Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Class Distribution
    plt.subplot(3, 4, 6)
    class_counts = np.bincount(y_test)
    plt.pie(class_counts, labels=['No Subscription', 'Subscription'], 
            autopct='%1.1f%%', colors=['lightcoral', 'lightgreen'])
    plt.title('Test Set Class Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    return feature_importance

def plot_feature_importance_comparison(feature_importance, feature_names, top_n=10):
    """Plot feature importance comparison"""
    plt.figure(figsize=(12, 8))
    
    # Get top N features
    top_indices = np.argsort(feature_importance)[-top_n:]
    top_features = [feature_names[i] for i in top_indices]
    top_importance = feature_importance[top_indices]
    
    plt.barh(range(top_n), top_importance, color='teal', alpha=0.7)
    plt.yticks(range(top_n), top_features)
    plt.xlabel('Importance Score')
    plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()

# Execute visualizations
if __name__ == "__main__":
    # This would be called from the main pipeline
    print("Visualization module loaded. Call functions with appropriate data.")