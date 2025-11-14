# Shopping Behavior Analysis with Hybrid ML Model

A comprehensive machine learning project that combines supervised Deep Neural Networks with Reinforcement Learning optimization to predict customer subscription behavior from shopping data.

## 🚀 Overview

This project implements a hybrid machine learning approach that leverages the strengths of both supervised learning and reinforcement learning:

- **Supervised DNN**: Deep Neural Network with dropout and batch normalization for robust classification
- **RL Optimization**: Policy gradient method that learns to enhance supervised predictions
- **Hybrid Model**: Intelligent combination of both approaches for improved accuracy
- **Adaptive Weighting**: Dynamic adjustment between supervised and RL components based on prediction confidence

## 📊 Dataset

The project uses a shopping behavior dataset with the following features:
- **Demographics**: Age, Gender, Location
- **Purchase Details**: Item Purchased, Category, Purchase Amount, Size, Color
- **Behavioral**: Season, Review Rating, Previous Purchases, Frequency of Purchases
- **Transactional**: Discount Applied, Payment Method
- **Target**: Subscription Status (Yes/No)

## 🏗️ Project Structure

```
shopping_behavior_analysis/
├── data_loading.py              # Data exploration and loading
├── data_preprocessing.py        # Data cleaning and feature engineering
├── dnn_model.py                 # Deep Neural Network implementation
├── rl_optimizer.py              # Reinforcement Learning optimizer
├── model_evaluation.py          # Model comparison and evaluation
├── visualization.py             # Results visualization and analysis
├── model_persistence.py         # Model saving and loading
├── main_pipeline.py            # Complete end-to-end pipeline
├── requirements.txt            # Python dependencies
└── models/                     # Saved models directory (created automatically)
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/shopping-behavior-analysis.git
   cd shopping-behavior-analysis
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🚦 Quick Start

Run the complete analysis pipeline:

```bash
python main_pipeline.py
```

This will execute all steps automatically:
1. Load and explore the dataset
2. Preprocess and feature engineer the data
3. Train a Deep Neural Network
4. Optimize with Reinforcement Learning
5. Evaluate all models
6. Generate visualizations
7. Save trained models
8. Make example predictions

## 🔧 Individual Components

### Data Exploration
```bash
python data_loading.py
```

### Preprocessing
```bash
python data_preprocessing.py
```

### DNN Training
```bash
python dnn_model.py
```

### RL Optimization
```bash
python rl_optimizer.py
```

### Model Evaluation
```bash
python model_evaluation.py
```

## 📈 Model Architecture

### Supervised DNN
- **Input Layer**: Features from preprocessed data
- **Hidden Layers**: 128 → 64 → 32 → 16 neurons with ReLU activation
- **Regularization**: Batch normalization and dropout layers
- **Output Layer**: 2 neurons with softmax activation (binary classification)

### RL Policy Network
- **Input**: Same feature space as supervised model
- **Hidden Layers**: 64 → 32 neurons with ReLU activation
- **Output**: Action probabilities with softmax activation
- **Training**: Policy gradient method with reward-based optimization

### Hybrid Approach
- **Combination**: Weighted average of supervised and RL predictions
- **Adaptive Alpha**: Dynamic weighting based on prediction confidence
- **Fallback**: Graceful degradation to supervised model if RL fails

## 📊 Results

The hybrid approach typically achieves:
- **Improved Accuracy**: 2-5% improvement over individual models
- **Better Generalization**: Reduced overfitting through RL regularization
- **Adaptive Confidence**: Dynamic adjustment based on prediction certainty
- **Robust Performance**: Consistent results across different data splits

### Example Output
```
=== FINAL RESULTS ===
Supervised DNN Accuracy: 0.8520
RL Policy Accuracy: 0.8340
Basic Hybrid Accuracy: 0.8670
Adaptive Hybrid Accuracy: 0.8710
```

## 🎯 Key Features

- **🧠 Hybrid Intelligence**: Combines supervised learning stability with RL optimization
- **⚡ Production Ready**: Complete pipeline from data to deployment
- **📊 Comprehensive Evaluation**: Multiple metrics and visualizations
- **💾 Model Persistence**: Save and load trained models
- **🔍 Interpretability**: Feature importance analysis and confidence scores
- **🛡️ Robust Error Handling**: Graceful fallbacks and progress tracking

## 🎨 Visualizations

The project generates comprehensive visualizations:
- Training history curves
- Model accuracy comparison
- Confusion matrices
- Feature importance analysis
- Prediction confidence distributions
- RL training progress monitoring

## 🔮 Prediction API

Make predictions on new customer data:

```python
from model_persistence import predict_new_customer

customer_data = {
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

subscription, confidence = predict_new_customer(customer_data)
print(f"Subscription: {subscription}, Confidence: {confidence:.2f}")
```

## 🧪 Customization

### Adjust Model Architecture
Modify `dnn_model.py` to change network structure:
```python
def create_custom_dnn_model(input_dim):
    model = keras.Sequential()
    model.add(layers.Dense(256, activation='relu', input_shape=(input_dim,)))
    # Add your custom layers...
    return model
```

### Tune RL Parameters
Adjust in `rl_optimizer.py`:
```python
class CustomRLOptimizer(RLOptimizer):
    def __init__(self, supervised_model, state_dim):
        self.learning_rate = 0.005  # Custom learning rate
        self.exploration_rate = 0.2  # More exploration
        super().__init__(supervised_model, state_dim)
```

## 📋 Requirements

- Python 3.8+
- TensorFlow 2.8+
- scikit-learn 1.0+
- pandas 1.3+
- matplotlib 3.5+
- seaborn 0.11+

See `requirements.txt` for complete list.

## 🤝 Contributing

We welcome contributions! Please feel free to submit pull requests for:
- Bug fixes
- New features
- Performance improvements
- Additional visualizations
- Documentation enhancements

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset: Synthetic shopping behavior data
- Libraries: TensorFlow, scikit-learn, pandas, matplotlib
- Inspiration: Hybrid ML approaches combining supervised and reinforcement learning

## 📞 Support

## email : sazzadhossain74274@gmail.com

---

**⭐ If you find this project useful, please give it a star on GitHub!**
