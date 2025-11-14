# shopping_behavior_analysis/dnn_model.py

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

def create_dnn_model(input_dim, num_classes=2):
    """
    Create a Deep Neural Network model properly
    """
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.3))
    
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.3))
    
    model.add(layers.Dense(32, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.2))
    
    model.add(layers.Dense(16, activation='relu'))
    model.add(layers.Dropout(0.1))
    
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    return model

def compile_and_train_dnn(model, X_train, y_train, X_test, y_test, epochs=100):
    """
    Compile and train the DNN model
    """
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Define callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
    ]
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=epochs,
        validation_data=(X_test, y_test),
        verbose=1,
        callbacks=callbacks
    )
    
    return history, model

def evaluate_dnn_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate the DNN model performance
    """
    # Evaluate on training and test sets
    train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"DNN Training Accuracy: {train_accuracy:.4f}")
    print(f"DNN Test Accuracy: {test_accuracy:.4f}")
    
    # Make predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return train_accuracy, test_accuracy, y_pred

# Execute DNN training
if __name__ == "__main__":
    from data_preprocessing import preprocess_data, prepare_features_target
    from data_loading import load_and_explore_data
    
    # Load and preprocess data
    df = load_and_explore_data()
    df_processed, label_encoders = preprocess_data(df)
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = prepare_features_target(df_processed)
    
    # Create and train DNN
    input_dim = X_train_scaled.shape[1]
    dnn_model = create_dnn_model(input_dim)
    
    print("DNN Model Summary:")
    dnn_model.summary()
    
    # Train the model
    history, trained_model = compile_and_train_dnn(
        dnn_model, X_train_scaled, y_train, X_test_scaled, y_test, epochs=50
    )
    
    # Evaluate the model
    train_acc, test_acc, y_pred = evaluate_dnn_model(
        trained_model, X_train_scaled, y_train, X_test_scaled, y_test
    )