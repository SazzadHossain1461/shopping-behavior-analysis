# shopping_behavior_analysis/rl_optimizer.py

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time
import sys

class RLOptimizer:
    """
    Reinforcement Learning Optimizer for enhancing supervised model predictions
    """
    def __init__(self, supervised_model, state_dim, action_dim=2):
        self.supervised_model = supervised_model
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = 0.01
        
        # Simple policy network
        self.policy_network = self._build_policy_network()
        self.optimizer = keras.optimizers.Adam(self.learning_rate)
        
        print(f"RL Optimizer initialized: state_dim={state_dim}, action_dim={action_dim}")
    
    def _build_policy_network(self):
        """Build a simple policy network"""
        model = keras.Sequential([
            layers.Dense(32, activation='relu', input_shape=(self.state_dim,)),
            layers.Dense(16, activation='relu'),
            layers.Dense(self.action_dim, activation='softmax')
        ])
        return model
    
    def get_action(self, state):
        """Get action from policy network"""
        state = np.array(state).reshape(1, -1)
        action_probs = self.policy_network.predict(state, verbose=0)[0]
        
        # Add exploration
        exploration_rate = max(0.1, 0.5 - (self.training_step / 1000) * 0.4)  # Decaying exploration
        if np.random.random() < exploration_rate:
            action = np.random.choice(self.action_dim)
        else:
            action = np.random.choice(self.action_dim, p=action_probs)
            
        return action, action_probs
    
    def update_policy(self, states, actions, rewards):
        """Update policy network"""
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        
        # Normalize rewards
        if len(rewards) > 1:
            rewards = (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-8)
        
        with tf.GradientTape() as tape:
            # Get action probabilities
            action_probs = self.policy_network(states)
            
            # Calculate log probabilities
            action_masks = tf.one_hot(actions, self.action_dim)
            log_probs = tf.reduce_sum(action_masks * tf.math.log(action_probs + 1e-10), axis=1)
            
            # Policy gradient loss
            loss = -tf.reduce_mean(log_probs * rewards)
        
        # Apply gradients
        gradients = tape.gradient(loss, self.policy_network.trainable_variables)
        if gradients[0] is not None:  # Check if gradients are valid
            self.optimizer.apply_gradients(zip(gradients, self.policy_network.trainable_variables))
        
        return loss.numpy()

def train_rl_component_fast(rl_optimizer, X_train, y_train, episodes=50):
    """Fast and stable RL training"""
    print("Starting Fast RL Training...")
    
    # Initialize tracking variables
    rl_optimizer.training_step = 0
    episode_rewards = []
    episode_accuracies = []
    
    start_time = time.time()
    
    for episode in range(episodes):
        # Sample batch
        batch_size = min(100, len(X_train))
        indices = np.random.choice(len(X_train), batch_size, replace=False)
        batch_states = X_train[indices]
        batch_labels = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
        
        states_batch = []
        actions_batch = []
        rewards_batch = []
        correct_predictions = 0
        
        # Process each sample in batch
        for state, true_label in zip(batch_states, batch_labels):
            # Get RL action
            action, _ = rl_optimizer.get_action(state)
            
            # Get supervised prediction for comparison
            supervised_pred = rl_optimizer.supervised_model.predict(state.reshape(1, -1), verbose=0)[0]
            supervised_action = np.argmax(supervised_pred)
            
            # Simple reward function
            if action == true_label:
                reward = 1.0
                correct_predictions += 1
            else:
                reward = -0.5
            
            states_batch.append(state)
            actions_batch.append(action)
            rewards_batch.append(reward)
            
            rl_optimizer.training_step += 1
        
        # Update policy
        if states_batch:
            loss = rl_optimizer.update_policy(states_batch, actions_batch, rewards_batch)
            
            accuracy = correct_predictions / batch_size
            avg_reward = np.mean(rewards_batch)
            
            episode_rewards.append(avg_reward)
            episode_accuracies.append(accuracy)
            
            # Progress update
            if (episode + 1) % 5 == 0 or episode == 0 or episode == episodes - 1:
                elapsed = time.time() - start_time
                progress = (episode + 1) / episodes * 100
                print(f"Episode {episode + 1:2d}/{episodes} "
                      f"({progress:5.1f}%) - "
                      f"Acc: {accuracy:.3f}, "
                      f"Reward: {avg_reward:.3f}, "
                      f"Loss: {loss:.3f}, "
                      f"Time: {elapsed:.1f}s")
        
        # Force progress every episode
        sys.stdout.flush()
    
    total_time = time.time() - start_time
    print(f"\nRL Training Completed in {total_time:.1f}s")
    print(f"Final Accuracy: {np.mean(episode_accuracies[-5:]):.3f}")
    
    return episode_rewards, episode_accuracies

def train_rl_component_simple(rl_optimizer, X_train, y_train, episodes=30):
    """Even simpler RL training for guaranteed completion"""
    print("Starting Simple RL Training...")
    
    episode_accuracies = []
    
    for episode in range(episodes):
        # Very small batch for speed
        batch_size = min(50, len(X_train))
        indices = np.random.choice(len(X_train), batch_size, replace=False)
        batch_states = X_train[indices]
        batch_labels = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
        
        states = []
        actions = []
        rewards = []
        correct = 0
        
        for state, label in zip(batch_states, batch_labels):
            # Simple action selection
            action_probs = rl_optimizer.policy_network.predict(state.reshape(1, -1), verbose=0)[0]
            action = np.argmax(action_probs)  # Greedy action
            
            # Simple reward
            if action == label:
                reward = 1.0
                correct += 1
            else:
                reward = -1.0
                
            states.append(state)
            actions.append(action)
            rewards.append(reward)
        
        # Update
        if states:
            rl_optimizer.update_policy(states, actions, rewards)
        
        accuracy = correct / batch_size
        episode_accuracies.append(accuracy)
        
        print(f"Episode {episode + 1:2d}/{episodes} - Accuracy: {accuracy:.3f}")
        
        # Early completion if good enough
        if accuracy > 0.8 and episode >= 10:
            print("Good accuracy achieved - early completion")
            break
    
    return [], episode_accuracies

def train_rl_component(rl_optimizer, X_train, y_train, episodes=50):
    """Main RL training function - tries fast version first"""
    try:
        return train_rl_component_fast(rl_optimizer, X_train, y_train, episodes)
    except Exception as e:
        print(f"Fast RL training failed: {e}")
        print("Falling back to simple RL training...")
        return train_rl_component_simple(rl_optimizer, X_train, y_train, min(episodes, 30))

# Test function
if __name__ == "__main__":
    from data_preprocessing import preprocess_data, prepare_features_target
    from data_loading import load_and_explore_data
    from dnn_model import create_dnn_model, compile_and_train_dnn
    
    # Quick test with small data
    df = load_and_explore_data()
    df_processed, label_encoders = preprocess_data(df)
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = prepare_features_target(df_processed)
    
    # Use only first 1000 samples for quick test
    if len(X_train_scaled) > 1000:
        X_train_small = X_train_scaled[:1000]
        y_train_small = y_train[:1000] if hasattr(y_train, 'iloc') else y_train[:1000]
    else:
        X_train_small = X_train_scaled
        y_train_small = y_train
    
    input_dim = X_train_small.shape[1]
    dnn_model = create_dnn_model(input_dim)
    
    # Quick training
    print("Quick DNN training for RL test...")
    history, trained_dnn = compile_and_train_dnn(
        dnn_model, X_train_small, y_train_small, X_test_scaled, y_test, epochs=20
    )
    
    # RL training
    rl_optimizer = RLOptimizer(trained_dnn, input_dim)
    rl_rewards, rl_accuracies = train_rl_component(rl_optimizer, X_train_small, y_train_small, episodes=20)
    
    print("RL test completed!")