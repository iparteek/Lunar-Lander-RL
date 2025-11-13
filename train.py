"""
Q-Learning Agent for Lunar Lander
Simple implementation using discretized states
"""
import numpy as np
import pickle
from lunar_lander_env import LunarLanderEnv


class QLearningAgent:
    """
    Simple Q-Learning agent with discretized state space
    """
    
    def __init__(self, state_bins=[15, 15, 8, 8, 8, 8], n_actions=4):
        """
        Args:
            state_bins: Number of bins for each state dimension
            n_actions: Number of possible actions
        """
        self.state_bins = state_bins
        self.n_actions = n_actions
        
        # Q-table: maps (discretized_state, action) -> Q-value
        self.q_table = {}
        
        # Hyperparameters
        self.alpha = 0.15  # Higher learning rate
        self.gamma = 0.99  # Discount factor
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9975  # Slower decay
        
    def discretize_state(self, state):
        """Convert continuous state to discrete bins"""
        discrete_state = []
        for i, (val, bins) in enumerate(zip(state, self.state_bins)):
            # Clip values to reasonable range
            val = np.clip(val, 0, 1)
            bin_idx = int(val * bins)
            bin_idx = min(bin_idx, bins - 1)
            discrete_state.append(bin_idx)
        return tuple(discrete_state)
    
    def get_q_value(self, state, action):
        """Get Q-value for state-action pair"""
        discrete_state = self.discretize_state(state)
        return self.q_table.get((discrete_state, action), 0.0)
    
    def choose_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        # Choose best action
        q_values = [self.get_q_value(state, a) for a in range(self.n_actions)]
        return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning update rule"""
        discrete_state = self.discretize_state(state)
        discrete_next_state = self.discretize_state(next_state)
        
        current_q = self.get_q_value(state, action)
        
        if done:
            target_q = reward
        else:
            next_q_values = [self.get_q_value(next_state, a) for a in range(self.n_actions)]
            target_q = reward + self.gamma * max(next_q_values)
        
        # Q-learning update
        new_q = current_q + self.alpha * (target_q - current_q)
        self.q_table[(discrete_state, action)] = new_q
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filename='q_table.pkl'):
        """Save Q-table to file"""
        with open(filename, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'state_bins': self.state_bins
            }, f)
        print(f"Q-table saved to {filename}")
    
    def load(self, filename='q_table.pkl'):
        """Load Q-table from file"""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.q_table = data['q_table']
                self.epsilon = data.get('epsilon', self.epsilon_min)
                self.state_bins = data.get('state_bins', self.state_bins)
            print(f"Q-table loaded from {filename}")
            return True
        except FileNotFoundError:
            print(f"No saved Q-table found at {filename}")
            return False


def train(episodes=1000, save_interval=100):
    """Train the Q-learning agent"""
    env = LunarLanderEnv()
    agent = QLearningAgent()
    
    # Try to load existing Q-table
    agent.load()
    
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    print("Starting training...")
    print(f"Episodes: {episodes}")
    print("-" * 50)
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            action = agent.choose_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        if info['landed']:
            success_count += 1
        
        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_length = np.mean(episode_lengths[-50:])
            success_rate = success_count / 50
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Steps: {avg_length:.1f} | "
                  f"Success Rate: {success_rate:.2%} | "
                  f"Epsilon: {agent.epsilon:.3f}")
            success_count = 0
        
        # Save periodically
        if (episode + 1) % save_interval == 0:
            agent.save()
    
    # Final save
    agent.save()
    print("\nTraining completed!")
    print(f"Final average reward (last 100 episodes): {np.mean(episode_rewards[-100:]):.2f}")
    
    return agent, episode_rewards


if __name__ == "__main__":
    agent, rewards = train(episodes=2000)  # Train for more episodes
