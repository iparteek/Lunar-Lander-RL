# 🚀 Lunar Landing Game with Reinforcement Learning

A simple lunar lander game where an AI agent learns to land safely using Q-Learning reinforcement learning.

## 📋 Features

- **Simple Physics**: Basic gravity and thrust mechanics
- **Q-Learning Agent**: Learns to land the spacecraft safely
- **Visual Feedback**: See the agent learn and play in real-time
- **Manual Mode**: Play the game yourself!

## 🎮 Game Rules

The goal is to land the spacecraft on the landing pad safely:
- ✅ **Successful Landing**: Low velocity + upright position + on landing pad
- ❌ **Crash**: High velocity or wrong angle when touching ground
- **Actions**: Do nothing, fire main engine, fire left thruster, fire right thruster

## 🛠️ Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## 🚀 How to Use

### 1. Train the Agent

Train the RL agent to learn how to land:

```bash
python train.py
```

Training will run for 1000 episodes by default. The agent will:
- Start with random exploration
- Gradually learn better landing strategies
- Save progress every 100 episodes to `q_table.pkl`

You'll see output like:
```
Episode 50/1000 | Avg Reward: -45.23 | Avg Steps: 234.5 | Success Rate: 12.00% | Epsilon: 0.779
Episode 100/1000 | Avg Reward: -20.15 | Avg Steps: 198.3 | Success Rate: 35.00% | Epsilon: 0.606
...
```

### 2. Watch the Trained Agent

After training, watch the agent play:

```bash
python play.py
```

Press **SPACE** to start each episode. The agent will use what it learned to land the spacecraft.

### 3. Play Manually (Optional)

Want to try landing yourself?

```bash
python play.py manual
```

**Controls:**
- **↑ UP ARROW**: Fire main engine (slow descent)
- **← LEFT ARROW**: Fire left thruster (move right)
- **→ RIGHT ARROW**: Fire right thruster (move left)
- **R**: Reset the game
- **ESC**: Quit

## 📊 How It Works

### Environment (`lunar_lander_env.py`)
- **State**: Position, velocity, angle, fuel
- **Actions**: 4 discrete actions (nothing, main engine, left, right)
- **Rewards**: 
  - +100 for successful landing
  - -100 for crashing
  - Small penalties to encourage efficiency

### Q-Learning Agent (`train.py`)
- Uses **Q-Learning** algorithm
- Discretizes continuous state space into bins
- Explores vs exploits using epsilon-greedy strategy
- Saves learned Q-table for reuse

### Hyperparameters
- Learning rate (α): 0.1
- Discount factor (γ): 0.99
- Initial exploration (ε): 1.0
- Epsilon decay: 0.995
- Minimum epsilon: 0.01

## 📈 Training Tips

- **More episodes = better performance**: Try 2000-5000 episodes for best results
- **Adjust hyperparameters**: Edit values in `train.py` to experiment
- **Resume training**: The agent automatically loads saved Q-table if available

## 🎯 Project Structure

```
Game/
├── lunar_lander_env.py   # Game environment
├── train.py              # Training script with Q-Learning agent
├── play.py               # Visualization and manual play
├── requirements.txt      # Dependencies
├── README.md            # This file
└── q_table.pkl          # Saved Q-table (generated after training)
```

## 🔧 Customization

### Change Training Duration
Edit `train.py`:
```python
agent, rewards = train(episodes=2000)  # Change from 1000 to 2000
```

### Adjust Game Difficulty
Edit `lunar_lander_env.py`:
```python
self.gravity = 0.8  # Increase for harder landing
self.max_fuel = 150  # More fuel makes it easier
```

### Modify State Bins
Edit `train.py` for finer/coarser discretization:
```python
agent = QLearningAgent(state_bins=[20, 20, 10, 10, 10, 10])  # More bins = finer control
```

## 🎓 Learning Outcomes

This project demonstrates:
- **Reinforcement Learning basics**: States, actions, rewards
- **Q-Learning algorithm**: Value-based RL method
- **Exploration vs Exploitation**: Epsilon-greedy strategy
- **Game development**: Physics simulation with Pygame
- **State discretization**: Converting continuous to discrete spaces

## 🐛 Troubleshooting

**Agent doesn't improve?**
- Train for more episodes (2000+)
- Adjust learning rate or discount factor
- Check if Q-table is saving/loading correctly

**Game runs too fast/slow?**
- Change FPS in `play.py`: `clock.tick(60)` for faster, `clock.tick(15)` for slower

**Import errors?**
- Make sure all files are in the same directory
- Reinstall requirements: `pip install -r requirements.txt`

## 📝 License

Feel free to use and modify this project for learning purposes!

---

Have fun landing! 🌙✨
