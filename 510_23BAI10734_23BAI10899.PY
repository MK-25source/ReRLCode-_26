import numpy as np

# --- THE LIFESAVER FIX ---
# This adds the missing 'np.float_' back so Gymnasium doesn't crash.
if not hasattr(np, 'float_'):
    np.float_ = np.float64
# -------------------------

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt

# 1. Pure Environment
env = gym.make("Acrobot-v1", render_mode=None)

# 2. Pure Model
model = DQN("MlpPolicy", env, verbose=0, learning_rate=0.001)

print("Starting training... You will see progress percentages below.")

# 3. Manual Training Loop
rewards_history = []
intervals = 10

for i in range(intervals):
    # Train in small chunks
    model.learn(total_timesteps=2000, reset_num_timesteps=False)
    
    # Evaluate to get a real score for the graph
    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=5)
    rewards_history.append(mean_reward)
    
    print(f"Progress: {(i+1)*10}% complete | Current Score: {mean_reward}")

print("Training finished! Generating graph...")

# 4. Generate and Save Graph
plt.figure(figsize=(10, 5))
plt.plot(range(1, intervals + 1), rewards_history, marker='o', color='blue', linewidth=2)
plt.title("Acrobot-v1 Learning Progress")
plt.xlabel("Training Checkpoints")
plt.ylabel("Mean Reward (Closer to 0 is better)")
plt.grid(True)

# Save directly to your folder
plt.savefig("result.png")
print("SUCCESS! 'result.png' has been created in your folder. You are ready to upload.")