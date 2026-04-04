import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise

print("--- RUNNING FULLY OPTIMIZED DDPG (HEAVY TUNING) ---")
env_continuous = ThermostatEnv(continuous=True)

# 1. The Fix: Ornstein-Uhlenbeck Noise (Momentum Noise)
n_actions = env_continuous.action_space.shape[-1]
# Higher sigma (0.5) forces it to take big, sweeping turns of the dial early on
action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=0.5 * np.ones(n_actions))

# 2. Hyperparameter Tuning for Stability
model_ddpg = DDPG(
    "MlpPolicy", 
    env_continuous, 
    action_noise=action_noise, 
    learning_rate=0.001,       # Slower, more stable learning
    batch_size=256,            # Look at a larger chunk of memory at once
    learning_starts=1000,      # Force 1,000 steps of pure random exploration first
    verbose=0
)

# 3. Train for longer to ensure it settles on the perfect dial percentage
model_ddpg.learn(total_timesteps=30000)

# ==========================================
# EVALUATION METRICS
# ==========================================
obs, _ = env_continuous.reset()
total_reward = 0
action_history = []
temp_errors = []

for _ in range(100):
    action, _states = model_ddpg.predict(obs, deterministic=True) 
    obs, reward, done, _, _ = env_continuous.step(action)
    
    total_reward += reward
    action_history.append(action[0])
    temp_errors.append(abs(20.0 - obs[0]))

energy_fluctuation = sum(abs(action_history[i] - action_history[i-1]) for i in range(1, len(action_history)))
avg_temp_error = sum(temp_errors) / len(temp_errors)

print(f"Optimized DDPG Total Reward: {total_reward:.2f}")
print(f"Optimized DDPG Action Jerkiness (Lower is better): {energy_fluctuation:.2f}")
print(f"Optimized DDPG Average Temp Error: {avg_temp_error:.2f}°C\n")