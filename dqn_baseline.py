from environment import ThermostatEnv
from stable_baselines3 import DQN

print("--- RUNNING DQN (VALUE-BASED BASE) ---")
env_discrete = ThermostatEnv(continuous=False)

# 1. Initialize and Train
model_dqn = DQN("MlpPolicy", env_discrete, learning_rate=0.01, verbose=0)
model_dqn.learn(total_timesteps=10000)

# 2. Evaluate Metrics for DQN
obs, _ = env_discrete.reset()
total_reward = 0
action_history = []
temp_errors = []

for _ in range(100):
    action, _states = model_dqn.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env_discrete.step(action)
    
    total_reward += reward
    power_used = 0.0 if action == 0 else (0.5 if action == 1 else 1.0)
    action_history.append(power_used)
    temp_errors.append(abs(20.0 - obs[0]))

# 3. Calculate Independent Results
# Jerkiness is the sum of sudden changes in AC power
energy_fluctuation = sum(abs(action_history[i] - action_history[i-1]) for i in range(1, len(action_history)))
avg_temp_error = sum(temp_errors) / len(temp_errors)

print(f"DQN Total Reward: {total_reward:.2f}")
print(f"DQN Action Jerkiness (Lower is better): {energy_fluctuation:.2f}")
print(f"DQN Average Temp Error: {avg_temp_error:.2f}°C\n")