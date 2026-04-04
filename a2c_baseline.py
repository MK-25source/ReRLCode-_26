from stable_baselines3 import A2C

print("--- RUNNING A2C (POLICY-BASED BASE) ---")
env_continuous = ThermostatEnv(continuous=True)

# 1. Initialize and Train
model_pg = A2C("MlpPolicy", env_continuous, learning_rate=0.005, verbose=0)
model_pg.learn(total_timesteps=10000)

# 2. Evaluate Metrics for Policy Gradient
obs, _ = env_continuous.reset()
total_reward = 0
action_history = []
temp_errors = []

for _ in range(100):
    action, _states = model_pg.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env_continuous.step(action)
    
    total_reward += reward
    action_history.append(action[0])
    temp_errors.append(abs(20.0 - obs[0]))

# 3. Calculate Independent Results
energy_fluctuation = sum(abs(action_history[i] - action_history[i-1]) for i in range(1, len(action_history)))
avg_temp_error = sum(temp_errors) / len(temp_errors)

print(f"Policy Gradient Total Reward: {total_reward:.2f}")
print(f"Policy Gradient Action Jerkiness: {energy_fluctuation:.2f}")
print(f"Policy Gradient Average Temp Error: {avg_temp_error:.2f}°C\n")