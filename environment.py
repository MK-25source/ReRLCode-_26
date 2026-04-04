import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# THE COMMON ENVIRONMENT
# ==========================================
class ThermostatEnv(gym.Env):
    def __init__(self, continuous=False):
        super(ThermostatEnv, self).__init__()
        self.continuous = continuous
        self.target_temp = 20.0
        self.outside_temp = 30.0
        self.max_steps = 100
        self.current_step = 0
        
        self.observation_space = spaces.Box(low=-10.0, high=50.0, shape=(1,), dtype=np.float32)
        
        if self.continuous:
            self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(3) # 0%, 50%, 100%

    def reset(self, seed=None):
        self.current_step = 0
        self.current_temp = np.array([30.0], dtype=np.float32)
        return self.current_temp, {}

    def step(self, action):
        self.current_step += 1
        
        if not self.continuous:
            power = 0.0 if action == 0 else (0.5 if action == 1 else 1.0)
        else:
            power = action[0]
            
        heat_leak = (self.outside_temp - self.current_temp[0]) * 0.05
        cooling = power * 2.0 
        self.current_temp[0] += heat_leak - cooling
        
        temp_penalty = -abs(self.target_temp - self.current_temp[0])
        energy_penalty = -0.5 * power
        reward = temp_penalty + energy_penalty
        
        done = self.current_step >= self.max_steps
        return self.current_temp, reward, done, False, {}