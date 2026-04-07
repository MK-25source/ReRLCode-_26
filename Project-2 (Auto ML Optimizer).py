import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification # Naya Dataset Generator
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# ==========================================================
# 1. UPDATED ENVIRONMENT WITH NOISY DATA & SMALL STEPS
# ==========================================================
class HPOEnv(gym.Env):
    def __init__(self):
        super(HPOEnv, self).__init__()
        
        # Mushkil Dataset: 1000 samples, 20 features, aur 10% noise (flip_y)
        # Isse agent ko "Ratta" maarne mein mushkil hogi
        X, y = make_classification(
            n_samples=1000, n_features=20, n_informative=15, 
            n_redundant=5, flip_y=0.1, random_state=42
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Actions: Ab steps chhote hain (±10 estimators, ±1 depth)
        self.action_space = spaces.Discrete(4)

        # Observation State: [n_estimators, max_depth, val_accuracy, gap]
        self.observation_space = spaces.Box(low=0, high=1, shape=(4,), dtype=np.float32)

        # Initial Hyperparameters
        self.n_estimators = 50
        self.max_depth = 5
        self.current_step = 0
        self.max_steps = 30 # Episode thoda lamba kiya taaki tuning ka time mile

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.n_estimators = 50
        self.max_depth = 5
        self.current_step = 0
        return np.array([50/200, 5/20, 0.0, 0.0], dtype=np.float32), {}

    def step(self, action):
        # Action steps chhote kar diye (Chhoti tuning)
        if action == 0: self.n_estimators = min(self.n_estimators + 10, 200)
        elif action == 1: self.n_estimators = max(self.n_estimators - 10, 10)
        elif action == 2: self.max_depth = min(self.max_depth + 1, 20)
        elif action == 3: self.max_depth = max(self.max_depth - 1, 1)

        clf = RandomForestClassifier(
            n_estimators=self.n_estimators, 
            max_depth=self.max_depth, 
            n_jobs=-1, 
            random_state=42
        )
        clf.fit(self.X_train, self.y_train)
        
        train_acc = clf.score(self.X_train, self.y_train)
        val_acc = clf.score(self.X_test, self.y_test)
        gap = abs(train_acc - val_acc)

        # Reward Function (Same Lambda=0.1)
        reward = val_acc - (0.1 * gap)

        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        obs = np.array([self.n_estimators/200, self.max_depth/20, val_acc, gap], dtype=np.float32)
        return obs, reward, done, False, {}

# ==========================================================
# 2. TRAINING WITH 20,000 TIMESTEPS
# ==========================================================
if __name__ == "__main__":
    env = HPOEnv()
    env = Monitor(env)

    print("Agent ko train kar rahe hain mushkil raste par...")
    # Timesteps badha kar 20,000 kar diye hain
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)
    model.learn(total_timesteps=20000) 
    
    print("\nTraining khatam! Ab dekhte hain agent ne kya seekha...")

    obs, _ = env.reset()
    history = []
    
    for i in range(20): # 20 steps tak tuning dekhte hain
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        
        val_acc = obs[2]
        history.append(val_acc)
        
        current_est = int(obs[0] * 200)
        current_depth = int(obs[1] * 20)
        print(f"Step {i+1}: Est={current_est}, Depth={current_depth} | Val Acc: {val_acc:.4f}")

    plt.figure(figsize=(10, 5))
    plt.plot(history, marker='o', color='blue')
    plt.title("Accuracy Curve: Noisy Data Tuning (20k Steps)")
    plt.xlabel("Tuning Step")
    plt.ylabel("Validation Accuracy")
    plt.grid(True)
    plt.show()