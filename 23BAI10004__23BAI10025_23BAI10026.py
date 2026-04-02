"""
===========================================================
Vision-Based Autonomous Driving using PPO (CarRacing-v2)
===========================================================

This project implements a vision-based autonomous driving agent
using Proximal Policy Optimization (PPO) in the CarRacing environment.

The agent learns continuous control:
    - Steering
    - Acceleration (Gas)
    - Braking

It uses raw pixel input and a CNN-based Actor-Critic policy.

-----------------------------------------------------------
Features:
-----------------------------------------------------------
- End-to-end learning from images
- PPO algorithm (Stable-Baselines3)
- Parallel environments for faster training
- Automatic CPU/GPU selection
- Model checkpoint saving
- Real-time evaluation (rendering)

-----------------------------------------------------------
How to Use (IMPORTANT):
-----------------------------------------------------------
Just click ▶️ RUN — no arguments needed.

To switch modes, change:
    MODE = "train"   → for training
    MODE = "eval"    → for testing

-----------------------------------------------------------
Project:
Vision-Based-Autonomous-Driving-PPO
-----------------------------------------------------------
"""

# ============================
# Imports
# ============================
import os
import gymnasium as gym
import torch
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed


# ============================
# USER CONTROL PANEL
# ============================
MODE = "train"   # 🔁 Change to "eval" to test the model


# ============================
# Configuration
# ============================
ENV_ID = "CarRacing-v2"
EVAL_ENV_ID = "CarRacing-v3"

TOTAL_TIMESTEPS = 500_000
SEED = 42

MODELS_DIR = "models"
LOGS_DIR = "logs"

MODEL_NAME = "ppo_carracing_500k_v2"
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_NAME)


# ============================
# Directory Setup
# ============================
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


# ============================
# Environment Factory
# ============================
def make_env(seed: int = 0):
    """
    Creates a monitored CarRacing environment.

    This is used for parallel environments during training
    to speed up learning.
    """
    def _init():
        env = gym.make(ENV_ID, continuous=True)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


# ============================
# Training Function
# ============================
def train():
    """
    Train a PPO agent on CarRacing-v2.

    The agent learns from raw pixel observations using a CNN.
    """

    print("\n🚀 Training Started...\n")

    # Set seed for reproducibility
    set_random_seed(SEED)

    # Select device (GPU if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create 4 parallel environments
    env = DummyVecEnv([make_env(SEED + i) for i in range(4)])

    # Initialize PPO model
    model = PPO(
        policy="CnnPolicy",       # CNN for image input
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=LOGS_DIR,
        device=device
    )

    # Save checkpoints every 50k steps
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=MODELS_DIR,
        name_prefix="ppo_carracing"
    )

    try:
        # Start training
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
            log_interval=1
        )
    finally:
        env.close()

    # Save final model
    model.save(MODEL_PATH)

    print("\n✅ Training Finished!")
    print(f"Model saved at: {MODEL_PATH}\n")


# ============================
# Evaluation Function
# ============================
def evaluate():
    """
    Run the trained agent in a visible environment.

    This will open a window showing the car driving.
    """

    print("\n🎮 Evaluation Started...\n")

    # Fix numpy compatibility issue (important)
    np.core.numeric = np.core

    # Create environment with rendering
    env = gym.make(EVAL_ENV_ID, render_mode="human", continuous=True)

    # Load trained model
    model = PPO.load(MODEL_PATH, device="cpu", print_system_info=True)

    obs, _ = env.reset()

    while True:
        # Predict action
        action, _ = model.predict(obs, deterministic=True)

        # Take step
        obs, reward, done, truncated, _ = env.step(action)

        # Reset environment if episode ends
        if done or truncated:
            obs, _ = env.reset()


# ============================
# Main Execution
# ============================
def main():
    """
    Main function that runs based on selected MODE.
    """

    if MODE == "train":
        train()
    elif MODE == "eval":
        evaluate()
    else:
        print("❌ Invalid MODE. Use 'train' or 'eval'.")


# ============================
# Run Script
# ============================
if __name__ == "__main__":
    main()