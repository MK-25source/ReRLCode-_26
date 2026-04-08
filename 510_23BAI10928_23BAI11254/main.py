from environment import ParkingEnv
from q_learning import QLearningAgent
from sarsa import SARSAAgent
from value_iteration import value_iteration
from visualize import ParkingUI

import matplotlib.pyplot as plt
import time


# ----------- Helper Function (Smoothing Graph) -----------
def smooth(data, window=20):
    if len(data) < window:
        return data
    return [sum(data[i:i+window]) / window for i in range(len(data) - window)]


# ----------- STEP 1: Create Environment -----------
env = ParkingEnv(size=5)


# ----------- STEP 2: Train Q-Learning -----------
print("Training Q-Learning...")
q_agent = QLearningAgent(env)
q_rewards = q_agent.train(episodes=1000)


# ----------- STEP 3: Train SARSA -----------
print("\nTraining SARSA...")
sarsa_agent = SARSAAgent(env)
sarsa_rewards = sarsa_agent.train(episodes=1000)


# ----------- STEP 4: Value Iteration (MDP) -----------
print("\nRunning Value Iteration...")
V = value_iteration(env)


# ----------- STEP 5: Plot Graph -----------
plt.figure(figsize=(10, 5))

plt.plot(smooth(q_rewards), label="Q-Learning", linewidth=2)
plt.plot(smooth(sarsa_rewards), label="SARSA", linewidth=2)

plt.title("RL Algorithm Comparison (Smart Parking)")
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.legend()
plt.grid()

plt.show()


# ----------- STEP 6: GUI Simulation -----------
print("\nRunning Simulation...")

ui = ParkingUI(env)

state = env.reset()
total_reward = 0

for step in range(30):
    action = q_agent.choose_action(state)
    state, reward, done = env.step(action)

    total_reward += reward

    ui.update(
        steps=step,
        reward=total_reward,
        parked=done
    )

    time.sleep(0.4)

    if done:
        print("Car Parked Successfully 🚗")
        break

ui.root.mainloop()