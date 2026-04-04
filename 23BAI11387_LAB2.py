import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Environment 
env = gym.make("FrozenLake-v1", is_slippery=True)

# Parameters
alpha = 0.1
gamma = 0.99
lam = 0.9
epsilon = 0.3
episodes = 3000

n_states = env.observation_space.n
n_actions = env.action_space.n

Q = np.zeros((n_states, n_actions))
E = np.zeros((n_states, n_actions))

def choose_action(state):
    if np.random.rand() < epsilon:
        return env.action_space.sample()
    return np.argmax(Q[state])

rewards = []

# ================= TRAIN =================
for ep in range(episodes):
    state, _ = env.reset()
    action = choose_action(state)
    E.fill(0)

    done = False
    total_reward = 0

    while not done:
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        next_action = choose_action(next_state)

        td_error = reward + gamma * Q[next_state][next_action] - Q[state][action]

        E[state][action] += 1
        Q += alpha * td_error * E
        E *= gamma * lam

        state = next_state
        action = next_action
        total_reward += reward

    rewards.append(total_reward)

env.close()

# ================= GRAPH =================
# Smooth graph 
window = 100
smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')

plt.plot(smoothed)
plt.title("SARSA(λ) Frozen Lake (Smoothed)")
plt.xlabel("Episodes")
plt.ylabel("Success Rate")
plt.show()

# ================= POLICY =================
actions_map = ['←','↓','→','↑']
print("\nLearned Policy:\n")

for s in range(n_states):
    print(actions_map[np.argmax(Q[s])], end=" ")
    if (s+1) % 4 == 0:
        print()

# ================= DEMO =================
env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human")

state, _ = env.reset()
done = False

print("\nWatching trained agent...\n")

while not done:
    action = np.argmax(Q[state])
    state, _, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

env.close()