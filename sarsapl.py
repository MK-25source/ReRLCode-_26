import numpy as np
import matplotlib.pyplot as plt
import random

ROWS = 4
COLS = 12

START = (3, 0)
GOAL = (3, 11)

actions = [0, 1, 2, 3]

def step(state, action):
    r, c = state
    
    if action == 0:
        r = max(r - 1, 0)
    elif action == 1:
        r = min(r + 1, ROWS - 1)
    elif action == 2:
        c = max(c - 1, 0)
    elif action == 3:
        c = min(c + 1, COLS - 1)

    next_state = (r, c)

    if r == 3 and 1 <= c <= 10:
        return START, -100

    if next_state == GOAL:
        return next_state, 0

    return next_state, -1


def epsilon_greedy(Q, state, epsilon):
    if random.random() < epsilon:
        return random.choice(actions)
    else:
        return np.argmax(Q[state[0], state[1]])


def sarsa_lambda(alpha=0.5, gamma=0.9, lam=0.8, epsilon=0.1, episodes=500):
    
    Q = np.zeros((ROWS, COLS, 4))
    rewards = []

    for ep in range(episodes):
        state = START
        action = epsilon_greedy(Q, state, epsilon)

        E = np.zeros_like(Q)
        total_reward = 0

        while state != GOAL:
            next_state, reward = step(state, action)
            next_action = epsilon_greedy(Q, next_state, epsilon)

            total_reward += reward

            delta = reward + gamma * Q[next_state[0], next_state[1], next_action] \
                    - Q[state[0], state[1], action]

            E[state[0], state[1], action] += 1

            Q += alpha * delta * E
            E *= gamma * lam

            state = next_state
            action = next_action

        rewards.append(total_reward)

    return rewards, Q


def get_optimal_path(Q):
    state = START
    path = [state]

    while state != GOAL:
        action = np.argmax(Q[state[0], state[1]])
        state, _ = step(state, action)
        path.append(state)

        if len(path) > 50:
            break

    return path


# NEW: graphical grid plot
def plot_grid(path):
    grid = np.zeros((ROWS, COLS))

    # cliff
    for c in range(1, 11):
        grid[3][c] = -1

    # path
    for r, c in path:
        grid[r][c] = 0.5

    # start & goal
    grid[START] = 1
    grid[GOAL] = 2

    plt.figure()
    plt.imshow(grid)
    plt.title("SARSA(λ) Learned Path - Cliff Walking")
    plt.colorbar()

    # draw grid lines
    plt.xticks(np.arange(-.5, COLS, 1), [])
    plt.yticks(np.arange(-.5, ROWS, 1), [])
    plt.grid(True)

    plt.show()


# Run training
rewards, Q = sarsa_lambda()

# Plot reward curve
plt.figure()
plt.plot(rewards)
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.title("SARSA(λ) Cliff Walking Learning Curve")
plt.show()

# Plot grid
path = get_optimal_path(Q)
plot_grid(path)