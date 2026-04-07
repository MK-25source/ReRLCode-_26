import numpy as np
import matplotlib.pyplot as plt
import random
from pathlib import Path
import imageio

# ===== CONFIG =====
GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
INITIAL_OBSTACLES = [(1,1), (1,2), (2,1), (3,3)]
ACTIONS = [0,1,2,3]

# ===== MOVE OBSTACLES =====
def move_obstacles(obstacles):
    new_obs = []
    for r, c in obstacles:
        move = random.choice([(0,1),(0,-1),(1,0),(-1,0),(0,0)])
        nr, nc = r + move[0], c + move[1]

        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
            new_obs.append((nr, nc))
        else:
            new_obs.append((r, c))
    return new_obs

# ===== ENV STEP =====
def step(state, action, obstacles):
    obstacles = move_obstacles(obstacles)

    r, c = state
    moves = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1)
    }

    dr, dc = moves[action]
    nr, nc = r + dr, c + dc

    if nr < 0 or nr >= GRID_SIZE or nc < 0 or nc >= GRID_SIZE:
        return state, -2, False, obstacles

    new_state = (nr, nc)

    if new_state in obstacles:
        return new_state, -15, False, obstacles

    if new_state == GOAL:
        return new_state, 25, True, obstacles

    return new_state, -1, False, obstacles


def state_to_index(state):
    return state[0]*GRID_SIZE + state[1]

# ===== TRAIN =====
def train():
    q = np.zeros((GRID_SIZE*GRID_SIZE, 4))
    rewards = []

    alpha = 0.1
    gamma = 0.95
    epsilon = 1.0

    for episode in range(800):
        state = START
        obstacles = INITIAL_OBSTACLES.copy()
        total = 0

        for _ in range(100):
            s = state_to_index(state)

            if random.random() < epsilon:
                action = random.choice(ACTIONS)
            else:
                action = np.argmax(q[s])

            next_state, reward, done, obstacles = step(state, action, obstacles)
            ns = state_to_index(next_state)

            q[s][action] += alpha * (reward + gamma*np.max(q[ns]) - q[s][action])

            state = next_state
            total += reward

            if done:
                break

        rewards.append(total)
        epsilon = max(0.05, epsilon * 0.995)

    return q, rewards

# ===== RANDOM AGENT =====
def random_agent():
    state = START
    obstacles = INITIAL_OBSTACLES.copy()
    total = 0

    for _ in range(50):
        action = random.choice(ACTIONS)
        state, reward, done, obstacles = step(state, action, obstacles)
        total += reward
        if done:
            break

    return total

# ===== PATH =====
def get_path(q):
    state = START
    obstacles = INITIAL_OBSTACLES.copy()
    path = [state]

    for _ in range(50):
        s = state_to_index(state)
        action = np.argmax(q[s])
        state, _, done, obstacles = step(state, action, obstacles)
        path.append(state)
        if done:
            break

    return path

# ===== VISUALS =====
def plot_rewards(rewards):
    plt.figure()
    plt.plot(rewards)
    plt.title("Reward vs Episodes (Dynamic Environment)")
    plt.savefig("output/rewards.png")
    plt.close()

def plot_heatmap(q):
    values = np.max(q, axis=1).reshape((GRID_SIZE, GRID_SIZE))
    plt.figure()
    plt.imshow(values)
    plt.colorbar()
    plt.title("State Value Heatmap")
    plt.savefig("output/heatmap.png")
    plt.close()

def plot_path(path):
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r,c in path:
        grid[r][c] = 1
    plt.figure()
    plt.imshow(grid)
    plt.title("Path in Dynamic Environment")
    plt.savefig("output/path.png")
    plt.close()

# ===== ANIMATION =====
def animate_path(path):
    images = []
    obstacles = INITIAL_OBSTACLES.copy()

    for step_num, (r, c) in enumerate(path):
        obstacles = move_obstacles(obstacles)

        grid = np.zeros((GRID_SIZE, GRID_SIZE))

        for orow, ocol in obstacles:
            grid[orow][ocol] = -1

        grid[r][c] = 1

        plt.figure()
        plt.imshow(grid)
        plt.title(f"Step {step_num}")

        fname = f"output/frame_{step_num}.png"
        plt.savefig(fname)
        plt.close()

        images.append(imageio.imread(fname))

    imageio.mimsave("output/animation.gif", images, duration=0.5)

# ===== MAIN =====
if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)

    print("Training in dynamic environment...")
    q, rewards = train()

    path = get_path(q)

    print("\n===== RESULTS =====")
    print("RL Reward:", rewards[-1])
    print("Random Reward:", random_agent())
    print("Path:", path)

    plot_rewards(rewards)
    plot_heatmap(q)
    plot_path(path)
    animate_path(path)

    print("\nDone! Check output folder.")
