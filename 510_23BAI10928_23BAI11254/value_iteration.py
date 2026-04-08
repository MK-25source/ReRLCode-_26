import numpy as np

def value_iteration(env, gamma=0.9, theta=0.01):
    V = np.zeros((env.size, env.size))

    while True:
        delta = 0
        for i in range(env.size):
            for j in range(env.size):
                if env.grid[i][j] == -1:
                    continue

                v = V[i][j]
                values = []

                for action in range(4):
                    env.agent_pos = [i, j]
                    next_state, reward, _ = env.step(action)
                    ni, nj = next_state
                    values.append(reward + gamma * V[ni][nj])

                V[i][j] = max(values)
                delta = max(delta, abs(v - V[i][j]))

        if delta < theta:
            break

    return V