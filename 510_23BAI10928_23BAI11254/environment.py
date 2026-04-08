import numpy as np

class ParkingEnv:
    def __init__(self, size=5):
        self.size = size
        self.reset()

    def reset(self):
        # Fixed grid (no randomness)
        self.grid = np.zeros((self.size, self.size))

        # Fixed obstacles (stable learning)
        self.grid[1][2] = -1
        self.grid[2][2] = -1
        self.grid[3][1] = -1

        # Start position
        self.agent_pos = [0, 0]

        # Goal position
        self.goal = [self.size - 1, self.size - 1]

        return tuple(self.agent_pos)

    def is_valid(self, pos):
        x, y = pos
        if x < 0 or y < 0 or x >= self.size or y >= self.size:
            return False
        if self.grid[x][y] == -1:
            return False
        return True

    def step(self, action):
        moves = [(-1,0),(1,0),(0,-1),(0,1)]
        move = moves[action]

        new_pos = [self.agent_pos[0] + move[0], self.agent_pos[1] + move[1]]

        # Distance function
        def distance(pos):
            return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

        old_distance = distance(self.agent_pos)

        reward = -1

        if self.is_valid(new_pos):
            self.agent_pos = new_pos
            new_distance = distance(self.agent_pos)

            # Strong reward shaping
            if new_distance < old_distance:
                reward += 5
            else:
                reward -= 2

            if self.agent_pos == self.goal:
                reward = 100
                done = True
            else:
                done = False
        else:
            reward = -10
            done = False

        return tuple(self.agent_pos), reward, done