import numpy as np
import random

class QLearningAgent:
    def __init__(self, env):
        self.env = env
        self.q_table = {}

        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.5  # start higher exploration

    def get_q(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(4)
        return self.q_table[state]

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        return np.argmax(self.get_q(state))

    def train(self, episodes=500):
        rewards = []

        for ep in range(episodes):
            state = self.env.reset()
            total_reward = 0

            for _ in range(50):
                action = self.choose_action(state)
                next_state, reward, done = self.env.step(action)

                q = self.get_q(state)
                q_next = self.get_q(next_state)

                # Q-learning update
                q[action] += self.alpha * (
                    reward + self.gamma * np.max(q_next) - q[action]
                )

                state = next_state
                total_reward += reward

                if done:
                    break

            # Epsilon decay
            self.epsilon = max(0.01, self.epsilon * 0.995)

            rewards.append(total_reward)

        return rewards