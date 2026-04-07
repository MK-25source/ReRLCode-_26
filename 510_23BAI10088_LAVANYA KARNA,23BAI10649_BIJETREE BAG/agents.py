import numpy as np

class QLearningAgent:
    def __init__(self, name, n_actions=5):
        self.name          = name
        self.n_actions     = n_actions
        self.q_table       = {}
        self.lr            = 0.1
        self.gamma         = 0.95
        self.epsilon       = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min   = 0.01

    def get_q(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions)
        return self.q_table[state]

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.get_q(state))

    def learn(self, state, action, reward, next_state):
        q_vals               = self.get_q(state)
        next_q_vals          = self.get_q(next_state)
        q_vals[action]      += self.lr * (reward + self.gamma * np.max(next_q_vals) - q_vals[action])
        if self.epsilon > self.epsilon_min:
            self.epsilon    *= self.epsilon_decay