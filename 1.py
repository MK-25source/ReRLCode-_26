import numpy as np
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

target = 10
actions = [-1, +1]

model = Sequential([
    Input(shape=(1,)),
    Dense(24, activation='relu'),
    Dense(24, activation='relu'),
    Dense(2, activation='linear')
])

model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))

gamma = 0.9
agents = 3
episodes = 200

epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01

for _ in range(episodes):
    states = [0]*agents
    done = [False]*agents

    while not all(done):
        for i in range(agents):
            if done[i]:
                continue

            state = states[i]
            state_input = np.array([[state / target]])

            if random.random() < epsilon:
                action_idx = random.randint(0,1)
            else:
                q_vals = model.predict(state_input, verbose=0)
                action_idx = np.argmax(q_vals[0])

            action = actions[action_idx]
            next_state = state + action
            next_state_input = np.array([[next_state / target]])

            reward = 10 if next_state == target else -1

            target_q = model.predict(state_input, verbose=0)
            next_q = model.predict(next_state_input, verbose=0)

            if next_state == target:
                target_q[0][action_idx] = reward
            else:
                target_q[0][action_idx] = reward + gamma*np.max(next_q[0])

            model.fit(state_input, target_q, verbose=0)

            states[i] = next_state

            if next_state == target:
                done[i] = True

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# Testing
state = 0
path = [state]

while state != target:
    state_input = np.array([[state / target]])
    q_vals = model.predict(state_input, verbose=0)
    action = actions[np.argmax(q_vals[0])]
    state += action
    path.append(state)

print("Learned Path:", path)