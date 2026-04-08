import numpy as np
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# environment
target = 10
actions = [-1, +1]

# build neural network
model = Sequential([
    Dense(24, input_dim=1, activation='relu'),
    Dense(24, activation='relu'),
    Dense(2, activation='linear')
])

model.compile(loss='mse', optimizer=Adam(learning_rate=0.01))

# parameters
gamma = 0.9
epsilon = 0.2
episodes = 200

# training
for _ in range(episodes):
    state = 0

    while state != target:
        # choose action
        if random.random() < epsilon:
            action_idx = random.randint(0,1)
        else:
            q_vals = model.predict(np.array([[state]]), verbose=0)
            action_idx = np.argmax(q_vals[0])

        action = actions[action_idx]
        next_state = state + action

        # reward
        reward = 10 if next_state == target else -1

        # predict Q values
        target_q = model.predict(np.array([[state]]), verbose=0)
        next_q = model.predict(np.array([[next_state]]), verbose=0)

        # DQN update
        target_q[0][action_idx] = reward + gamma * np.max(next_q[0])

        # train model
        model.fit(np.array([[state]]), target_q, epochs=1, verbose=0)

        state = next_state

# testing
state = 0
path = [state]

while state != target:
    q_vals = model.predict(np.array([[state]]), verbose=0)
    action = actions[np.argmax(q_vals[0])]
    state += action
    path.append(state)

print("Learned Path:", path)