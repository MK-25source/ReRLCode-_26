import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, x):
        return self.net(x)


class BehaviorLSTM(nn.Module):
    def __init__(self, state_size, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=state_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.fc(last_hidden)


class BehaviorPredictor:
    def __init__(self, state_size, sequence_length=10):
        self.sequence_length = sequence_length
        self.state_size = state_size
        self.device = torch.device('cpu')
        self.model = BehaviorLSTM(state_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.BCEWithLogitsLoss()

    def _prepare_sequence(self, state_sequence):
        if len(state_sequence) < self.sequence_length:
            padding = [np.zeros(self.state_size, dtype=np.float32)] * (self.sequence_length - len(state_sequence))
            state_sequence = padding + list(state_sequence)
        return np.array(state_sequence[-self.sequence_length:], dtype=np.float32)

    def predict_distraction(self, state_sequence):
        self.model.eval()
        sequence = self._prepare_sequence(state_sequence)
        state_tensor = torch.tensor(sequence, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(state_tensor)
            probability = torch.sigmoid(logits).item()
        self.model.train()
        return float(probability)

    def fit(self, states, labels, epochs=3):
        sequences = []
        seq_labels = []

        for i in range(len(states) - self.sequence_length):
            sequences.append(states[i:i + self.sequence_length])
            seq_labels.append(labels[i + self.sequence_length])

        if len(sequences) < 10:
            return

        X = torch.tensor(np.array(sequences, dtype=np.float32), dtype=torch.float32, device=self.device)
        y = torch.tensor(np.array(seq_labels, dtype=np.float32).reshape(-1, 1), dtype=torch.float32, device=self.device)

        self.model.train()
        for _ in range(epochs):
            logits = self.model(X)
            loss = self.criterion(logits, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


class DQNAgent:
    def __init__(self, state_size=6, action_size=5):
        self.state_size = state_size
        self.action_size = action_size

        self.model = DQN(self.state_size, self.action_size)
        self.target_model = DQN(self.state_size, self.action_size)
        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()

        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.update_target_every = 10

        self.replay_buffer = deque(maxlen=10000)
        self.batch_size = 64
        self.behavior_predictor = BehaviorPredictor(self.state_size)
        self.state_history = []
        self.episode_count = 0

    def act(self, state, return_info=False):
        q_values = self.get_q_values(state)
        exploration = np.random.rand() < self.epsilon

        if exploration:
            action = random.randint(0, self.action_size - 1)
        else:
            action = int(np.argmax(q_values))

        if return_info:
            return action, {"exploration": exploration, "q_values": q_values}
        return action

    def get_q_values(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor).squeeze(0).cpu().numpy()
        return [float(v) for v in q_values]

    def remember(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self, state, action, reward, next_state, done):
        self.remember(state, action, reward, next_state, done)

        if len(self.replay_buffer) < self.batch_size:
            return

        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

        if self.episode_count % self.update_target_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def predict_behavior(self, state):
        self.state_history.append(np.array(state, dtype=np.float32))
        if len(self.state_history) > 200:
            self.state_history.pop(0)
        return self.behavior_predictor.predict_distraction(self.state_history)

    def train_behavior_predictor(self, states, labels):
        self.behavior_predictor.fit(states, labels, epochs=3)

    def adapt_from_feedback(self, state, action, reward, next_state, done=False, steps=8):
        state_array = np.array(state, dtype=np.float32)
        next_state_array = np.array(next_state, dtype=np.float32)

        state_tensor = torch.tensor(state_array, dtype=torch.float32).unsqueeze(0)
        next_state_tensor = torch.tensor(next_state_array, dtype=torch.float32).unsqueeze(0)
        action_tensor = torch.tensor([action], dtype=torch.long)
        reward_tensor = torch.tensor([reward], dtype=torch.float32)
        done_tensor = torch.tensor([float(done)], dtype=torch.float32)

        pre_update_q = self.get_q_values(state_array)
        self.remember(state_array, action, reward, next_state_array, done)

        self.model.train()
        last_loss = 0.0
        for _ in range(max(1, steps)):
            current_q = self.model(state_tensor).gather(1, action_tensor.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                max_next_q = self.target_model(next_state_tensor).max(1)[0]
                target_q = reward_tensor + (1 - done_tensor) * self.gamma * max_next_q

            loss = self.criterion(current_q, target_q)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            last_loss = float(loss.item())

        self.episode_count += 1
        if self.episode_count % self.update_target_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        post_update_q = self.get_q_values(state_array)
        return {
            'loss': last_loss,
            'pre_q_values': pre_update_q,
            'post_q_values': post_update_q,
            'delta_q_values': [post - pre for pre, post in zip(pre_update_q, post_update_q)],
        }

    def save(self, model_path='models/dqn_model.pth'):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(self.model.state_dict(), model_path)

    def load(self, model_path='models/dqn_model.pth'):
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            self.target_model.load_state_dict(self.model.state_dict())
            self.model.eval()
            self.epsilon = 0.05
            return True
        except Exception:
            return False