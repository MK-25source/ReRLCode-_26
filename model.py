import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

class DuelingQNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        x = F.relu(self.linear1(x))
        val = self.value_stream(x)
        adv = self.advantage_stream(x)
        return val + (adv - adv.mean(dim=1, keepdim=True))

    def save(self, file_name='model.pth', n_games=0):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        checkpoint = {
            "model_state": self.state_dict(),
            "n_games": n_games
        }
        torch.save(checkpoint, file_name)

    def load(self, file_name='model.pth'):
        model_folder_path = './model'
        file_name = os.path.join(model_folder_path, file_name)
        if os.path.exists(file_name):
            try:
                checkpoint = torch.load(file_name)
                if isinstance(checkpoint, dict) and "model_state" in checkpoint:
                    self.load_state_dict(checkpoint["model_state"])
                    return checkpoint["n_games"]
            except:
                return 0
        return 0

class QTrainer:
    def __init__(self, model, target_model, lr, gamma):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.target_model = target_model # <--- NEW: Store the Teacher
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)

        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # Get current Q values from Main Model (Student)
        pred = self.model(state)

        target = pred.clone()
        
        # Get next Q values from Target Model (Teacher)
        # We use no_grad() because we don't want to update the teacher yet
        with torch.no_grad():
            next_pred = self.target_model(next_state)
        
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Standard DQN Formula using the Teacher's prediction
                Q_new = reward[idx] + self.gamma * torch.max(next_pred[idx])

            target[idx][torch.argmax(action[idx]).item()] = Q_new
    
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()

        self.optimizer.step()