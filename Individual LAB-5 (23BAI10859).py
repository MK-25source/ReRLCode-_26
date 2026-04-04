import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import threading
import matplotlib.pyplot as plt
from matplotlib import animation
from IPython.display import HTML
import numpy as np

# 1. The Core Neural Network (With Pro-Level Initialization)
class ActorCriticNetwork(nn.Module):
    def __init__(self, input_dims, n_actions):
        super(ActorCriticNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dims, 128)
        self.actor = nn.Linear(128, n_actions)
        self.critic = nn.Linear(128, 1)

        # Orthogonal Initialization for stability
        nn.init.orthogonal_(self.fc1.weight)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        policy_dist = Categorical(F.softmax(self.actor(x), dim=-1))
        value = self.critic(x)
        return policy_dist, value

# 2. The Asynchronous Worker
class A3CWorker(threading.Thread):
    def __init__(self, global_net, global_optimizer, worker_id, env_name, global_episodes, max_episodes, results_list, lock):
        super(A3CWorker, self).__init__()
        self.worker_id = worker_id
        self.env = gym.make(env_name)
        self.local_net = ActorCriticNetwork(self.env.observation_space.shape[0], self.env.action_space.n)
        self.global_net = global_net
        self.global_optimizer = global_optimizer
        self.global_episodes = global_episodes
        self.max_episodes = max_episodes
        self.results_list = results_list
        self.lock = lock
        self.gamma = 0.99
        self.entropy_coef = 0.01 # Forces exploration

    def run(self):
        while self.global_episodes[0] < self.max_episodes:
            self.local_net.load_state_dict(self.global_net.state_dict())

            state, _ = self.env.reset()
            done = False
            score = 0
            log_probs, values, rewards, entropies = [], [], [], []

            while not done:
                state_tensor = torch.FloatTensor(state)
                policy_dist, value = self.local_net(state_tensor)

                action = policy_dist.sample()
                next_state, reward, terminated, truncated, _ = self.env.step(action.item())
                done = terminated or truncated

                log_probs.append(policy_dist.log_prob(action))
                values.append(value)
                rewards.append(torch.tensor([reward], dtype=torch.float))
                entropies.append(policy_dist.entropy())

                score += reward
                state = next_state

            # Calculate Loss
            returns = []
            G = 0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.insert(0, G)
            returns = torch.cat(returns)
            values = torch.cat(values)
            log_probs = torch.stack(log_probs)
            entropies = torch.stack(entropies)

            advantage = returns - values

            actor_loss = -(log_probs * advantage.detach()).mean() - self.entropy_coef * entropies.mean()
            critic_loss = F.mse_loss(values, returns)
            total_loss = actor_loss + 0.5 * critic_loss

            self.local_net.zero_grad()
            total_loss.backward()

            # Global Update
            with self.lock:
                self.global_optimizer.zero_grad()

                for local_param, global_param in zip(self.local_net.parameters(), self.global_net.parameters()):
                    if local_param.grad is not None:
                        global_param.grad = local_param.grad.clone()

                # Gradient Clipping
                torch.nn.utils.clip_grad_norm_(self.global_net.parameters(), max_norm=0.5)

                self.global_optimizer.step()

                self.global_episodes[0] += 1
                self.results_list.append((self.global_episodes[0], score))

                if self.global_episodes[0] % 100 == 0:
                    print(f"Worker {self.worker_id} | Global Episode: {self.global_episodes[0]} | Score: {score}")

        self.env.close()

# 3. Main Execution
if __name__ == '__main__':
    env_name = 'CartPole-v1'
    temp_env = gym.make(env_name)
    input_dims = temp_env.observation_space.shape[0]
    n_actions = temp_env.action_space.n
    temp_env.close()

    global_net = ActorCriticNetwork(input_dims, n_actions)
    global_net.share_memory()

    global_optimizer = optim.Adam(global_net.parameters(), lr=0.001)

    global_episodes = [0]

    # --- UPDATED: Extended training time to reach mastery ---
    max_episodes = 2500
    results_list = []
    num_workers = 4
    global_lock = threading.Lock()

    print(f"Starting Final A3C Training Run ({max_episodes} Episodes)...")
    workers = [A3CWorker(global_net, global_optimizer, i, env_name, global_episodes, max_episodes, results_list, global_lock) for i in range(num_workers)]

    for worker in workers: worker.start()
    for worker in workers: worker.join()

    print("Training Complete! Generating Graph and Video...")

    # 4. Plot Results
    results_list.sort(key=lambda x: x[0])
    episodes = [x[0] for x in results_list]
    scores = [x[1] for x in results_list]

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, scores, color='blue', alpha=0.3, label='Raw Score')

    smoothed_scores = [np.mean(scores[max(0, i-20):i+1]) for i in range(len(scores))]
    plt.plot(episodes, smoothed_scores, color='red', linewidth=2.5, label='20-Episode Moving Average')

    plt.title('Final A3C Performance on CartPole')
    plt.xlabel('Global Episode')
    plt.ylabel('Score (Time Steps Balanced)')
    plt.axhline(y=500, color='green', linestyle='--', linewidth=2, label='Perfect Score (500)')
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.show()

    # 5. Generate Video Visualizer
    def display_trained_agent(model, env_name='CartPole-v1'):
        render_env = gym.make(env_name, render_mode='rgb_array')
        state, _ = render_env.reset()
        frames = []
        done = False

        while not done:
            frames.append(render_env.render())
            state_tensor = torch.FloatTensor(state)

            with torch.no_grad():
                policy_dist, _ = model(state_tensor)
                # Take the best possible action determined by the fully trained AI
                action = torch.argmax(policy_dist.probs).item()

            state, _, terminated, truncated, _ = render_env.step(action)
            done = terminated or truncated

        render_env.close()

        fig = plt.figure(figsize=(6, 4))
        plt.axis('off')
        im = plt.imshow(frames[0])

        def animate(i):
            im.set_array(frames[i])
            return [im]

        anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=30, blit=True)
        plt.close()
        return HTML(anim.to_jshtml())

    video_html = display_trained_agent(global_net)
    display(video_html)