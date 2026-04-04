"""
dqn_traffic.py — DQN Agent for Traffic Signal Control

Uses PyTorch if available, falls back to pure NumPy.
"""

import numpy as np
import random
from collections import deque
from typing import List, Tuple, Optional, Dict


# ── Replay Buffer ─────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buf.append((
            np.array(s, dtype=np.float32),
            int(a), float(r),
            np.array(ns, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s,  dtype=np.float32),
            np.array(a,  dtype=np.int64),
            np.array(r,  dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d,  dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


# ── Pure NumPy network ────────────────────────────────────────────────

class _Net:
    def __init__(self, sizes: List[int], lr: float):
        self.lr = lr
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            w = np.random.randn(sizes[i], sizes[i+1]) * np.sqrt(2.0 / sizes[i])
            self.W.append(w.astype(np.float32))
            self.b.append(np.zeros(sizes[i+1], dtype=np.float32))

    def predict(self, x: np.ndarray) -> np.ndarray:
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = x @ w + b
            if i < len(self.W) - 1:
                x = np.maximum(0, x)
        return x

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache = []
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            pre = x @ w + b
            self._cache.append((x, pre))
            is_last = i == len(self.W) - 1
            x = pre if is_last else np.maximum(0, pre)
        return x

    def backward(self, grad: np.ndarray):
        for i in reversed(range(len(self.W))):
            x_in, pre = self._cache[i]
            if i < len(self.W) - 1:
                grad = grad * (pre > 0)
            batch = x_in.shape[0]
            dw = x_in.T @ grad / batch
            db = grad.mean(axis=0)
            self.W[i] -= self.lr * np.clip(dw, -1, 1)
            self.b[i] -= self.lr * np.clip(db, -1, 1)
            grad = grad @ self.W[i].T

    def copy_from(self, other: "_Net"):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


# ── DQN Agent ─────────────────────────────────────────────────────────

TORCH_OK = False
try:
    import torch, torch.nn as nn, torch.optim as optim
    TORCH_OK = True
except ImportError:
    pass


class DQNTrafficAgent:
    """
    DQN agent with:
    - Experience replay
    - Target network (hard update)
    - Double DQN
    - Epsilon-greedy decay
    """

    def __init__(
        self,
        state_dim: int = 6,
        n_actions: int = 4,
        hidden: List[int] = None,
        lr: float = 5e-4,
        gamma: float = 0.97,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.998,
        buffer_size: int = 20_000,
        batch_size: int = 128,
        target_freq: int = 200,
        use_torch: bool = True,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.target_freq = target_freq
        self.train_steps = 0
        self.use_torch = use_torch and TORCH_OK

        if hidden is None:
            hidden = [256, 256]
        sizes = [state_dim] + hidden + [n_actions]

        if self.use_torch:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            def make_net():
                layers = []
                for i in range(len(sizes) - 1):
                    layers += [nn.Linear(sizes[i], sizes[i+1])]
                    if i < len(sizes) - 2:
                        layers += [nn.ReLU()]
                return nn.Sequential(*layers).to(self.device)

            self.online = make_net()
            self.target = make_net()
            self.target.load_state_dict(self.online.state_dict())
            self.target.eval()
            self.opt = optim.Adam(self.online.parameters(), lr=lr)
            self.loss_fn = nn.SmoothL1Loss()
        else:
            self.online = _Net(sizes, lr)
            self.target = _Net(sizes, lr)
            self.target.copy_from(self.online)

        self.buf = ReplayBuffer(buffer_size)

        # Logging
        self.ep_rewards: List[float] = []
        self.ep_queues: List[float] = []
        self.ep_throughputs: List[int] = []
        self.losses: List[float] = []

    def act(self, state: np.ndarray, train: bool = True) -> int:
        if train and random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        if self.use_torch:
            with torch.no_grad():
                x = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                return int(self.online(x).argmax().item())
        else:
            return int(np.argmax(self.online.predict(state.reshape(1, -1))[0]))

    def learn(self) -> Optional[float]:
        if len(self.buf) < self.batch_size:
            return None
        s, a, r, ns, d = self.buf.sample(self.batch_size)

        if self.use_torch:
            s  = torch.FloatTensor(s).to(self.device)
            a  = torch.LongTensor(a).to(self.device)
            r  = torch.FloatTensor(r).to(self.device)
            ns = torch.FloatTensor(ns).to(self.device)
            d  = torch.FloatTensor(d).to(self.device)

            curr_q = self.online(s).gather(1, a.unsqueeze(1)).squeeze()
            with torch.no_grad():
                best_a = self.online(ns).argmax(dim=1, keepdim=True)
                next_q = self.target(ns).gather(1, best_a).squeeze()
                tgt_q  = r + self.gamma * next_q * (1 - d)

            loss = self.loss_fn(curr_q, tgt_q)
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
            self.opt.step()
            loss_val = loss.item()
        else:
            curr_all = self.online.forward(s)
            curr_q   = curr_all[np.arange(self.batch_size), a]
            next_q_online = self.online.predict(ns)
            best_a   = np.argmax(next_q_online, axis=1)
            next_q_target = self.target.predict(ns)
            next_q   = next_q_target[np.arange(self.batch_size), best_a]
            tgt_q    = r + self.gamma * next_q * (1 - d)
            td       = tgt_q - curr_q
            grad     = np.zeros_like(curr_all)
            grad[np.arange(self.batch_size), a] = -2 * td / self.batch_size
            self.online.backward(grad)
            loss_val = float(np.mean(td**2))

        self.train_steps += 1
        if self.train_steps % self.target_freq == 0:
            if self.use_torch:
                self.target.load_state_dict(self.online.state_dict())
            else:
                self.target.copy_from(self.online)

        return loss_val

    def train(self, env, n_episodes: int = 800, verbose: bool = True, log_every: int = 100):
        print("=" * 60)
        print(f"  DQN Traffic Controller — {n_episodes} episodes")
        backend = "PyTorch" if self.use_torch else "NumPy"
        print(f"  Backend: {backend}  |  gamma={self.gamma}  batch={self.batch_size}")
        print("=" * 60)

        for ep in range(1, n_episodes + 1):
            state = env.reset()
            ep_reward, ep_losses = 0.0, []

            while True:
                action = self.act(state, train=True)
                next_state, reward, done, info = env.step(action)
                self.buf.push(state, action, reward, next_state, done)
                loss = self.learn()
                if loss is not None:
                    ep_losses.append(loss)
                state = next_state
                ep_reward += reward
                if done:
                    break

            self.eps = max(self.eps_end, self.eps * self.eps_decay)
            summary = env.get_summary()

            self.ep_rewards.append(ep_reward)
            self.ep_queues.append(summary.get("avg_total_queue", 0))
            self.ep_throughputs.append(summary.get("total_throughput", 0))
            if ep_losses:
                self.losses.append(np.mean(ep_losses))

            if verbose and ep % log_every == 0:
                avg_r  = np.mean(self.ep_rewards[-log_every:])
                avg_q  = np.mean(self.ep_queues[-log_every:])
                avg_tp = np.mean(self.ep_throughputs[-log_every:])
                print(
                    f"  Ep {ep:4d} | reward: {avg_r:+8.1f} | avg queue: {avg_q:5.2f}"
                    f" | throughput: {avg_tp:5.0f} | eps: {self.eps:.3f}"
                )

        print("=" * 60)
        return {
            "rewards": self.ep_rewards,
            "avg_queues": self.ep_queues,
            "throughputs": self.ep_throughputs,
            "losses": self.losses,
        }
