# RL GridWorld Report: Q-Learning vs SARSA

## 1. Theory (Concise)
- **Q-Learning** is off-policy: it updates toward $\max_a Q(s',a)$ regardless of behavior policy.
- **SARSA** is on-policy: it updates toward $Q(s', a')$ where $a'$ is chosen by the current epsilon-greedy policy.
- In risky environments, Q-Learning is often more optimistic/risk-seeking, while SARSA tends to learn safer policies under exploration.

## 2. Environment
- Grid size: 6x8
- Start: (5, 0)
- Goal: (0, 7)
- Obstacles: 5
- Traps: 3
- Step penalty: -0.2
- Goal reward: 20.0
- Trap terminal: True
- Slip probability (stochastic bonus): 0.1

## 3. Training Setup
- Episodes: 800
- Max steps/episode: 200
- Baseline hyperparameters: $\alpha=0.2$, $\gamma=0.95$, $\epsilon_0=1.0$
- Epsilon decay: 0.995 (min 0.05)

## 4. Baseline Results
### Q-Learning
- Convergence episode (reward threshold): 217
- Stability (std of final rewards): 0.498
- Evaluation success rate: 1.000
- Evaluation avg reward: 17.480
- Evaluation avg steps: 13.600
- Greedy path length: 12

### SARSA
- Convergence episode (reward threshold): 199
- Stability (std of final rewards): 4.368
- Evaluation success rate: 1.000
- Evaluation avg reward: 17.480
- Evaluation avg steps: 13.600
- Greedy path length: 12

## 5. Comparative Discussion
- **Off-policy vs on-policy**: Q-Learning generally converges to the greedy target faster, while SARSA reflects behavior-policy risk during learning.
- **Risk-taking vs safety**: under exploration/noise, SARSA can prefer safer routes because it updates with the actually selected action.
- **Convergence**: Q-value delta curves show whether updates settle smoothly; lower tail variance indicates better stability.

## 6. Hyperparameter Impact
- **High $\alpha$**: faster learning but larger oscillations (instability).
- **Low $\alpha$**: slower, often smoother convergence.
- **High $\gamma$**: stronger long-term planning; may delay convergence.
- **Low $\gamma$**: short-term focus, faster but potentially suboptimal behavior.
- **High $\epsilon$**: broad exploration, slower exploitation.
- **Low $\epsilon$**: quick exploitation, risk of local optima.

See generated plots in `results/`:
- `learning_curves.png`
- `q_convergence.png`
- `final_paths.png`
- `hyperparameter_impact.png`

## 7. Conclusion
Q-Learning and SARSA both learn effective policies in GridWorld, but their update targets create different learning dynamics. The best choice depends on whether aggressive optimality (Q-Learning) or policy-consistent safety during exploration (SARSA) is preferred.
