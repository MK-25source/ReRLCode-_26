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

            import numpy as np

class NegotiationEnv:
    def __init__(self, true_value=100, seller_cost=60, buyer_start=50, seller_start=150):
        self.true_value   = true_value
        self.seller_cost  = seller_cost
        self.buyer_start  = buyer_start
        self.seller_start = seller_start
        self.max_rounds   = 20
        self.threshold    = 5

    def reset(self):
        self.round        = 0
        self.buyer_offer  = self.buyer_start
        self.seller_offer = self.seller_start
        return self._get_state()

    def _get_state(self):
        return (self.buyer_offer, self.seller_offer, self.round)

    def step(self, buyer_action, seller_action):
        actions = [-10, -5, 0, 5, 10]

        self.buyer_offer  += actions[buyer_action]  * (self.true_value / 100)
        self.seller_offer -= actions[seller_action] * (self.true_value / 100)

        self.buyer_offer  = np.clip(self.buyer_offer,  self.buyer_start,  self.seller_start)
        self.seller_offer = np.clip(self.seller_offer, self.buyer_start,  self.seller_start)

        self.round += 1
        deal_price = (self.buyer_offer + self.seller_offer) / 2

        if abs(self.buyer_offer - self.seller_offer) <= self.threshold * (self.true_value / 100):
            buyer_reward  = self.true_value - deal_price
            seller_reward = deal_price - self.seller_cost
            return self._get_state(), buyer_reward, seller_reward, True

        if self.round >= self.max_rounds:
            return self._get_state(), -10, -10, True

        return self._get_state(), -1, -1, False
    

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from env import NegotiationEnv
from agents import QLearningAgent

SCENARIOS = {
    "1": {"name": "Car Deal",           "true_value": 800000, "seller_cost": 600000, "buyer_start": 500000,  "seller_start": 1000000, "currency": "Rs"},
    "2": {"name": "Salary Negotiation", "true_value": 80000,  "seller_cost": 50000,  "buyer_start": 40000,   "seller_start": 120000,  "currency": "Rs"},
    "3": {"name": "House Rent",         "true_value": 25000,  "seller_cost": 18000,  "buyer_start": 12000,   "seller_start": 35000,   "currency": "Rs"},
    "4": {"name": "Bulk Order",         "true_value": 500,    "seller_cost": 300,    "buyer_start": 200,     "seller_start": 800,     "currency": "Rs"},
    "5": {"name": "Custom",             "true_value": None,   "seller_cost": None,   "buyer_start": None,    "seller_start": None,    "currency": "Rs"},
}

print("\n" + "="*50)
print("       🤝  NEGOTIATION BOT — RL PROJECT")
print("="*50)
print("\nChoose a scenario:\n")
print("  [1] Car Deal")
print("  [2] Salary Negotiation")
print("  [3] House Rent")
print("  [4] Bulk Order")
print("  [5] Custom — enter your own values")

choice = input("\nEnter choice (1-5): ").strip()
if choice not in SCENARIOS:
    choice = "1"

S = SCENARIOS[choice]

if S["true_value"] is None:
    S["name"]         = input("What are you negotiating?: ")
    S["currency"]     = input("Currency symbol (Rs / $): ")
    S["true_value"]   = float(input("Fair price: "))
    S["seller_cost"]  = float(input("Seller minimum price: "))
    S["buyer_start"]  = float(input("Buyer opening offer: "))
    S["seller_start"] = float(input("Seller opening offer: "))

C = S["currency"]

print(f"\n✅ Scenario : {S['name']}")
print(f"   Fair Value  : {C}{S['true_value']}")
print(f"   Seller Cost : {C}{S['seller_cost']}")
print(f"   Buyer Start : {C}{S['buyer_start']}")
print(f"   Seller Start: {C}{S['seller_start']}")

env    = NegotiationEnv(S["true_value"], S["seller_cost"], S["buyer_start"], S["seller_start"])
buyer  = QLearningAgent("Buyer")
seller = QLearningAgent("Seller")

print("\n🔄 Training agents...")
rewards_log = []

for ep in range(5000):
    state = env.reset()
    done  = False
    br = sr = 0
    while not done:
        ba = buyer.act(state)
        sa = seller.act(state)
        ns, b_reward, s_reward, done = env.step(ba, sa)
        buyer.learn(state, ba, b_reward, ns)
        seller.learn(state, sa, s_reward, ns)
        br += b_reward
        sr += s_reward
        state = ns
    rewards_log.append((br, sr))

print("✅ Training done!\n")

buyer.epsilon  = 0
seller.epsilon = 0
state = env.reset()
done  = False
rounds, buyer_offers, seller_offers = [], [], []

print("="*50)
print(f"  LIVE NEGOTIATION — {S['name']}")
print("="*50)

while not done:
    ba = buyer.act(state)
    sa = seller.act(state)
    ns, b_reward, s_reward, done = env.step(ba, sa)
    rounds.append(env.round)
    buyer_offers.append(env.buyer_offer)
    seller_offers.append(env.seller_offer)
    print(f"  Round {env.round:2} | Buyer: {C}{env.buyer_offer:.0f}  →  Seller: {C}{env.seller_offer:.0f}  |  Gap: {C}{abs(env.buyer_offer - env.seller_offer):.0f}")
    state = ns

deal_price = (env.buyer_offer + env.seller_offer) / 2
deal_made  = b_reward > -10

print("="*50)
if deal_made:
    print(f"  ✅ DEAL CLOSED at {C}{deal_price:.0f}")
    print(f"  Buyer saved  : {C}{b_reward:.0f}")
    print(f"  Seller earned: {C}{s_reward:.0f}")
else:
    print("  ❌ No deal reached!")
print("="*50)
print("\n📊 Opening graph now...")

logs = np.array(rewards_log)

def smooth(arr, w=100):
    return np.convolve(arr, np.ones(w)/w, mode='valid')

fig = plt.figure(figsize=(14, 8), facecolor='#1e1e2e')
fig.suptitle(f"Negotiation Bot — {S['name']}", fontsize=18, color='white', fontweight='bold', y=0.97)

ax1 = fig.add_subplot(2, 2, 1, facecolor='#2a2a3e')
ax2 = fig.add_subplot(2, 2, 2, facecolor='#2a2a3e')
ax3 = fig.add_subplot(2, 2, 3, facecolor='#2a2a3e')
ax4 = fig.add_subplot(2, 2, 4, facecolor='#2a2a3e')

for ax in [ax1, ax2, ax3, ax4]:
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444466')

ax1.plot(smooth(logs[:,0]), color='#4fc3f7', linewidth=2, label='Buyer')
ax1.plot(smooth(logs[:,1]), color='#ffb74d', linewidth=2, label='Seller')
ax1.axhline(0, color='gray', linestyle='--', alpha=0.4)
ax1.set_title('RL Learning Curve', color='white', fontsize=11)
ax1.set_xlabel('Episodes', color='#aaaacc')
ax1.set_ylabel('Avg Reward', color='#aaaacc')
ax1.legend(facecolor='#2a2a3e', labelcolor='white')

ax2.set_xlim(0, len(rounds) + 1)
ax2.set_ylim(S["buyer_start"] * 0.8, S["seller_start"] * 1.1)
ax2.set_title('Negotiation Rounds (Animated)', color='white', fontsize=11)
ax2.set_xlabel('Round', color='#aaaacc')
ax2.set_ylabel(f'Offer ({C})', color='#aaaacc')
ax2.axhline(S["true_value"], color='white', linestyle=':', alpha=0.4, label=f'Fair Value')
ax2.legend(facecolor='#2a2a3e', labelcolor='white', fontsize=8)

buyer_line,  = ax2.plot([], [], 'o-', color='#4fc3f7', linewidth=2, label='Buyer')
seller_line, = ax2.plot([], [], 's-', color='#ffb74d', linewidth=2, label='Seller')
deal_text    = ax2.text(0.5, 0.05, '', transform=ax2.transAxes, ha='center', fontsize=11, color='#69ff47', fontweight='bold')

bar_labels = ['Buyer\nStart', 'Deal\nPrice', 'Seller\nStart', 'Fair\nValue']
bar_vals   = [S["buyer_start"], deal_price, S["seller_start"], S["true_value"]]
bar_colors = ['#4fc3f7', '#69ff47', '#ffb74d', '#ffffff']
bars = ax3.bar(bar_labels, bar_vals, color=bar_colors, alpha=0.85, width=0.5)
ax3.set_ylim(0, S["seller_start"] * 1.3)
ax3.set_title('Price Comparison', color='white', fontsize=11)
ax3.set_ylabel(f'Price ({C})', color='#aaaacc')
for bar, val in zip(bars, bar_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + S["seller_start"] * 0.02,
             f'{C}{val:.0f}', ha='center', color='white', fontsize=9, fontweight='bold')

if deal_made and b_reward > 0 and s_reward > 0:
    ax4.pie([b_reward, s_reward],
            labels=[f'Buyer\n{C}{b_reward:.0f}', f'Seller\n{C}{s_reward:.0f}'],
            colors=['#4fc3f7', '#ffb74d'], autopct='%1.0f%%',
            textprops={'color': 'white'},
            wedgeprops={'edgecolor': '#1e1e2e', 'linewidth': 2})
    ax4.set_title('Profit Split', color='white', fontsize=11)
else:
    ax4.text(0.5, 0.5, '❌ No Deal\nReached', transform=ax4.transAxes,
             ha='center', va='center', color='red', fontsize=14)
    ax4.set_title('Profit Split', color='white', fontsize=11)

def animate(i):
    i = min(i, len(rounds) - 1)
    buyer_line.set_data(rounds[:i+1], buyer_offers[:i+1])
    seller_line.set_data(rounds[:i+1], seller_offers[:i+1])
    if i == len(rounds) - 1 and deal_made:
        deal_text.set_text(f'Deal closed at {C}{deal_price:.0f}!')
    return buyer_line, seller_line, deal_text

ani = animation.FuncAnimation(fig, animate, frames=len(rounds)+5, interval=700, blit=True, repeat=False)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
# ── Win Rate Graph ───────────────────────────────────────────
print("\n🔄 Calculating win rate...")

win_rates = []
window    = 100

for i in range(len(rewards_log)):
    start = max(0, i - window)
    chunk = rewards_log[start:i+1]
    wins  = sum(1 for br, sr in chunk if br > -10)
    win_rates.append(wins / len(chunk) * 100)

fig3, ax = plt.subplots(figsize=(10, 5), facecolor='#1e1e2e')
ax.set_facecolor('#2a2a3e')
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_edgecolor('#444466')

ax.plot(win_rates, color='#ffb74d', linewidth=2, label='Deal Success Rate')
ax.axhline(50, color='gray', linestyle='--', alpha=0.4, label='50% baseline')
ax.fill_between(range(len(win_rates)), win_rates, alpha=0.15, color='#ffb74d')

ax.annotate('Agent struggling\n(mostly failing)',
            xy=(200, win_rates[200] + 3), color='white', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#3a3a5e', alpha=0.8))

ax.annotate('Agent learned!\n(mostly winning)',
            xy=(4000, win_rates[4000] + 3), color='white', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#3a3a5e', alpha=0.8))

ax.set_title(f'Win Rate Over Time — {S["name"]}',
             color='white', fontsize=13, fontweight='bold')
ax.set_xlabel('Episodes', color='#aaaacc', fontsize=11)
ax.set_ylabel('Deal Success %', color='#aaaacc', fontsize=11)
ax.set_ylim(0, 110)
ax.legend(facecolor='#2a2a3e', labelcolor='white')
plt.tight_layout()
plt.show()


# ── Q-Learning vs SARSA Comparison ──────────────────────────
print("\n🔄 Training SARSA agents for comparison...")

class SARSAAgent:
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

    def learn(self, state, action, reward, next_state, next_action):
        q_vals          = self.get_q(state)
        next_q_vals     = self.get_q(next_state)
        # SARSA uses next actual action, not max
        q_vals[action] += self.lr * (reward + self.gamma * next_q_vals[next_action] - q_vals[action])
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

sarsa_buyer  = SARSAAgent("Buyer")
sarsa_seller = SARSAAgent("Seller")
sarsa_env    = NegotiationEnv(S["true_value"], S["seller_cost"],
                               S["buyer_start"], S["seller_start"])
sarsa_log    = []

for ep in range(5000):
    state        = sarsa_env.reset()
    ba           = sarsa_buyer.act(state)
    sa           = sarsa_seller.act(state)
    done         = False
    br = sr      = 0

    while not done:
        ns, b_reward, s_reward, done = sarsa_env.step(ba, sa)
        next_ba  = sarsa_buyer.act(ns)
        next_sa  = sarsa_seller.act(ns)

        sarsa_buyer.learn(state,  ba, b_reward, ns, next_ba)
        sarsa_seller.learn(state, sa, s_reward, ns, next_sa)

        br      += b_reward
        sr      += s_reward
        state    = ns
        ba       = next_ba
        sa       = next_sa

    sarsa_log.append((br, sr))

print("✅ SARSA training done!")

# smooth both
ql_buyer_smooth    = smooth(np.array([r[0] for r in rewards_log]))
sarsa_buyer_smooth = smooth(np.array([r[0] for r in sarsa_log]))

fig4, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='#1e1e2e')
fig4.suptitle(f'Q-Learning vs SARSA — {S["name"]}',
              fontsize=15, color='white', fontweight='bold')

for ax in axes:
    ax.set_facecolor('#2a2a3e')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444466')

# Left — Buyer reward comparison
axes[0].plot(ql_buyer_smooth,    color='#4fc3f7', linewidth=2, label='Q-Learning Buyer')
axes[0].plot(sarsa_buyer_smooth, color='#69ff47', linewidth=2, label='SARSA Buyer')
axes[0].axhline(0, color='gray', linestyle='--', alpha=0.4)
axes[0].set_title('Buyer Reward — Q-Learning vs SARSA', color='white', fontsize=11)
axes[0].set_xlabel('Episodes', color='#aaaacc')
axes[0].set_ylabel('Avg Reward', color='#aaaacc')
axes[0].legend(facecolor='#2a2a3e', labelcolor='white')

# Right — Win rate comparison
ql_wins    = [1 if r[0] > -10 else 0 for r in rewards_log]
sarsa_wins = [1 if r[0] > -10 else 0 for r in sarsa_log]

axes[1].plot(smooth(np.array(ql_wins,    dtype=float)), color='#4fc3f7', linewidth=2, label='Q-Learning')
axes[1].plot(smooth(np.array(sarsa_wins, dtype=float)), color='#69ff47', linewidth=2, label='SARSA')
axes[1].set_title('Deal Success Rate — Q-Learning vs SARSA', color='white', fontsize=11)
axes[1].set_xlabel('Episodes', color='#aaaacc')
axes[1].set_ylabel('Win Rate', color='#aaaacc')
axes[1].legend(facecolor='#2a2a3e', labelcolor='white')

plt.tight_layout()
plt.show()

print("\n✅ All done! Your project is complete.")
