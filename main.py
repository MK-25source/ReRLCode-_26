import numpy as np
import torch

from agent.dqn_agent import DQNAgent
from env.addiction_env import AddictionEnv
from simulation.user_simulator import UserSimulator
from utils.plotter import plot_behavior_prediction, plot_comprehensive_metrics, plot_user_profiles


def train_agent(episodes=60, max_steps=60, render_plots=False):
    print("🧠 Training Adaptive Digital Addiction Intervention System")
    print("=" * 60)

    env = AddictionEnv()
    agent = DQNAgent()
    user_sim = UserSimulator(num_users=5)

    rewards_history = []
    screen_times = []
    productivities = []
    actions_taken = []
    behavior_predictions = []
    actual_behaviors = []
    state_sequence = []
    epsilon_history = []
    exploration_rates = []
    exploitation_rates = []
    actions_by_episode = []
    reward_breakdown = {"base": [], "shaping": [], "final": [], "success_rate": []}

    for ep in range(episodes):
        env.user_profile = user_sim.get_current_user_profile()
        state = env.reset()

        total_reward = 0.0
        ep_screen_times = []
        ep_productivities = []
        ep_actions = []
        episode_random_actions = 0
        episode_policy_actions = 0
        episode_base_reward = 0.0
        episode_shaping_reward = 0.0
        successful_interventions = 0
        total_interventions = 0

        for _ in range(max_steps):
            action, action_info = agent.act(state, return_info=True)
            next_state, base_reward, done, _ = env.step(action)

            shaping_reward = 0.0
            user_response = user_sim.respond(action, state)
            if action in [1, 2, 3, 4]:
                total_interventions += 1
            if user_response and action in [3, 4]:
                shaping_reward += 8
                successful_interventions += 1
            elif user_response and action in [1, 2]:
                shaping_reward += 4
                successful_interventions += 1
            elif not user_response and action == 0:
                shaping_reward -= 4

            reward = base_reward + shaping_reward
            agent.train(state, action, reward, next_state, done)

            total_reward += reward
            episode_base_reward += base_reward
            episode_shaping_reward += shaping_reward
            ep_screen_times.append(float(state[1]))
            ep_productivities.append(float(state[5]))
            ep_actions.append(int(action))
            episode_random_actions += int(action_info['exploration'])
            episode_policy_actions += int(not action_info['exploration'])

            distraction_prob = agent.predict_behavior(state)
            behavior_predictions.append(float(distraction_prob))
            actual_behaviors.append(int(state[2] > 0.5))
            state_sequence.append(np.array(state, dtype=np.float32))

            if len(state_sequence) > 5000:
                state_sequence.pop(0)

            state = next_state
            if done:
                break

        rewards_history.append(float(total_reward))
        screen_times.append(float(np.mean(ep_screen_times) if ep_screen_times else 0))
        productivities.append(float(np.mean(ep_productivities) if ep_productivities else 0))
        actions_taken.extend(ep_actions)
        actions_by_episode.append(ep_actions.copy())
        epsilon_history.append(float(agent.epsilon))
        total_steps_ep = max(1, len(ep_actions))
        exploration_rates.append(float(episode_random_actions / total_steps_ep))
        exploitation_rates.append(float(episode_policy_actions / total_steps_ep))
        reward_breakdown['base'].append(float(episode_base_reward / total_steps_ep))
        reward_breakdown['shaping'].append(float(episode_shaping_reward / total_steps_ep))
        reward_breakdown['final'].append(float(total_reward / total_steps_ep))
        reward_breakdown['success_rate'].append(float(successful_interventions / max(1, total_interventions)))

        if (ep + 1) % 20 == 0:
            user_sim.switch_user()
            print(f"🔄 Switched to User {user_sim.current_user + 1}")

        if (ep + 1) % 10 == 0:
            avg_reward = np.mean(rewards_history[-10:])
            print(f"Episode {ep + 1}/{episodes} | Avg Reward: {avg_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

    print("\n🧠 Training behavior predictor...")
    agent.train_behavior_predictor(states=state_sequence, labels=actual_behaviors)

    metrics = {
        'rewards': rewards_history,
        'screen_times': screen_times,
        'productivities': productivities,
        'actions': actions_taken,
        'predictions': behavior_predictions,
        'actuals': actual_behaviors,
        'user_profiles': user_sim.users,
        'epsilon_history': epsilon_history,
        'exploration_rates': exploration_rates,
        'exploitation_rates': exploitation_rates,
        'actions_by_episode': actions_by_episode,
        'reward_breakdown': reward_breakdown,
    }

    if render_plots:
        episodes_range = list(range(len(rewards_history)))
        plot_comprehensive_metrics(episodes_range, rewards_history, screen_times, productivities, actions_taken[:500])
        if len(behavior_predictions) > 50:
            plot_behavior_prediction(actual_behaviors[:200], behavior_predictions[:200])
        plot_user_profiles(user_sim.users)

    agent.save('models/dqn_model.pth')
    print("\n💾 Model saved to models/dqn_model.pth")
    print(f"Final reward: {rewards_history[-1]:.2f} | Final productivity: {productivities[-1]:.2f} | Final screen time: {screen_times[-1]:.2f}")

    return agent, metrics


def evaluate_agent(agent, env, user_sim, episodes=10):
    print("\n🔍 Evaluating Trained Agent...")
    total_rewards = []
    original_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for ep in range(episodes):
        env.user_profile = user_sim.get_current_user_profile()
        state = env.reset()
        episode_reward = 0.0

        for _ in range(50):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)

            if user_sim.respond(action, state) and action in [3, 4]:
                reward += 8

            episode_reward += reward
            state = next_state
            if done:
                break

        total_rewards.append(float(episode_reward))
        print(f"Eval Episode {ep + 1}/{episodes} - Reward: {episode_reward:.2f}")

    agent.epsilon = original_epsilon
    avg_eval = float(np.mean(total_rewards))
    print(f"Average evaluation reward: {avg_eval:.2f}")
    return total_rewards


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    trained_agent, metrics = train_agent(episodes=60, max_steps=60, render_plots=False)

    env = AddictionEnv()
    user_sim = UserSimulator(num_users=5)
    evaluate_agent(trained_agent, env, user_sim, episodes=10)

    print("\n🚀 System Ready! Run 'streamlit run ui/dashboard.py' to launch the interactive dashboard.")