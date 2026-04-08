import os

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _ensure_parent_dir(save_path):
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)


def plot_rewards(rewards, save_path="logs/rewards.png", show=False):
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, linewidth=2)
    plt.title("Reward over Episodes - RL Training Progress")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, alpha=0.3)

    if save_path:
        _ensure_parent_dir(save_path)
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_comprehensive_metrics(episodes, rewards, screen_times, productivities, actions_taken, save_path="logs/comprehensive_metrics.html", show=False):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Training Rewards", "Screen Time Reduction", "Productivity Improvement", "Action Distribution"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}], [{"secondary_y": False}, {"secondary_y": False}]],
    )

    fig.add_trace(go.Scatter(x=episodes, y=rewards, mode='lines', name='Rewards', line=dict(color='blue', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=episodes, y=screen_times, mode='lines', name='Avg Screen Time', line=dict(color='red', width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=episodes, y=productivities, mode='lines', name='Avg Productivity', line=dict(color='green', width=2)), row=2, col=1)

    action_counts = np.bincount(actions_taken, minlength=5) if len(actions_taken) > 0 else np.zeros(5)
    action_labels = ['Observe', 'Gentle Reminder', 'Suggest Break', 'Priority Reminder', 'Productive Task']
    fig.add_trace(go.Bar(x=action_labels, y=action_counts, name='Actions', marker_color=['gray', 'yellow', 'orange', 'red', 'green']), row=2, col=2)

    fig.update_layout(height=800, title_text="🧠 Adaptive Digital Addiction Intervention - Performance Metrics", showlegend=False)

    if save_path:
        _ensure_parent_dir(save_path)
        fig.write_html(save_path)
    if show:
        fig.show()
    return fig


def plot_behavior_prediction(actual_distractions, predicted_distractions, save_path="logs/behavior_prediction.png", show=False):
    plt.figure(figsize=(12, 6))
    plt.plot(actual_distractions, label='Actual Distractions', alpha=0.7)
    plt.plot(predicted_distractions, label='LSTM Predictions', alpha=0.7)
    plt.title("LSTM Behavior Prediction Accuracy")
    plt.xlabel("Time Steps")
    plt.ylabel("Distraction Probability")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        _ensure_parent_dir(save_path)
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_user_profiles(user_profiles, save_path="logs/user_profiles.png", show=False):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Multi-User Profile Analysis")

    addiction_levels = [p['addiction_level'] for p in user_profiles]
    willpower_levels = [p['willpower'] for p in user_profiles]
    productivity_prefs = [p['productivity_preference'] for p in user_profiles]
    time_sensitivities = [p['time_sensitivity'] for p in user_profiles]

    axes[0, 0].bar(range(len(user_profiles)), addiction_levels, color='red', alpha=0.7)
    axes[0, 0].set_title("Addiction Levels")
    axes[0, 0].set_ylabel("Level")

    axes[0, 1].bar(range(len(user_profiles)), willpower_levels, color='blue', alpha=0.7)
    axes[0, 1].set_title("Willpower Levels")

    axes[1, 0].bar(range(len(user_profiles)), productivity_prefs, color='green', alpha=0.7)
    axes[1, 0].set_title("Productivity Preferences")
    axes[1, 0].set_ylabel("Preference")

    axes[1, 1].bar(range(len(user_profiles)), time_sensitivities, color='purple', alpha=0.7)
    axes[1, 1].set_title("Time Sensitivity")

    plt.tight_layout()
    if save_path:
        _ensure_parent_dir(save_path)
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()