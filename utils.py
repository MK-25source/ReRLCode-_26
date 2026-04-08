import matplotlib.pyplot as plt
import os


def plot(scores, mean_scores):
    plt.figure(figsize=(8, 5))
    plt.clf()
    plt.title('Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Average Score')
    plt.legend()
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)


def save_plot(scores, mean_scores, filename='plot.png'):
    plt.figure(figsize=(8, 5))
    plt.clf()
    plt.title('Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Average Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
