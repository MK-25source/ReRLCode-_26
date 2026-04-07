from pathlib import Path

from src.experiments import run_all_experiments


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    summary = run_all_experiments(root)

    q = summary["baseline"]["Q-Learning"]
    s = summary["baseline"]["SARSA"]

    print("=== Baseline Comparison ===")
    print(
        f"Q-Learning: success={q['eval']['success_rate']:.3f}, "
        f"avg_reward={q['eval']['avg_reward']:.3f}, "
        f"convergence_ep={q['convergence_episode']}"
    )
    print(
        f"SARSA:      success={s['eval']['success_rate']:.3f}, "
        f"avg_reward={s['eval']['avg_reward']:.3f}, "
        f"convergence_ep={s['convergence_episode']}"
    )
    print("Results saved under: results/ and report/report.md")
