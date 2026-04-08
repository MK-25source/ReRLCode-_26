"""
Pygame real-time visualisation of the traffic intersection.

Usage:
    python visualize.py --agent dqn --traffic medium
    python visualize.py --agent fixed --traffic high
    python visualize.py --compare --agent dqn --traffic medium --fps 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import pygame
except ImportError:
    print("pygame is required for visualisation. Install it with: pip install pygame")
    sys.exit(1)

from traffic_env import TrafficEnv, GREEN_DIRS


# ── Colour palette ───────────────────────────────────────────────────
BG           = (15, 23, 42)       # slate-900
ROAD         = (30, 41, 59)       # slate-800
ROAD_LINE    = (71, 85, 105)      # slate-600
GREEN_LIGHT  = (52, 211, 153)     # emerald-400
RED_LIGHT    = (248, 113, 113)    # red-400
YELLOW_LIGHT = (251, 191, 36)     # amber-400
CAR_NS       = (56, 189, 248)     # sky-400
CAR_EW       = (244, 114, 182)    # pink-400
TEXT_COL     = (226, 232, 240)    # slate-200
PANEL_BG     = (30, 41, 59, 200)  # semi-transparent
WHITE        = (255, 255, 255)


# ── Constants ────────────────────────────────────────────────────────
WIDTH, HEIGHT = 800, 800
ROAD_W = 100
CENTRE = WIDTH // 2
DEFAULT_FPS = 10
MIN_FPS = 1
MAX_FPS = 30


def draw_intersection(screen):
    """Draw the 4-way intersection roads."""
    # Vertical road (NS)
    pygame.draw.rect(screen, ROAD, (CENTRE - ROAD_W // 2, 0, ROAD_W, HEIGHT))
    # Horizontal road (EW)
    pygame.draw.rect(screen, ROAD, (0, CENTRE - ROAD_W // 2, WIDTH, ROAD_W))

    # Centre dashed lines
    for y in range(0, HEIGHT, 30):
        pygame.draw.line(screen, ROAD_LINE, (CENTRE, y), (CENTRE, y + 15), 2)
    for x in range(0, WIDTH, 30):
        pygame.draw.line(screen, ROAD_LINE, (x, CENTRE), (x + 15, CENTRE), 2)


def draw_traffic_lights(screen, phase):
    """Draw traffic lights near the intersection centre."""
    r = 14
    positions = {
        "N": (CENTRE - ROAD_W // 2 - 25, CENTRE - ROAD_W // 2 - 25),
        "S": (CENTRE + ROAD_W // 2 + 25, CENTRE + ROAD_W // 2 + 25),
        "E": (CENTRE + ROAD_W // 2 + 25, CENTRE - ROAD_W // 2 - 25),
        "W": (CENTRE - ROAD_W // 2 - 25, CENTRE + ROAD_W // 2 + 25),
    }
    green_dirs = GREEN_DIRS[phase]
    for d, pos in positions.items():
        if d in green_dirs:
            col = GREEN_LIGHT
        else:
            col = RED_LIGHT
        # Glow effect
        glow = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*col, 60), (r * 2, r * 2), r * 2)
        screen.blit(glow, (pos[0] - r * 2, pos[1] - r * 2))
        pygame.draw.circle(screen, col, pos, r)


def _draw_car(screen, x, y, w, h, body_col, horizontal=False):
    """Draw a tiny stylized car with wheels and windows."""
    body = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, body_col, body, border_radius=4)

    # Windshield/cabin
    if horizontal:
        cabin = pygame.Rect(x + int(w * 0.25), y + 2, int(w * 0.5), h - 4)
        wheel_r = 2
        wheels = [
            (x + int(w * 0.2), y + h + 1),
            (x + int(w * 0.8), y + h + 1),
            (x + int(w * 0.2), y - 1),
            (x + int(w * 0.8), y - 1),
        ]
    else:
        cabin = pygame.Rect(x + 2, y + int(h * 0.25), w - 4, int(h * 0.5))
        wheel_r = 2
        wheels = [
            (x - 1, y + int(h * 0.2)),
            (x - 1, y + int(h * 0.8)),
            (x + w + 1, y + int(h * 0.2)),
            (x + w + 1, y + int(h * 0.8)),
        ]

    pygame.draw.rect(screen, (185, 222, 255), cabin, border_radius=3)
    for wx, wy in wheels:
        pygame.draw.circle(screen, (20, 27, 45), (wx, wy), wheel_r)


def draw_vehicles(screen, queues):
    """Draw vehicle queues as small car sprites."""
    ns_w, ns_h = 12, 20
    ew_w, ew_h = 20, 12
    gap = 4

    # North queue (vehicles coming from north, stacking upwards from centre)
    n_count = int(min(queues["N"], 25))
    for i in range(n_count):
        x = CENTRE - ROAD_W // 4 - ns_w // 2
        y = CENTRE - ROAD_W // 2 - 30 - i * (ns_h + gap)
        _draw_car(screen, x, y, ns_w, ns_h, CAR_NS, horizontal=False)

    # South queue (stacking downwards)
    s_count = int(min(queues["S"], 25))
    for i in range(s_count):
        x = CENTRE + ROAD_W // 4 - ns_w // 2
        y = CENTRE + ROAD_W // 2 + 30 + i * (ns_h + gap)
        _draw_car(screen, x, y, ns_w, ns_h, CAR_NS, horizontal=False)

    # East queue (stacking rightward)
    e_count = int(min(queues["E"], 25))
    for i in range(e_count):
        x = CENTRE + ROAD_W // 2 + 30 + i * (ew_w + gap)
        y = CENTRE - ROAD_W // 4 - ew_h // 2
        _draw_car(screen, x, y, ew_w, ew_h, CAR_EW, horizontal=True)

    # West queue (stacking leftward)
    w_count = int(min(queues["W"], 25))
    for i in range(w_count):
        x = CENTRE - ROAD_W // 2 - 30 - i * (ew_w + gap) - ew_w
        y = CENTRE + ROAD_W // 4 - ew_h // 2
        _draw_car(screen, x, y, ew_w, ew_h, CAR_EW, horizontal=True)


def draw_hud(screen, font, step, phase, queues, waiting, reward, agent_name):
    """Draw the heads-up display panel."""
    panel = pygame.Surface((220, 220), pygame.SRCALPHA)
    panel.fill((30, 41, 59, 210))
    screen.blit(panel, (10, 10))

    phase_label = "NS Green" if phase == 0 else "EW Green"
    lines = [
        f"Agent: {agent_name}",
        f"Step:  {step}",
        f"Phase: {phase_label}",
        f"",
        f"N queue: {queues['N']:.0f}   S: {queues['S']:.0f}",
        f"E queue: {queues['E']:.0f}   W: {queues['W']:.0f}",
        f"",
        f"Total Wait: {sum(waiting.values()):.0f}",
        f"Reward:     {reward:.1f}",
    ]
    for i, line in enumerate(lines):
        surf = font.render(line, True, TEXT_COL)
        screen.blit(surf, (20, 18 + i * 22))


def draw_controls_hud(screen, font, fps, paused, compare_mode):
    """Draw keyboard controls and speed status."""
    panel = pygame.Surface((390, 148), pygame.SRCALPHA)
    panel.fill((30, 41, 59, 210))
    screen.blit(panel, (WIDTH - 400, 10))

    lines = [
        f"Speed (FPS): {fps}",
        f"Paused: {'Yes' if paused else 'No'}",
        "[+] faster   [-] slower",
        "[Space] pause/resume",
        "[N] next step when paused",
        "[R] restart   [ESC] quit",
    ]
    if compare_mode:
        lines.append("Mode: Side-by-side RL vs Fixed")
    else:
        lines.append("Mode: Single controller")

    for i, line in enumerate(lines):
        surf = font.render(line, True, TEXT_COL)
        screen.blit(surf, (WIDTH - 390, 18 + i * 20))


def draw_direction_labels(screen, font_big):
    """Draw N / S / E / W labels."""
    for label, pos in [("N", (CENTRE - 8, 20)), ("S", (CENTRE - 8, HEIGHT - 40)),
                       ("E", (WIDTH - 35, CENTRE - 10)), ("W", (15, CENTRE - 10))]:
        surf = font_big.render(label, True, ROAD_LINE)
        screen.blit(surf, pos)


def _load_controller(agent_name: str, results_dir: Path):
    """Load controller and return (controller, display_name)."""
    if agent_name == "fixed":
        from fixed_time_controller import FixedTimeController
        return FixedTimeController(), "Fixed-Time"

    if agent_name == "qlearning":
        from q_learning_agent import QLearningAgent
        controller = QLearningAgent()
        controller.load(results_dir / "qlearning_model.json")
        controller.epsilon = 0.0
        return controller, "Q-Learning"

    from dqn_agent import DQNAgent
    controller = DQNAgent()
    controller.load(results_dir / "dqn_model.pt")
    controller.epsilon = 0.0
    return controller, "DQN"


def _restart_single(env, controller, seed):
    """Reset env and controller state for single-agent mode."""
    state, _ = env.reset(seed=seed)
    if hasattr(controller, "reset"):
        controller.reset()
    return state, 0.0, False


def _restart_compare(rl_env, fixed_env, rl_controller, fixed_controller, seed):
    """Reset both environments/controllers for compare mode."""
    rl_state, _ = rl_env.reset(seed=seed)
    fixed_state, _ = fixed_env.reset(seed=seed)
    if hasattr(rl_controller, "reset"):
        rl_controller.reset()
    if hasattr(fixed_controller, "reset"):
        fixed_controller.reset()
    return rl_state, fixed_state, 0.0, 0.0, False, False


def _draw_comparison_summary(screen, font, font_big, rl_env, fixed_env, rl_reward, fixed_reward, rl_name):
    """Draw quick metric deltas for side-by-side mode."""
    panel = pygame.Surface((WIDTH - 20, 80), pygame.SRCALPHA)
    panel.fill((30, 41, 59, 210))
    screen.blit(panel, (10, HEIGHT - 90))

    rl_avg_wait = rl_env._episode_total_wait_steps / max(1, rl_env.step_count)
    fx_avg_wait = fixed_env._episode_total_wait_steps / max(1, fixed_env.step_count)
    rl_avg_q = rl_env._episode_total_queue / max(1, rl_env.step_count)
    fx_avg_q = fixed_env._episode_total_queue / max(1, fixed_env.step_count)

    wait_delta = fx_avg_wait - rl_avg_wait
    queue_delta = fx_avg_q - rl_avg_q

    title = font_big.render(f"{rl_name} vs Fixed-Time (same traffic seed)", True, WHITE)
    screen.blit(title, (20, HEIGHT - 84))

    line = (
        f"Wait delta (Fixed - RL): {wait_delta:+.2f}   "
        f"Queue delta: {queue_delta:+.2f}   "
        f"Reward RL: {rl_reward:.1f}   Reward Fixed: {fixed_reward:.1f}"
    )
    screen.blit(font.render(line, True, TEXT_COL), (20, HEIGHT - 52))


def _render_scene(surface, font, font_big, env, total_reward, display_name):
    """Draw one full intersection scene to a surface."""
    surface.fill(BG)
    draw_intersection(surface)
    draw_direction_labels(surface, font_big)
    draw_traffic_lights(surface, env.phase)
    draw_vehicles(surface, env.queues)
    draw_hud(surface, font, env.step_count, env.phase, env.queues,
             env.wait_counters, total_reward, display_name)


def _run_single_mode(screen, clock, font, font_big, agent_name, traffic, results_dir, fps, seed):
    """Render one controller in a single intersection view."""
    env = TrafficEnv(traffic_profile=traffic, seed=seed)
    controller, display_name = _load_controller(agent_name, results_dir)

    state, total_reward, done = _restart_single(env, controller, seed)
    running = True
    paused = False

    while running:
        step_once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                state, total_reward, done = _restart_single(env, controller, seed)
                paused = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                paused = not paused
            if event.type == pygame.KEYDOWN and event.key == pygame.K_n and paused:
                step_once = True
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                fps = max(MIN_FPS, fps - 1)
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                fps = min(MAX_FPS, fps + 1)

        if not paused or step_once:
            if not done:
                action = controller.select_action(state, training=False)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated

        screen.fill(BG)
        draw_intersection(screen)
        draw_direction_labels(screen, font_big)
        draw_traffic_lights(screen, env.phase)
        draw_vehicles(screen, env.queues)
        draw_hud(screen, font, env.step_count, env.phase, env.queues,
                 env.wait_counters, total_reward, display_name)
        draw_controls_hud(screen, font, fps, paused, compare_mode=False)

        if done:
            msg = font_big.render("Episode Done - Press R to restart, ESC to quit", True, YELLOW_LIGHT)
            screen.blit(msg, (WIDTH // 2 - msg.get_width() // 2, HEIGHT - 50))

        pygame.display.flip()
        clock.tick(fps)


def _run_compare_mode(screen, clock, font, font_big, agent_name, traffic, results_dir, fps, seed):
    """Render RL and fixed-time controllers side-by-side with matched traffic."""
    rl_env = TrafficEnv(traffic_profile=traffic, seed=seed)
    fixed_env = TrafficEnv(traffic_profile=traffic, seed=seed)

    rl_controller, rl_name = _load_controller(agent_name, results_dir)
    from fixed_time_controller import FixedTimeController
    fixed_controller = FixedTimeController()

    (rl_state, fixed_state, rl_reward, fixed_reward,
     rl_done, fixed_done) = _restart_compare(rl_env, fixed_env, rl_controller, fixed_controller, seed)

    left_target = (WIDTH // 2, HEIGHT - 95)
    right_target = (WIDTH // 2, HEIGHT - 95)
    rl_full = pygame.Surface((WIDTH, HEIGHT))
    fixed_full = pygame.Surface((WIDTH, HEIGHT))

    running = True
    paused = False

    while running:
        step_once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                (rl_state, fixed_state, rl_reward, fixed_reward,
                 rl_done, fixed_done) = _restart_compare(
                    rl_env, fixed_env, rl_controller, fixed_controller, seed
                )
                paused = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                paused = not paused
            if event.type == pygame.KEYDOWN and event.key == pygame.K_n and paused:
                step_once = True
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                fps = max(MIN_FPS, fps - 1)
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                fps = min(MAX_FPS, fps + 1)

        if not paused or step_once:
            if not rl_done:
                rl_action = rl_controller.select_action(rl_state, training=False)
                rl_state, reward, terminated, truncated, _ = rl_env.step(rl_action)
                rl_reward += reward
                rl_done = terminated or truncated

            if not fixed_done:
                fixed_action = fixed_controller.select_action(fixed_state, training=False)
                fixed_state, reward, terminated, truncated, _ = fixed_env.step(fixed_action)
                fixed_reward += reward
                fixed_done = terminated or truncated

        _render_scene(rl_full, font, font_big, rl_env, rl_reward, rl_name)
        _render_scene(fixed_full, font, font_big, fixed_env, fixed_reward, "Fixed-Time")

        left = pygame.transform.smoothscale(rl_full, left_target)
        right = pygame.transform.smoothscale(fixed_full, right_target)

        screen.fill(BG)
        screen.blit(left, (0, 0))
        screen.blit(right, (WIDTH // 2, 0))
        pygame.draw.line(screen, ROAD_LINE, (WIDTH // 2, 0), (WIDTH // 2, HEIGHT - 95), 2)
        draw_controls_hud(screen, font, fps, paused, compare_mode=True)
        _draw_comparison_summary(screen, font, font_big, rl_env, fixed_env, rl_reward, fixed_reward, rl_name)

        if rl_done and fixed_done:
            msg = font_big.render("Both Episodes Done - Press R to restart, ESC to quit", True, YELLOW_LIGHT)
            screen.blit(msg, (WIDTH // 2 - msg.get_width() // 2, HEIGHT - 120))

        pygame.display.flip()
        clock.tick(fps)


# ── Main visualisation loop ──────────────────────────────────────────
def run_visualisation(agent_name: str, traffic: str, results_dir: Path,
                      compare: bool = False, fps: int = DEFAULT_FPS, seed: int = 42):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Adaptive Traffic Signal Control - RL Visualisation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    font_big = pygame.font.SysFont("consolas", 22, bold=True)

    fps = max(MIN_FPS, min(MAX_FPS, fps))

    if compare:
        _run_compare_mode(screen, clock, font, font_big, agent_name, traffic, results_dir, fps, seed)
    else:
        _run_single_mode(screen, clock, font, font_big, agent_name, traffic, results_dir, fps, seed)

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Visualise traffic signal controller")
    parser.add_argument("--agent", choices=["qlearning", "dqn", "fixed"], default="dqn")
    parser.add_argument("--traffic", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--compare", action="store_true",
                        help="Side-by-side RL agent vs fixed-time controller")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS,
                        help=f"Simulation speed in frames per second ({MIN_FPS}-{MAX_FPS})")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible traffic arrivals")
    args = parser.parse_args()

    if args.compare and args.agent == "fixed":
        print("--compare requires an RL agent (qlearning or dqn), not fixed.")
        sys.exit(1)

    run_visualisation(
        args.agent,
        args.traffic,
        Path("results"),
        compare=args.compare,
        fps=args.fps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
