import csv
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from agent.dqn_agent import DQNAgent
from env.addiction_env import AddictionEnv
from main import evaluate_agent, train_agent
from simulation.user_simulator import UserSimulator

st.set_page_config(page_title="🎓 RL Learning Studio | Adaptive Digital Wellbeing", layout="wide")

ACTION_LABELS = [
    "Observe",
    "Gentle Reminder",
    "Suggest Break",
    "Priority Focus Reminder",
    "Suggest Productive Task",
]
ACTION_COLORS = ['#64748b', '#f59e0b', '#fb923c', '#ef4444', '#22c55e']
STATE_NAMES = ['Time of Day', 'Screen Time', 'Usage Type', 'Focus Level', 'Addiction Level', 'Productivity']
CHECKIN_LOG_PATH = 'logs/manual_checkins.csv'
CSV_COLUMNS = [
    'time_of_day', 'app_type', 'screen_minutes', 'focus_level', 'addiction_level',
    'productivity', 'risk_score', 'recommended_action', 'goal', 'mood', 'feedback'
]

DEMO_PRESETS = {
    "Exam Prep Sprint": {
        "focus_base": 0.72,
        "productivity_base": 0.76,
        "addiction_base": 0.28,
        "risk_bias": 0.36,
        "productive_apps": [("VS Code", 0.2), ("Google Docs", 0.2), ("Notion", 0.3), ("Research Chrome Tab", 0.4)],
        "distracting_apps": [("Instagram", 0.8), ("YouTube Shorts", 0.8), ("WhatsApp Web", 0.65)],
    },
    "Late-Night Scroll": {
        "focus_base": 0.46,
        "productivity_base": 0.40,
        "addiction_base": 0.56,
        "risk_bias": 0.62,
        "productive_apps": [("Notes", 0.3), ("Calendar", 0.25), ("Gmail", 0.35)],
        "distracting_apps": [("Instagram", 0.8), ("YouTube", 0.75), ("Reddit", 0.7), ("Gaming Launcher", 0.8)],
    },
    "Hybrid Workday": {
        "focus_base": 0.61,
        "productivity_base": 0.63,
        "addiction_base": 0.35,
        "risk_bias": 0.44,
        "productive_apps": [("Slack", 0.45), ("Excel", 0.25), ("Docs", 0.2), ("Power BI", 0.3)],
        "distracting_apps": [("LinkedIn Feed", 0.65), ("YouTube", 0.75), ("News Site", 0.6)],
    },
}

APP_TYPE_MAP = {
    'Deep Work / Study': 0.2,
    'Mixed Browsing': 0.5,
    'Social Media / Reels': 0.8,
    'Gaming / Entertainment': 0.8,
}

TIME_MAP = {
    'Morning': 0.25,
    'Afternoon': 0.50,
    'Evening': 0.78,
    'Late Night': 0.92,
}


def time_bucket_from_ratio(value):
    if value < 0.38:
        return 'Morning'
    if value < 0.65:
        return 'Afternoon'
    if value < 0.85:
        return 'Evening'
    return 'Late Night'

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(135deg, #f8fbff 0%, #eef4ff 55%, #fdfefe 100%);}
    .hero-card {
        padding: 1.1rem 1.25rem;
        border-radius: 20px;
        background: linear-gradient(100deg, #0f172a 0%, #1d4ed8 58%, #38bdf8 100%);
        color: white;
        box-shadow: 0 12px 30px rgba(29, 78, 216, 0.18);
        margin-bottom: 1rem;
    }
    .chip-row {margin-top: 0.65rem;}
    .chip {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        margin: 0.15rem 0.35rem 0 0;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        color: white;
        font-size: 0.84rem;
        border: 1px solid rgba(255, 255, 255, 0.24);
    }
    .lesson-card {
        padding: 0.9rem 1rem;
        border-radius: 16px;
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #dbeafe;
        box-shadow: 0 10px 24px rgba(59, 130, 246, 0.08);
        margin-bottom: 0.8rem;
    }
    .section-tip {
        padding: 0.8rem 1rem;
        border-left: 5px solid #2563eb;
        background: #eff6ff;
        border-radius: 12px;
        margin: 0.35rem 0 0.9rem 0;
        color: #0f172a;
    }
    .notice-card {
        padding: 1rem 1.1rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 0.8rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.10);
    }
    .arena-card {
        padding: 1rem 1.1rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 0.8rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
    }
    .center-wrap {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.35rem 0 0.95rem 0;
    }
    .center-card {
        background: linear-gradient(180deg, #ffffff 0%, #eff6ff 100%);
        border: 1px solid #bfdbfe;
        border-radius: 16px;
        padding: 0.9rem 1rem;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.08);
    }
    .center-label {
        font-size: 0.78rem;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
        font-weight: 700;
    }
    .center-value {
        font-size: 1rem;
        color: #0f172a;
        font-weight: 700;
        line-height: 1.35;
    }
    .center-sub {
        margin-top: 0.35rem;
        color: #334155;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, value in {
    'model_loaded': False,
    'manual_result': None,
    'playback_rows': [],
    'arena_result': None,
}.items():
    st.session_state.setdefault(key, value)


def save_metrics(agent, metrics):
    st.session_state['trained_agent'] = agent
    st.session_state['model_loaded'] = True
    for key, value in metrics.items():
        st.session_state[key] = value


def get_or_prepare_agent(auto_train=False):
    agent = st.session_state.get('trained_agent')
    if agent is not None:
        return agent

    agent = DQNAgent()
    if agent.load('models/dqn_model.pth'):
        st.session_state['trained_agent'] = agent
        st.session_state['model_loaded'] = True
        return agent

    if auto_train:
        agent, metrics = train_agent(episodes=40, max_steps=50, render_plots=False)
        save_metrics(agent, metrics)
        return agent

    return None


def build_demo_state(step_index, total_steps, scenario_name, prev_state=None):
    preset = DEMO_PRESETS[scenario_name]
    time_ratio = step_index / max(total_steps - 1, 1)
    risk_wave = np.clip(preset['risk_bias'] + 0.16 * np.sin(step_index / 2.3), 0.1, 0.9)

    if np.random.rand() < risk_wave:
        active_app, usage_type = preset['distracting_apps'][np.random.randint(len(preset['distracting_apps']))]
    else:
        active_app, usage_type = preset['productive_apps'][np.random.randint(len(preset['productive_apps']))]

    previous_screen = float(prev_state[1]) if prev_state is not None else 0.10
    screen_time = np.clip(previous_screen + 0.035 + (0.04 if usage_type > 0.5 else -0.01), 0, 1)
    focus_level = np.clip(preset['focus_base'] + (0.16 if usage_type < 0.5 else -0.14) - 0.08 * time_ratio + np.random.normal(0, 0.03), 0, 1)
    addiction_level = np.clip(preset['addiction_base'] + (0.10 if usage_type > 0.5 else -0.03) + np.random.normal(0, 0.02), 0, 1)
    productivity = np.clip(preset['productivity_base'] + (0.14 if usage_type < 0.5 else -0.12) - 0.03 * screen_time + np.random.normal(0, 0.03), 0, 1)

    state = np.array([
        np.clip(0.25 + 0.6 * time_ratio, 0, 1),
        screen_time,
        usage_type,
        focus_level,
        addiction_level,
        productivity,
    ], dtype=np.float32)

    context = {
        'active_app': active_app,
        'mode': 'Distracted' if usage_type > 0.5 else 'Focused',
        'screen_minutes': int(15 + screen_time * 150),
        'time_label': time_bucket_from_ratio(float(state[0])),
        'scenario': scenario_name,
        'source': 'Scenario simulator',
    }
    return state, context


def risk_engine(agent, state, return_components=False):
    learned_risk = float(agent.predict_behavior(state))
    telemetry_risk = float(0.45 * state[2] + 0.35 * (1 - state[3]) + 0.20 * state[4])
    final_risk = float(np.clip(0.55 * learned_risk + 0.45 * telemetry_risk, 0, 1))

    if return_components:
        return final_risk, {
            'learned_risk': learned_risk,
            'telemetry_risk': telemetry_risk,
            'blend_rule': '0.55 × behavior predictor + 0.45 × live telemetry',
        }
    return final_risk


def choose_intervention(agent, state, risk_score):
    raw_action, action_info = agent.act(state, return_info=True)
    chosen_action = raw_action
    override_reason = 'No override. Final action comes directly from the DQN policy.'

    if risk_score > 0.75 and raw_action in [0, 1]:
        chosen_action = 3
        override_reason = 'Safety override: risk is very high, so the system escalates to a strong focus reminder.'
    elif risk_score > 0.55 and raw_action == 0:
        chosen_action = 1
        override_reason = 'Risk-aware override: pure observation is upgraded to a gentle reminder.'

    q_values = action_info['q_values']
    ranked = np.argsort(q_values)[::-1]
    top_action = int(ranked[0])
    runner_up = int(ranked[1]) if len(ranked) > 1 else top_action

    action_info['raw_action'] = raw_action
    action_info['chosen_action'] = chosen_action
    action_info['decision_mode'] = 'Exploration' if action_info.get('exploration') else 'Exploitation'
    action_info['top_action'] = top_action
    action_info['runner_up_action'] = runner_up
    action_info['confidence_gap'] = float(q_values[top_action] - q_values[runner_up])
    action_info['override_reason'] = override_reason
    return chosen_action, action_info


def simulate_transition(state, action):
    env = AddictionEnv(user_profile={
        'addiction_sensitivity': float(state[4]),
        'productivity_bias': float(state[5]),
        'willpower': float(state[3]),
    })
    env.state = np.array(state, dtype=np.float32)
    next_state, base_reward, _, info = env.step(action)

    shaping_reward = 0.0
    if action in [1, 2] and state[2] > 0.5:
        shaping_reward += 2.5
    elif action in [3, 4] and state[2] > 0.5:
        shaping_reward += 4.0
    elif action == 0 and state[2] > 0.5:
        shaping_reward -= 3.0

    total_reward = float(base_reward + shaping_reward)
    return next_state, float(base_reward), float(shaping_reward), total_reward, info


def reminder_content(action, app_name):
    if action == 0:
        return 'System Stable', f'Current activity on **{app_name}** looks under control. Monitoring continues.', ACTION_COLORS[action]
    if action == 1:
        return 'Gentle Reminder', f'You are drifting on **{app_name}**. A small nudge now can protect your focus block.', ACTION_COLORS[action]
    if action == 2:
        return 'Micro-Break Suggestion', 'Take a 2-minute reset, hydrate, and return with one clear task target.', ACTION_COLORS[action]
    if action == 3:
        return 'Priority Focus Reminder', f'High distraction risk detected on **{app_name}**. Refocus for the next 10 minutes.', ACTION_COLORS[action]
    return 'Productive Task Prompt', 'Suggested next move: write one micro-goal and finish it now.', ACTION_COLORS[action]


def append_checkin_log(row):
    os.makedirs('logs', exist_ok=True)
    normalized_row = {column: row.get(column, '') for column in CSV_COLUMNS}
    frame = pd.DataFrame([normalized_row], columns=CSV_COLUMNS)
    if os.path.exists(CHECKIN_LOG_PATH):
        frame.to_csv(CHECKIN_LOG_PATH, mode='a', header=False, index=False)
    else:
        frame.to_csv(CHECKIN_LOG_PATH, index=False)


def load_checkin_history():
    if not os.path.exists(CHECKIN_LOG_PATH):
        return pd.DataFrame(columns=CSV_COLUMNS)

    rows = []
    with open(CHECKIN_LOG_PATH, 'r', encoding='utf-8', newline='') as csv_file:
        reader = csv.reader(csv_file)
        _ = next(reader, None)
        for row in reader:
            if not row:
                continue
            normalized_row = (row + [''] * len(CSV_COLUMNS))[:len(CSV_COLUMNS)]
            rows.append(normalized_row)

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def format_state_table(state, next_state=None):
    table = pd.DataFrame({'Feature': STATE_NAMES, 'Current State': np.round(state, 3)})
    if next_state is not None:
        table['Projected Next State'] = np.round(next_state, 3)
        table['Delta'] = np.round(next_state - state, 3)
    return table


def build_policy_heatmap(agent, scenario_name, steps=12):
    prev_state = None
    q_matrix = []
    chosen_actions = []
    app_labels = []

    for step in range(1, steps + 1):
        state, context = build_demo_state(step, steps, scenario_name, prev_state)
        q_values = agent.get_q_values(state)
        q_matrix.append(q_values)
        chosen_actions.append(int(np.argmax(q_values)))
        app_labels.append(context['active_app'])
        prev_state = state

    q_array = np.array(q_matrix, dtype=np.float32).T
    x_labels = [f"Step {idx}<br>{app}" for idx, app in enumerate(app_labels, start=1)]
    y_labels = ACTION_LABELS
    chosen_labels = [ACTION_LABELS[action] for action in chosen_actions]
    return q_array, x_labels, y_labels, chosen_labels


def build_state_explainer_table(context, state):
    usage_label = 'Distracting app pattern' if float(state[2]) > 0.5 else 'Productive app pattern'
    screen_minutes = context.get('screen_minutes', int(float(state[1]) * 300))
    return pd.DataFrame([
        {'Feature': 'Scenario source', 'Where it comes from': context.get('source', 'Simulator'), 'Current value': context.get('scenario', 'Demo preset')},
        {'Feature': 'Time of day', 'Where it comes from': 'Scenario clock / user input', 'Current value': context.get('time_label', time_bucket_from_ratio(float(state[0])))},
        {'Feature': 'Active app', 'Where it comes from': 'App sampler / current activity', 'Current value': context.get('active_app', 'Unknown')},
        {'Feature': 'Screen time', 'Where it comes from': 'Running usage counter', 'Current value': f'{screen_minutes} min'},
        {'Feature': 'Usage type score', 'Where it comes from': 'App classifier', 'Current value': f'{usage_label} ({float(state[2]):.2f})'},
        {'Feature': 'Focus / productivity', 'Where it comes from': 'Behavior simulator or manual check-in', 'Current value': f"Focus {float(state[3]) * 100:.1f}% | Productivity {float(state[5]) * 100:.1f}%"},
    ])


def build_decision_trace_table(risk_parts, action_info, chosen_action, base_reward, shaping_reward, total_reward):
    q_values = action_info['q_values']
    top_idx = int(np.argmax(q_values))
    return pd.DataFrame([
        {'Stage': 'Behavior predictor', 'How it is created': 'LSTM-style sequence model over recent states', 'Live value': f"{risk_parts['learned_risk'] * 100:.1f}%"},
        {'Stage': 'Telemetry rule', 'How it is created': 'Usage type + low focus + addiction intensity', 'Live value': f"{risk_parts['telemetry_risk'] * 100:.1f}%"},
        {'Stage': 'Policy mode', 'How it is created': f"epsilon-greedy choice ({action_info['decision_mode'].lower()})", 'Live value': action_info['decision_mode']},
        {'Stage': 'Top Q preference', 'How it is created': 'DQN forward pass on the encoded state vector', 'Live value': f"{ACTION_LABELS[top_idx]} (gap {action_info['confidence_gap']:.3f})"},
        {'Stage': 'Final action', 'How it is created': action_info['override_reason'], 'Live value': ACTION_LABELS[chosen_action]},
        {'Stage': 'Reward signal', 'How it is created': 'base environment reward + reward shaping bonus/penalty', 'Live value': f"{base_reward:.2f} + {shaping_reward:.2f} = {total_reward:.2f}"},
    ])


def build_command_center_html(context, state, risk_score, action_info, chosen_action, total_reward, q_shift=None):
    state_vector = ', '.join(f'{float(value):.2f}' for value in state)
    q_shift_text = 'pending' if q_shift is None else f'{q_shift:.4f}'
    confidence = float(action_info.get('confidence_gap', 0.0))
    if confidence > 0.25:
        confidence_label = 'High'
    elif confidence > 0.10:
        confidence_label = 'Medium'
    else:
        confidence_label = 'Low'

    return f"""
    <div class="center-wrap">
        <div class="center-card">
            <div class="center-label">Current user state</div>
            <div class="center-value">{context['active_app']} • {context['mode']}</div>
            <div class="center-sub">{context['time_label']} • {context['screen_minutes']} min screen load</div>
        </div>
        <div class="center-card">
            <div class="center-label">What the agent sees</div>
            <div class="center-value">[{state_vector}]</div>
            <div class="center-sub">time, screen, usage, focus, addiction, productivity</div>
        </div>
        <div class="center-card">
            <div class="center-label">Policy read</div>
            <div class="center-value">{action_info['decision_mode']} • {ACTION_LABELS[action_info['top_action']]}</div>
            <div class="center-sub">confidence: {confidence_label} ({confidence:.3f})</div>
        </div>
        <div class="center-card">
            <div class="center-label">Outcome</div>
            <div class="center-value">{ACTION_LABELS[chosen_action]} | reward {total_reward:.2f}</div>
            <div class="center-sub">risk {risk_score * 100:.1f}% • Q-shift {q_shift_text}</div>
        </div>
    </div>
    """


def build_decision_timeline_figure(context, risk_score, action_info, chosen_action, total_reward, q_shift=0.0, step_label='Snapshot'):
    stages = ['User signal', 'State vector', 'Risk score', 'Policy', 'Action', 'Update']
    details = [
        f"{context['active_app']}\n{context['mode']}",
        f"screen {context['screen_minutes']} min\nfocus {float(action_info['q_values'][chosen_action]):.2f} Q ref",
        f"{risk_score * 100:.1f}%\nblended risk",
        f"{action_info['decision_mode']}\n{ACTION_LABELS[action_info['top_action']]}",
        ACTION_LABELS[chosen_action],
        f"reward {total_reward:.2f}\nΔQ {q_shift:.4f}",
    ]
    x_values = list(range(len(stages)))
    y_values = [1] * len(stages)
    colors = ['#0ea5e9', '#2563eb', '#7c3aed', '#f59e0b', ACTION_COLORS[chosen_action], '#10b981' if total_reward >= 0 else '#ef4444']

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_values,
        y=y_values,
        mode='lines+markers+text',
        line=dict(color='#94a3b8', width=4),
        marker=dict(size=28, color=colors, line=dict(color='white', width=2)),
        text=[f"<b>{stage}</b><br>{detail.replace(chr(10), '<br>')}" for stage, detail in zip(stages, details)],
        textposition='top center',
        hoverinfo='skip',
        showlegend=False,
    ))
    fig.update_layout(
        height=260,
        title=f'Animated Decision Timeline — {step_label}',
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    fig.update_xaxes(visible=False, range=[-0.3, len(stages) - 0.7])
    fig.update_yaxes(visible=False, range=[0.82, 1.2])
    return fig


def baseline_policy(state, risk_score):
    if risk_score > 0.75:
        return 1
    if state[1] > 0.65:
        return 2
    return 0


def run_battle_arena(agent, scenario_name, rounds=16):
    prev_state = None
    rl_total_reward = 0.0
    baseline_total_reward = 0.0
    rl_wins = 0
    baseline_wins = 0
    ties = 0
    rl_action_counts = np.zeros(5, dtype=int)
    baseline_action_counts = np.zeros(5, dtype=int)
    rl_productivities = []
    baseline_productivities = []
    rl_screen_times = []
    baseline_screen_times = []
    q_shift_history = []
    rows = []

    for step in range(1, rounds + 1):
        state, context = build_demo_state(step, rounds, scenario_name, prev_state)
        risk_score = risk_engine(agent, state)

        rl_action, rl_info = choose_intervention(agent, state, risk_score)
        baseline_action = baseline_policy(state, risk_score)

        rl_next_state, rl_base, rl_shape, rl_reward, _ = simulate_transition(state, rl_action)
        baseline_next_state, base_base, base_shape, baseline_reward, _ = simulate_transition(state, baseline_action)

        adaptation = agent.adapt_from_feedback(state, rl_action, rl_reward, rl_next_state, done=(step == rounds), steps=4)
        q_shift = float(sum(abs(delta) for delta in adaptation['delta_q_values']))
        q_shift_history.append(q_shift)

        rl_total_reward += rl_reward
        baseline_total_reward += baseline_reward
        rl_action_counts[rl_action] += 1
        baseline_action_counts[baseline_action] += 1
        rl_productivities.append(float(rl_next_state[5]))
        baseline_productivities.append(float(baseline_next_state[5]))
        rl_screen_times.append(float(rl_next_state[1]))
        baseline_screen_times.append(float(baseline_next_state[1]))

        if rl_reward > baseline_reward:
            winner = 'RL Agent'
            rl_wins += 1
        elif baseline_reward > rl_reward:
            winner = 'Baseline'
            baseline_wins += 1
        else:
            winner = 'Tie'
            ties += 1

        rows.append({
            'Step': step,
            'App': context['active_app'],
            'Risk %': round(risk_score * 100, 1),
            'RL Action': ACTION_LABELS[rl_action],
            'Baseline Action': ACTION_LABELS[baseline_action],
            'RL Reward': round(rl_reward, 2),
            'Baseline Reward': round(baseline_reward, 2),
            'Winner': winner,
            'RL Q* Before': round(max(adaptation['pre_q_values']), 3),
            'RL Q* After': round(max(adaptation['post_q_values']), 3),
            'Policy Shift': round(q_shift, 4),
        })

        prev_state = rl_next_state

    agent.save('models/dqn_model.pth')

    summary = {
        'rl_total_reward': float(rl_total_reward),
        'baseline_total_reward': float(baseline_total_reward),
        'rl_win_rate': float(rl_wins / rounds),
        'baseline_win_rate': float(baseline_wins / rounds),
        'ties': ties,
        'rl_avg_productivity': float(np.mean(rl_productivities)),
        'baseline_avg_productivity': float(np.mean(baseline_productivities)),
        'rl_avg_screen': float(np.mean(rl_screen_times)),
        'baseline_avg_screen': float(np.mean(baseline_screen_times)),
        'avg_policy_shift': float(np.mean(q_shift_history) if q_shift_history else 0.0),
    }

    return {
        'table': pd.DataFrame(rows),
        'summary': summary,
        'rl_action_counts': rl_action_counts.tolist(),
        'baseline_action_counts': baseline_action_counts.tolist(),
        'q_shift_history': q_shift_history,
    }


st.markdown(
    """
    <div class="hero-card">
        <h1>🎓 Reinforcement Learning Studio</h1>
        <p>Learn how an RL agent observes a digital wellbeing state, chooses an intervention, receives reward, and improves its policy in real time.</p>
        <div class="chip-row">
            <span class="chip">State</span>
            <span class="chip">Action</span>
            <span class="chip">Reward</span>
            <span class="chip">Policy Update</span>
            <span class="chip">Real-Time Addiction Intervention Example</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

learn_c1, learn_c2, learn_c3 = st.columns(3)
learn_c1.markdown(
    """
    <div class="lesson-card">
        <h4>1) Observe the state</h4>
        <p>The agent reads screen time, app type, focus, addiction risk, and productivity as its state vector.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
learn_c2.markdown(
    """
    <div class="lesson-card">
        <h4>2) Choose an action</h4>
        <p>It decides whether to observe, remind, suggest a break, or redirect the user toward a productive task.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
learn_c3.markdown(
    """
    <div class="lesson-card">
        <h4>3) Learn from reward</h4>
        <p>Positive outcomes strengthen the policy, while ignored or weak interventions reduce future preference.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-tip">
        <strong>How to use this learning app:</strong> train the model, inspect the RL lab, compare against a baseline in the arena, and try the manual check-in to see online learning happen live.
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header('⚙️ Experiment Controls')
episodes = st.sidebar.slider('Training Episodes', 20, 120, 60, 10)
max_steps = st.sidebar.slider('Max Steps per Episode', 20, 100, 60, 10)

if st.sidebar.button('🚀 Train & Save Model', width='stretch'):
    with st.spinner('Training RL agent...'):
        agent, metrics = train_agent(episodes=episodes, max_steps=max_steps, render_plots=False)
        save_metrics(agent, metrics)
        st.sidebar.success('Training complete.')

if st.sidebar.button('🔄 Load Saved Model', width='stretch'):
    agent = DQNAgent()
    if agent.load('models/dqn_model.pth'):
        st.session_state['trained_agent'] = agent
        st.session_state['model_loaded'] = True
        st.sidebar.success('Saved model loaded.')
    else:
        st.sidebar.error('No saved model found. Train the model first.')

if st.sidebar.button('🔍 Evaluate Current Model', width='stretch'):
    agent = st.session_state.get('trained_agent')
    if agent is None:
        st.sidebar.warning('Train or load a model first.')
    else:
        env = AddictionEnv()
        user_sim = UserSimulator(num_users=5)
        eval_rewards = evaluate_agent(agent, env, user_sim, episodes=10)
        st.session_state['eval_rewards'] = eval_rewards
        st.sidebar.success(f'Avg eval reward: {np.mean(eval_rewards):.2f}')

st.sidebar.markdown('---')
st.sidebar.markdown('### ▶️ Exact commands')
st.sidebar.code(
    """python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt
python main.py
streamlit run ui/dashboard.py"""
)

if 'rewards' in st.session_state:
    improvement = st.session_state['screen_times'][0] - st.session_state['screen_times'][-1]
    productivity_gain = st.session_state['productivities'][-1] - st.session_state['productivities'][0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('🏆 Final Reward', f"{st.session_state['rewards'][-1]:.2f}")
    c2.metric('📉 Screen Time', f"{st.session_state['screen_times'][-1]:.2f}", f"{improvement:.2f}")
    c3.metric('📈 Productivity', f"{st.session_state['productivities'][-1]:.2f}", f"{productivity_gain:.2f}")
    c4.metric('🤖 Model Status', 'Ready' if st.session_state['model_loaded'] else 'Not loaded')
else:
    st.info('Train or load the agent from the left panel to unlock the full RL dashboard.')


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    '📊 Learning Dashboard',
    '🧠 Behavior Signals',
    '🎓 RL Learning Lab',
    '🏟️ Policy Arena',
    '🙋 Interactive Check-In',
    '⚡ Live Lesson Demo',
])

with tab1:
    st.subheader('Performance Overview')
    st.caption('Use this like a learning dashboard: effective RL should push reward up while reducing screen-load and improving productivity.')
    if 'rewards' in st.session_state:
        episodes_range = list(range(len(st.session_state['rewards'])))
        action_counts = np.bincount(st.session_state.get('actions', []), minlength=5) if len(st.session_state.get('actions', [])) else np.zeros(5)

        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=('Training Rewards', 'Screen Time Trend', 'Productivity Trend', 'Reminder Strategy Distribution'),
        )
        fig.add_trace(go.Scatter(x=episodes_range, y=st.session_state['rewards'], mode='lines+markers', line=dict(color='#2563eb', width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=episodes_range, y=st.session_state['screen_times'], mode='lines', line=dict(color='#dc2626', width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=episodes_range, y=st.session_state['productivities'], mode='lines', line=dict(color='#16a34a', width=2)), row=2, col=1)
        fig.add_trace(go.Bar(x=ACTION_LABELS, y=action_counts, marker_color=ACTION_COLORS), row=2, col=2)
        fig.update_layout(height=700, showlegend=False, paper_bgcolor='white', plot_bgcolor='white')
        st.plotly_chart(fig, width='stretch')

        if 'eval_rewards' in st.session_state:
            eval_fig = go.Figure()
            eval_fig.add_trace(go.Bar(y=st.session_state['eval_rewards'], marker_color='#1d4ed8'))
            eval_fig.update_layout(title='Evaluation Reward by Episode', xaxis_title='Episode', yaxis_title='Reward', height=320)
            st.plotly_chart(eval_fig, width='stretch')
    else:
        st.info('Use the Train & Save button to populate this dashboard.')

with tab2:
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader('Distraction Risk Prediction')
        if 'predictions' in st.session_state and len(st.session_state['predictions']) > 20:
            pred_fig = go.Figure()
            pred_fig.add_trace(go.Scatter(y=st.session_state['actuals'][:150], mode='lines', name='Actual', line=dict(color='red', width=1.5)))
            pred_fig.add_trace(go.Scatter(y=st.session_state['predictions'][:150], mode='lines', name='Predicted', line=dict(color='blue', width=1.5)))
            pred_fig.update_layout(height=360, xaxis_title='Step', yaxis_title='Distraction Probability')
            st.plotly_chart(pred_fig, width='stretch')
        else:
            st.info('Prediction graph will appear after training.')

    with right:
        st.subheader('Multi-User Profile Radar')
        if 'user_profiles' in st.session_state:
            radar = go.Figure()
            for i, profile in enumerate(st.session_state['user_profiles']):
                radar.add_trace(go.Scatterpolar(
                    r=[profile['addiction_level'], profile['willpower'], profile['productivity_preference'], profile['time_sensitivity'], profile['social_preference'], profile['gaming_preference']],
                    theta=['Addiction', 'Willpower', 'Productivity', 'Time Sensitivity', 'Social', 'Gaming'],
                    fill='toself',
                    name=f'User {i + 1}',
                ))
            radar.update_layout(height=420, polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
            st.plotly_chart(radar, width='stretch')
        else:
            st.info('User behavior radar will appear after training.')

with tab3:
    st.subheader('🎓 RL Learning Lab')
    st.caption('This lesson space teaches the RL loop using the adaptive digital addiction intervention example: state → action → reward → updated policy.')
    st.markdown(
        """
        <div class="section-tip">
            <strong>Reading tip:</strong> brighter Q-values mean the agent prefers that action more, and a shrinking epsilon curve means the system is relying less on random exploration and more on learned behavior.
        </div>
        """,
        unsafe_allow_html=True,
    )

    agent = get_or_prepare_agent(auto_train=False)
    if agent is None:
        st.warning('Load or train a model first to explore the RL internals.')
    else:
        st.markdown('### 1) Q-Value Visualization + 2) State → Action → Reward → Update')
        lab_c1, lab_c2 = st.columns(2)
        lab_scenario = lab_c1.selectbox('Sample Scenario', list(DEMO_PRESETS.keys()), key='lab_scenario')
        lab_tick = lab_c2.slider('Scenario Snapshot Step', 1, 20, 8, key='lab_tick')

        sample_state, sample_context = build_demo_state(lab_tick, 20, lab_scenario)
        risk_score, risk_parts = risk_engine(agent, sample_state, return_components=True)
        chosen_action, action_info = choose_intervention(agent, sample_state, risk_score)
        next_state, base_reward, shaping_reward, total_reward, _ = simulate_transition(sample_state, chosen_action)

        q_colors = [ACTION_COLORS[i] if i == chosen_action else '#cbd5e1' for i in range(len(ACTION_LABELS))]
        q_fig = go.Figure(go.Bar(x=ACTION_LABELS, y=action_info['q_values'], marker_color=q_colors))
        q_fig.update_layout(height=320, title='Current State Q-Values', xaxis_title='Possible Actions', yaxis_title='Q-value')

        sankey = go.Figure(go.Sankey(
            node=dict(label=['Current State', ACTION_LABELS[chosen_action], f'Reward {total_reward:.2f}', 'Updated Next State'], pad=20, thickness=20, color=['#1d4ed8', ACTION_COLORS[chosen_action], '#10b981' if total_reward >= 0 else '#ef4444', '#6366f1']),
            link=dict(source=[0, 1, 2], target=[1, 2, 3], value=[1, 1, 1]),
        ))
        sankey.update_layout(height=320, title='RL Decision Flow')

        x1, x2 = st.columns([1, 1])
        with x1:
            st.plotly_chart(q_fig, width='stretch')
        with x2:
            st.plotly_chart(sankey, width='stretch')

        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Selected App', sample_context['active_app'])
        m2.metric('Risk Score', f'{risk_score * 100:.1f}%')
        m3.metric('Chosen Action', ACTION_LABELS[chosen_action])
        m4.metric('Total Reward', f'{total_reward:.2f}')

        st.markdown('### 🕹️ RL Command Center')
        st.markdown(
            build_command_center_html(sample_context, sample_state, risk_score, action_info, chosen_action, total_reward),
            unsafe_allow_html=True,
        )
        timeline_fig = build_decision_timeline_figure(
            sample_context,
            risk_score,
            action_info,
            chosen_action,
            total_reward,
            q_shift=0.0,
            step_label=f'{lab_scenario} • Step {lab_tick}',
        )
        st.plotly_chart(timeline_fig, width='stretch')
        st.dataframe(format_state_table(sample_state, next_state), width='stretch', hide_index=True)

        st.markdown('### 2b) Where this live data and decision came from')
        prov_left, prov_right = st.columns([1.05, 0.95])
        with prov_left:
            st.dataframe(build_state_explainer_table(sample_context, sample_state), width='stretch', hide_index=True)
        with prov_right:
            risk_fig = go.Figure(go.Bar(
                x=['Behavior Predictor', 'Telemetry Rule', 'Final Risk'],
                y=[risk_parts['learned_risk'], risk_parts['telemetry_risk'], risk_score],
                marker_color=['#7c3aed', '#0ea5e9', '#ef4444'],
            ))
            risk_fig.update_layout(height=300, title='How the final risk score is built', yaxis=dict(range=[0, 1], title='Normalized score'))
            st.plotly_chart(risk_fig, width='stretch')

        st.dataframe(
            build_decision_trace_table(risk_parts, action_info, chosen_action, base_reward, shaping_reward, total_reward),
            width='stretch',
            hide_index=True,
        )
        st.info('Nothing here is a static infographic: the tables and charts above are computed from the currently generated scenario snapshot and the agent’s live Q-values.')

        st.markdown('### 3) Reward Shaping Dashboard')
        if 'reward_breakdown' in st.session_state:
            rb = st.session_state['reward_breakdown']
            reward_fig = make_subplots(specs=[[{'secondary_y': True}]])
            reward_fig.add_trace(go.Scatter(y=rb['base'], name='Base Reward', line=dict(color='#2563eb')), secondary_y=False)
            reward_fig.add_trace(go.Scatter(y=rb['shaping'], name='Shaping Reward', line=dict(color='#f97316')), secondary_y=False)
            reward_fig.add_trace(go.Scatter(y=rb['final'], name='Final Reward', line=dict(color='#16a34a')), secondary_y=False)
            reward_fig.add_trace(go.Scatter(y=rb['success_rate'], name='Intervention Success Rate', line=dict(color='#7c3aed', dash='dot')), secondary_y=True)
            reward_fig.update_layout(height=360, title='Reward Shaping and Success Dynamics')
            reward_fig.update_yaxes(title_text='Reward', secondary_y=False)
            reward_fig.update_yaxes(title_text='Success Rate', secondary_y=True)
            st.plotly_chart(reward_fig, width='stretch')
        else:
            st.info('Training metrics are needed for reward-shaping visuals.')

        st.markdown('### 4) Policy Evolution Graph')
        if 'actions_by_episode' in st.session_state and len(st.session_state['actions_by_episode']) >= 3:
            grouped_actions = st.session_state['actions_by_episode']
            third = max(1, len(grouped_actions) // 3)
            phases = {
                'Early': grouped_actions[:third],
                'Middle': grouped_actions[third:2 * third],
                'Late': grouped_actions[2 * third:],
            }
            phase_fig = go.Figure()
            for phase_name, phase_episodes in phases.items():
                flattened = [action for episode in phase_episodes for action in episode]
                counts = np.bincount(flattened, minlength=5) if flattened else np.zeros(5)
                phase_fig.add_trace(go.Bar(name=phase_name, x=ACTION_LABELS, y=counts))
            phase_fig.update_layout(barmode='group', height=360, title='How the RL Policy Evolves Across Training')
            st.plotly_chart(phase_fig, width='stretch')

        st.markdown('### 4b) Policy Heatmap')
        heatmap_steps = st.slider('Heatmap Snapshots', 6, 18, 10, key='policy_heatmap_steps')
        q_array, x_labels, y_labels, chosen_labels = build_policy_heatmap(agent, lab_scenario, steps=heatmap_steps)
        heatmap_fig = go.Figure(data=go.Heatmap(
            z=q_array,
            x=x_labels,
            y=y_labels,
            colorscale='YlGnBu',
            colorbar=dict(title='Q-value'),
            hovertemplate='Snapshot: %{x}<br>Action: %{y}<br>Q-value: %{z:.3f}<extra></extra>',
        ))
        heatmap_fig.add_trace(go.Scatter(
            x=x_labels,
            y=chosen_labels,
            mode='markers+lines',
            name='Greedy policy',
            marker=dict(color='#ef4444', size=9, symbol='diamond'),
            line=dict(color='#ef4444', dash='dot'),
        ))
        heatmap_fig.update_layout(
            height=380,
            title='Policy Heatmap: which action the RL agent prefers across scenario snapshots',
            xaxis_title='Scenario snapshot',
            yaxis_title='Available actions',
        )
        st.plotly_chart(heatmap_fig, width='stretch')
        st.info('Read the heatmap column-by-column: brighter cells mean the action is expected to produce better long-term value in that situation.')

        st.markdown('### 5) Exploration vs Exploitation')
        if 'epsilon_history' in st.session_state:
            ee_fig = go.Figure()
            ee_fig.add_trace(go.Scatter(y=st.session_state['epsilon_history'], name='Epsilon (exploration knob)', line=dict(color='#ef4444', width=3)))
            ee_fig.add_trace(go.Scatter(y=st.session_state['exploration_rates'], name='Random Actions', line=dict(color='#f59e0b')))
            ee_fig.add_trace(go.Scatter(y=st.session_state['exploitation_rates'], name='Policy Actions', line=dict(color='#16a34a')))
            ee_fig.update_layout(height=360, title='Exploration vs Exploitation Over Episodes', xaxis_title='Episode', yaxis_title='Rate')
            st.plotly_chart(ee_fig, width='stretch')

        st.markdown('### 6) Live Episode Playback')
        play_c1, play_c2 = st.columns(2)
        play_scenario = play_c1.selectbox('Playback Scenario', list(DEMO_PRESETS.keys()), key='play_scenario')
        playback_steps = play_c2.slider('Playback Steps', 8, 20, 12, key='play_steps')

        if st.button('▶️ Run Episode Playback', width='stretch'):
            playback_rows = []
            prev_state = None
            cumulative_reward = 0.0
            for step in range(1, playback_steps + 1):
                state, context = build_demo_state(step, playback_steps, play_scenario, prev_state)
                risk = risk_engine(agent, state)
                action, info = choose_intervention(agent, state, risk)
                next_state, base_r, shaping_r, total_r, _ = simulate_transition(state, action)
                cumulative_reward += total_r
                playback_rows.append({
                    'Step': step,
                    'App': context['active_app'],
                    'Risk': round(risk, 3),
                    'Action': ACTION_LABELS[action],
                    'Reward': round(total_r, 3),
                    'Cumulative Reward': round(cumulative_reward, 3),
                    'Focus': round(float(next_state[3]), 3),
                })
                prev_state = next_state
            st.session_state['playback_rows'] = playback_rows

        if st.session_state.get('playback_rows'):
            playback_df = pd.DataFrame(st.session_state['playback_rows'])
            playback_fig = go.Figure()
            playback_fig.add_trace(go.Scatter(x=playback_df['Step'], y=playback_df['Cumulative Reward'], name='Cumulative Reward', line=dict(color='#2563eb', width=3)))
            playback_fig.add_trace(go.Scatter(x=playback_df['Step'], y=playback_df['Risk'], name='Risk', line=dict(color='#ef4444', width=2)))
            playback_fig.update_layout(height=320, title='Episode Playback: Reward Accumulation and Risk Over Time')
            st.plotly_chart(playback_fig, width='stretch')
            st.dataframe(playback_df, width='stretch', hide_index=True)

with tab4:
    st.subheader('🏟️ RL Battle Arena')
    st.caption('Head-to-head benchmark: the trained RL agent faces a fixed non-learning reminder system on the same distraction sequence.')

    arena_c1, arena_c2 = st.columns(2)
    arena_scenario = arena_c1.selectbox('Arena Scenario', list(DEMO_PRESETS.keys()), key='arena_scenario')
    arena_rounds = arena_c2.slider('Arena Rounds', 10, 30, 16, key='arena_rounds')

    if st.button('⚔️ Run RL vs Baseline Arena', width='stretch'):
        agent = get_or_prepare_agent(auto_train=True)
        agent.epsilon = 0.0
        st.session_state['arena_result'] = run_battle_arena(agent, arena_scenario, arena_rounds)

    arena_result = st.session_state.get('arena_result')
    if arena_result:
        summary = arena_result['summary']
        winner_name = 'RL Agent' if summary['rl_total_reward'] >= summary['baseline_total_reward'] else 'Baseline'
        rl_delta = summary['rl_total_reward'] - summary['baseline_total_reward']

        card1, card2 = st.columns(2)
        with card1:
            st.markdown(
                f"""
                <div class="arena-card" style="background:linear-gradient(90deg, #1d4ed8 0%, #0f172a 100%);">
                    <h3 style="margin:0;">🤖 RL Agent</h3>
                    <p style="margin:0.4rem 0;">Adaptive Q-value driven policy</p>
                    <h2 style="margin:0;">{summary['rl_total_reward']:.2f}</h2>
                    <p style="margin:0.3rem 0 0 0;">Avg productivity: {summary['rl_avg_productivity'] * 100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with card2:
            st.markdown(
                f"""
                <div class="arena-card" style="background:linear-gradient(90deg, #334155 0%, #64748b 100%);">
                    <h3 style="margin:0;">📏 Static Baseline</h3>
                    <p style="margin:0.4rem 0;">Fixed non-learning reminder logic</p>
                    <h2 style="margin:0;">{summary['baseline_total_reward']:.2f}</h2>
                    <p style="margin:0.3rem 0 0 0;">Avg productivity: {summary['baseline_avg_productivity'] * 100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric('Arena Winner', winner_name)
        k2.metric('Reward Advantage', f"{rl_delta:.2f}")
        k3.metric('RL Step Win Rate', f"{summary['rl_win_rate'] * 100:.1f}%")
        k4.metric('Lower Screen Load', 'RL' if summary['rl_avg_screen'] <= summary['baseline_avg_screen'] else 'Baseline')
        k5.metric('Avg Policy Shift', f"{summary['avg_policy_shift']:.4f}")

        arena_df = arena_result['table']
        battle_fig = go.Figure()
        battle_fig.add_trace(go.Scatter(x=arena_df['Step'], y=arena_df['RL Reward'].cumsum(), name='RL Cumulative Reward', line=dict(color='#2563eb', width=3)))
        battle_fig.add_trace(go.Scatter(x=arena_df['Step'], y=arena_df['Baseline Reward'].cumsum(), name='Baseline Cumulative Reward', line=dict(color='#64748b', width=3)))
        battle_fig.update_layout(height=340, title='Head-to-Head Reward Race', xaxis_title='Step', yaxis_title='Cumulative Reward')
        st.plotly_chart(battle_fig, width='stretch')

        compare_c1, compare_c2, compare_c3 = st.columns([1.1, 1, 1])
        with compare_c1:
            comparison_fig = go.Figure()
            comparison_fig.add_trace(go.Bar(name='RL Agent', x=ACTION_LABELS, y=arena_result['rl_action_counts'], marker_color='#2563eb'))
            comparison_fig.add_trace(go.Bar(name='Baseline', x=ACTION_LABELS, y=arena_result['baseline_action_counts'], marker_color='#94a3b8'))
            comparison_fig.update_layout(barmode='group', height=320, title='Action Strategy Comparison')
            st.plotly_chart(comparison_fig, width='stretch')

        with compare_c2:
            rl_scores = [summary['rl_total_reward'], summary['rl_avg_productivity'] * 100, (1 - summary['rl_avg_screen']) * 100, summary['rl_win_rate'] * 100]
            baseline_scores = [summary['baseline_total_reward'], summary['baseline_avg_productivity'] * 100, (1 - summary['baseline_avg_screen']) * 100, summary['baseline_win_rate'] * 100]
            max_vals = [max(1, max(rl_scores[i], baseline_scores[i])) for i in range(4)]
            rl_norm = [rl_scores[i] / max_vals[i] for i in range(4)]
            baseline_norm = [baseline_scores[i] / max_vals[i] for i in range(4)]
            radar = go.Figure()
            radar.add_trace(go.Scatterpolar(r=rl_norm + [rl_norm[0]], theta=['Reward', 'Productivity', 'Low Screen Time', 'Step Wins', 'Reward'], fill='toself', name='RL Agent'))
            radar.add_trace(go.Scatterpolar(r=baseline_norm + [baseline_norm[0]], theta=['Reward', 'Productivity', 'Low Screen Time', 'Step Wins', 'Reward'], fill='toself', name='Baseline'))
            radar.update_layout(height=320, title='Who Dominates the Arena?', polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
            st.plotly_chart(radar, width='stretch')

        with compare_c3:
            q_shift_fig = go.Figure()
            q_shift_fig.add_trace(go.Scatter(y=arena_result['q_shift_history'], mode='lines+markers', line=dict(color='#7c3aed', width=3), name='Policy shift'))
            q_shift_fig.update_layout(height=320, title='Live Backend Learning (Q-value shift)', xaxis_title='Arena step', yaxis_title='Shift magnitude')
            st.plotly_chart(q_shift_fig, width='stretch')

        st.dataframe(arena_df.tail(12), width='stretch', hide_index=True)
        st.success('Why RL wins: the backend policy is updated after each arena step using the new reward signal, while the baseline never learns.')
    else:
        st.info('Run the arena to compare the learned RL policy against a static system.')

with tab5:
    st.subheader('Manual Live User Check-In')
    st.caption('Use this to show a real-use workflow: the user enters their current condition and the RL agent responds with a recommendation.')

    mc1, mc2, mc3 = st.columns(3)
    time_label = mc1.selectbox('Time of Day', list(TIME_MAP.keys()))
    app_label = mc2.selectbox('Current App Type', list(APP_TYPE_MAP.keys()))
    screen_minutes = mc3.slider('Screen Time Today (minutes)', 0, 300, 90)

    mc4, mc5, mc6 = st.columns(3)
    focus_level = mc4.slider('Focus Level', 0.0, 1.0, 0.55, 0.05)
    addiction_level = mc5.slider('Urge to Scroll / Addiction Risk', 0.0, 1.0, 0.45, 0.05)
    productivity = mc6.slider('Current Productivity', 0.0, 1.0, 0.60, 0.05)

    goal_text = st.text_input('Current Goal / Task', value='Finish assignment draft')
    mood_text = st.text_input('Current Mood', value='Slightly distracted but motivated')

    if st.button('🧠 Analyze My State', width='stretch'):
        agent = get_or_prepare_agent(auto_train=True)
        manual_state = np.array([
            TIME_MAP[time_label],
            min(1.0, screen_minutes / 300.0),
            APP_TYPE_MAP[app_label],
            focus_level,
            addiction_level,
            productivity,
        ], dtype=np.float32)

        risk_score = risk_engine(agent, manual_state)
        action, action_info = choose_intervention(agent, manual_state, risk_score)
        next_state, base_reward, shaping_reward, total_reward, _ = simulate_transition(manual_state, action)
        title, message, color = reminder_content(action, app_label)

        result = {
            'time_label': time_label,
            'app_label': app_label,
            'risk_score': risk_score,
            'action': action,
            'q_values': action_info['q_values'],
            'pre_update_q_values': action_info['q_values'],
            'manual_state': manual_state,
            'next_state': next_state,
            'base_reward': base_reward,
            'shaping_reward': shaping_reward,
            'total_reward': total_reward,
            'message_title': title,
            'message_body': message,
            'message_color': color,
            'goal': goal_text,
            'mood': mood_text,
            'feedback_applied': False,
            'feedback_label': 'Pending',
            'feedback_reward': 0.0,
            'loss': None,
        }
        st.session_state['manual_result'] = result

        append_checkin_log({
            'time_of_day': time_label,
            'app_type': app_label,
            'screen_minutes': screen_minutes,
            'focus_level': focus_level,
            'addiction_level': addiction_level,
            'productivity': productivity,
            'risk_score': round(risk_score, 3),
            'recommended_action': ACTION_LABELS[action],
            'goal': goal_text,
            'mood': mood_text,
            'feedback': 'pending',
        })

    result = st.session_state.get('manual_result')
    if result:
        st.markdown(
            f"""
            <div class="notice-card" style="background:{result['message_color']};">
                <h3 style="margin:0;">{result['message_title']}</h3>
                <p style="margin:0.4rem 0 0 0;">{result['message_body']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not result.get('feedback_applied', False):
            fb1, fb2 = st.columns(2)
            if fb1.button('✅ I followed this advice', width='stretch'):
                agent = get_or_prepare_agent(auto_train=True)
                feedback_reward = float(result['total_reward'] + 4.0)
                adaptation = agent.adapt_from_feedback(result['manual_state'], result['action'], feedback_reward, result['next_state'], done=False, steps=6)
                agent.save('models/dqn_model.pth')
                result['feedback_applied'] = True
                result['feedback_label'] = 'followed'
                result['feedback_reward'] = feedback_reward
                result['loss'] = adaptation['loss']
                result['post_update_q_values'] = adaptation['post_q_values']
                result['delta_q_values'] = adaptation['delta_q_values']
                st.session_state['manual_result'] = result
                st.success('Backend updated: the RL policy has learned from positive live feedback.')

            if fb2.button('❌ I ignored this advice', width='stretch'):
                agent = get_or_prepare_agent(auto_train=True)
                feedback_reward = float(result['total_reward'] - 5.0)
                adaptation = agent.adapt_from_feedback(result['manual_state'], result['action'], feedback_reward, result['next_state'], done=False, steps=6)
                agent.save('models/dqn_model.pth')
                result['feedback_applied'] = True
                result['feedback_label'] = 'ignored'
                result['feedback_reward'] = feedback_reward
                result['loss'] = adaptation['loss']
                result['post_update_q_values'] = adaptation['post_q_values']
                result['delta_q_values'] = adaptation['delta_q_values']
                st.session_state['manual_result'] = result
                st.warning('Backend updated: the RL policy has learned from negative live feedback.')

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric('Risk Score', f"{result['risk_score'] * 100:.1f}%")
        r2.metric('RL Action', ACTION_LABELS[result['action']])
        r3.metric('Projected Reward', f"{result['total_reward']:.2f}")
        r4.metric('Projected Focus After Action', f"{result['next_state'][3] * 100:.1f}%")
        r5.metric('Feedback Status', result.get('feedback_label', 'Pending').title())

        c_left, c_right = st.columns([1, 1])
        with c_left:
            q_vals = result.get('post_update_q_values', result['q_values'])
            q_fig = go.Figure(go.Bar(x=ACTION_LABELS, y=q_vals, marker_color=[ACTION_COLORS[i] if i == result['action'] else '#cbd5e1' for i in range(5)]))
            q_fig.update_layout(height=320, title='Q-Values for This User Check-In', xaxis_title='Action', yaxis_title='Q-value')
            st.plotly_chart(q_fig, width='stretch')
        with c_right:
            reward_fig = go.Figure(go.Indicator(mode='number+gauge', value=result['risk_score'] * 100, title={'text': 'Predicted Distraction Risk %'}, gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#1d4ed8'}, 'steps': [{'range': [0, 40], 'color': '#dcfce7'}, {'range': [40, 70], 'color': '#fef3c7'}, {'range': [70, 100], 'color': '#fee2e2'}]}))
            reward_fig.update_layout(height=320)
            st.plotly_chart(reward_fig, width='stretch')

        if result.get('feedback_applied', False):
            delta_fig = go.Figure()
            delta_fig.add_trace(go.Bar(name='Before feedback', x=ACTION_LABELS, y=result['pre_update_q_values'], marker_color='#94a3b8'))
            delta_fig.add_trace(go.Bar(name='After feedback', x=ACTION_LABELS, y=result['post_update_q_values'], marker_color='#2563eb'))
            delta_fig.update_layout(barmode='group', height=320, title='Live Backend Learning: Q-values changed after your feedback')
            st.plotly_chart(delta_fig, width='stretch')
            st.info(f"Online RL update complete — reward used: {result['feedback_reward']:.2f}, training loss: {result['loss']:.4f}")

        st.dataframe(format_state_table(result['manual_state'], result['next_state']), width='stretch', hide_index=True)

    st.markdown('### Recent Check-In History')
    if os.path.exists(CHECKIN_LOG_PATH):
        checkin_df = load_checkin_history()
        st.dataframe(checkin_df.tail(10).iloc[::-1], width='stretch', hide_index=True)

        trend_fig = go.Figure()
        trend_fig.add_trace(go.Scatter(y=checkin_df['risk_score'].tail(20), mode='lines+markers', name='Risk Score', line=dict(color='#2563eb')))
        trend_fig.update_layout(height=280, title='Recent Manual Check-In Risk Trend')
        st.plotly_chart(trend_fig, width='stretch')
    else:
        st.info('No manual check-ins saved yet.')

with tab6:
    st.subheader('⚡ Live Lesson Demo')
    st.caption('This tab visualizes the full RL pipeline in real time: simulator data → encoded state → risk score → Q-values → action → reward → policy update.')
    st.markdown(
        """
        <div class="section-tip">
            <strong>Where the data comes from:</strong> every row below is generated live from the selected scenario preset, and the charts are redrawn from those just-created values on each tick.
        </div>
        """,
        unsafe_allow_html=True,
    )

    demo_c1, demo_c2, demo_c3, demo_c4 = st.columns(4)
    selected_scenario = demo_c1.selectbox('Demo Persona', list(DEMO_PRESETS.keys()), key='demo_persona')
    session_steps = demo_c2.slider('Demo Length (ticks)', 10, 30, 16, key='demo_ticks')
    refresh_seconds = demo_c3.slider('Refresh Speed (sec)', 0.1, 0.8, 0.25, 0.05, key='demo_speed')
    live_learning = demo_c4.checkbox('Live policy update each tick', value=True)

    alert_placeholder = st.empty()
    summary_placeholder = st.empty()
    command_center_placeholder = st.empty()
    source_placeholder = st.empty()
    chart_placeholder = st.empty()
    log_placeholder = st.empty()

    if st.button('▶️ Start Live Monitoring Demo', width='stretch'):
        with st.spinner('Preparing live demo engine...'):
            agent = get_or_prepare_agent(auto_train=True)
        agent.epsilon = 0.05

        prev_state = None
        risk_history, focus_history, productivity_history = [], [], []
        reward_history, policy_shift_history = [], []
        log_rows = []

        for step in range(1, session_steps + 1):
            state, context = build_demo_state(step, session_steps, selected_scenario, prev_state)
            risk_score, risk_parts = risk_engine(agent, state, return_components=True)
            action, action_info = choose_intervention(agent, state, risk_score)
            title, message, color = reminder_content(action, context['active_app'])
            next_state, base_reward, shaping_reward, total_reward, _ = simulate_transition(state, action)

            if live_learning:
                adaptation = agent.adapt_from_feedback(state, action, total_reward, next_state, done=(step == session_steps), steps=4)
                pre_q_values = adaptation['pre_q_values']
                post_q_values = adaptation['post_q_values']
                q_shift = float(sum(abs(delta) for delta in adaptation['delta_q_values']))
                loss_value = float(adaptation['loss'])
            else:
                pre_q_values = action_info['q_values']
                post_q_values = action_info['q_values']
                q_shift = 0.0
                loss_value = 0.0

            risk_history.append(risk_score)
            focus_history.append(float(state[3]))
            productivity_history.append(float(state[5]))
            reward_history.append(float(total_reward))
            policy_shift_history.append(float(q_shift))
            log_rows.append({
                'Tick': step,
                'Scenario': selected_scenario,
                'App': context['active_app'],
                'Time': context['time_label'],
                'Risk %': round(risk_score * 100, 1),
                'Decision Mode': action_info['decision_mode'],
                'Action': ACTION_LABELS[action],
                'Reward': round(total_reward, 2),
                'Q Shift': round(q_shift, 4),
            })

            decision_reason = f"{action_info['decision_mode']} | {action_info['override_reason']}"
            alert_placeholder.markdown(
                f"""
                <div class="notice-card" style="background:{color};">
                    <h3 style="margin:0;">{title}</h3>
                    <p style="margin:0.4rem 0 0 0;">{message}</p>
                    <p style="margin:0.45rem 0 0 0;"><strong>Why this action:</strong> {decision_reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with summary_placeholder.container():
                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric('Active App', context['active_app'])
                s2.metric('Learned Risk', f"{risk_parts['learned_risk'] * 100:.1f}%")
                s3.metric('Telemetry Risk', f"{risk_parts['telemetry_risk'] * 100:.1f}%")
                s4.metric('Final Risk', f'{risk_score * 100:.1f}%')
                s5.metric('AI Intervention', ACTION_LABELS[action])
                st.progress(float(state[1]), text=f"Estimated cumulative screen-load: {context['screen_minutes']} minutes | Source: {context['source']}")

            with command_center_placeholder.container():
                st.markdown('### 🕹️ RL Command Center')
                st.markdown(
                    build_command_center_html(context, state, risk_score, action_info, action, total_reward, q_shift=q_shift),
                    unsafe_allow_html=True,
                )
                live_timeline_fig = build_decision_timeline_figure(
                    context,
                    risk_score,
                    action_info,
                    action,
                    total_reward,
                    q_shift=q_shift,
                    step_label=f'Tick {step}',
                )
                st.plotly_chart(live_timeline_fig, width='stretch')

            with source_placeholder.container():
                source_left, source_right = st.columns([1.05, 1.15])
                with source_left:
                    st.markdown('#### Live data being generated right now')
                    st.dataframe(build_state_explainer_table(context, state), width='stretch', hide_index=True)
                with source_right:
                    st.markdown('#### Why the agent chose this action')
                    st.dataframe(
                        build_decision_trace_table(risk_parts, action_info, action, base_reward, shaping_reward, total_reward),
                        width='stretch',
                        hide_index=True,
                    )

            with chart_placeholder.container():
                left_chart, middle_chart, right_chart = st.columns([0.8, 1.15, 1.15])
                with left_chart:
                    gauge = go.Figure(go.Indicator(
                        mode='gauge+number',
                        value=float(risk_score * 100),
                        title={'text': 'Live Distraction Risk %'},
                        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#2563eb'}, 'steps': [{'range': [0, 40], 'color': '#dcfce7'}, {'range': [40, 70], 'color': '#fef3c7'}, {'range': [70, 100], 'color': '#fee2e2'}]},
                    ))
                    gauge.update_layout(height=300)
                    st.plotly_chart(gauge, width='stretch')
                with middle_chart:
                    trend = make_subplots(specs=[[{'secondary_y': True}]])
                    x_vals = list(range(1, len(risk_history) + 1))
                    trend.add_trace(go.Scatter(x=x_vals, y=risk_history, name='Risk', line=dict(color='#2563eb', width=3)), secondary_y=False)
                    trend.add_trace(go.Scatter(x=x_vals, y=focus_history, name='Focus', line=dict(color='#16a34a', width=2)), secondary_y=False)
                    trend.add_trace(go.Scatter(x=x_vals, y=productivity_history, name='Productivity', line=dict(color='#f97316', width=2)), secondary_y=False)
                    trend.add_trace(go.Scatter(x=x_vals, y=reward_history, name='Reward', line=dict(color='#7c3aed', width=2, dash='dot')), secondary_y=True)
                    trend.update_layout(height=300, title='The chart is being rebuilt from the live tick history')
                    trend.update_yaxes(range=[0, 1], title_text='Normalized scores', secondary_y=False)
                    trend.update_yaxes(title_text='Reward', secondary_y=True)
                    st.plotly_chart(trend, width='stretch')
                with right_chart:
                    q_update_fig = go.Figure()
                    q_update_fig.add_trace(go.Bar(name='Before update', x=ACTION_LABELS, y=pre_q_values, marker_color='#94a3b8'))
                    q_update_fig.add_trace(go.Bar(name='After update', x=ACTION_LABELS, y=post_q_values, marker_color='#2563eb'))
                    q_update_fig.update_layout(barmode='group', height=300, title=f'Policy update at tick {step} | Q-shift {q_shift:.4f}')
                    st.plotly_chart(q_update_fig, width='stretch')

            recent_logs = pd.DataFrame(log_rows).tail(8).iloc[::-1]
            log_placeholder.markdown('#### Raw tick-by-tick rows powering the visuals above')
            log_placeholder.dataframe(recent_logs, width='stretch', hide_index=True)
            prev_state = next_state
            time.sleep(refresh_seconds)

        reminder_count = sum(1 for row in log_rows if row['Action'] != 'Observe')
        avg_risk = np.mean(risk_history) * 100
        final_productivity = productivity_history[-1] * 100
        if live_learning:
            st.success(f'Live demo complete — avg risk {avg_risk:.1f}%, reminders triggered {reminder_count}, final productivity {final_productivity:.1f}%, avg Q-shift {np.mean(policy_shift_history):.4f}, last loss {loss_value:.4f}.')
        else:
            st.success(f'Live demo complete — avg risk {avg_risk:.1f}%, reminders triggered {reminder_count}, final productivity {final_productivity:.1f}%.')

st.markdown('---')
st.markdown('### 🚀 Run the project')
st.code("""python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt
python main.py
streamlit run ui/dashboard.py""", language='bash')
