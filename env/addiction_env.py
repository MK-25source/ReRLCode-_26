import numpy as np


class SimpleDiscrete:
    def __init__(self, n):
        self.n = n

    def sample(self):
        return int(np.random.randint(self.n))


class SimpleBox:
    def __init__(self, low, high, shape, dtype=np.float32):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


class AddictionEnv:
    def __init__(self, user_profile=None):
        self.observation_space = SimpleBox(low=0, high=1, shape=(6,), dtype=np.float32)
        self.action_space = SimpleDiscrete(5)
        self.state = None
        self.user_profile = user_profile or {'addiction_sensitivity': 0.5, 'productivity_bias': 0.5, 'willpower': 0.5}
        self.step_count = 0
        self.max_steps = 60
        self.reset()

    def reset(self):
        addiction_level = float(self.user_profile.get('addiction_level', self.user_profile.get('addiction_sensitivity', 0.5)))
        productivity_bias = float(self.user_profile.get('productivity_preference', self.user_profile.get('productivity_bias', 0.5)))
        willpower = float(self.user_profile.get('willpower', 0.5))

        self.state = np.array([
            np.random.rand(),
            0.0,
            np.random.choice([0.2, 0.5, 0.8]),
            np.clip(0.35 + 0.3 * willpower, 0, 1),
            np.clip(addiction_level, 0, 1),
            np.clip(productivity_bias, 0, 1)
        ], dtype=np.float32)
        self.step_count = 0
        return self.state

    def step(self, action):
        time_of_day, screen_time, usage_type, focus_level, addiction_level, productivity = self.state

        distraction_penalty = -5 if usage_type > 0.5 else 1
        base_reward = 0.0

        if action == 0:
            base_reward = distraction_penalty - 2
            focus_level -= 0.05
            screen_time += 0.08
        elif action == 1:
            base_reward = 1.5 + focus_level * 2 - addiction_level
            focus_level += 0.03
        elif action == 2:
            base_reward = 2.5 + productivity * 2
            focus_level += 0.06
            productivity += 0.04
            screen_time -= 0.03
        elif action == 3:
            success_prob = max(0.15, 1 - addiction_level)
            if np.random.rand() < success_prob:
                base_reward = 9.0
                usage_type = 0.2
                productivity += 0.08
                focus_level += 0.08
                screen_time -= 0.05
            else:
                base_reward = -8.0
                addiction_level += 0.02
        elif action == 4:
            base_reward = 4.0 + (1 - addiction_level) * 4
            productivity += 0.06
            focus_level += 0.04
            usage_type = max(0.2, usage_type - 0.05)

        time_of_day = (time_of_day + 0.08) % 1
        screen_time = np.clip(screen_time + np.random.normal(0.03, 0.015), 0, 1)
        focus_level = np.clip(focus_level + np.random.normal(0, 0.03), 0, 1)
        addiction_level = np.clip(addiction_level + np.random.normal(0, 0.008), 0, 1)
        productivity = np.clip(productivity + np.random.normal(0, 0.02), 0, 1)

        if time_of_day > 0.8:
            usage_type = np.clip(usage_type + np.random.normal(0.08, 0.03), 0.2, 0.8)
        elif focus_level > 0.7:
            usage_type = np.clip(usage_type - np.random.normal(0.08, 0.03), 0.2, 0.8)

        next_state = np.array([time_of_day, screen_time, usage_type, focus_level, addiction_level, productivity], dtype=np.float32)

        self.step_count += 1
        done = self.step_count >= self.max_steps
        self.state = next_state

        info = {'distraction_risk': float(usage_type > 0.5), 'productivity': float(productivity)}
        return next_state, float(base_reward), done, info