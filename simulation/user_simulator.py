import numpy as np


class UserSimulator:
    def __init__(self, num_users=5):
        self.num_users = num_users
        self.users = self.generate_user_profiles()
        self.current_user = 0

    def generate_user_profiles(self):
        profiles = []
        for _ in range(self.num_users):
            profile = {
                'addiction_level': float(np.random.beta(2, 5)),
                'willpower': float(np.random.beta(3, 2)),
                'productivity_preference': float(np.random.rand()),
                'time_sensitivity': float(np.random.rand()),
                'social_preference': float(np.random.rand()),
                'gaming_preference': float(np.random.rand()),
            }
            profile['addiction_sensitivity'] = profile['addiction_level']
            profile['productivity_bias'] = profile['productivity_preference']
            profiles.append(profile)
        return profiles

    def respond(self, action, state):
        user = self.users[self.current_user]
        time_of_day, screen_time, usage_type, focus_level, addiction_level, productivity = state

        base_prob = 0.5

        if action == 0:
            prob = base_prob - user['willpower'] * 0.3
        elif action == 1:
            prob = base_prob + user['willpower'] * 0.2
        elif action == 2:
            prob = base_prob + user['productivity_preference'] * 0.3
        elif action == 3:
            prob = (1 - user['addiction_level']) * user['willpower']
        else:
            prob = user['productivity_preference'] + user['willpower'] * 0.2

        if time_of_day > 0.7:
            prob *= (1 + user['time_sensitivity'] * 0.2)

        if usage_type > 0.6 and action in [3, 4]:
            prob *= (1 - user['addiction_level'])

        prob = float(np.clip(prob, 0.05, 0.95))
        response = np.random.rand() < prob

        if response and action in [3, 4]:
            user['addiction_level'] = max(0, user['addiction_level'] - 0.01)
        elif not response and action == 0:
            user['addiction_level'] = min(1, user['addiction_level'] + 0.005)

        user['addiction_sensitivity'] = user['addiction_level']
        return response

    def switch_user(self):
        self.current_user = (self.current_user + 1) % self.num_users

    def get_current_user_profile(self):
        return dict(self.users[self.current_user])