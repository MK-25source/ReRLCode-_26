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