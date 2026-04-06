import torch
import numpy as np
from game import SnakeGameAI
from agent import Agent

# 1. Inherit from Agent but override get_action to remove ALL randomness
class InferenceAgent(Agent):
    def get_action(self, state):
        # Pure Exploitation: Always choose the best predicted move
        final_move = [0, 0, 0]
        state0 = torch.tensor(state, dtype=torch.float).unsqueeze(0)
        
        # Ask the model what to do
        prediction = self.model(state0)
        move = torch.argmax(prediction).item()
        final_move[move] = 1
        
        return final_move

def play_game():
    agent = InferenceAgent()
    game = SnakeGameAI()
    
    # Force load the model if it wasn't loaded in __init__
    if agent.model.load():
        print("Model loaded! Starting game...")
    else:
        print("No model found! Please train the agent first using 'python agent.py'")
        return

    record = 0
    
    while True:
        # 1. Get current state
        state_old = agent.get_state(game)

        # 2. Get move (Deterministic - no random moves)
        final_move = agent.get_action(state_old)

        # 3. Perform move
        reward, done, score = game.play_step(final_move)
        
        # (Note: We removed train_short_memory and remember)

        if done:
            game.reset()
            agent.n_games += 1
            
            if score > record:
                record = score
                
            print('Game', agent.n_games, 'Score', score, 'Record:', record)

if __name__ == '__main__':
    play_game()