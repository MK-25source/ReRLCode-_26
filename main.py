import pygame
import sys
import matplotlib.pyplot as plt
from agent import Agent
from game import SnakeGame
from utils import plot, save_plot, ensure_dir
import os
import threading
import time

# --- GUI BUTTONS ---
BUTTON_WIDTH = 180
BUTTON_HEIGHT = 40
BUTTON_MARGIN = 15
INFO_PANEL_WIDTH = 250

# --- COLORS ---
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
DARK_GRAY = (50, 50, 50)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
BLACK = (0, 0, 0)

pygame.init()
font = pygame.font.SysFont('arial', 25)
small_font = pygame.font.SysFont('arial', 18)

class Button:
    def __init__(self, x, y, w, h, text, color=GRAY, text_color=BLACK):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.color = color
        self.text_color = text_color
        self.active = True
    def draw(self, surface):
        pygame.draw.rect(surface, self.color, self.rect)
        pygame.draw.rect(surface, DARK_GRAY, self.rect, 2)
        txt = small_font.render(self.text, True, self.text_color)
        surface.blit(txt, (self.rect.x + (self.rect.width-txt.get_width())//2, self.rect.y + (self.rect.height-txt.get_height())//2))
    def is_clicked(self, pos):
        return self.active and self.rect.collidepoint(pos)


class SnakeRLApp:
    def __init__(self):
        self.game_width = 400
        self.game_height = 400
        self.info_panel_width = INFO_PANEL_WIDTH
        self.window = pygame.display.set_mode((self.game_width + self.info_panel_width, self.game_height))
        pygame.display.set_caption('Snake RL - DQN')
        self.clock = pygame.time.Clock()
        self.agent = Agent()
        self.game = SnakeGame(self.game_width, self.game_height)
        self.scores = []
        self.mean_scores = []
        self.episodes = 0
        self.running = False
        self.paused = False
        self.demo_mode = False
        self.best_score = 0
        self.fps = 10
        self.model_path = 'model.pth'
        self._setup_buttons()
        ensure_dir('plots')
        self.train_thread = None
        self.stop_training = threading.Event()

    def _setup_buttons(self):
        bx = self.game_width + 30
        by = 40
        self.btn_train = Button(bx, by, BUTTON_WIDTH, BUTTON_HEIGHT, 'Start Training', GREEN)
        self.btn_pause = Button(bx, by+BUTTON_HEIGHT+BUTTON_MARGIN, BUTTON_WIDTH, BUTTON_HEIGHT, 'Pause', BLUE)
        self.btn_demo = Button(bx, by+2*(BUTTON_HEIGHT+BUTTON_MARGIN), BUTTON_WIDTH, BUTTON_HEIGHT, 'Run Trained Model', RED)
        self.btn_reset = Button(bx, by+3*(BUTTON_HEIGHT+BUTTON_MARGIN), BUTTON_WIDTH, BUTTON_HEIGHT, 'Reset Game', GRAY)
        self.btn_speed = Button(bx, by+4*(BUTTON_HEIGHT+BUTTON_MARGIN), BUTTON_WIDTH, BUTTON_HEIGHT, 'Speed: 10', GRAY)
        self.buttons = [self.btn_train, self.btn_pause, self.btn_demo, self.btn_reset, self.btn_speed]

    def draw_info_panel(self):
        panel_x = self.game_width
        pygame.draw.rect(self.window, DARK_GRAY, (panel_x, 0, self.info_panel_width, self.game_height))
        y = 10
        info = [
            f"Score: {self.game.score}",
            f"High Score: {self.best_score}",
            f"Episode: {self.episodes}",
            f"Epsilon: {max(self.agent.epsilon, 0):.2f}",
            f"FPS: {self.fps}",
        ]
        for line in info:
            txt = font.render(line, True, WHITE)
            self.window.blit(txt, (panel_x + 20, y))
            y += 40
        for btn in self.buttons:
            btn.draw(self.window)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.stop_training.set()
                pygame.quit()
                sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                pos = pygame.mouse.get_pos()
                if self.btn_train.is_clicked(pos):
                    if not self.running:
                        self.running = True
                        self.paused = False
                        self.demo_mode = False
                        self.stop_training.clear()
                        if self.train_thread is None or not self.train_thread.is_alive():
                            self.train_thread = threading.Thread(target=self.training_loop, daemon=True)
                            self.train_thread.start()
                elif self.btn_pause.is_clicked(pos):
                    self.paused = not self.paused
                    self.btn_pause.text = 'Resume' if self.paused else 'Pause'
                elif self.btn_demo.is_clicked(pos):
                    self.running = False
                    self.demo_mode = True
                    self.paused = False
                    self.stop_training.set()
                    self.agent.load_model(self.model_path)
                elif self.btn_reset.is_clicked(pos):
                    self.reset_game()
                elif self.btn_speed.is_clicked(pos):
                    self.fps = 5 if self.fps == 10 else 10
                    self.btn_speed.text = f'Speed: {self.fps}'

    def reset_game(self):
        self.stop_training.set()
        if self.train_thread is not None and self.train_thread.is_alive():
            self.train_thread.join(timeout=1)
        self.game.reset()
        self.agent.n_games = 0
        self.scores.clear()
        self.mean_scores.clear()
        self.episodes = 0
        self.best_score = 0
        self.running = False
        self.demo_mode = False
        self.paused = False


    def train_step(self):
        state_old = self.agent.get_state(self.game)
        final_move = self.agent.get_action(state_old)
        reward, done, score = self.game.play_step(final_move)
        state_new = self.agent.get_state(self.game)
        self.agent.train_short_memory(state_old, final_move, reward, state_new, done)
        self.agent.remember(state_old, final_move, reward, state_new, done)
        if done:
            self.game.reset()
            self.agent.n_games += 1
            self.episodes += 1
            if self.episodes % 5 == 0:
                self.agent.train_long_memory()
            self.scores.append(score)
            self.best_score = max(self.best_score, score)
            mean_score = sum(self.scores[-100:]) / min(100, len(self.scores))
            self.mean_scores.append(mean_score)
            print(f'Episode: {self.episodes} | Score: {score} | Best: {self.best_score} | Mean: {mean_score:.2f} | Epsilon: {self.agent.epsilon:.2f}')
            if score >= self.best_score:
                self.agent.save_model(self.model_path)
            if self.episodes % 10 == 0:
                save_plot(self.scores, self.mean_scores, f'plots/plot_{self.episodes}.png')

    def training_loop(self):
        while self.running and not self.stop_training.is_set():
            if not self.paused:
                self.train_step()
            pygame.event.pump()  # keep GUI responsive
            time.sleep(0.001)

    def demo_step(self):
        state = self.agent.get_state(self.game)
        final_move = self.agent.get_action(state)
        _, done, score = self.game.play_step(final_move)
        if done:
            self.game.reset()

    def run(self):
        while True:
            self.handle_events()
            if self.demo_mode and not self.paused:
                self.demo_step()
            self.game._update_ui()
            self.draw_info_panel()
            pygame.display.flip()
            self.clock.tick(self.fps)

if __name__ == '__main__':
    app = SnakeRLApp()
    app.run()
