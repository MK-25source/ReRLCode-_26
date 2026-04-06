import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

pygame.init()
font = pygame.font.SysFont('arial', 25)

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4
    
Point = namedtuple('Point', 'x, y')

# --- CYBERPUNK COLORS ---
WHITE = (255, 255, 255)
RED = (200, 0, 0)
NEON_RED = (255, 0, 80)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
NEON_GREEN = (57, 255, 20)
NEON_BLUE = (0, 255, 255)
DARK_GREY = (20, 20, 20)
GRID_COLOR = (40, 40, 40)
BLACK = (0, 0, 0)

BLOCK_SIZE = 20
SPEED = 25


class SnakeGameAI:
    
    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake AI - Lidar Vision')
        self.clock = pygame.time.Clock()
        self.reset()
        
    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.w/2, self.h/2)
        self.snake = [self.head, 
                      Point(self.head.x-BLOCK_SIZE, self.head.y),
                      Point(self.head.x-(2*BLOCK_SIZE), self.head.y)]
        
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        
    def _place_food(self):
        x = random.randint(0, (self.w-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE 
        y = random.randint(0, (self.h-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    # --- UPDATED: RAYCASTING WITH RETURN VALUES FOR DRAWING ---
    def get_collision_distance(self, point, direction):
        start_x, start_y = point.x, point.y
        step_x, step_y = direction
        
        distance = 0
        current_x, current_y = start_x + step_x, start_y + step_y
        max_blocks = 20 # How far can it see?
        
        while distance < max_blocks:
            if current_x < 0 or current_x >= self.w or current_y < 0 or current_y >= self.h:
                break
            if Point(current_x, current_y) in self.snake:
                break
                
            current_x += step_x
            current_y += step_y
            distance += 1
            
        # Return Normalized Distance (0-1) AND the raw distance for drawing
        norm_dist = max(0, (max_blocks - distance) / max_blocks)
        return norm_dist, distance
        
    def play_step(self, action):
        self.frame_iteration += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        # Calculate old distance for reward shaping
        dist_before = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)

        self._move(action) 
        self.snake.insert(0, self.head)
        
        # Calculate new distance
        dist_after = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)

        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score
            
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()
            # Reward Shaping
            if dist_after < dist_before:
                reward = 1 
            else:
                reward = -1.5 # Slightly higher penalty to discourage looping
        
        self._update_ui()
        self.clock.tick(SPEED)
        return reward, game_over, self.score
    
    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False
        
    def _update_ui(self):
        # 1. Dark Theme Background
        self.display.fill(DARK_GREY)
        
        # 2. Draw Faint Grid
        for x in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (x, 0), (x, self.h))
        for y in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (0, y), (self.w, y))

        # 3. VISUALIZE LIDAR RAYS (The Unique Part)
        # We recalculate rays just for graphics (lightweight)
        bs = BLOCK_SIZE
        directions = [
            (0, -bs), (0, bs), (-bs, 0), (bs, 0), 
            (-bs, -bs), (bs, -bs), (-bs, bs), (bs, bs)
        ]
        
        head_center = (self.head.x + bs/2, self.head.y + bs/2)
        
        for d in directions:
            # We only need the raw distance for drawing
            _, dist = self.get_collision_distance(self.head, d)
            
            # Calculate end point of the laser
            end_x = head_center[0] + (d[0]/bs) * (dist * bs)
            end_y = head_center[1] + (d[1]/bs) * (dist * bs)
            
            # Color logic: Red if close (< 3 blocks), Green if safe
            if dist < 4:
                color = NEON_RED
                thickness = 2
            else:
                color = NEON_GREEN
                thickness = 1
                
            pygame.draw.line(self.display, color, head_center, (end_x, end_y), thickness)

        # 4. Draw Snake with Neon Outline
        for i, pt in enumerate(self.snake):
            color = NEON_BLUE if i == 0 else BLUE2
            rect = pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE)
            pygame.draw.rect(self.display, color, rect)
            pygame.draw.rect(self.display, WHITE, rect, 1) # Outline

        # 5. Draw Eyes on Head
        self._draw_eyes(self.head)
            
        # 6. Draw Food
        pygame.draw.rect(self.display, NEON_RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        
        text = font.render("Score: " + str(self.score), True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def _draw_eyes(self, head):
        # Calculate eye position based on direction
        center_x = head.x + BLOCK_SIZE // 2
        center_y = head.y + BLOCK_SIZE // 2
        eye_offset = 5
        pupil_offset = 2
        
        # Simple logic to place eyes on the "front" of the face
        eye_color = WHITE
        pupil_color = BLACK
        
        # Default eyes (if moving right)
        left_eye = (center_x + 2, center_y - eye_offset)
        right_eye = (center_x + 2, center_y + eye_offset)
        
        if self.direction == Direction.LEFT:
            left_eye = (center_x - 6, center_y - eye_offset)
            right_eye = (center_x - 6, center_y + eye_offset)
        elif self.direction == Direction.UP:
            left_eye = (center_x - eye_offset, center_y - 6)
            right_eye = (center_x + eye_offset, center_y - 6)
        elif self.direction == Direction.DOWN:
            left_eye = (center_x - eye_offset, center_y + 2)
            right_eye = (center_x + eye_offset, center_y + 2)
            
        pygame.draw.circle(self.display, eye_color, left_eye, 4)
        pygame.draw.circle(self.display, eye_color, right_eye, 4)
        pygame.draw.circle(self.display, pupil_color, left_eye, 2)
        pygame.draw.circle(self.display, pupil_color, right_eye, 2)
        
    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx] 
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx] 
        else: 
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
            
        self.head = Point(x, y)