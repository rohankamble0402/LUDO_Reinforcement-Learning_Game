import pygame
import random
import numpy as np

# =========================
# Initialize Pygame
# =========================

pygame.init()

WIDTH = 800
HEIGHT = 600

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI RL Ludo")

clock = pygame.time.Clock()

# =========================
# Colors
# =========================

WHITE = (255,255,255)
BLACK = (0,0,0)
RED = (255,0,0)
BLUE = (0,0,255)
GREEN = (0,255,0)
YELLOW = (255,255,0)

# =========================
# Board Settings
# =========================

BOARD_SIZE = 20
CELL_SIZE = 35

# =========================
# RL Q-Table
# =========================

Q = {}

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.2

# =========================
# Player Positions
# =========================

player_pos = [0, 0]

current_player = 0

# =========================
# Draw Board
# =========================

def draw_board():

    screen.fill((30,30,40))

    font = pygame.font.SysFont(None, 28)

    for i in range(BOARD_SIZE):

        x = 50 + i * CELL_SIZE

        y = HEIGHT // 2

        pygame.draw.rect(
            screen,
            WHITE,
            (x,y,CELL_SIZE,CELL_SIZE),
            2
        )

        text = font.render(str(i), True, WHITE)

        screen.blit(text,(x+10,y-25))

    # Player 1
    pygame.draw.circle(
        screen,
        RED,
        (
            50 + player_pos[0] * CELL_SIZE + 18,
            HEIGHT//2 + 18
        ),
        15
    )

    # Player 2
    pygame.draw.circle(
        screen,
        BLUE,
        (
            50 + player_pos[1] * CELL_SIZE + 18,
            HEIGHT//2 + 18
        ),
        15
    )

# =========================
# Dice Roll
# =========================

def roll_dice():
    return random.randint(1,6)

# =========================
# Q-Learning Functions
# =========================

def get_q(state, action):
    return Q.get((state,action),0)

def choose_action(state):

    if random.uniform(0,1) < EPSILON:
        return random.randint(1,6)

    q_values = [
        get_q(state,a)
        for a in range(1,7)
    ]

    max_q = max(q_values)

    actions = [
        a for a,q in zip(range(1,7),q_values)
        if q == max_q
    ]

    return random.choice(actions)

def update_q(state, action, reward, next_state):

    old_q = get_q(state,action)

    future_q = max([
        get_q(next_state,a)
        for a in range(1,7)
    ])

    new_q = old_q + ALPHA * (
        reward + GAMMA * future_q - old_q
    )

    Q[(state,action)] = new_q

# =========================
# RL Training
# =========================

def train_ai(episodes=5000):

    global player_pos

    for ep in range(episodes):

        player_pos = [0,0]

        done = False

        while not done:

            state = tuple(player_pos)

            action = choose_action(state)

            player_pos[0] += action

            reward = -1

            if player_pos[0] >= BOARD_SIZE-1:

                reward = 100

                done = True

            next_state = tuple(player_pos)

            update_q(
                state,
                action,
                reward,
                next_state
            )

print("🤖 Training RL Agent...")
train_ai()
print("✅ Training Complete!")

# =========================
# Game Loop
# =========================

running = True

font = pygame.font.SysFont(None, 40)

winner = None

while running:

    clock.tick(30)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_SPACE and not winner:

                dice = roll_dice()

                player_pos[current_player] += dice

                if player_pos[current_player] >= BOARD_SIZE-1:

                    player_pos[current_player] = BOARD_SIZE-1

                    winner = current_player + 1

                current_player = 1 - current_player

    draw_board()

    # Status Text
    text = font.render(
        f"Player {current_player+1} Turn | SPACE = Roll Dice",
        True,
        YELLOW
    )

    screen.blit(text,(50,100))

    if winner:

        win_text = font.render(
            f"🏆 Player {winner} Wins!",
            True,
            GREEN
        )

        screen.blit(win_text,(250,200))

    pygame.display.update()

pygame.quit()