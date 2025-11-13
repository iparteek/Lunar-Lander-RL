"""
Play/Visualize the trained Lunar Lander agent
"""
import pygame
import time
from lunar_lander_env import LunarLanderEnv
from train import QLearningAgent


def play_game(agent, num_episodes=5, fps=30):
    """
    Visualize the trained agent playing the game
    
    Args:
        agent: Trained QLearningAgent
        num_episodes: Number of episodes to play
        fps: Frames per second for rendering
    """
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Lunar Lander - RL Agent")
    clock = pygame.time.Clock()
    
    env = LunarLanderEnv()
    
    print("Controls:")
    print("- Press SPACE to start next episode")
    print("- Press ESC to quit")
    print("-" * 50)
    
    episode = 0
    running = True
    playing = False
    
    while running and episode < num_episodes:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    playing = True
        
        if not playing:
            screen.fill((0, 0, 20))
            font = pygame.font.Font(None, 36)
            text = font.render("Press SPACE to start", True, (255, 255, 255))
            screen.blit(text, (250, 300))
            pygame.display.flip()
            clock.tick(30)
            continue
        
        # Run episode
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        
        while not done and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            # Agent chooses action
            action = agent.choose_action(state, training=False)
            
            # Environment step
            next_state, reward, done, info = env.step(action)
            
            # Render
            env.render(screen)
            
            # Update
            state = next_state
            total_reward += reward
            steps += 1
            
            clock.tick(fps)
        
        # Episode summary
        print(f"Steps: {steps}")
        print(f"Total Reward: {total_reward:.2f}")
        if info['landed']:
            print("✓ SUCCESSFUL LANDING!")
        elif info['crashed']:
            print("✗ CRASHED!")
        else:
            print("✗ TIMEOUT!")
        
        episode += 1
        playing = False
        
        # Wait a bit before next episode
        time.sleep(1)
    
    pygame.quit()
    print("\nGame closed.")


def play_manual():
    """
    Play the game manually using keyboard controls
    """
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Lunar Lander - Manual Control")
    clock = pygame.time.Clock()
    
    env = LunarLanderEnv()
    
    print("Manual Controls:")
    print("- UP ARROW: Fire main engine")
    print("- LEFT ARROW: Fire left thruster")
    print("- RIGHT ARROW: Fire right thruster")
    print("- R: Reset")
    print("- ESC: Quit")
    print("-" * 50)
    
    state = env.reset()
    running = True
    done = False
    total_reward = 0
    
    while running:
        action = 0  # Default: do nothing
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    state = env.reset()
                    done = False
                    total_reward = 0
                    print("\nGame Reset")
        
        # Get keyboard input
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            action = 1  # Main engine
        elif keys[pygame.K_LEFT]:
            action = 2  # Left thruster
        elif keys[pygame.K_RIGHT]:
            action = 3  # Right thruster
        
        # Step environment
        if not done:
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            state = next_state
            
            if done:
                print(f"\nTotal Reward: {total_reward:.2f}")
                if info['landed']:
                    print("✓ SUCCESSFUL LANDING!")
                elif info['crashed']:
                    print("✗ CRASHED!")
                else:
                    print("✗ TIMEOUT!")
                print("Press R to reset")
        
        # Render
        env.render(screen)
        clock.tick(30)
    
    pygame.quit()
    print("\nGame closed.")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "manual":
        # Manual play mode
        play_manual()
    else:
        # AI agent mode
        agent = QLearningAgent()
        if agent.load():
            play_game(agent, num_episodes=5)
        else:
            print("No trained agent found! Please run train.py first.")
            print("\nOr play manually with: python play.py manual")
