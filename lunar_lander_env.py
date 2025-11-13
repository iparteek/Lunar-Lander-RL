"""
Simple Lunar Lander Environment for Reinforcement Learning
"""
import numpy as np
import pygame


class LunarLanderEnv:
    """
    A simple lunar lander environment where the agent must safely land on the ground.
    
    State: [x_position, y_position, x_velocity, y_velocity, angle, fuel]
    Actions: 0=Do Nothing, 1=Fire Main Engine, 2=Fire Left Thruster, 3=Fire Right Thruster
    """
    
    def __init__(self, width=800, height=600):
        self.width = width
        self.height = height
        self.gravity = 0.4  # Reduced gravity for easier landing
        self.max_fuel = 150  # More fuel
        self.reset()
        
    def reset(self):
        """Reset the environment to initial state"""
        self.x = self.width // 2
        self.y = 100
        self.vx = np.random.uniform(-1, 1)  # Slower initial velocity
        self.vy = 0
        self.angle = 0
        self.fuel = self.max_fuel
        self.landed = False
        self.crashed = False
        self.steps = 0
        self.max_steps = 600  # More time to land
        
        return self._get_state()
    
    def _get_state(self):
        """Get current state as numpy array"""
        return np.array([
            self.x / self.width,  # Normalize position
            self.y / self.height,
            self.vx / 10,  # Normalize velocities
            self.vy / 10,
            self.angle / 30,  # Normalize angle
            self.fuel / self.max_fuel
        ])
    
    def step(self, action):
        """
        Take a step in the environment
        
        Args:
            action: 0=Do Nothing, 1=Fire Main Engine, 2=Fire Left, 3=Fire Right
            
        Returns:
            state, reward, done, info
        """
        self.steps += 1
        
        # Apply gravity
        self.vy += self.gravity
        
        # Apply actions if fuel available
        if self.fuel > 0:
            if action == 1:  # Main engine
                self.vy -= 1.5  # Stronger main engine
                self.fuel -= 0.8  # Less fuel consumption
            elif action == 2:  # Left thruster
                self.vx += 0.4
                self.angle -= 3
                self.fuel -= 0.3
            elif action == 3:  # Right thruster
                self.vx -= 0.4
                self.angle += 3
                self.fuel -= 0.3
        
        # Update position
        self.x += self.vx
        self.y += self.vy
        
        # Limit angle
        self.angle = np.clip(self.angle, -30, 30)
        
        # Check boundaries
        if self.x < 0 or self.x > self.width:
            self.crashed = True
            
        # Check landing/crash
        done = False
        reward = 0
        
        if self.y >= self.height - 50:  # Ground level
            if abs(self.vx) < 3 and abs(self.vy) < 4 and abs(self.angle) < 20:  # More forgiving
                # Successful landing
                self.landed = True
                reward = 200  # Bigger reward
                done = True
            else:
                # Crashed
                self.crashed = True
                reward = -50  # Less harsh penalty
                done = True
        
        # Check if out of bounds or timeout
        if self.crashed or self.steps >= self.max_steps:
            done = True
            if self.crashed:
                reward = -50
        
        # Shaping rewards to guide learning
        if not done:
            reward = -0.05  # Smaller step penalty
            # Bigger bonuses for good behavior
            if abs(self.angle) < 5:
                reward += 0.1
            if abs(self.vy) < 2:
                reward += 0.15
            # Reward for being close to center
            distance_from_center = abs(self.x - self.width // 2) / self.width
            reward += (1 - distance_from_center) * 0.1
            # Reward for low altitude with low speed
            if self.y > self.height - 200 and abs(self.vy) < 3:
                reward += 0.2
        
        info = {
            'landed': self.landed,
            'crashed': self.crashed,
            'fuel': self.fuel
        }
        
        return self._get_state(), reward, done, info
    
    def render(self, screen=None):
        """Render the environment using pygame"""
        if screen is None:
            return
            
        # Clear screen
        screen.fill((0, 0, 20))  # Dark blue space
        
        # Draw ground
        pygame.draw.rect(screen, (100, 100, 100), 
                        (0, self.height - 50, self.width, 50))
        
        # Draw landing pad
        landing_pad_x = self.width // 2 - 50
        pygame.draw.rect(screen, (0, 255, 0), 
                        (landing_pad_x, self.height - 55, 100, 5))
        
        # Draw lander
        lander_size = 20
        lander_color = (255, 255, 255)
        if self.landed:
            lander_color = (0, 255, 0)
        elif self.crashed:
            lander_color = (255, 0, 0)
            
        pygame.draw.polygon(screen, lander_color, [
            (int(self.x), int(self.y)),
            (int(self.x - lander_size), int(self.y + lander_size)),
            (int(self.x + lander_size), int(self.y + lander_size))
        ])
        
        # Draw fuel bar
        fuel_width = 100
        fuel_height = 10
        pygame.draw.rect(screen, (100, 100, 100), (10, 10, fuel_width, fuel_height))
        pygame.draw.rect(screen, (0, 255, 0), 
                        (10, 10, int(fuel_width * self.fuel / self.max_fuel), fuel_height))
        
        # Draw text
        font = pygame.font.Font(None, 24)
        text = font.render(f"Fuel: {int(self.fuel)}", True, (255, 255, 255))
        screen.blit(text, (10, 25))
        
        velocity_text = font.render(f"Vx: {self.vx:.1f} Vy: {self.vy:.1f}", True, (255, 255, 255))
        screen.blit(velocity_text, (10, 50))
        
        pygame.display.flip()
