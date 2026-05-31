"""
Eye renderer - Draws animated robot eyes using Pygame.
"""
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import Optional

import pygame

import config
from state.states import RobotState, get_state_config, EyeConfig

logger = logging.getLogger("nibo.display")


@dataclass
class EyeState:
    """Current animated state of a single eye."""
    lid_openness: float = 0.8
    pupil_x: float = 0.0
    pupil_y: float = 0.0
    pupil_size: float = 1.0
    lid_curve: float = 0.0
    squint: float = 0.0
    blink_progress: float = 0.0  # 0 = open, 1 = closed


def ease_in_out(t: float) -> float:
    """Smooth easing function."""
    return t * t * (3 - 2 * t)


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation."""
    return a + (b - a) * t


class Eye:
    """A single animated eye."""

    def __init__(self, center_x: int, center_y: int, size: int, is_left: bool = True):
        self.center_x = center_x
        self.center_y = center_y
        self.size = size  # Overall eye size (width)
        self.is_left = is_left
        
        # Current state
        self.state = EyeState()
        
        # Target state (for smooth transitions)
        self.target = EyeState()
        
        # Animation
        self.transition_speed = 3.0  # How fast to transition to target
        
        # Blink state
        self.is_blinking = False
        self.blink_timer = 0.0
        self.next_blink_time = self._random_blink_interval()
        
        # Micro-movement
        self.micro_offset_x = 0.0
        self.micro_offset_y = 0.0
        self.micro_timer = 0.0
        
        # Bounce animation
        self.bounce_offset = 0.0
        self.bounce_timer = 0.0
        self.is_bouncing = False

    def _random_blink_interval(self) -> float:
        """Get random time until next blink."""
        return random.uniform(config.BLINK_INTERVAL_MIN, config.BLINK_INTERVAL_MAX)

    def set_target(self, eye_config: EyeConfig, asymmetry_factor: float = 0.0):
        """Set target state from config."""
        self.target.lid_openness = eye_config.lid_openness
        self.target.pupil_size = eye_config.pupil_size
        self.target.lid_curve = eye_config.lid_curve
        self.target.squint = eye_config.squint
        self.target.pupil_x = eye_config.gaze_x
        self.target.pupil_y = eye_config.gaze_y
        
        # Apply asymmetry (for curious, skeptical states)
        if asymmetry_factor > 0 and self.is_left:
            self.target.lid_openness *= (1 + asymmetry_factor * 0.1)
            self.target.squint *= (1 - asymmetry_factor * 0.3)
        
        self.is_bouncing = eye_config.bounce

    def update(self, dt: float, blink_rate: str):
        """Update eye animation."""
        # Smooth transition to target
        t = min(1.0, dt * self.transition_speed)
        self.state.lid_openness = lerp(self.state.lid_openness, self.target.lid_openness, t)
        self.state.pupil_x = lerp(self.state.pupil_x, self.target.pupil_x, t)
        self.state.pupil_y = lerp(self.state.pupil_y, self.target.pupil_y, t)
        self.state.pupil_size = lerp(self.state.pupil_size, self.target.pupil_size, t)
        self.state.lid_curve = lerp(self.state.lid_curve, self.target.lid_curve, t)
        self.state.squint = lerp(self.state.squint, self.target.squint, t)
        
        # Handle blinking
        self._update_blink(dt, blink_rate)
        
        # Micro-movements for liveliness
        self._update_micro_movement(dt)
        
        # Bounce animation
        self._update_bounce(dt)

    def _update_blink(self, dt: float, blink_rate: str):
        """Update blink animation."""
        if blink_rate == "none":
            # Don't reset blink_progress here - it may be controlled externally
            return
        
        # Blink rate multipliers
        rate_multipliers = {
            "very_slow": 2.0,
            "slow": 1.5,
            "normal": 1.0,
            "fast": 0.6,
        }
        multiplier = rate_multipliers.get(blink_rate, 1.0)
        
        if self.is_blinking:
            # Progress through blink
            self.blink_timer += dt
            progress = self.blink_timer / config.BLINK_DURATION
            
            if progress < 0.5:
                # Closing
                self.state.blink_progress = ease_in_out(progress * 2)
            elif progress < 1.0:
                # Opening
                self.state.blink_progress = ease_in_out(1 - (progress - 0.5) * 2)
            else:
                # Blink complete
                self.is_blinking = False
                self.blink_timer = 0.0
                self.state.blink_progress = 0.0
                self.next_blink_time = self._random_blink_interval() * multiplier
        else:
            # Wait for next blink
            self.next_blink_time -= dt
            if self.next_blink_time <= 0:
                self.is_blinking = True

    def _update_micro_movement(self, dt: float):
        """Subtle random gaze drift for liveliness."""
        self.micro_timer += dt
        
        # Slowly drift the micro offset
        if self.micro_timer > 0.5:  # Update every 0.5 seconds
            self.micro_timer = 0.0
            target_x = random.uniform(-1, 1) * config.MICRO_MOVEMENT_SCALE
            target_y = random.uniform(-1, 1) * config.MICRO_MOVEMENT_SCALE
            self.micro_offset_x = lerp(self.micro_offset_x, target_x, 0.3)
            self.micro_offset_y = lerp(self.micro_offset_y, target_y, 0.3)

    def _update_bounce(self, dt: float):
        """Excitement bounce animation."""
        if self.is_bouncing:
            self.bounce_timer += dt * 8  # Speed of bounce
            self.bounce_offset = math.sin(self.bounce_timer) * 5  # 5 pixel amplitude
        else:
            self.bounce_offset = lerp(self.bounce_offset, 0, dt * 5)
            self.bounce_timer = 0

    def draw(self, surface: pygame.Surface):
        """Draw the eye."""
        eye_width = self.size
        eye_height = self.size 

        # Apply bounce offset
        center_y = self.center_y + int(self.bounce_offset)
        
        # Calculate effective lid openness (accounting for blink)
        effective_openness = self.state.lid_openness * (1 - self.state.blink_progress)
        effective_openness = max(0.05, effective_openness)  # Never fully closed
        
        # Apply squint (reduces height from bottom)
        squint_reduction = self.state.squint * 0.4
        effective_openness *= (1 - squint_reduction)
        
        # Sclera (white of eye) - draw as full circle
        sclera_rect = pygame.Rect(
            self.center_x - eye_width // 2,
            center_y - eye_height // 2,
            eye_width,
            eye_height
        )
        
        # Draw sclera as full circle
        pygame.draw.ellipse(surface, config.COLORS["sclera"], sclera_rect)
        
        # Iris and pupil position
        pupil_range_x = eye_width * 0.25
        pupil_range_y = eye_height * 0.15 * effective_openness
        
        pupil_offset_x = (self.state.pupil_x + self.micro_offset_x) * pupil_range_x
        pupil_offset_y = (self.state.pupil_y + self.micro_offset_y) * pupil_range_y
        
        iris_x = self.center_x + int(pupil_offset_x)
        iris_y = center_y + int(pupil_offset_y)
        
        # Iris size
        base_iris_radius = int(eye_width * 0.22)
        iris_radius = int(base_iris_radius * self.state.pupil_size)
        
        # Draw iris
        pygame.draw.circle(surface, config.COLORS["iris"], (iris_x, iris_y), iris_radius)
        
        # Pupil size
        pupil_radius = int(iris_radius * 0.5)
        
        # Draw pupil
        pygame.draw.circle(surface, config.COLORS["pupil"], (iris_x, iris_y), pupil_radius)
        
        # Highlight (gives life to the eye)
        highlight_radius = int(iris_radius * 0.2)
        highlight_x = iris_x - int(iris_radius * 0.3)
        highlight_y = iris_y - int(iris_radius * 0.3)
        pygame.draw.circle(surface, config.COLORS["highlight"], (highlight_x, highlight_y), highlight_radius)
        
        # Draw eyelids (mask the top and bottom)
        self._draw_eyelids(surface, center_y, eye_width, eye_height, effective_openness)

    def _draw_eyelids(self, surface: pygame.Surface, center_y: int, 
                      eye_width: int, eye_height: int, openness: float):
        """Draw eyelids that mask the eye.
        
        When open (openness=1.0): eyes are fully round, no eyelids visible
        When closing (openness->0): eyelids come in from top and bottom,
        creating an elongated oval that closes to a line
        
        lid_curve affects the angle/shape:
        - Negative values: sad/droopy (outer corners down)
        - Positive values: alert/angry (outer corners up)
        """
        lid_color = config.COLORS["eyelid"]
        
        # lid_coverage: 0 = fully open, 1 = fully closed
        lid_coverage = (1 - openness)
        
        # Get lid curve from current state (-1 to 1)
        lid_curve = self.state.lid_curve
        
        # Calculate curve offset for outer corners
        # Positive curve = outer corners up (alert/angry)
        # Negative curve = outer corners down (sad/droopy)
        curve_offset = int(eye_height * 0.15 * lid_curve)
        
        # Always draw eyelids if there's any curve (for expression)
        # or if closing during blink
        if lid_coverage < 0.05 and abs(lid_curve) < 0.1:
            return  # Eyes fully open and no expression curve
        
        # Minimum lid coverage when expressing emotion
        effective_coverage = max(lid_coverage, abs(lid_curve) * 0.15)
        
        # Upper eyelid
        points = []
        for i in range(25):
            t = i / 24
            angle = t * math.pi  # 0 to pi
            
            # X position follows eye curve
            x = self.center_x + int((eye_width // 2) * math.cos(math.pi - angle))
            
            # Base Y follows top of eye
            base_y = center_y - int((eye_height // 2) * math.sin(angle))
            
            # Add coverage (how far lid comes down)
            y = base_y + int(eye_height * effective_coverage * 0.5)
            
            # Add curve effect - outer corners go up/down based on lid_curve
            # t=0 is left edge, t=1 is right edge, t=0.5 is center
            # For left eye: left edge is outer, right edge is inner
            # For right eye: right edge is outer, left edge is inner
            distance_from_center = abs(t - 0.5) * 2  # 0 at center, 1 at edges
            
            if self.is_left:
                # Left eye: outer corner is at t=0
                outer_factor = 1 - t  # 1 at left (outer), 0 at right (inner)
            else:
                # Right eye: outer corner is at t=1
                outer_factor = t  # 0 at left (inner), 1 at right (outer)
            
            # Apply curve to outer portion more than inner
            y += int(curve_offset * outer_factor)
            
            points.append((x, y))
        
        # Close polygon above the eye
        points.append((self.center_x + eye_width // 2 + 10, center_y - eye_height))
        points.append((self.center_x - eye_width // 2 - 10, center_y - eye_height))
        
        if len(points) >= 3:
            pygame.draw.polygon(surface, lid_color, points)
        
        # Lower eyelid (mirror of upper, but curve effect is inverted)
        points = []
        for i in range(25):
            t = i / 24
            angle = t * math.pi
            
            x = self.center_x + int((eye_width // 2) * math.cos(math.pi - angle))
            base_y = center_y + int((eye_height // 2) * math.sin(angle))
            y = base_y - int(eye_height * effective_coverage * 0.5)
            
            # Lower lid curve is opposite - when upper outer goes down (sad),
            # lower outer goes up slightly to match
            if self.is_left:
                outer_factor = 1 - t
            else:
                outer_factor = t
            
            # Lower lid moves opposite direction but less dramatically
            y -= int(curve_offset * outer_factor * 0.3)
            
            points.append((x, y))
        
        # Close polygon below the eye
        points.append((self.center_x + eye_width // 2 + 10, center_y + eye_height))
        points.append((self.center_x - eye_width // 2 - 10, center_y + eye_height))
        
        if len(points) >= 3:
            pygame.draw.polygon(surface, lid_color, points)


class EyeRenderer:
    """Renders both eyes and manages their animation."""

    def __init__(self, surface: pygame.Surface, width: int, height: int):
        self.surface = surface
        self.width = width
        self.height = height
        
        # Calculate eye positions and size
        eye_size = int(min(width, height) * 0.70)  # Much bigger eyes
        eye_spacing = int(width * 0.28)  # More space between eyes (was 0.22)
        center_y = int(height * 0.48)
        
        # Create eyes
        self.left_eye = Eye(
            center_x=width // 2 - eye_spacing,
            center_y=center_y,
            size=eye_size,
            is_left=True
        )
        self.right_eye = Eye(
            center_x=width // 2 + eye_spacing,
            center_y=center_y,
            size=eye_size,
            is_left=False
        )
        
        # Current state
        self.current_state = RobotState.LISTENING
        self.blink_rate = "normal"
        
        # Synchronized blink timing (managed here, not per-eye)
        self._next_blink_time = self._random_blink_interval()
        self._blink_rate_multiplier = 1.0

    def _random_blink_interval(self) -> float:
        """Get random time until next synchronized blink."""
        return random.uniform(config.BLINK_INTERVAL_MIN, config.BLINK_INTERVAL_MAX)

    def set_state(self, state: RobotState):
        """Set the target state for the eyes."""
        if state == self.current_state:
            return
        
        self.current_state = state
        state_config = get_state_config(state)
        eye_config = state_config.eye
        
        self.blink_rate = eye_config.blink_rate
        
        # Update blink rate multiplier
        rate_multipliers = {
            "none": 0,
            "very_slow": 2.0,
            "slow": 1.5,
            "normal": 1.0,
            "fast": 0.6,
        }
        self._blink_rate_multiplier = rate_multipliers.get(self.blink_rate, 1.0)
        
        # Set targets for both eyes
        self.left_eye.set_target(eye_config, eye_config.asymmetry)
        self.right_eye.set_target(eye_config, 0)  # Right eye is reference
        
        logger.debug(f"Eye state set to {state.name}")

    def update(self, dt: float):
        """Update eye animations."""
        # Handle synchronized blinking (both eyes together)
        self._update_synchronized_blink(dt)
        
        # Update individual eye animations (but skip their independent blink logic)
        self.left_eye.update(dt, "none")  # Pass "none" to skip per-eye blink
        self.right_eye.update(dt, "none")

    def _update_synchronized_blink(self, dt: float):
        """Handle synchronized blinking for both eyes."""
        if self.blink_rate == "none" or self._blink_rate_multiplier == 0:
            self.left_eye.state.blink_progress = 0.0
            self.right_eye.state.blink_progress = 0.0
            return
        
        # Check if either eye is currently blinking
        if self.left_eye.is_blinking or self.right_eye.is_blinking:
            # Progress through blink for both eyes
            self.left_eye._update_blink(dt, self.blink_rate)
            self.right_eye._update_blink(dt, self.blink_rate)
            
            # Sync the blink progress (in case they got out of sync)
            avg_progress = (self.left_eye.state.blink_progress + self.right_eye.state.blink_progress) / 2
            self.left_eye.state.blink_progress = avg_progress
            self.right_eye.state.blink_progress = avg_progress
            
            # Check if blink is complete
            if not self.left_eye.is_blinking and not self.right_eye.is_blinking:
                self._next_blink_time = self._random_blink_interval() * self._blink_rate_multiplier
        else:
            # Wait for next blink
            self._next_blink_time -= dt
            if self._next_blink_time <= 0:
                self.blink()  # Trigger synchronized blink

    def draw(self):
        """Draw both eyes."""
        self.left_eye.draw(self.surface)
        self.right_eye.draw(self.surface)

    def look_at(self, x: float, y: float):
        """Make eyes look at a specific point (-1 to 1 range)."""
        self.left_eye.target.pupil_x = x
        self.left_eye.target.pupil_y = y
        self.right_eye.target.pupil_x = x
        self.right_eye.target.pupil_y = y

    def look_around(self):
        """Random look to the side (for idle animation)."""
        import random
        x = random.uniform(-0.6, 0.6)
        y = random.uniform(-0.3, 0.3)
        self.look_at(x, y)

    def blink(self):
        """Trigger a synchronized blink (both eyes together)."""
        self.left_eye.is_blinking = True
        self.left_eye.blink_timer = 0
        self.left_eye.state.blink_progress = 0
        self.right_eye.is_blinking = True
        self.right_eye.blink_timer = 0
        self.right_eye.state.blink_progress = 0

    def wink(self, left: bool = True):
        """Trigger a wink (one eye only)."""
        eye = self.left_eye if left else self.right_eye
        eye.is_blinking = True
        eye.blink_timer = 0
        eye.state.blink_progress = 0
