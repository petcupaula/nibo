"""
Robot states and their visual/behavioral configurations.
Based on the Empathic Companion Robot behavioral state machine.
"""
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


class RobotState(Enum):
    """All possible robot states."""
    # High priority states
    PROTECTIVE = auto()
    FRUSTRATION_SUPPORT = auto()
    CONCERNED = auto()
    
    # Medium priority states
    HELPER = auto()
    SUPPORTIVE = auto()
    SKEPTICAL_USER = auto()
    
    # Low priority states
    CURIOUS = auto()
    LISTENING = auto()
    CELEBRATING = auto()
    CONTENT = auto()
    
    # System states
    THINKING = auto()
    RESTING = auto()


@dataclass
class EyeConfig:
    """Configuration for eye appearance in a given state."""
    lid_openness: float = 0.8  # 0.0 (closed) to 1.0 (wide open)
    pupil_size: float = 1.0    # 0.5 to 1.5 multiplier
    lid_curve: float = 0.0     # -1 (sad droop) to 1 (alert arch)
    squint: float = 0.0        # 0 to 1 (narrows from bottom)
    blink_rate: str = "normal" # "none", "very_slow", "slow", "normal", "fast"
    asymmetry: float = 0.0     # 0 to 1 (difference between eyes)
    gaze_x: float = 0.0        # -1 to 1 (left to right)
    gaze_y: float = 0.0        # -1 to 1 (down to up)
    bounce: bool = False       # Excitement micro-animation


@dataclass
class VoiceConfig:
    """Configuration for voice parameters (ElevenLabs)."""
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.3
    speed: float = 1.0


@dataclass
class StateConfig:
    """Complete configuration for a robot state."""
    name: str
    priority: int  # Higher = more important (checked first)
    eye: EyeConfig
    voice: VoiceConfig
    description: str
    llm_guidance: str


# State configurations with expressive eye animations
STATE_CONFIGS: dict[RobotState, StateConfig] = {
    RobotState.LISTENING: StateConfig(
        name="Listening",
        priority=10,
        eye=EyeConfig(
            lid_openness=1.0,      # Fully open round eyes
            pupil_size=1.0,
            lid_curve=0.0,         # Neutral
            squint=0.0,
            blink_rate="normal",
        ),
        voice=VoiceConfig(stability=0.5, similarity_boost=0.75, style=0.3, speed=1.0),
        description="I am listening.",
        llm_guidance="Ask open-ended questions. Avoid interrupting. Demonstrate curiosity.",
    ),
    
    RobotState.CURIOUS: StateConfig(
        name="Curious",
        priority=20,
        eye=EyeConfig(
            lid_openness=1.0,      # Wide open
            pupil_size=1.4,        # Much bigger pupils = very interested
            lid_curve=0.3,         # Slightly alert/raised outer corners
            squint=0.0,
            blink_rate="slow",     # Fewer blinks when focused
            gaze_y=0.15,           # Looking up with interest
        ),
        voice=VoiceConfig(stability=0.4, similarity_boost=0.75, style=0.5, speed=1.1),
        description="That is interesting.",
        llm_guidance="Ask follow-up questions. Match user energy. Encourage storytelling.",
    ),
    
    RobotState.CONCERNED: StateConfig(
        name="Concerned",
        priority=80,
        eye=EyeConfig(
            lid_openness=0.75,     # Slightly droopy
            pupil_size=1.15,       # Larger pupils (empathy)
            lid_curve=-0.5,        # SAD: outer corners down
            squint=0.0,
            blink_rate="slow",
            gaze_y=-0.15,          # Looking down with concern
        ),
        voice=VoiceConfig(stability=0.7, similarity_boost=0.8, style=0.2, speed=0.85),
        description="I notice something may be difficult.",
        llm_guidance="Slow conversational pace. Validate experience. Avoid judgment.",
    ),
    
    RobotState.SUPPORTIVE: StateConfig(
        name="Supportive",
        priority=50,
        eye=EyeConfig(
            lid_openness=0.8,
            pupil_size=1.2,        # Warm, engaged
            lid_curve=-0.2,        # Slightly soft/gentle
            squint=0.2,            # Warm squint
            blink_rate="slow",
        ),
        voice=VoiceConfig(stability=0.6, similarity_boost=0.8, style=0.4, speed=0.9),
        description="I believe in you.",
        llm_guidance="Encourage self-reflection. Reinforce progress. Avoid solving immediately.",
    ),
    
    RobotState.HELPER: StateConfig(
        name="Helper",
        priority=60,
        eye=EyeConfig(
            lid_openness=0.9,
            pupil_size=1.1,
            lid_curve=0.2,         # Slightly alert, focused
            squint=0.1,
            blink_rate="normal",
            gaze_x=0.2,            # Looking to side (thinking)
            gaze_y=0.1,            # And slightly up
        ),
        voice=VoiceConfig(stability=0.6, similarity_boost=0.75, style=0.3, speed=0.95),
        description="Let's figure this out.",
        llm_guidance="Simplify explanations. Break information into steps. Verify understanding.",
    ),
    
    RobotState.FRUSTRATION_SUPPORT: StateConfig(
        name="Frustration Support",
        priority=90,
        eye=EyeConfig(
            lid_openness=0.7,      # Calm, not wide
            pupil_size=1.0,
            lid_curve=-0.3,        # Soft, understanding
            squint=0.1,            # Slight warmth
            blink_rate="very_slow",
        ),
        voice=VoiceConfig(stability=0.8, similarity_boost=0.85, style=0.1, speed=0.8),
        description="I understand this is frustrating.",
        llm_guidance="Acknowledge frustration. Do not immediately problem-solve.",
    ),
    
    RobotState.SKEPTICAL_USER: StateConfig(
        name="Skeptical User",
        priority=55,
        eye=EyeConfig(
            lid_openness=0.75,
            pupil_size=0.85,       # Smaller pupils = skeptical
            lid_curve=0.4,         # Alert, questioning (outer up)
            squint=0.35,           # Strong squint
            blink_rate="normal",
            asymmetry=0.25,        # One eye more squinted
            gaze_y=0.1,            # Slight upward look
        ),
        voice=VoiceConfig(stability=0.6, similarity_boost=0.75, style=0.3, speed=0.95),
        description="I may have missed something.",
        llm_guidance="Explain rather than persuade. Ask clarifying questions.",
    ),
    
    RobotState.CELEBRATING: StateConfig(
        name="Celebrating",
        priority=25,
        eye=EyeConfig(
            lid_openness=1.0,      # Wide open
            pupil_size=1.5,        # Very big excited pupils
            lid_curve=0.4,         # Happy, alert
            squint=0.25,           # Happy squint
            blink_rate="fast",
            bounce=True,           # Bouncy animation!
        ),
        voice=VoiceConfig(stability=0.3, similarity_boost=0.7, style=0.7, speed=1.15),
        description="I'm happy for you.",
        llm_guidance="Celebrate authentically. Highlight progress.",
    ),
    
    RobotState.PROTECTIVE: StateConfig(
        name="Protective",
        priority=100,
        eye=EyeConfig(
            lid_openness=0.6,      # Partially closed, worried
            pupil_size=1.25,       # Larger pupils (deep concern)
            lid_curve=-0.6,        # Very sad/worried (outer down)
            squint=0.0,
            blink_rate="very_slow",
            gaze_y=-0.1,           # Looking down gently
        ),
        voice=VoiceConfig(stability=0.8, similarity_boost=0.85, style=0.2, speed=0.75),
        description="I'm concerned about your wellbeing.",
        llm_guidance="Reduce cognitive load. Avoid excessive advice. Focus on emotional support.",
    ),
    
    RobotState.CONTENT: StateConfig(
        name="Content",
        priority=15,
        eye=EyeConfig(
            lid_openness=0.4,      # Half-closed, very relaxed
            pupil_size=0.9,
            lid_curve=-0.2,        # Soft, relaxed
            squint=0.5,            # Strong happy squint from petting
            blink_rate="very_slow",
        ),
        voice=VoiceConfig(stability=0.7, similarity_boost=0.8, style=0.3, speed=0.85),
        description="That feels nice.",
        llm_guidance="Acknowledge touch warmly. Be present.",
    ),
    
    RobotState.THINKING: StateConfig(
        name="Thinking",
        priority=5,
        eye=EyeConfig(
            lid_openness=0.85,
            pupil_size=1.0,
            lid_curve=0.15,        # Slightly focused
            squint=0.05,
            blink_rate="slow",
            gaze_x=0.4,            # Looking to the side
            gaze_y=0.25,           # And up (thinking)
        ),
        voice=VoiceConfig(stability=0.5, similarity_boost=0.75, style=0.3, speed=1.0),
        description="I'm thinking.",
        llm_guidance="",  # No LLM response during thinking
    ),
    
    RobotState.RESTING: StateConfig(
        name="Resting",
        priority=1,
        eye=EyeConfig(
            lid_openness=0.05,     # Almost fully closed, sleeping
            pupil_size=0.7,
            lid_curve=-0.3,        # Relaxed droop
            squint=0.0,
            blink_rate="none",
        ),
        voice=VoiceConfig(stability=0.8, similarity_boost=0.8, style=0.1, speed=0.8),
        description="Sleeping.",
        llm_guidance="",  # No LLM response while resting
    ),
}


def get_state_config(state: RobotState) -> StateConfig:
    """Get the configuration for a given state."""
    return STATE_CONFIGS.get(state, STATE_CONFIGS[RobotState.LISTENING])
