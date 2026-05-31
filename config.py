"""
Nibo - Empathic Robot Head Configuration
Environment-aware settings for Pi and desktop development.
"""
import os
from pathlib import Path

# Load .env file if present
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())

# Environment
ENV = os.getenv("NIBO_ENV", "development")
DEBUG = os.getenv("NIBO_DEBUG", "false").lower() == "true"

# API Keys
INTERHUMAN_API_KEY = os.getenv("INTERHUMAN_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")

# API Endpoints
INTERHUMAN_WS_URL = "wss://api.interhuman.ai/v1/stream/analyze"
MISTRAL_API_URL = "https://api.mistral.ai/v1"
ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1"

# Platform detection
IS_PI = os.path.exists("/sys/firmware/devicetree/base/model")

# Display settings
if IS_PI:
    DISPLAY_WIDTH = 800
    DISPLAY_HEIGHT = 480
    FULLSCREEN = True
else:
    DISPLAY_WIDTH = 800
    DISPLAY_HEIGHT = 480
    FULLSCREEN = False

# Target FPS for eye rendering
TARGET_FPS = 60

# Camera settings
CAMERA_DEVICE = 0  # /dev/video0 for USB camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Audio settings
AUDIO_DEVICE = 1  # Card 1 for DELTACO W-200 mic
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

# State engine settings
SIGNAL_SMOOTHING_WINDOW = 5  # Rolling average over N samples
STATE_TRANSITION_DELAY = 0.5  # Minimum seconds between state changes
IDLE_TIMEOUT = 120  # Seconds before entering RESTING state (2 minutes)

# Eye animation settings
BLINK_INTERVAL_MIN = 2.0  # Minimum seconds between blinks
BLINK_INTERVAL_MAX = 6.0  # Maximum seconds between blinks
BLINK_DURATION = 0.15  # Seconds for a blink
MICRO_MOVEMENT_SCALE = 0.02  # Subtle gaze drift amount

# Touch settings
PETTING_THRESHOLD = 2.0  # Seconds of sustained drag to trigger CONTENT
TAP_THRESHOLD = 0.2  # Max seconds for a tap
DOUBLE_TAP_THRESHOLD = 0.4  # Max seconds between taps

# Colors (RGB)
COLORS = {
    "background": (20, 20, 30),
    "eye_glow": (0, 200, 220),  # Cyan/teal like Cozmo
    "sclera": (255, 255, 250),
    "iris": (70, 130, 180),
    "pupil": (20, 20, 20),
    "highlight": (255, 255, 255),
    "eyelid": (20, 20, 30),
}

# Logging
import logging
LOG_LEVEL = logging.DEBUG if DEBUG else logging.INFO
