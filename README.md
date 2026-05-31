# Nibo - Empathic Robot Head

An empathic companion robot that uses Interhuman AI's social signal analysis to adapt both its visual behavior (animated eyes) and conversational responses in real-time.

## Features

- **Animated Eyes**: Expressive robot eyes rendered with Pygame that react to the user's emotional state
- **Social Signal Detection**: Uses Interhuman AI to detect engagement, hesitation, stress, confusion, and other social signals from video
- **Audio Event Detection**: ElevenLabs Scribe v2 detects laughter, sighs, and other non-verbal sounds
- **Empathic Conversation**: Mistral Large generates contextually appropriate responses based on detected signals
- **Dynamic Voice**: ElevenLabs TTS adjusts voice parameters (stability, style, speed) based on robot state
- **Touch Interaction**: Responds to petting, taps, and other touch gestures on the touchscreen

## Robot States

The robot transitions between states based on detected signals:

| State | Trigger | Behavior |
|-------|---------|----------|
| LISTENING | Engaged user | Attentive eyes, open questions |
| CURIOUS | High interest | Wide eyes, follow-up questions |
| CONCERNED | Stress/hesitation | Soft eyes, validation |
| SUPPORTIVE | Low confidence | Warm expression, encouragement |
| HELPER | Confusion | Head tilt, simplify explanations |
| CELEBRATING | High confidence + agreement | Happy eyes, celebrate progress |
| CONTENT | Petting touch | Half-closed eyes, purring |
| PROTECTIVE | Prolonged stress | Very gentle, reduce cognitive load |
| RESTING | 5 min idle | Eyes closed, sleeping |

## Hardware Requirements

- Raspberry Pi 4/5 (4GB+ RAM)
- USB webcam with microphone (e.g., DELTACO W-200)
- Touchscreen display (800x480 or higher)
- Speaker (3.5mm or USB)

## Setup

### 1. Clone and install

```bash
git clone https://github.com/youruser/nibo.git
cd nibo
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required API keys:
- `INTERHUMAN_API_KEY` - [Interhuman AI](https://interhuman.ai) for social signals
- `MISTRAL_API_KEY` - [Mistral AI](https://mistral.ai) for LLM
- `ELEVENLABS_API_KEY` - [ElevenLabs](https://elevenlabs.io) for STT/TTS
- `ELEVENLABS_VOICE_ID` - Your ElevenLabs voice ID

### 3. Run

```bash
# Development mode (windowed, debug overlay)
python main.py --debug --no-fullscreen

# With mock signals (no API needed)
python main.py --debug --mock-signals

# Production mode (fullscreen)
python main.py
```

## Development

### Local development on Mac/Linux

```bash
# Run with auto-reload
make dev

# Deploy to Pi
make deploy

# View Pi logs
make logs
```

### Debug controls

- `SPACE` - Cycle through states
- `B` - Trigger blink
- `ESC` - Quit

### Project structure

```
nibo/
├── main.py              # Entry point
├── config.py            # Configuration
├── display/
│   └── eyes.py          # Eye rendering
├── state/
│   ├── states.py        # State definitions
│   └── engine.py        # State machine
├── media/
│   ├── capture.py       # Camera/mic capture
│   └── stream.py        # Interhuman API client
├── conversation/
│   ├── stt.py           # ElevenLabs STT
│   ├── llm.py           # Mistral LLM
│   └── tts.py           # ElevenLabs TTS
└── scripts/
    ├── nibo.service     # Systemd service
    └── test_hardware.py # Hardware test
```

## Deployment

### Install as systemd service

```bash
make install-service
make restart
```

### Raspberry Pi Connect

Access your Pi remotely via [connect.raspberrypi.com](https://connect.raspberrypi.com):
- **Remote Shell**: Deploy, debug, view logs
- **Screen Sharing**: See the robot eyes display

## Design Principles

From the Empathic Companion Robot spec:

1. React to observable signals, never claim certainty about emotions
2. Avoid "You are sad" - prefer "You seem hesitant"
3. Create a feeling of being noticed
4. Prioritize empathy over efficiency
5. Prioritize listening over advice

The robot's value comes from understanding **how** something is said, not only **what** is said.

## License

MIT
