# Nibo - Empathic Robot Head

An empathic companion robot that uses Interhuman AI's social signal analysis to adapt both its visual behavior (animated eyes) and conversational responses in real-time.

## Features

- **Animated Eyes**: Expressive robot eyes rendered with Pygame that react to the user's emotional state
- **Social Signal Detection**: Uses Interhuman AI to detect engagement, hesitation, stress, confusion, and other social signals from video
- **Conversation Quality Index**: CQI metrics (clarity, energy, rapport) modulate voice expressiveness
- **Audio Event Detection**: ElevenLabs Scribe v2 detects laughter, sighs, and other non-verbal sounds
- **Empathic Conversation**: Mistral Large generates contextually appropriate responses based on detected signals
- **Dynamic Voice**: ElevenLabs v3 TTS adjusts voice parameters (stability, style, speed) based on robot state, plus audio tags for expressive speech (`[laughs]`, `[sighs]`, `[whispers]`, etc.)
- **Touch Interaction**: Responds to petting, taps, and other touch gestures on the touchscreen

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

---

## Signal Response System

This section describes how Nibo responds to different inputs and how those inputs map to changes in the robot's behavior (eyes, voice, conversation).

### Input Sources

#### 1. Social Signals (Interhuman AI)
Real-time analysis of video stream providing categorical levels:

| Signal | Values | Description |
|--------|--------|-------------|
| engagement | engaged / disengaged / neutral | Overall attention state |
| interest | low / medium / high | Level of curiosity/engagement with topic |
| stress | low / medium / high | Signs of tension or anxiety |
| hesitation | low / medium / high | Uncertainty in speech/behavior |
| confusion | low / medium / high | Difficulty understanding |
| frustration | low / medium / high | Signs of annoyance or irritation |
| confidence | low / medium / high | Self-assurance level |
| uncertainty | low / medium / high | Doubt about what to say/do |
| skepticism | low / medium / high | Doubt about what's being said |
| agreement | low / medium / high | Alignment with conversation |
| disagreement | low / medium / high | Opposition to what's being said |

#### 2. Conversation Quality Index - CQI (Interhuman AI)
Numeric metrics (0-100) about conversation dynamics:

| Metric | Description |
|--------|-------------|
| cqi_quality_index | Overall conversation quality score |
| cqi_clarity | How clear the communication is |
| cqi_authority | Speaker's perceived authority/confidence |
| cqi_energy | Energy level of the conversation |
| cqi_rapport | Connection/rapport between participants |
| cqi_learning | Learning/growth happening in conversation |

#### 3. Audio Events (ElevenLabs Scribe v2)
Non-speech sounds detected during transcription (with timestamps):
- laughter, nervous laugh, sigh, crying, applause, cough, sniff

#### 4. Touch Input
- Tap (quick touch)
- Double tap
- Petting (sustained drag motion > 2 seconds)
- Hold

#### 5. Time-based
- Idle timeout (2 minutes of no interaction) → RESTING state

---

### Input → State Mapping

States are evaluated in priority order. The first matching condition wins.

| Priority | State | Trigger Condition |
|----------|-------|-------------------|
| 100 | **PROTECTIVE** | stress=high AND engagement=disengaged |
| 90 | **FRUSTRATION_SUPPORT** | frustration=high OR (frustration≥medium AND stress≥medium) |
| 80 | **CONCERNED** | stress=high OR hesitation=high |
| 60 | **HELPER** | confusion=high OR confusion=medium |
| 55 | **SKEPTICAL_USER** | skepticism=high OR disagreement≥medium |
| 50 | **SUPPORTIVE** | confidence=low AND uncertainty≥medium |
| 25 | **CELEBRATING** | confidence=high AND engagement=engaged AND agreement=high |
| 20 | **CURIOUS** | interest=high |
| 15 | **CONTENT** | Touch: petting detected |
| 10 | **LISTENING** | Default (no other conditions met) |
| 5 | **THINKING** | System: processing/generating response |
| 1 | **RESTING** | Time: idle > 2 minutes |

---

### State → Eye Changes

Each state produces specific eye parameters:

| State | Lid Open | Pupil | Lid Curve | Squint | Gaze | Blink | Special |
|-------|----------|-------|-----------|--------|------|-------|---------|
| **LISTENING** | 1.0 | 1.0x | 0 (neutral) | 0 | center | normal | Default |
| **CURIOUS** | 1.0 | **1.4x** | +0.3 (alert) | 0 | up | slow | Big pupils, raised |
| **CONCERNED** | 0.75 | 1.15x | **-0.5 (sad)** | 0 | down | slow | Droopy outer corners |
| **SUPPORTIVE** | 0.8 | 1.2x | -0.2 (soft) | 0.2 | center | slow | Warm squint |
| **HELPER** | 0.9 | 1.1x | +0.2 (focused) | 0.1 | side+up | normal | Thinking pose |
| **FRUSTRATION_SUPPORT** | 0.7 | 1.0x | -0.3 (soft) | 0.1 | center | very slow | Understanding |
| **SKEPTICAL_USER** | 0.75 | **0.85x** | **+0.4 (alert)** | **0.35** | up | normal | **Asymmetric**, questioning |
| **CELEBRATING** | 1.0 | **1.5x** | +0.4 (happy) | 0.25 | center | fast | **Bounce**, big pupils |
| **PROTECTIVE** | 0.6 | 1.25x | **-0.6 (worried)** | 0 | down | very slow | Very droopy |
| **CONTENT** | 0.4 | 0.9x | -0.2 (relaxed) | **0.5** | center | very slow | Happy squint |
| **THINKING** | 0.85 | 1.0x | +0.15 | 0.05 | side+up | slow | Looking away |
| **RESTING** | **0.05** | 0.7x | -0.3 (relaxed) | 0 | center | none | Sleeping |

#### Eye Parameter Effects
- **Lid Openness**: 0.0 = closed, 1.0 = fully open
- **Pupil Size**: Larger = interest/empathy/excitement, smaller = skepticism
- **Lid Curve**: Negative = sad/droopy (outer corners down), Positive = alert/happy (outer corners up)
- **Squint**: Creates warmth (happy squint) or skepticism
- **Gaze**: Where eyes look (-1 to 1 on x/y axes)
- **Asymmetry**: Different openness between eyes (skeptical look)
- **Bounce**: Vertical bouncing animation (excitement)

---

### State → Voice Changes

Each state adjusts ElevenLabs TTS parameters:

| State | Stability | Style | Speed | Resulting Voice |
|-------|-----------|-------|-------|-----------------|
| **LISTENING** | 0.5 | 0.3 | 1.0 | Neutral, attentive |
| **CURIOUS** | 0.4 | **0.5** | **1.1** | Animated, engaged |
| **CONCERNED** | **0.7** | 0.2 | **0.85** | Calm, gentle, slower |
| **SUPPORTIVE** | 0.6 | 0.4 | 0.9 | Warm, encouraging |
| **HELPER** | 0.6 | 0.3 | 0.95 | Clear, helpful |
| **FRUSTRATION_SUPPORT** | **0.8** | **0.1** | **0.8** | Very calm, steady, slow |
| **SKEPTICAL_USER** | 0.6 | 0.3 | 0.95 | Thoughtful |
| **CELEBRATING** | **0.3** | **0.7** | **1.15** | Excited, expressive, fast |
| **PROTECTIVE** | **0.8** | 0.2 | **0.75** | Soft, careful, slowest |
| **CONTENT** | 0.7 | 0.3 | 0.85 | Relaxed, warm |

#### Voice Parameter Effects
- **Stability**: Higher = more consistent tone, Lower = more variation
- **Style**: Higher = more expressive/emotional
- **Speed**: Speech rate multiplier

*Note: Each state also applies an audio tag for emotional direction. See [ElevenLabs v3 Audio Tags](#elevenlabs-v3-audio-tags) below.*

---

### ElevenLabs v3 Audio Tags

Nibo uses ElevenLabs v3 which supports audio tags for expressive speech synthesis. Audio tags are applied at two levels:

#### 1. State-Based Tags (Automatic)
The TTS engine automatically prepends an audio tag based on the current robot state:

| State | Auto Tag | Effect |
|-------|----------|--------|
| CURIOUS | `[curious]` | Inquisitive, interested tone |
| CONCERNED | `[sympathetic]` | Gentle, caring tone |
| SUPPORTIVE | `[warm]` | Encouraging, supportive tone |
| HELPER | `[helpful]` | Clear, instructive tone |
| FRUSTRATION_SUPPORT | `[calm]` | Soothing, steady tone |
| SKEPTICAL_USER | `[thoughtful]` | Reflective, measured tone |
| CELEBRATING | `[excited]` | Enthusiastic, joyful tone |
| PROTECTIVE | `[gentle]` | Soft, careful tone |
| CONTENT | `[happy]` | Pleased, relaxed tone |

#### 2. LLM-Generated Tags (Dynamic)
The LLM can include audio tags anywhere in its responses for fine-grained expression:

**Emotional Delivery:**
| Tag | Effect |
|-----|--------|
| `[laughs]`, `[chuckles]`, `[giggles]` | Laughter sounds |
| `[laughs harder]`, `[wheezing]` | Intense laughter |
| `[sighs]`, `[exhales]` | Breath/sigh sounds |
| `[whispers]` | Whispered speech |
| `[gasps]` | Surprised intake of breath |
| `[crying]` | Tearful voice |
| `[snorts]` | Amused snort |

**Emotional Direction:**
| Tag | Effect |
|-----|--------|
| `[excited]` | Enthusiastic delivery |
| `[curious]` | Inquisitive tone |
| `[happy]`, `[sad]` | Emotional coloring |
| `[sympathetic]` | Caring, understanding |
| `[sarcastic]` | Ironic delivery |
| `[mischievously]` | Playful, teasing |
| `[dismissive]` | Casual, brushing off |
| `[thoughtful]` | Reflective, considering |

**Pacing & Pauses:**
| Tag | Effect |
|-----|--------|
| `[pauses]` | Brief pause |
| `[short pause]` | Quick beat |
| `[long pause]` | Extended silence |
| `[clears throat]` | Throat clearing sound |
| `[inhales deeply]` | Deep breath |

**Other Sounds:**
| Tag | Effect |
|-----|--------|
| `[swallows]`, `[gulps]` | Swallowing sounds |
| `[applause]`, `[clapping]` | Clapping sounds |
| `[sings]` | Singing voice |

#### Example LLM Responses

```
"[sighs] That sounds really tough... [pauses] Want to tell me more about it?"

"[curious] Oh! That's interesting. [excited] How did you figure that out?"

"[laughs] That's hilarious! [pauses] But seriously, are you okay?"

"[whispers] I think you already know the answer... What do you think?"

"[sympathetic] Hmm... I can see this has been weighing on you."

"[excited] You did it! [clapping] That's amazing progress!"
```

#### How Tags Combine

When Nibo speaks, the final text sent to ElevenLabs looks like:
```
[state_tag] [LLM response with embedded tags]
```

For example, if Nibo is in CURIOUS state and the LLM generates:
```
"[laughs] That's a great question!"
```

The TTS receives:
```
"[curious] [laughs] That's a great question!"
```

---

### CQI → Voice Modifiers

CQI metrics apply additional modifiers on top of state-based voice settings:

| CQI Condition | Voice Adjustment |
|---------------|------------------|
| **cqi_energy > 70** | style +0.1, speed +0.05 (more expressive) |
| **cqi_energy < 30** | speed -0.05, stability +0.1 (calmer, steadier) |
| **cqi_rapport > 70** | stability -0.1 (more natural variation) |

---

### State → LLM Guidance

Each state provides specific conversational guidance:

| State | LLM Guidance |
|-------|--------------|
| **LISTENING** | Ask open-ended questions. Avoid interrupting. Demonstrate curiosity. |
| **CURIOUS** | Ask follow-up questions. Match user energy. Encourage storytelling. |
| **CONCERNED** | Slow conversational pace. Validate experience. Avoid judgment. |
| **SUPPORTIVE** | Encourage self-reflection. Reinforce progress. Avoid solving immediately. |
| **HELPER** | Simplify explanations. Break information into steps. Verify understanding. |
| **FRUSTRATION_SUPPORT** | Acknowledge frustration. Do not immediately problem-solve. |
| **SKEPTICAL_USER** | Explain rather than persuade. Ask clarifying questions. |
| **CELEBRATING** | Celebrate authentically. Highlight progress. |
| **PROTECTIVE** | Reduce cognitive load. Avoid excessive advice. Focus on emotional support. |
| **CONTENT** | Acknowledge touch warmly. Be present. |

---

### Signal Timeline → LLM Context

Signals are buffered during user speech to provide temporal context:

#### During User Speech
```
Signal changes during speech:
- At 0.0s: interest=medium, engagement=engaged
- At 1.2s: hesitation=high
- At 2.5s: stress=medium
```

This tells the LLM *when* emotional shifts occurred relative to what was said.

#### While Nibo Speaks (Listener Signals)
```
While you were speaking, the user showed:
- Became disengaged or distracted
- Medium confusion (may not have understood)
- Sigh (at 2.3s into your response)
```

This helps Nibo adjust follow-up responses based on how the user reacted.

---

### Audio Events → LLM Context

Audio events are passed to the LLM with timestamps:

```
Non-verbal sounds detected:
- Laughter at 1.5s
- Sigh at 4.2s
```

The LLM can reference these naturally in responses.

---

### Touch → State + Sound

| Touch Type | Duration | Result |
|------------|----------|--------|
| Tap | < 0.2s | Wake from RESTING |
| Petting | > 2.0s sustained drag | → CONTENT state + purring sound |
| No touch | > 2 minutes | → RESTING state + snoring sound |

#### Sound Effects
- **Purring**: Procedurally generated low-frequency rumble during CONTENT
- **Snoring**: Procedurally generated breathing pattern during RESTING

---

### Complete Signal Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT SOURCES                           │
├─────────────────┬─────────────────┬─────────────────┬───────────┤
│ Interhuman AI   │ ElevenLabs STT  │ Touchscreen     │ Timer     │
│ (Video Stream)  │ (Audio)         │                 │           │
├─────────────────┼─────────────────┼─────────────────┼───────────┤
│ Social Signals  │ Audio Events    │ Touch Events    │ Idle Time │
│ CQI Metrics     │ (timestamped)   │                 │           │
└────────┬────────┴────────┬────────┴────────┬────────┴─────┬─────┘
         │                 │                 │              │
         ▼                 ▼                 ▼              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       STATE ENGINE                              │
│  Evaluates conditions in priority order → determines state      │
└────────────────────────────┬────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   EYE RENDERER  │ │   TTS ENGINE    │ │   LLM CLIENT    │
├─────────────────┤ ├─────────────────┤ ├─────────────────┤
│ • Lid openness  │ │ • Stability     │ │ • State guidance│
│ • Pupil size    │ │ • Style         │ │ • Signal context│
│ • Squint        │ │ • Speed         │ │ • Audio events  │
│ • Gaze position │ │ • CQI modifiers │ │ • Timeline      │
│ • Blink rate    │ │                 │ │                 │
│ • Bounce/anim   │ │                 │ │                 │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

---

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
│   ├── sounds.py        # Procedural sound generation
│   └── stream.py        # Interhuman API client
├── conversation/
│   ├── stt.py           # ElevenLabs STT
│   ├── llm.py           # Mistral LLM
│   └── tts.py           # ElevenLabs TTS
└── scripts/
    ├── nibo.service     # Systemd service
    └── test_hardware.py # Hardware test
```

---

## Configuration Reference

Key settings in `config.py`:

```python
# State timing
STATE_TRANSITION_DELAY = 0.5  # Min seconds between state changes
IDLE_TIMEOUT = 120            # Seconds before RESTING (2 minutes)

# Eye animation
BLINK_INTERVAL_MIN = 2.0      # Seconds between blinks
BLINK_INTERVAL_MAX = 6.0
BLINK_DURATION = 0.15

# Touch
PETTING_THRESHOLD = 2.0       # Seconds of drag for CONTENT state
```

---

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

---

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
