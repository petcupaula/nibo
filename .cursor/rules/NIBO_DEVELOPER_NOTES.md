# Nibo Developer Notes

> **Maintenance reminder**: If you make significant changes during this session, update this file before ending. Keep it current with new decisions, fixes, and implementation details.

This document captures key decisions, architecture choices, and implementation details from the initial development of Nibo - the empathic robot head companion.

## Project Overview

**Nibo** is an empathic companion robot head running on a Raspberry Pi with:
- Animated eyes displayed on a touchscreen
- Real-time social signal detection via Interhuman AI
- Voice conversation with Mistral Large LLM
- Speech recognition and synthesis via ElevenLabs

## Architecture Decisions

### Why Direct API Integration (No LiveKit)

We chose to integrate APIs directly rather than using the Interhuman interaction-backend with LiveKit because:

1. **Simpler demo** - Self-contained on the Pi, no backend hosting needed
2. **Direct showcase** - Demonstrates the public Interhuman Signals API clearly
3. **Full control** - We manage the conversation flow and can tune each component
4. **Portability** - Runs anywhere with just API keys

The architecture is:
```
Camera → Interhuman API (social signals)
Microphone → ElevenLabs STT → Mistral LLM → ElevenLabs TTS → Speaker
```

### Technology Choices

| Component | Choice | Reason |
|-----------|--------|--------|
| **LLM** | Mistral Large | User preference, good empathic responses |
| **STT** | ElevenLabs Scribe v2 | Detects `audio_events` (laughter, sighs, coughs) which add context |
| **TTS** | ElevenLabs v3 | Dynamic voice modulation + audio tags for emotional expression |
| **Display** | Pygame CE | Hardware-accelerated, good for Pi, handles touch events |
| **Video encoding** | OpenCV VideoWriter | MP4 segments for Interhuman API (requires 3+ second segments) |

### Why ElevenLabs for Both STT and TTS

Originally considered Mistral for STT, but ElevenLabs Scribe v2 was chosen because:
- **Audio event detection**: Identifies non-speech sounds (laughter, sighs, coughs) via `audio_events` field
- **Better control**: Voice parameters can be adjusted per emotional state
- **Consistency**: Same provider for both directions simplifies the pipeline

### ElevenLabs v3 Audio Tags (`conversation/tts.py`)

The TTS uses `eleven_v3` model which supports audio tags for emotional expression:

**State-based auto tags** - Prepended automatically based on robot state:
```python
STATE_AUDIO_TAGS = {
    RobotState.CURIOUS: "[curious]",
    RobotState.CONCERNED: "[sympathetic]",
    RobotState.SUPPORTIVE: "[gentle]",
    RobotState.CELEBRATING: "[excited]",
    # ... etc
}
```

**LLM-generated tags** - The LLM can include tags in its response:
- `[laughs]`, `[sighs]`, `[whispers]`, `[excited]`, `[curious]`
- These are preserved and passed through to ElevenLabs

The `_prepare_text` method prepends state tags, and `_clean_for_tts` in `llm.py` preserves bracketed audio tags while removing other formatting.

## Key Implementation Details

### Eye Rendering (`display/eyes.py`)

The eyes are custom-drawn with Pygame, not sprites. Key parameters:

```python
@dataclass
class EyeConfig:
    lid_openness: float = 0.8   # 0.0 (closed) to 1.0 (wide open)
    pupil_size: float = 1.0     # 0.5 to 1.5 multiplier
    lid_curve: float = 0.0      # -1 (sad droop) to 1 (alert arch)
    squint: float = 0.0         # 0 to 1 (narrows from bottom)
    gaze_x: float = 0.0         # -1 to 1 (left to right)
    gaze_y: float = 0.0         # -1 to 1 (down to up)
    bounce: bool = False        # Excitement micro-animation
    blink_rate: str = "normal"  # "none", "very_slow", "slow", "normal", "fast"
    asymmetry: float = 0.0      # 0 to 1 (difference between eyes)
```

**lid_curve** controls eyelid shape for expressions:
- Negative values: sad/droopy (outer corners down)
- Positive values: alert/angry (outer corners up)
- Combined with `lid_openness` for dramatic state differences

**Important fixes applied:**
- Eyes are drawn as circles with `eye_height = int(self.size * 1.15)` to compensate for the 800x480 display aspect ratio
- Eyelids only draw when there's coverage or expression curve
- Blinking is synchronized between both eyes unless it's a wink
- Blink interval: 2-6 seconds (configurable in `config.py`)

### Interhuman API Integration (`media/stream.py`)

**Critical requirement**: Video segments must be at least 3 seconds long.

```python
# Enforce minimum 45 frames (~3 seconds at 15fps) before sending
min_frames = 45
if len(self._segment_frames) < min_frames:
    return  # Wait for more frames
```

The API returns social signals as strings (`"low"`, `"medium"`, `"high"`):
- `engagement`, `disengagement`, `interest`
- `stress`, `hesitation`, `confusion`, `frustration`
- `confidence`, `uncertainty`, `skepticism`, `agreement`

**Signal handling**: Signals are used directly as strings, not converted to numeric values. The state engine compares strings (e.g., `signal == "high"`).

### Conversation Pipeline (`main.py`)

The flow is: **VAD → STT → LLM → TTS**

**Self-talk prevention** (robot hearing itself):
1. `_post_tts_cooldown = 2.5` seconds after TTS finishes
2. `_vad_speech_chunks` counter requires 2+ chunks of confirmed speech
3. VAD chunks are reset after TTS completes

**Interruption handling**:
- Silero VAD detects speech during TTS playback
- TTS is stopped mid-sentence if user interrupts
- Audio buffer is cleared to prevent echo

### State Machine (`state/engine.py`)

States are evaluated in priority order using string signal comparisons:

| Priority | State | Trigger |
|----------|-------|---------|
| 100 | PROTECTIVE | stress == "high" AND engagement != "high" |
| 90 | FRUSTRATION_SUPPORT | frustration == "high" |
| 80 | CONCERNED | stress == "high" OR hesitation == "high" |
| 60 | HELPER | confusion == "high" |
| 55 | SKEPTICAL_USER | skepticism == "high" AND agreement != "high" |
| 50 | SUPPORTIVE | confidence == "low" AND uncertainty == "high" |
| 25 | CELEBRATING | confidence == "high" AND engagement == "high" |
| 20 | CURIOUS | interest == "high" |
| 15 | CONTENT | touch petting gesture |
| 10 | LISTENING | default engaged state |
| 1 | RESTING | idle > 2 minutes |

**Signal buffering**: Signals are timestamped and buffered during user speech to provide context for the entire utterance. Listener signals (captured while Nibo speaks) are also tracked separately.

### Touch Handling

Touch gestures detected:
- **Petting**: Sustained drag (>1s, >100px movement) → CONTENT state
- **Tap**: Quick touch (<0.3s) → Wake from sleep
- **Hold**: Long press → Future use

### Sounds (`media/sounds.py`)

Procedurally generated with numpy:
- **Purring**: 27Hz base + harmonics with 4Hz amplitude modulation
- **Snoring**: 80-120Hz with inhale/exhale envelope and flutter

Sounds are triggered by state:
- CONTENT → purring (when being petted)
- RESTING → snoring (when sleeping)

### Idle Animations

When in LISTENING state, eyes randomly:
- Look around (70% chance) - random gaze position
- Wink (15% chance) - left eye only
- Return to center (15% chance)

Interval: 3-8 seconds between animations

## Deployment

### SSH Access

Use the dedicated key for Pi deployment:
```bash
ssh -i ~/.ssh/nibo_pi paula@192.168.1.27
rsync -avz -e "ssh -i ~/.ssh/nibo_pi" --exclude 'venv' --exclude '__pycache__' --exclude '.env' . paula@192.168.1.27:/home/paula/nibo/
```

### Running on Pi

```bash
# Via SSH with logs visible
ssh -i ~/.ssh/nibo_pi paula@192.168.1.27 "cd /home/paula/nibo && source venv/bin/activate && DISPLAY=:0 python main.py"

# Desktop shortcut exists at ~/Desktop/Nibo.desktop
```

### Display Environment

Always set `DISPLAY=:0` when running via SSH to show on the Pi's screen.

## Testing (`scripts/test_nibo.py`)

A comprehensive testing tool with multiple modes:

```bash
# Eye state showcase - automatically cycles through all states
python scripts/test_nibo.py --mode showcase --duration 4

# Interactive mode - press SPACE to cycle states, number keys for signal profiles
python scripts/test_nibo.py --mode interactive

# State transition scenarios - tests signal -> state mappings
python scripts/test_nibo.py --mode scenarios

# LLM conversation tests - automated tests with mock signals and speech
python scripts/test_nibo.py --mode llm --headless

# All tests
python scripts/test_nibo.py --mode all
```

**LLM tests** verify that responses:
- Match the expected tone for each emotional context
- Don't contain forbidden phrases (e.g., "You are sad", "Calm down")
- Properly incorporate social signals and audio events

Useful for debugging eye animations without a physical keyboard on the Pi.

## Debug Features

- **Close button**: Red X in top-right corner
- **Audio events display**: Shows detected laughter, sighs, etc.
- **LLM signals display**: Shows which signals were passed to the LLM
- **State display**: Current robot state (removed from display but logged)

## Known Issues & Workarounds

1. **Video segment too short (ih5006)**: Accumulate at least 45 frames before sending to Interhuman API

2. **Robot talks to itself**: Increase `_post_tts_cooldown` and reset VAD counters after TTS

3. **Eyes not round**: Compensate for display aspect ratio with `eye_height = int(self.size * 1.15)`

4. **Eyelids covering open eyes**: Only draw eyelids when there's coverage or expression curve

5. **SSH key issues**: Use `~/.ssh/nibo_pi` key specifically created for Pi access

6. **Skeptical expression limitations**: Current round eyes with curved eyelids cannot achieve a "raised eyebrow" look. Would require angled/tilted eyelid drawing approach.

## Design Principles

1. React to **observable signals**, never claim certainty about emotions
2. Avoid "You are sad" - prefer "You seem hesitant"
3. Create a feeling of being **noticed**
4. Prioritize **empathy over efficiency**
5. Prioritize **listening over advice**

The robot's value comes from understanding **how** something is said, not only **what** is said.

## File Structure

```
nibo/
├── main.py                 # Main orchestrator, conversation loop
├── config.py               # All configuration constants
├── display/
│   └── eyes.py             # Pygame eye rendering with animations
├── state/
│   ├── states.py           # RobotState enum, EyeConfig, VoiceConfig
│   └── engine.py           # State machine logic
├── media/
│   ├── capture.py          # Camera/microphone capture
│   ├── stream.py           # Interhuman WebSocket client
│   └── sounds.py           # Procedural sound generation (purr, snore)
├── conversation/
│   ├── stt.py              # ElevenLabs Scribe v2 STT
│   ├── llm.py              # Mistral Large client
│   └── tts.py              # ElevenLabs TTS with voice modulation
└── scripts/
    ├── test_nibo.py        # Comprehensive test suite
    ├── nibo.service        # Systemd service file
    ├── nibo.desktop        # Desktop shortcut
    ├── start_nibo.sh       # Launcher script
    └── test_hardware.py    # Hardware verification
```

## API Keys Required

- `INTERHUMAN_API_KEY` - Social signal detection
- `MISTRAL_API_KEY` - LLM responses
- `ELEVENLABS_API_KEY` - STT and TTS
- `ELEVENLABS_VOICE_ID` - Voice for TTS

## Future Improvements

- [ ] Tune signal thresholds based on real-world testing
- [ ] Add more touch gestures (swipe, multi-touch)
- [ ] Implement eye tracking (look at detected face)
- [ ] Handle multiple speakers
- [ ] Add more ambient sounds (happy chirps, curious hums)
- [ ] Wake word detection for hands-free activation
- [ ] Improve expresiveness of the eyes
