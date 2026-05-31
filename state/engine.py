"""
State engine - Manages robot state based on signals, touch, and other inputs.
"""
import logging
import time
from typing import Optional

import config
from state.states import RobotState, get_state_config, STATE_CONFIGS

logger = logging.getLogger("nibo.state")


class StateEngine:
    """
    Manages the robot's behavioral state based on:
    - Social signals from Interhuman AI
    - Audio events from ElevenLabs STT
    - Touch input from the display
    - Time-based triggers (idle timeout)
    """

    def __init__(self):
        self.current_state = RobotState.LISTENING
        self.previous_state = RobotState.LISTENING
        self.state_start_time = time.time()
        self.last_interaction_time = time.time()
        
        # Signal values (low/medium/high strings from Interhuman API)
        self.signals = {
            "engagement": "neutral",  # engaged/disengaged/neutral
            "interest": None,
            "stress": None,
            "hesitation": None,
            "confusion": None,
            "frustration": None,
            "confidence": None,
            "uncertainty": None,
            "skepticism": None,
            "agreement": None,
            "disagreement": None,
        }
        
        # Signal timestamps - when each signal was last updated
        self.signal_timestamps: dict[str, float] = {}
        
        # Signal buffer for collecting signals during speech
        self._speech_signal_buffer: list[tuple[float, dict]] = []  # (timestamp, signals)
        self._speech_start_time: float = 0
        self._is_buffering_speech = False
        
        # Listener signals - collected while robot is speaking
        self._listener_signal_buffer: list[tuple[float, dict]] = []
        self._listener_audio_events: list[tuple[float, str]] = []  # Audio events while listening
        self._is_buffering_listener = False
        self._listener_start_time: float = 0
        
        # Touch state
        self.touch_active = False
        self.touch_start_time: Optional[float] = None
        self.touch_positions: list[tuple[int, int]] = []
        self.is_petting = False
        
        # For cycling through states in debug mode
        self._state_cycle_index = 0
        self._all_states = list(RobotState)

    def update(self, dt: float):
        """Update state based on current signals and inputs."""
        now = time.time()
        
        # Check for idle timeout -> RESTING
        if now - self.last_interaction_time > config.IDLE_TIMEOUT:
            if self.current_state != RobotState.RESTING:
                self._transition_to(RobotState.RESTING)
            return
        
        # Check touch-based states
        if self.is_petting:
            if self.current_state != RobotState.CONTENT:
                self._transition_to(RobotState.CONTENT)
            return
        
        # Evaluate signal-based states (in priority order)
        new_state = self._evaluate_signals()
        if new_state != self.current_state:
            # Check minimum time in current state
            time_in_state = now - self.state_start_time
            if time_in_state >= config.STATE_TRANSITION_DELAY:
                self._transition_to(new_state)

    def _evaluate_signals(self) -> RobotState:
        """Determine the appropriate state based on current signals."""
        s = self.signals
        
        # Helper to check signal level
        def is_high(signal): return s.get(signal) == "high"
        def is_medium_or_high(signal): return s.get(signal) in ("medium", "high")
        def is_low(signal): return s.get(signal) == "low"
        
        # High priority: PROTECTIVE
        # High stress AND disengaged
        if is_high("stress") and s.get("engagement") == "disengaged":
            return RobotState.PROTECTIVE
        
        # High priority: FRUSTRATION_SUPPORT
        if is_high("frustration") or (is_medium_or_high("frustration") and is_medium_or_high("stress")):
            return RobotState.FRUSTRATION_SUPPORT
        
        # High priority: CONCERNED
        if is_high("stress") or is_high("hesitation"):
            return RobotState.CONCERNED
        
        # Medium priority: HELPER
        if is_high("confusion") or is_medium_or_high("confusion"):
            return RobotState.HELPER
        
        # Medium priority: SUPPORTIVE
        if is_low("confidence") and is_medium_or_high("uncertainty"):
            return RobotState.SUPPORTIVE
        
        # Medium priority: SKEPTICAL_USER
        if is_high("skepticism") or is_medium_or_high("disagreement"):
            return RobotState.SKEPTICAL_USER
        
        # Low priority: CELEBRATING
        if is_high("confidence") and s.get("engagement") == "engaged" and is_high("agreement"):
            return RobotState.CELEBRATING
        
        # Low priority: CURIOUS
        if is_high("interest"):
            return RobotState.CURIOUS
        
        # Default: LISTENING
        return RobotState.LISTENING

    def _transition_to(self, new_state: RobotState):
        """Transition to a new state."""
        if new_state == self.current_state:
            return
        
        self.previous_state = self.current_state
        self.current_state = new_state
        self.state_start_time = time.time()
        
        config_info = get_state_config(new_state)
        logger.info(f"State transition: {self.previous_state.name} -> {new_state.name}")
        logger.debug(f"  Description: {config_info.description}")

    def update_signals(self, new_signals: dict[str, str]):
        """
        Update signal values from Interhuman API.
        Values are strings: low/medium/high for signals, engaged/disengaged/neutral for engagement.
        """
        now = time.time()
        self.last_interaction_time = now
        
        for key, value in new_signals.items():
            if key in self.signals:
                self.signals[key] = value
                self.signal_timestamps[key] = now
                logger.debug(f"Signal updated: {key}={value}")
        
        # If buffering speech, store timestamped signals
        if self._is_buffering_speech:
            self._speech_signal_buffer.append((now, new_signals.copy()))
            logger.debug(f"Buffered signals during speech: {new_signals}")
        
        # If buffering listener signals (while robot talks), store them
        if self._is_buffering_listener:
            self._listener_signal_buffer.append((now, new_signals.copy()))
            logger.debug(f"Buffered listener signals: {new_signals}")

    def start_speech_buffering(self):
        """Start buffering signals during user speech."""
        self._is_buffering_speech = True
        self._speech_signal_buffer = []
        self._speech_start_time = time.time()
        logger.debug("Started buffering signals for speech")

    def stop_speech_buffering(self) -> dict:
        """
        Stop buffering and return signals with timeline information.
        Returns dict with 'signals' (aggregated) and 'timeline' (chronological changes).
        """
        self._is_buffering_speech = False
        speech_duration = time.time() - self._speech_start_time if self._speech_start_time else 0
        
        if not self._speech_signal_buffer:
            logger.debug("No signals buffered during speech, using current signals")
            return {
                "signals": self.signals.copy(),
                "timeline": [],
                "duration": speech_duration
            }
        
        # Build timeline of signal changes relative to speech start
        timeline = []
        intensity_order = {"low": 1, "medium": 2, "high": 3}
        aggregated = {}
        prev_signals = {}
        
        for timestamp, signals in self._speech_signal_buffer:
            relative_time = timestamp - self._speech_start_time
            
            # Track changes for timeline
            changes = {}
            for key, value in signals.items():
                if key not in prev_signals or prev_signals[key] != value:
                    changes[key] = value
                    prev_signals[key] = value
                
                # Aggregate - keep highest intensity
                if key == "engagement":
                    aggregated[key] = value  # Most recent
                elif value in intensity_order:
                    if key not in aggregated:
                        aggregated[key] = value
                    elif intensity_order.get(value, 0) > intensity_order.get(aggregated[key], 0):
                        aggregated[key] = value
            
            if changes:
                timeline.append({
                    "time": round(relative_time, 1),
                    "signals": changes
                })
        
        # Fill in missing signals from current state
        for key in self.signals:
            if key not in aggregated and self.signals[key] is not None:
                aggregated[key] = self.signals[key]
        
        buffer_count = len(self._speech_signal_buffer)
        self._speech_signal_buffer = []
        
        logger.info(f"Speech signals: {buffer_count} updates over {speech_duration:.1f}s")
        return {
            "signals": aggregated,
            "timeline": timeline,
            "duration": speech_duration
        }

    def start_listener_buffering(self):
        """Start buffering signals while robot is speaking (user listening)."""
        self._is_buffering_listener = True
        self._listener_signal_buffer = []
        self._listener_audio_events = []
        self._listener_start_time = time.time()
        logger.debug("Started buffering listener signals")

    def add_listener_audio_event(self, event_name: str):
        """Add an audio event detected while user is listening."""
        if self._is_buffering_listener:
            relative_time = time.time() - self._listener_start_time
            self._listener_audio_events.append((relative_time, event_name))
            logger.debug(f"Buffered listener audio event: {event_name} at {relative_time:.1f}s")

    def stop_listener_buffering(self) -> dict:
        """
        Stop buffering listener signals and return summary.
        Returns dict with notable signals and audio events observed while user was listening.
        """
        self._is_buffering_listener = False
        listen_duration = time.time() - self._listener_start_time if self._listener_start_time else 0
        
        # Collect audio events
        audio_events = self._listener_audio_events.copy()
        self._listener_audio_events = []
        
        if not self._listener_signal_buffer and not audio_events:
            return {"signals": {}, "audio_events": [], "duration": listen_duration}
        
        # Find notable signals during listening
        intensity_order = {"low": 1, "medium": 2, "high": 3}
        notable = {}
        
        for timestamp, signals in self._listener_signal_buffer:
            for key, value in signals.items():
                if key == "engagement":
                    notable[key] = value  # Most recent
                elif value in intensity_order:
                    # Keep highest intensity
                    if key not in notable:
                        notable[key] = value
                    elif intensity_order.get(value, 0) > intensity_order.get(notable[key], 0):
                        notable[key] = value
        
        # Filter to only notable signals (medium or high, or disengaged)
        filtered = {}
        for key, value in notable.items():
            if key == "engagement" and value == "disengaged":
                filtered[key] = value
            elif value in ("medium", "high"):
                filtered[key] = value
        
        buffer_count = len(self._listener_signal_buffer)
        self._listener_signal_buffer = []
        
        if filtered or audio_events:
            logger.info(f"Listener signals ({listen_duration:.1f}s): {filtered}, audio: {audio_events}")
        
        return {"signals": filtered, "audio_events": audio_events, "duration": listen_duration}

    def get_signal_age(self, signal_name: str) -> float:
        """Get how old a signal is in seconds."""
        if signal_name not in self.signal_timestamps:
            return float('inf')
        return time.time() - self.signal_timestamps[signal_name]

    def reset_signals(self):
        """Reset all signals to default values (for testing)."""
        self.signals = {
            "engagement": "neutral",
            "interest": None,
            "stress": None,
            "hesitation": None,
            "confusion": None,
            "frustration": None,
            "confidence": None,
            "uncertainty": None,
            "skepticism": None,
            "agreement": None,
            "disagreement": None,
        }
        self.signal_timestamps = {}
        self._speech_signal_buffer = []
        self._listener_signal_buffer = []
        self._listener_audio_events = []
        logger.debug("Signals reset to defaults")

    def handle_touch_start(self, pos: tuple[int, int]):
        """Handle touch/click start."""
        self.touch_active = True
        self.touch_start_time = time.time()
        self.touch_positions = [pos]
        self.last_interaction_time = time.time()
        
        # Wake from resting
        if self.current_state == RobotState.RESTING:
            self._transition_to(RobotState.LISTENING)
        
        logger.debug(f"Touch start at {pos}")

    def handle_touch_move(self, pos: tuple[int, int]):
        """Handle touch/drag movement."""
        if not self.touch_active:
            return
        
        self.touch_positions.append(pos)
        self.last_interaction_time = time.time()
        
        # Check for petting gesture (sustained drag)
        if self.touch_start_time:
            duration = time.time() - self.touch_start_time
            if duration > config.PETTING_THRESHOLD and len(self.touch_positions) > 10:
                # Calculate movement to confirm it's a drag, not just a hold
                if self._is_petting_gesture():
                    self.is_petting = True
                    logger.debug("Petting detected!")

    def handle_touch_end(self):
        """Handle touch/click end."""
        if self.touch_start_time:
            duration = time.time() - self.touch_start_time
            
            # Check for tap
            if duration < config.TAP_THRESHOLD and len(self.touch_positions) < 5:
                logger.debug("Tap detected")
                # TODO: Handle tap (e.g., look toward touch point)
        
        self.touch_active = False
        self.touch_start_time = None
        self.touch_positions = []
        self.is_petting = False

    def _is_petting_gesture(self) -> bool:
        """Check if the touch movement looks like petting."""
        if len(self.touch_positions) < 5:
            return False
        
        # Calculate total movement distance
        total_distance = 0
        for i in range(1, len(self.touch_positions)):
            dx = self.touch_positions[i][0] - self.touch_positions[i-1][0]
            dy = self.touch_positions[i][1] - self.touch_positions[i-1][1]
            total_distance += (dx*dx + dy*dy) ** 0.5
        
        # Petting should have significant movement
        return total_distance > 100

    def cycle_state(self):
        """Debug: Cycle through all states."""
        self._state_cycle_index = (self._state_cycle_index + 1) % len(self._all_states)
        new_state = self._all_states[self._state_cycle_index]
        self._transition_to(new_state)
        logger.info(f"Debug: Cycled to state {new_state.name}")

    def set_thinking(self, thinking: bool):
        """Set thinking state (while waiting for LLM response)."""
        if thinking and self.current_state != RobotState.THINKING:
            self._transition_to(RobotState.THINKING)
        elif not thinking and self.current_state == RobotState.THINKING:
            self._transition_to(self.previous_state)

    def set_state(self, state: RobotState):
        """Directly set the robot state (for conversation flow control)."""
        self._transition_to(state)
