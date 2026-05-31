#!/usr/bin/env python3
"""
Nibo - Empathic Robot Head
Main entry point that orchestrates all components.
"""
import argparse
import asyncio
import logging
import random
import signal
import sys
import time

import pygame

import config
from display.eyes import EyeRenderer
from state.engine import StateEngine
from state.states import RobotState


# Configure logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("nibo")


class Nibo:
    """Main application class that coordinates all components."""

    def __init__(self, args):
        self.args = args
        self.running = False
        self.clock = None
        self.screen = None
        self.eye_renderer = None
        self.state_engine = None
        self.media_capture = None
        self.interhuman_client = None
        
        # Conversation components
        self.stt_client = None
        self.llm_client = None
        self.tts_client = None
        
        # Conversation state
        self._is_speaking = False
        self._is_listening = False
        self._last_process_time = 0
        self._process_interval = 0.5  # Check every 0.5s (was 5s - too slow!)
        self._silence_threshold = 1.0  # Wait 1s of silence before processing
        self._last_speech_time = 0
        self._last_tts_end_time = 0  # When TTS finished (to avoid hearing ourselves)
        self._post_tts_cooldown = 2.5  # Wait 2.5s after TTS before processing new audio
        self._audio_buffer = []
        self._vad_speech_chunks = 0  # Count of VAD-confirmed speech chunks
        self._min_speech_chunks = 2  # Need at least 2 chunks (~64ms) of confirmed speech
        self._pending_response = None
        
        # Listener signals - what was observed while robot was talking
        self._last_listener_signals: dict = {"signals": {}, "audio_events": []}
        
        # VAD-based interruption detection
        self._interruption_detector = None
        self._interrupt_detected = False
        
        # Debug: conversation display (scrolling history)
        self._conversation_history = []  # List of (speaker, text) tuples
        self._max_history = 6  # Show last 6 messages
        
        # Debug: detected audio events
        self._recent_audio_events = []  # List of (timestamp, event_type)
        self._audio_event_display_duration = 3.0  # Show events for 3 seconds
        
        # Debug: signals sent to LLM
        self._llm_signals_sent = []  # List of signal descriptions sent to LLM
        self._llm_signals_time = 0  # When signals were last sent
        
        # Close button rect (initialized in _draw_debug_info)
        self._close_btn_rect = None
        
        # Sound generator (initialized in setup)
        self.sound_generator = None
        
        # Idle animation timer
        self._next_look_around_time = 0
        self._look_around_interval = (3.0, 8.0)  # Random interval between looks

    async def setup(self):
        """Initialize all components."""
        logger.info("Initializing Nibo...")

        # Initialize Pygame
        pygame.init()
        pygame.display.set_caption("Nibo")

        # Set up display
        flags = pygame.FULLSCREEN if config.FULLSCREEN else 0
        self.screen = pygame.display.set_mode(
            (config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT), flags
        )
        self.clock = pygame.time.Clock()

        # Hide mouse cursor on Pi
        if config.IS_PI:
            pygame.mouse.set_visible(False)

        # Initialize state engine
        self.state_engine = StateEngine()

        # Initialize eye renderer
        self.eye_renderer = EyeRenderer(
            self.screen, config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT
        )

        # Initialize sound generator
        try:
            from media.sounds import SoundGenerator
            self.sound_generator = SoundGenerator()
            logger.info("Sound generator initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize sound generator: {e}")
            self.sound_generator = None

        # Initialize media capture (unless disabled)
        if not self.args.no_camera:
            try:
                from media.capture import MediaCapture
                self.media_capture = MediaCapture(
                    video_device=config.CAMERA_DEVICE,
                    audio_device=config.AUDIO_DEVICE if not self.args.no_audio else None
                )
                self.media_capture.start()
                logger.info("Media capture initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize media capture: {e}")
                self.media_capture = None

        # Initialize Interhuman client (unless disabled or using mock)
        if self.args.mock_signals:
            # Use mock client for testing
            from media.stream import MockInterhumanClient
            self.interhuman_client = MockInterhumanClient(on_signals=self._handle_signals)
            await self.interhuman_client.connect()
            logger.info("Using mock signal generator")
        elif not self.args.no_api and config.INTERHUMAN_API_KEY:
            try:
                from media.stream import InterhumanStreamClient
                self.interhuman_client = InterhumanStreamClient(
                    api_key=config.INTERHUMAN_API_KEY,
                    on_signals=self._handle_signals
                )
                await self.interhuman_client.connect()
                logger.info("Interhuman API connected")
            except Exception as e:
                logger.warning(f"Failed to connect to Interhuman API: {e}")
                self.interhuman_client = None

        logger.info(f"Display: {config.DISPLAY_WIDTH}x{config.DISPLAY_HEIGHT}")
        logger.info(f"Running on Pi: {config.IS_PI}")
        
        # Initialize conversation components (STT, LLM, TTS)
        if not self.args.no_conversation:
            await self._setup_conversation()
        
        logger.info("Nibo initialized successfully")

    def _handle_signals(self, signals: dict):
        """Handle incoming signals from Interhuman API."""
        self.state_engine.update_signals(signals)

    async def _setup_conversation(self):
        """Initialize STT, LLM, and TTS clients."""
        # Initialize STT (ElevenLabs Scribe)
        if config.ELEVENLABS_API_KEY:
            try:
                from conversation.stt import ElevenLabsSTT
                self.stt_client = ElevenLabsSTT(
                    api_key=config.ELEVENLABS_API_KEY,
                    on_audio_event=self._handle_audio_event
                )
                logger.info("STT initialized (ElevenLabs Scribe)")
            except Exception as e:
                logger.warning(f"Failed to initialize STT: {e}")
        
        # Initialize LLM (Mistral)
        if config.MISTRAL_API_KEY:
            try:
                from conversation.llm import MistralLLM
                self.llm_client = MistralLLM(api_key=config.MISTRAL_API_KEY)
                logger.info("LLM initialized (Mistral Large)")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}")
        
        # Initialize TTS (ElevenLabs)
        if config.ELEVENLABS_API_KEY and config.ELEVENLABS_VOICE_ID:
            try:
                from conversation.tts import ElevenLabsTTS
                self.tts_client = ElevenLabsTTS(
                    api_key=config.ELEVENLABS_API_KEY,
                    voice_id=config.ELEVENLABS_VOICE_ID
                )
                logger.info("TTS initialized (ElevenLabs)")
            except Exception as e:
                logger.warning(f"Failed to initialize TTS: {e}")
        
        if self.stt_client and self.llm_client and self.tts_client:
            logger.info("Conversation pipeline ready")
            
            # Initialize VAD-based interruption detector
            try:
                from media.vad import InterruptionDetector
                self._interruption_detector = InterruptionDetector()
                logger.info("Silero VAD initialized for interruption detection")
            except Exception as e:
                logger.warning(f"Failed to initialize Silero VAD: {e}")
                logger.warning("Using fallback energy-based detection")
        else:
            missing = []
            if not self.stt_client:
                missing.append("STT")
            if not self.llm_client:
                missing.append("LLM")
            if not self.tts_client:
                missing.append("TTS")
            logger.warning(f"Conversation partially disabled, missing: {', '.join(missing)}")

    def _handle_audio_event(self, event_type: str, timestamp: float = None):
        """Handle non-speech audio events from STT (laughter, sighs, etc.)."""
        logger.info(f"Audio event detected: {event_type}" + (f" at {timestamp:.1f}s" if timestamp else ""))
        
        # Store for debug display
        self._recent_audio_events.append((time.time(), event_type))
        # Keep only recent events
        self._recent_audio_events = [
            (t, e) for t, e in self._recent_audio_events 
            if time.time() - t < self._audio_event_display_duration
        ]
        
        # If robot is speaking, buffer as listener audio event
        if self._is_speaking:
            self.state_engine.add_listener_audio_event(event_type)
        
        # Map audio events to state engine signals
        from conversation.stt import AUDIO_EVENT_SIGNALS
        if event_type in AUDIO_EVENT_SIGNALS:
            self.state_engine.update_signals(AUDIO_EVENT_SIGNALS[event_type])

    async def run(self):
        """Main application loop."""
        self.running = True
        logger.info("Starting main loop...")

        try:
            while self.running:
                # Handle Pygame events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            self.running = False
                        elif event.key == pygame.K_SPACE:
                            # Debug: cycle through states
                            self.state_engine.cycle_state()
                        elif event.key == pygame.K_b:
                            # Debug: trigger blink
                            self.eye_renderer.blink()
                    elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.FINGERDOWN):
                        pos = self._get_event_pos(event)
                        logger.info(f"Touch start at {pos}")
                        
                        # Check if close button was clicked
                        if hasattr(self, '_close_btn_rect') and self._close_btn_rect.collidepoint(pos):
                            logger.info("Close button pressed")
                            self.running = False
                        else:
                            self.state_engine.handle_touch_start(pos)
                    elif event.type in (pygame.MOUSEBUTTONUP, pygame.FINGERUP):
                        logger.info("Touch end")
                        self.state_engine.handle_touch_end()
                    elif event.type in (pygame.MOUSEMOTION, pygame.FINGERMOTION):
                        if self.state_engine.touch_active:
                            pos = self._get_event_pos(event)
                            self.state_engine.handle_touch_move(pos)

                # Get delta time
                dt = self.clock.get_time() / 1000.0

                # Capture and stream media
                await self._process_media()

                # Process conversation (STT -> LLM -> TTS)
                await self._process_conversation()

                # Update state engine
                self.state_engine.update(dt)

                # Get current state and update eye renderer
                current_state = self.state_engine.current_state
                self.eye_renderer.set_state(current_state)
                self.eye_renderer.update(dt)
                
                # Idle eye animations (look around randomly when listening)
                self._update_idle_animations(current_state, dt)
                
                # Handle state-based sounds
                self._update_sounds(current_state)

                # Render
                self.screen.fill(config.COLORS["background"])
                self.eye_renderer.draw()
                
                # Always show debug info for now
                self._draw_debug_info()
                
                pygame.display.flip()

                # Cap frame rate
                self.clock.tick(config.TARGET_FPS)

                # Yield to other async tasks
                await asyncio.sleep(0)

        except Exception as e:
            logger.exception(f"Error in main loop: {e}")
            raise
        finally:
            await self.cleanup()

    def _get_event_pos(self, event) -> tuple[int, int]:
        """Get position from mouse or touch event."""
        if hasattr(event, "pos"):
            return event.pos
        else:
            return (
                int(event.x * config.DISPLAY_WIDTH),
                int(event.y * config.DISPLAY_HEIGHT),
            )

    async def _process_media(self):
        """Capture and stream media to Interhuman API."""
        if not self.media_capture:
            return

        # Get video frame for Interhuman API
        frame = self.media_capture.get_frame()
        if frame is not None and self.interhuman_client:
            await self.interhuman_client.send_frame(frame)

        # Get audio chunk
        audio = self.media_capture.get_audio_chunk()
        if audio is not None:
            # Process through VAD for interruption detection
            if self._interruption_detector:
                vad_result = self._interruption_detector.process_audio(audio)
                
                if vad_result['is_speech']:
                    logger.debug(f"VAD: speech detected (prob={vad_result['probability']:.2f})")
                
                if self._is_speaking:
                    # During TTS: check for interruption
                    if vad_result['is_interruption']:
                        self._interrupt_detected = True
                    # Only buffer high-confidence speech during TTS
                    if vad_result['is_speech'] and vad_result['probability'] > 0.7:
                        self._audio_buffer.append(audio)
                        self._vad_speech_chunks += 1
                        self._last_speech_time = time.time()
                else:
                    # Not speaking: buffer all detected speech
                    if vad_result['is_speech']:
                        # Start signal buffering when speech begins
                        if not self._audio_buffer:
                            self.state_engine.start_speech_buffering()
                        self._audio_buffer.append(audio)
                        self._vad_speech_chunks += 1
                        self._last_speech_time = time.time()
            else:
                # Fallback: simple energy-based detection
                import numpy as np
                audio_array = np.frombuffer(audio, dtype=np.int16)
                energy = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))
                
                # Log energy periodically for debugging
                if random.random() < 0.1:  # 10% of chunks
                    logger.debug(f"Audio energy: {energy:.0f}")
                
                if self._is_speaking:
                    if energy > 500:  # High threshold during TTS
                        self._audio_buffer.append(audio)
                        self._vad_speech_chunks += 1
                        self._interrupt_detected = True
                        self._last_speech_time = time.time()
                else:
                    if energy > 80:  # Lower threshold for speech detection
                        # Start signal buffering when speech begins
                        if not self._audio_buffer:
                            self.state_engine.start_speech_buffering()
                            logger.info(f"Speech started (energy={energy:.0f})")
                        self._audio_buffer.append(audio)
                        self._vad_speech_chunks += 1
                        self._last_speech_time = time.time()

    async def _process_conversation(self):
        """Process the conversation pipeline: STT -> LLM -> TTS."""
        # Don't process if we're currently speaking
        if self._is_speaking:
            return
        
        # Don't process during post-TTS cooldown (avoid hearing ourselves)
        now = time.time()
        if now - self._last_tts_end_time < self._post_tts_cooldown:
            self._audio_buffer = []  # Discard audio during cooldown
            self._vad_speech_chunks = 0
            return
        
        # Check if we have audio to process
        if not self._audio_buffer:
            return
        
        # Wait for silence (user stopped speaking) before processing
        time_since_speech = now - self._last_speech_time
        
        # Only process if there's been silence for the threshold duration
        if time_since_speech < self._silence_threshold:
            return
        
        # Check if we have enough VAD-confirmed speech chunks
        if self._vad_speech_chunks < self._min_speech_chunks:
            logger.debug(f"Not enough speech detected ({self._vad_speech_chunks} chunks, need {self._min_speech_chunks})")
            self._audio_buffer = []
            self._vad_speech_chunks = 0
            self.state_engine.stop_speech_buffering()  # Discard buffered signals
            return
        
        # Check if we have enough audio (at least 0.5 seconds)
        total_bytes = sum(len(chunk) for chunk in self._audio_buffer)
        min_bytes = int(config.AUDIO_SAMPLE_RATE * 2 * 0.5)  # 0.5 seconds of 16-bit audio
        
        if total_bytes < min_bytes:
            self._audio_buffer = []  # Clear too-short audio
            self._vad_speech_chunks = 0
            self.state_engine.stop_speech_buffering()  # Discard buffered signals
            return
        
        logger.info(f"Processing speech: {total_bytes / 1000:.1f}KB ({self._vad_speech_chunks} VAD chunks, after {time_since_speech:.1f}s silence)")
        
        # Reset VAD counter
        self._vad_speech_chunks = 0
        
        # Process accumulated audio immediately
        if self.stt_client and self.llm_client and self.tts_client:
            await self._handle_speech_input()

    async def _handle_speech_input(self):
        """Process speech input through the full pipeline."""
        if not self._audio_buffer:
            return
        
        try:
            # Combine audio chunks (already bytes)
            audio_data = b''.join(self._audio_buffer)
            self._audio_buffer = []
            
            # Convert bytes to numpy array for STT
            import numpy as np
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            duration = len(audio_array) / config.AUDIO_SAMPLE_RATE
            logger.debug(f"Processing {duration:.1f}s of audio ({len(audio_data)} bytes)")
            
            # Transcribe with STT
            transcript, audio_events = await self.stt_client.transcribe(audio_array)
            
            # Process any audio events (even if no transcript) - now with timestamps
            for timestamp, event in audio_events:
                self._handle_audio_event(event, timestamp)
            
            if not transcript or not transcript.strip():
                logger.debug("No speech detected (audio events only)")
                return
            
            logger.info(f"User said: {transcript}")
            self._add_to_conversation("You", transcript)
            
            # Reset idle timer on speech
            self.state_engine.last_interaction_time = time.time()
            
            # Set state to LISTENING while processing
            self.state_engine.set_state(RobotState.LISTENING)
            
            # Get signals collected during speech (with timeline)
            speech_data = self.state_engine.stop_speech_buffering()
            signals = speech_data["signals"]
            signal_timeline = speech_data["timeline"]
            current_state = self.state_engine.current_state
            
            # Capture signals being sent to LLM for debug display
            self._capture_llm_signals(signals, audio_events)
            
            response = await self.llm_client.generate_response(
                user_message=transcript,
                current_state=current_state,
                signals=signals,
                audio_events=audio_events,
                signal_timeline=signal_timeline,
                listener_signals=self._last_listener_signals
            )
            
            # Clear listener signals after using them
            self._last_listener_signals = {}
            
            if not response:
                logger.warning("LLM returned empty response")
                return
            
            logger.info(f"Nibo says: {response}")
            self._add_to_conversation("Nibo", response)
            
            # Speak the response with TTS (with interruption support)
            self._is_speaking = True
            self._interrupt_detected = False
            self._audio_buffer = []  # Clear buffer before speaking
            
            # Start buffering listener signals while robot talks
            self.state_engine.start_listener_buffering()
            
            # Tell VAD that TTS is playing
            if self._interruption_detector:
                self._interruption_detector.set_tts_playing(True)
            
            # Use THINKING state while speaking (no dedicated SPEAKING state)
            self.state_engine.set_state(RobotState.THINKING)
            
            def check_interrupt():
                return self._interrupt_detected
            
            try:
                was_interrupted = await self.tts_client.speak(
                    response, 
                    current_state,
                    on_interrupt_check=check_interrupt
                )
                if was_interrupted:
                    logger.info("Speech was interrupted by user")
            finally:
                self._is_speaking = False
                self._interrupt_detected = False
                self._last_tts_end_time = time.time()  # Record when TTS ended
                self._audio_buffer = []  # Clear any audio captured during TTS
                
                # Capture listener signals for next turn
                listener_data = self.state_engine.stop_listener_buffering()
                self._last_listener_signals = {
                    "signals": listener_data.get("signals", {}),
                    "audio_events": listener_data.get("audio_events", [])
                }
                self._vad_speech_chunks = 0  # Reset VAD counter
                
                # Tell VAD that TTS stopped
                if self._interruption_detector:
                    self._interruption_detector.set_tts_playing(False)
                
                # If interrupted, the buffered audio will be processed next cycle
                self.state_engine.set_state(RobotState.LISTENING)
            
        except Exception as e:
            logger.error(f"Conversation error: {e}")
            import traceback
            traceback.print_exc()
            self._is_speaking = False
            self._audio_buffer = []

    def _add_to_conversation(self, speaker: str, text: str):
        """Add a message to the conversation history."""
        self._conversation_history.append((speaker, text))
        # Keep only the last N messages
        if len(self._conversation_history) > self._max_history:
            self._conversation_history = self._conversation_history[-self._max_history:]

    def _capture_llm_signals(self, signals: dict, audio_events: list):
        """Capture what signals are being sent to the LLM for debug display."""
        self._llm_signals_sent = []
        self._llm_signals_time = time.time()
        
        # Check Interhuman signals (now using low/medium/high strings)
        engagement = signals.get("engagement")
        if engagement == "engaged":
            self._llm_signals_sent.append("engaged")
        elif engagement == "disengaged":
            self._llm_signals_sent.append("disengaged")
        
        if signals.get("stress") in ("medium", "high"):
            self._llm_signals_sent.append("stressed")
        if signals.get("confusion") in ("medium", "high"):
            self._llm_signals_sent.append("confused")
        if signals.get("hesitation") in ("medium", "high"):
            self._llm_signals_sent.append("hesitant")
        if signals.get("frustration") in ("medium", "high"):
            self._llm_signals_sent.append("frustrated")
        if signals.get("interest") == "high":
            self._llm_signals_sent.append("interested")
        if signals.get("confidence") == "low":
            self._llm_signals_sent.append("uncertain")
        if signals.get("skepticism") in ("medium", "high"):
            self._llm_signals_sent.append("skeptical")
        
        # Add audio events (now with timestamps)
        if audio_events:
            for timestamp, event in audio_events[-3:]:
                self._llm_signals_sent.append(f"[{event}@{timestamp:.1f}s]")
        
        if self._llm_signals_sent:
            logger.info(f"Signals sent to LLM: {', '.join(self._llm_signals_sent)}")

    def _update_sounds(self, current_state: RobotState):
        """Update ambient sounds based on current state."""
        if not self.sound_generator:
            return
        
        # Purring when being petted (CONTENT state)
        if current_state == RobotState.CONTENT:
            if not self.sound_generator.is_purring:
                self.sound_generator.start_purring()
        else:
            if self.sound_generator.is_purring:
                self.sound_generator.stop_purring()
        
        # Snoring when sleeping (RESTING state)
        if current_state == RobotState.RESTING:
            if not self.sound_generator.is_snoring:
                self.sound_generator.start_snoring()
        else:
            if self.sound_generator.is_snoring:
                self.sound_generator.stop_snoring()

    def _update_idle_animations(self, current_state: RobotState, dt: float):
        """Update idle eye animations (looking around, occasional winks)."""
        import random
        
        # Only do idle animations in LISTENING state
        if current_state != RobotState.LISTENING:
            return
        
        self._next_look_around_time -= dt
        
        if self._next_look_around_time <= 0:
            # Random chance to look around or wink
            action = random.random()
            
            if action < 0.7:
                # Look around
                self.eye_renderer.look_around()
            elif action < 0.85:
                # Wink (left eye)
                self.eye_renderer.wink(left=True)
            else:
                # Look back to center
                self.eye_renderer.look_at(0, 0)
            
            # Schedule next animation
            self._next_look_around_time = random.uniform(*self._look_around_interval)

    def _draw_debug_info(self):
        """Draw debug information on screen."""
        font = pygame.font.Font(None, 24)
        small_font = pygame.font.Font(None, 20)
        
        # Close button (top right corner)
        close_btn_size = 30
        self._close_btn_rect = pygame.Rect(
            config.DISPLAY_WIDTH - close_btn_size - 5,
            5,
            close_btn_size,
            close_btn_size
        )
        pygame.draw.rect(self.screen, (180, 60, 60), self._close_btn_rect, border_radius=5)
        close_font = pygame.font.Font(None, 28)
        x_text = close_font.render("X", True, (255, 255, 255))
        x_rect = x_text.get_rect(center=self._close_btn_rect.center)
        self.screen.blit(x_text, x_rect)
        
        # Touch indicator (center top)
        if self.state_engine.touch_active:
            touch_text = "TOUCH" if not self.state_engine.is_petting else "PETTING"
            touch_color = (100, 200, 100) if self.state_engine.is_petting else (200, 200, 100)
            text_surface = font.render(touch_text, True, touch_color)
            self.screen.blit(text_surface, (config.DISPLAY_WIDTH // 2 - 40, 10))
        
        # Audio events (top left) - show recent detected events
        now = time.time()
        self._recent_audio_events = [
            (t, e) for t, e in self._recent_audio_events 
            if now - t < self._audio_event_display_duration
        ]
        if self._recent_audio_events:
            event_y = 10
            for t, event_type in self._recent_audio_events[-3:]:
                event_text = f"[{event_type}]"
                text_surface = font.render(event_text, True, (200, 100, 100))
                self.screen.blit(text_surface, (10, event_y))
                event_y += 25
        
        # Signals sent to LLM (show briefly after response)
        if self._llm_signals_sent and (now - self._llm_signals_time) < 5.0:
            llm_y = 10
            for sig in self._llm_signals_sent[:3]:
                text_surface = small_font.render(sig, True, (150, 100, 150))
                self.screen.blit(text_surface, (10, llm_y))
                llm_y += 16

    def _wrap_text(self, text: str, font, max_width: int) -> list[str]:
        """Wrap text to fit within max_width."""
        words = text.split()
        lines = []
        current_line = []
        
        for word in words:
            test_line = ' '.join(current_line + [word])
            if font.size(test_line)[0] <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        
        if current_line:
            lines.append(' '.join(current_line))
        
        return lines if lines else [""]

    async def cleanup(self):
        """Clean up resources."""
        logger.info("Shutting down Nibo...")
        
        # Stop sounds
        if self.sound_generator:
            self.sound_generator.stop_all()
        
        if self.interhuman_client:
            await self.interhuman_client.disconnect()
        
        if self.media_capture:
            self.media_capture.stop()
        
        pygame.quit()
        logger.info("Goodbye!")


def handle_signal(signum, frame):
    """Handle shutdown signals."""
    logger.info(f"Received signal {signum}, shutting down...")
    sys.exit(0)


async def main():
    """Entry point."""
    parser = argparse.ArgumentParser(description="Nibo - Empathic Robot Head")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging and overlay")
    parser.add_argument("--mock-signals", action="store_true", help="Use simulated signals")
    parser.add_argument("--no-fullscreen", action="store_true", help="Run in windowed mode")
    parser.add_argument("--no-api", action="store_true", help="Disable Interhuman API")
    parser.add_argument("--no-camera", action="store_true", help="Disable camera capture")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio capture")
    parser.add_argument("--no-conversation", action="store_true", help="Disable STT/LLM/TTS")
    args = parser.parse_args()

    # Override config based on args
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        config.DEBUG = True
    if args.no_fullscreen:
        config.FULLSCREEN = False

    # Set up signal handlers
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Create and run application
    app = Nibo(args)
    await app.setup()
    await app.run()


if __name__ == "__main__":
    asyncio.run(main())
