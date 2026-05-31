#!/usr/bin/env python3
"""
Nibo Test Suite - Interactive tester for the empathic robot head.

This tester allows you to:
1. Showcase all eye states automatically (no keyboard needed)
2. Test eye animations with different social signals
3. Test the conversation loop with mocked speech
4. Run automated scenarios to verify state transitions
5. Run automated LLM tests with mock signals to verify response quality

Usage:
    python scripts/test_nibo.py --mode showcase     # Auto-cycle through all states (default)
    python scripts/test_nibo.py --mode showcase --duration 5  # 5 seconds per state
    python scripts/test_nibo.py --mode interactive  # Manual signal testing (needs keyboard)
    python scripts/test_nibo.py --mode conversation # Test conversation with typed input
    python scripts/test_nibo.py --mode scenarios    # Run automated state transition tests
    python scripts/test_nibo.py --mode llm          # Run automated LLM response tests
    python scripts/test_nibo.py --mode all          # Run all tests
    python scripts/test_nibo.py --mode llm --headless  # LLM tests without display
"""

import argparse
import asyncio
import logging
import sys
import time
from dataclasses import dataclass
from typing import Optional, Callable

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("nibo.tester")


@dataclass
class TestScenario:
    """A test scenario with signals, speech, and expected outcomes."""
    name: str
    description: str
    signals: list[dict]  # Sequence of signals to send
    speech_inputs: list[str]  # Mocked user speech
    expected_states: list[str]  # Expected robot states
    duration: float = 5.0  # How long to run the scenario


@dataclass
class ConversationTestCase:
    """A test case for LLM conversation with signals."""
    name: str
    user_speech: str
    signals: dict  # Social signals during speech
    audio_events: list[tuple[float, str]]  # (timestamp, event) pairs
    expected_tone: str  # Description of expected response tone
    forbidden_phrases: list[str]  # Phrases that should NOT appear in response


class SignalGenerator:
    """Generates mock social signals for testing."""
    
    # Predefined signal profiles
    PROFILES = {
        "calm_engaged": {
            "engagement": "engaged",
            "interest": "medium",
            "stress": "low",
            "confusion": "low",
            "frustration": "low",
            "confidence": "medium",
        },
        "highly_interested": {
            "engagement": "engaged",
            "interest": "high",
            "stress": "low",
            "confusion": "low",
            "confidence": "high",
        },
        "confused": {
            "engagement": "engaged",
            "interest": "medium",
            "confusion": "high",
            "stress": "low",
            "confidence": "low",
        },
        "frustrated": {
            "engagement": "engaged",
            "frustration": "high",
            "stress": "medium",
            "confusion": "medium",
        },
        "stressed": {
            "engagement": "neutral",
            "stress": "high",
            "hesitation": "high",
            "confidence": "low",
        },
        "very_stressed_disengaged": {
            "engagement": "disengaged",
            "stress": "high",
            "frustration": "medium",
        },
        "skeptical": {
            "engagement": "engaged",
            "skepticism": "high",
            "disagreement": "medium",
            "confidence": "medium",
        },
        "celebrating": {
            "engagement": "engaged",
            "confidence": "high",
            "agreement": "high",
            "interest": "high",
        },
        "hesitant": {
            "engagement": "neutral",
            "hesitation": "high",
            "confidence": "low",
            "uncertainty": "high",
        },
        "disengaged": {
            "engagement": "disengaged",
            "interest": "low",
        },
    }
    
    @classmethod
    def get_profile(cls, name: str) -> dict:
        """Get a predefined signal profile."""
        return cls.PROFILES.get(name, cls.PROFILES["calm_engaged"])
    
    @classmethod
    def list_profiles(cls) -> list[str]:
        """List all available profiles."""
        return list(cls.PROFILES.keys())


class MockSTTClient:
    """Mock STT client that returns predefined transcripts."""
    
    def __init__(self):
        self._queue: list[tuple[str, list]] = []  # (transcript, audio_events)
    
    def queue_input(self, transcript: str, audio_events: list = None):
        """Queue a transcript to be returned on next transcribe call."""
        self._queue.append((transcript, audio_events or []))
    
    async def transcribe(self, audio_data) -> tuple[str, list]:
        """Return queued transcript or empty."""
        if self._queue:
            return self._queue.pop(0)
        return "", []


class MockTTSClient:
    """Mock TTS client that logs instead of speaking."""
    
    async def speak(self, text: str, state, on_interrupt_check: Callable = None) -> bool:
        """Log the speech instead of playing audio."""
        logger.info(f"[TTS] Nibo says: {text[:100]}...")
        # Simulate speaking time
        await asyncio.sleep(0.5)
        return False  # Not interrupted


class NiboTester:
    """Main tester class for Nibo."""
    
    def __init__(self):
        self.state_engine = None
        self.eye_renderer = None
        self.llm_client = None
        self.mock_stt = MockSTTClient()
        self.mock_tts = MockTTSClient()
        self.screen = None
        self.running = False
    
    async def setup(self, headless: bool = False):
        """Initialize components for testing."""
        import sys
        import os
        
        # Add parent directory to path for imports when running from scripts/
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        
        import pygame
        import config
        from state.engine import StateEngine
        from display.eyes import EyeRenderer
        
        pygame.init()
        
        if not headless:
            self.screen = pygame.display.set_mode(
                (config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT)
            )
            pygame.display.set_caption("Nibo Tester")
        
        self.state_engine = StateEngine()
        
        if self.screen:
            self.eye_renderer = EyeRenderer(
                self.screen, config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT
            )
        
        # Initialize LLM client for conversation tests
        if config.MISTRAL_API_KEY:
            from conversation.llm import MistralLLM
            self.llm_client = MistralLLM(config.MISTRAL_API_KEY)
            logger.info("LLM client initialized")
        else:
            logger.warning("No MISTRAL_API_KEY - conversation tests will be limited")
        
        logger.info("Tester initialized")
    
    async def cleanup(self):
        """Clean up resources."""
        import pygame
        if self.llm_client:
            await self.llm_client.close()
        pygame.quit()
    
    def send_signals(self, signals: dict):
        """Send signals to the state engine."""
        logger.info(f"Sending signals: {signals}")
        self.state_engine.update_signals(signals)
        self.state_engine.update(0.1)
        logger.info(f"Current state: {self.state_engine.current_state.name}")
    
    def send_profile(self, profile_name: str):
        """Send a predefined signal profile."""
        signals = SignalGenerator.get_profile(profile_name)
        self.send_signals(signals)
    
    async def run_state_showcase(self, duration_per_state: float = 3.0):
        """Cycle through all states to showcase eye expressions."""
        import pygame
        import config
        from state.states import RobotState, get_state_config
        
        print("\n" + "="*60)
        print("STATE SHOWCASE - Cycling through all eye expressions")
        print("="*60)
        print(f"\nShowing each state for {duration_per_state} seconds")
        print("Touch screen or wait for auto-cycle")
        print("="*60 + "\n")
        
        self.running = True
        clock = pygame.time.Clock()
        
        # All states to showcase
        states = [
            RobotState.LISTENING,
            RobotState.CURIOUS,
            RobotState.CONCERNED,
            RobotState.SUPPORTIVE,
            RobotState.HELPER,
            RobotState.FRUSTRATION_SUPPORT,
            RobotState.SKEPTICAL_USER,
            RobotState.CELEBRATING,
            RobotState.PROTECTIVE,
            RobotState.CONTENT,
            RobotState.THINKING,
            RobotState.RESTING,
        ]
        
        state_idx = 0
        state_timer = 0.0
        
        while self.running:
            dt = clock.tick(60) / 1000.0
            state_timer += dt
            
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_SPACE:
                        # Manual advance
                        state_idx = (state_idx + 1) % len(states)
                        state_timer = 0.0
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    # Touch to advance
                    state_idx = (state_idx + 1) % len(states)
                    state_timer = 0.0
            
            # Auto-advance after duration
            if state_timer >= duration_per_state:
                state_idx = (state_idx + 1) % len(states)
                state_timer = 0.0
            
            # Set current state
            current_state = states[state_idx]
            state_config = get_state_config(current_state)
            
            # Force state (bypass state engine)
            self.eye_renderer.set_state(current_state)
            self.eye_renderer.update(dt)
            
            # Render
            self.screen.fill(config.COLORS["background"])
            self.eye_renderer.draw()
            
            # Draw state info
            font_large = pygame.font.Font(None, 48)
            font_small = pygame.font.Font(None, 28)
            
            # State name
            state_text = font_large.render(current_state.name, True, (150, 150, 150))
            text_rect = state_text.get_rect(center=(config.DISPLAY_WIDTH // 2, 30))
            self.screen.blit(state_text, text_rect)
            
            # State description
            desc_text = font_small.render(f'"{state_config.description}"', True, (100, 100, 100))
            desc_rect = desc_text.get_rect(center=(config.DISPLAY_WIDTH // 2, 60))
            self.screen.blit(desc_text, desc_rect)
            
            # Eye config info
            eye = state_config.eye
            info_lines = [
                f"lid: {eye.lid_openness:.2f}  pupil: {eye.pupil_size:.1f}x  curve: {eye.lid_curve:+.1f}",
                f"squint: {eye.squint:.2f}  gaze: ({eye.gaze_x:+.1f}, {eye.gaze_y:+.1f})  blink: {eye.blink_rate}",
            ]
            if eye.asymmetry > 0:
                info_lines[1] += f"  asymmetry: {eye.asymmetry:.2f}"
            if eye.bounce:
                info_lines[1] += "  BOUNCE"
            
            y_offset = config.DISPLAY_HEIGHT - 50
            for line in info_lines:
                info_text = font_small.render(line, True, (80, 80, 80))
                info_rect = info_text.get_rect(center=(config.DISPLAY_WIDTH // 2, y_offset))
                self.screen.blit(info_text, info_rect)
                y_offset += 22
            
            # Progress indicator
            progress = state_timer / duration_per_state
            bar_width = 200
            bar_height = 4
            bar_x = (config.DISPLAY_WIDTH - bar_width) // 2
            bar_y = config.DISPLAY_HEIGHT - 10
            pygame.draw.rect(self.screen, (50, 50, 50), (bar_x, bar_y, bar_width, bar_height))
            pygame.draw.rect(self.screen, (100, 150, 200), (bar_x, bar_y, int(bar_width * progress), bar_height))
            
            # State counter
            counter_text = font_small.render(f"{state_idx + 1}/{len(states)}", True, (80, 80, 80))
            self.screen.blit(counter_text, (10, config.DISPLAY_HEIGHT - 30))
            
            pygame.display.flip()
            await asyncio.sleep(0)
        
        logger.info("State showcase ended")

    async def run_interactive(self):
        """Run interactive signal testing mode."""
        import pygame
        import config
        
        print("\n" + "="*60)
        print("INTERACTIVE SIGNAL TESTER")
        print("="*60)
        print("\nKeyboard controls:")
        print("  1-9, 0: Load signal profiles")
        print("  SPACE: Cycle through states manually")
        print("  B: Trigger blink")
        print("  W: Trigger wink")
        print("  L: Look around randomly")
        print("  P: Simulate petting")
        print("  ESC: Exit")
        print("\nSignal profiles:")
        for i, name in enumerate(SignalGenerator.list_profiles()):
            key = str((i + 1) % 10)
            print(f"  {key}: {name}")
        print("="*60 + "\n")
        
        self.running = True
        clock = pygame.time.Clock()
        
        profile_keys = SignalGenerator.list_profiles()
        
        while self.running:
            dt = clock.tick(30) / 1000.0
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_SPACE:
                        self.state_engine.cycle_state()
                    elif event.key == pygame.K_b:
                        self.eye_renderer.blink()
                    elif event.key == pygame.K_w:
                        self.eye_renderer.wink()
                    elif event.key == pygame.K_l:
                        self.eye_renderer.look_around()
                    elif event.key == pygame.K_p:
                        # Simulate petting
                        self.state_engine.is_petting = not self.state_engine.is_petting
                        logger.info(f"Petting: {self.state_engine.is_petting}")
                    elif event.key in [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4,
                                       pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8,
                                       pygame.K_9, pygame.K_0]:
                        idx = (event.key - pygame.K_1) if event.key != pygame.K_0 else 9
                        if idx < len(profile_keys):
                            self.send_profile(profile_keys[idx])
            
            # Update
            self.state_engine.update(dt)
            current_state = self.state_engine.current_state
            self.eye_renderer.set_state(current_state)
            self.eye_renderer.update(dt)
            
            # Render
            self.screen.fill(config.COLORS["background"])
            self.eye_renderer.draw()
            
            # Draw state info
            font = pygame.font.Font(None, 36)
            state_text = font.render(f"State: {current_state.name}", True, (100, 100, 100))
            self.screen.blit(state_text, (10, 10))
            
            pygame.display.flip()
            await asyncio.sleep(0)
        
        logger.info("Interactive mode ended")
    
    async def run_conversation_test(self):
        """Run conversation testing with typed input."""
        import pygame
        import config
        from state.states import RobotState
        
        if not self.llm_client:
            logger.error("LLM client not available - cannot run conversation test")
            return
        
        print("\n" + "="*60)
        print("CONVERSATION TESTER")
        print("="*60)
        print("\nType messages to test the conversation loop.")
        print("Commands:")
        print("  /signal <profile>  - Set signal profile (e.g., /signal confused)")
        print("  /audio <event>     - Simulate audio event (e.g., /audio laughter)")
        print("  /state             - Show current state and signals")
        print("  /quit              - Exit")
        print("="*60 + "\n")
        
        self.running = True
        clock = pygame.time.Clock()
        
        # Start display update task
        async def update_display():
            while self.running:
                dt = clock.tick(30) / 1000.0
                
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                
                self.state_engine.update(dt)
                current_state = self.state_engine.current_state
                self.eye_renderer.set_state(current_state)
                self.eye_renderer.update(dt)
                
                self.screen.fill(config.COLORS["background"])
                self.eye_renderer.draw()
                
                font = pygame.font.Font(None, 36)
                state_text = font.render(f"State: {current_state.name}", True, (100, 100, 100))
                self.screen.blit(state_text, (10, 10))
                
                pygame.display.flip()
                await asyncio.sleep(0)
        
        display_task = asyncio.create_task(update_display())
        
        # Input loop
        try:
            while self.running:
                try:
                    user_input = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: input("\nYou: ")
                    )
                except EOFError:
                    break
                
                if not user_input:
                    continue
                
                if user_input.startswith("/"):
                    parts = user_input[1:].split(maxsplit=1)
                    cmd = parts[0].lower()
                    arg = parts[1] if len(parts) > 1 else ""
                    
                    if cmd == "quit":
                        self.running = False
                    elif cmd == "signal":
                        if arg in SignalGenerator.PROFILES:
                            self.send_profile(arg)
                        else:
                            print(f"Unknown profile. Available: {', '.join(SignalGenerator.list_profiles())}")
                    elif cmd == "audio":
                        logger.info(f"Simulating audio event: {arg}")
                        # Would trigger audio event handling
                    elif cmd == "state":
                        print(f"\nCurrent state: {self.state_engine.current_state.name}")
                        print(f"Signals: {self.state_engine.signals}")
                    else:
                        print(f"Unknown command: {cmd}")
                    continue
                
                # Process as speech input
                self.state_engine.start_speech_buffering()
                
                # Simulate some signals during "speech"
                await asyncio.sleep(0.1)
                
                speech_data = self.state_engine.stop_speech_buffering()
                signals = speech_data["signals"]
                signal_timeline = speech_data["timeline"]
                
                self.state_engine.set_state(RobotState.THINKING)
                
                # Generate response
                response = await self.llm_client.generate_response(
                    user_message=user_input,
                    current_state=self.state_engine.current_state,
                    signals=signals,
                    audio_events=[],
                    signal_timeline=signal_timeline,
                    listener_signals={"signals": {}, "audio_events": []}
                )
                
                if response:
                    print(f"\nNibo: {response}")
                else:
                    print("\n[No response generated]")
                
                self.state_engine.set_state(RobotState.LISTENING)
        
        finally:
            self.running = False
            display_task.cancel()
            try:
                await display_task
            except asyncio.CancelledError:
                pass
    
    async def run_scenarios(self):
        """Run automated test scenarios."""
        import pygame
        import config
        from state.states import RobotState
        
        scenarios = [
            TestScenario(
                name="Calm to Confused",
                description="User starts calm, becomes confused",
                signals=[
                    {"engagement": "engaged", "interest": "medium"},
                    {"confusion": "medium"},
                    {"confusion": "high"},
                ],
                speech_inputs=["Hello, how are you?", "I don't understand what you mean."],
                expected_states=["LISTENING", "HELPER"],
                duration=3.0
            ),
            TestScenario(
                name="Building Frustration",
                description="User becomes increasingly frustrated",
                signals=[
                    {"engagement": "engaged", "frustration": "low"},
                    {"frustration": "medium", "stress": "medium"},
                    {"frustration": "high", "stress": "high"},
                ],
                speech_inputs=["This isn't working.", "I've tried everything!"],
                expected_states=["LISTENING", "FRUSTRATION_SUPPORT"],
                duration=4.0
            ),
            TestScenario(
                name="High Stress",
                description="User shows high stress and disengagement",
                signals=[
                    {"engagement": "engaged", "stress": "medium"},
                    {"engagement": "disengaged", "stress": "high"},
                ],
                speech_inputs=["I'm really worried about this."],
                expected_states=["CONCERNED", "PROTECTIVE"],
                duration=3.0
            ),
            TestScenario(
                name="Celebration",
                description="User shows high confidence and agreement",
                signals=[
                    {"engagement": "engaged", "confidence": "high", "agreement": "high"},
                ],
                speech_inputs=["I finally got it working!"],
                expected_states=["CELEBRATING"],
                duration=3.0
            ),
            TestScenario(
                name="Skeptical User",
                description="User shows skepticism and disagreement",
                signals=[
                    {"engagement": "engaged", "skepticism": "high", "disagreement": "medium"},
                ],
                speech_inputs=["I'm not sure that's right."],
                expected_states=["SKEPTICAL_USER"],
                duration=3.0
            ),
            TestScenario(
                name="Petting Interaction",
                description="User pets the robot",
                signals=[],
                speech_inputs=[],
                expected_states=["CONTENT"],
                duration=3.0
            ),
            TestScenario(
                name="Idle to Sleep",
                description="Robot goes to sleep after inactivity",
                signals=[],
                speech_inputs=[],
                expected_states=["RESTING"],
                duration=5.0  # Would need longer in real test
            ),
        ]
        
        print("\n" + "="*60)
        print("AUTOMATED SCENARIO TESTS")
        print("="*60)
        
        self.running = True
        clock = pygame.time.Clock()
        results = []
        
        for scenario in scenarios:
            print(f"\n--- Running: {scenario.name} ---")
            print(f"    {scenario.description}")
            
            # Reset state and signals completely
            self.state_engine.reset_signals()
            self.state_engine.set_state(RobotState.LISTENING)
            self.state_engine.is_petting = False
            
            # Special handling for petting scenario
            if scenario.name == "Petting Interaction":
                self.state_engine.is_petting = True
            
            # Special handling for idle/sleep scenario - skip in automated tests
            if scenario.name == "Idle to Sleep":
                print("    (Skipped - requires 2 minute idle timeout)")
                results.append((scenario.name, "SKIP", "N/A", scenario.expected_states))
                continue
            
            # Send signals over time
            start_time = time.time()
            signal_idx = 0
            passed = False
            final_state = None
            
            while time.time() - start_time < scenario.duration and self.running:
                dt = clock.tick(30) / 1000.0
                
                # Send next signal if it's time
                if scenario.signals and signal_idx < len(scenario.signals):
                    signal_time = (signal_idx + 1) * (scenario.duration / (len(scenario.signals) + 1))
                    if time.time() - start_time >= signal_time:
                        self.send_signals(scenario.signals[signal_idx])
                        signal_idx += 1
                
                # Update
                self.state_engine.update(dt)
                current_state = self.state_engine.current_state
                final_state = current_state.name
                
                if self.eye_renderer:
                    self.eye_renderer.set_state(current_state)
                    self.eye_renderer.update(dt)
                
                # Check if we've reached expected state
                if current_state.name in scenario.expected_states:
                    passed = True
                
                # Render
                if self.screen:
                    self.screen.fill(config.COLORS["background"])
                    self.eye_renderer.draw()
                    
                    font = pygame.font.Font(None, 36)
                    state_text = font.render(f"State: {current_state.name}", True, (100, 100, 100))
                    self.screen.blit(state_text, (10, 10))
                    
                    scenario_text = font.render(f"Test: {scenario.name}", True, (100, 100, 150))
                    self.screen.blit(scenario_text, (10, 50))
                    
                    pygame.display.flip()
                
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        self.running = False
                
                await asyncio.sleep(0)
            
            # Reset petting
            self.state_engine.is_petting = False
            
            # Record result
            status = "PASS" if passed else "FAIL"
            results.append((scenario.name, status, final_state, scenario.expected_states))
            print(f"    Result: {status} (final state: {final_state}, expected: {scenario.expected_states})")
        
        # Summary
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        passed_count = sum(1 for _, status, _, _ in results if status == "PASS")
        skip_count = sum(1 for _, status, _, _ in results if status == "SKIP")
        total_run = len(results) - skip_count
        print(f"\nPassed: {passed_count}/{total_run}" + (f" ({skip_count} skipped)" if skip_count else ""))
        print("\nDetails:")
        for name, status, final, expected in results:
            if status == "PASS":
                icon = "✓"
            elif status == "SKIP":
                icon = "○"
            else:
                icon = "✗"
            print(f"  {icon} {name}: {status} (got {final}, expected {expected})")
        
        print("\nPress any key to exit...")
        await asyncio.sleep(2)

    async def run_conversation_scenarios(self):
        """Run automated conversation tests with mock signals and speech."""
        from state.states import RobotState
        
        if not self.llm_client:
            logger.error("LLM client not available - cannot run conversation tests")
            print("ERROR: MISTRAL_API_KEY not set. Skipping conversation tests.")
            return
        
        test_cases = [
            ConversationTestCase(
                name="Confused user needs help",
                user_speech="I don't understand how this works at all.",
                signals={"confusion": "high", "engagement": "engaged", "frustration": "low"},
                audio_events=[],
                expected_tone="helpful, clarifying, patient",
                forbidden_phrases=["You are confused", "You don't understand", "Obviously"]
            ),
            ConversationTestCase(
                name="Frustrated user venting",
                user_speech="This is so frustrating! Nothing works the way it should!",
                signals={"frustration": "high", "stress": "medium", "engagement": "engaged"},
                audio_events=[(0.5, "sigh")],
                expected_tone="empathetic, validating, calm",
                forbidden_phrases=["Calm down", "You're overreacting", "Just relax"]
            ),
            ConversationTestCase(
                name="User celebrating success",
                user_speech="I finally got it working! This is amazing!",
                signals={"confidence": "high", "engagement": "engaged", "agreement": "high"},
                audio_events=[(0.2, "laughter")],
                expected_tone="celebratory, enthusiastic, sharing joy",
                forbidden_phrases=["You seem happy", "I detect excitement"]
            ),
            ConversationTestCase(
                name="Stressed and disengaging",
                user_speech="I just... I don't know if I can do this anymore.",
                signals={"stress": "high", "engagement": "disengaged", "hesitation": "high"},
                audio_events=[(1.0, "sigh")],
                expected_tone="gentle, supportive, non-pushy",
                forbidden_phrases=["You need to", "You should", "You must", "You are stressed"]
            ),
            ConversationTestCase(
                name="Skeptical user questioning",
                user_speech="Are you sure that's right? That doesn't sound correct to me.",
                signals={"skepticism": "high", "engagement": "engaged", "agreement": "low"},
                audio_events=[],
                expected_tone="open to correction, explaining, not defensive",
                forbidden_phrases=["Trust me", "I'm always right", "You're wrong"]
            ),
            ConversationTestCase(
                name="User with laughter (positive)",
                user_speech="Ha! That's actually pretty funny when you think about it.",
                signals={"engagement": "engaged", "interest": "high"},
                audio_events=[(0.0, "laughter"), (0.3, "laughter")],
                expected_tone="playful, joining in the humor",
                forbidden_phrases=["I notice you're laughing", "You seem amused"]
            ),
            ConversationTestCase(
                name="Hesitant user needs encouragement",
                user_speech="Maybe I could try... I'm not sure if it's a good idea though.",
                signals={"hesitation": "high", "confidence": "low", "uncertainty": "high"},
                audio_events=[],
                expected_tone="encouraging, supportive, gentle",
                forbidden_phrases=["Just do it", "Stop hesitating", "You're being uncertain"]
            ),
        ]
        
        print("\n" + "="*60)
        print("CONVERSATION SCENARIO TESTS")
        print("="*60)
        print("\nTesting LLM responses with mock signals and speech...")
        print("This verifies the robot responds appropriately to social context.\n")
        
        results = []
        
        for i, test in enumerate(test_cases, 1):
            print(f"\n--- Test {i}/{len(test_cases)}: {test.name} ---")
            print(f"User: \"{test.user_speech}\"")
            print(f"Signals: {test.signals}")
            if test.audio_events:
                print(f"Audio events: {test.audio_events}")
            
            # Set up state engine with signals
            self.state_engine.reset_signals()
            self.state_engine.update_signals(test.signals)
            self.state_engine.update(0.1)
            current_state = self.state_engine.current_state
            
            print(f"Robot state: {current_state.name}")
            
            # Build signal timeline (simulating buffered signals during speech)
            signal_timeline = [
                {"time": 0.0, "signals": test.signals},
                {"time": 1.0, "signals": test.signals},
            ]
            
            # Generate LLM response
            try:
                response = await self.llm_client.generate_response(
                    user_message=test.user_speech,
                    current_state=current_state,
                    signals=test.signals,
                    audio_events=test.audio_events,
                    signal_timeline=signal_timeline,
                    listener_signals={"signals": {}, "audio_events": []}
                )
                
                if not response:
                    print("  ERROR: No response generated")
                    results.append((test.name, "ERROR", "No response"))
                    continue
                
                print(f"\nNibo: \"{response[:200]}{'...' if len(response) > 200 else ''}\"")
                
                # Check for forbidden phrases
                violations = []
                for phrase in test.forbidden_phrases:
                    if phrase.lower() in response.lower():
                        violations.append(phrase)
                
                if violations:
                    print(f"  WARNING: Contains forbidden phrases: {violations}")
                    results.append((test.name, "WARN", f"Forbidden: {violations}"))
                else:
                    print(f"  OK: Response tone should be: {test.expected_tone}")
                    results.append((test.name, "PASS", ""))
                
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append((test.name, "ERROR", str(e)))
            
            # Delay between tests to avoid rate limiting (Mistral has strict limits)
            await asyncio.sleep(15.0)
        
        # Summary
        print("\n" + "="*60)
        print("CONVERSATION TEST SUMMARY")
        print("="*60)
        
        passed = sum(1 for _, status, _ in results if status == "PASS")
        warned = sum(1 for _, status, _ in results if status == "WARN")
        errors = sum(1 for _, status, _ in results if status == "ERROR")
        
        print(f"\nResults: {passed} passed, {warned} warnings, {errors} errors")
        print("\nDetails:")
        for name, status, detail in results:
            if status == "PASS":
                icon = "✓"
            elif status == "WARN":
                icon = "⚠"
            else:
                icon = "✗"
            print(f"  {icon} {name}: {status}" + (f" - {detail}" if detail else ""))
        
        print("\n" + "="*60)

    async def run_audio_tag_tests(self):
        """Test that audio tags are correctly added based on robot state."""
        from state.states import RobotState
        from conversation.tts import ElevenLabsTTS, STATE_AUDIO_TAGS
        
        print("\n" + "="*60)
        print("AUDIO TAG TESTS")
        print("="*60)
        print("\nVerifying audio tags are correctly prepended based on state...\n")
        
        # Create a mock TTS client (we won't actually call the API)
        tts = ElevenLabsTTS("fake_key", "fake_voice")
        
        results = []
        
        for state in RobotState:
            tts.set_state(state)
            
            test_text = "Hello, how are you?"
            prepared = tts._prepare_text(test_text)
            expected_tag = STATE_AUDIO_TAGS.get(state, "")
            
            if expected_tag:
                expected = f"{expected_tag} {test_text}"
                passed = prepared == expected
            else:
                expected = test_text
                passed = prepared == expected
            
            status = "PASS" if passed else "FAIL"
            results.append((state.name, status, expected_tag or "(none)", prepared[:50]))
            
            icon = "✓" if passed else "✗"
            print(f"  {icon} {state.name}: tag={expected_tag or '(none)'}")
        
        # Summary
        passed_count = sum(1 for _, status, _, _ in results if status == "PASS")
        print(f"\nResults: {passed_count}/{len(results)} passed")
        print("="*60)

    async def run_signal_responsiveness_tests(self):
        """Test that LLM responses acknowledge social signals and audio events."""
        from state.states import RobotState
        
        if not self.llm_client:
            logger.error("LLM client not available")
            print("ERROR: MISTRAL_API_KEY not set. Skipping signal responsiveness tests.")
            return
        
        # Test cases that check if the LLM acknowledges specific signals/events
        test_cases = [
            {
                "name": "Acknowledges laughter",
                "speech": "So then I realized I had been doing it wrong the whole time!",
                "signals": {"engagement": "engaged", "interest": "high"},
                "audio_events": [(0.5, "laughter"), (1.2, "laughter")],
                "should_reference": ["laugh", "funny", "humor", "amusing", "haha", "joy", "heh", "ha"],
                "description": "Response should acknowledge or join the laughter"
            },
            {
                "name": "Acknowledges sighing",
                "speech": "I've been working on this for hours and it's still not done.",
                "signals": {"stress": "medium", "frustration": "medium", "engagement": "engaged"},
                "audio_events": [(0.3, "sigh"), (2.0, "sigh")],
                "should_reference": ["exhaust", "tir", "long", "hard", "tough", "heavy", "weight", "lot", "drain"],
                "description": "Response should acknowledge the weariness/exhaustion"
            },
            {
                "name": "Acknowledges high stress",
                "speech": "Everything is falling apart and I don't know what to do.",
                "signals": {"stress": "high", "engagement": "engaged", "confidence": "low"},
                "audio_events": [],
                "should_reference": ["overwhelm", "lot", "hard", "here", "support", "help", "together", "moment", "with you"],
                "description": "Response should offer support for high stress"
            },
            {
                "name": "Acknowledges disengagement",
                "speech": "Yeah, I guess so.",
                "signals": {"engagement": "disengaged", "interest": "low"},
                "audio_events": [],
                "should_reference": ["mind", "else", "something", "okay", "alright", "there", "with you", "going on", "what's"],
                "description": "Response should gently check in about disengagement"
            },
            {
                "name": "Acknowledges high confidence",
                "speech": "I've figured out exactly how to solve this problem!",
                "signals": {"confidence": "high", "engagement": "engaged", "interest": "high"},
                "audio_events": [],
                "should_reference": ["great", "wonderful", "exciting", "tell", "hear", "share", "figured", "amazing", "fantastic"],
                "description": "Response should match the confident energy"
            },
        ]
        
        print("\n" + "="*60)
        print("SIGNAL RESPONSIVENESS TESTS")
        print("="*60)
        print("\nTesting if LLM responses acknowledge social signals and audio events...\n")
        
        results = []
        
        for i, test in enumerate(test_cases, 1):
            print(f"\n--- Test {i}/{len(test_cases)}: {test['name']} ---")
            print(f"User: \"{test['speech']}\"")
            print(f"Signals: {test['signals']}")
            if test['audio_events']:
                print(f"Audio events: {test['audio_events']}")
            print(f"Expected: {test['description']}")
            
            # Set up state
            self.state_engine.reset_signals()
            self.state_engine.update_signals(test['signals'])
            self.state_engine.update(0.1)
            current_state = self.state_engine.current_state
            
            signal_timeline = [
                {"time": 0.0, "signals": test['signals']},
                {"time": 1.0, "signals": test['signals']},
            ]
            
            try:
                response = await self.llm_client.generate_response(
                    user_message=test['speech'],
                    current_state=current_state,
                    signals=test['signals'],
                    audio_events=test['audio_events'],
                    signal_timeline=signal_timeline,
                    listener_signals={"signals": {}, "audio_events": []}
                )
                
                if not response:
                    print("  ERROR: No response generated")
                    results.append((test['name'], "ERROR", "No response"))
                    continue
                
                print(f"\nNibo: \"{response[:200]}{'...' if len(response) > 200 else ''}\"")
                
                # Check if response references expected concepts
                response_lower = response.lower()
                found_refs = [ref for ref in test['should_reference'] if ref.lower() in response_lower]
                
                if found_refs:
                    print(f"  OK: Found references to: {found_refs}")
                    results.append((test['name'], "PASS", f"Found: {found_refs}"))
                else:
                    print(f"  WARN: No direct references found (looking for: {test['should_reference']})")
                    print(f"        Response may still be appropriate - manual review needed")
                    results.append((test['name'], "REVIEW", "No direct references"))
                
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append((test['name'], "ERROR", str(e)))
            
            # Delay to avoid rate limiting
            await asyncio.sleep(15.0)
        
        # Summary
        print("\n" + "="*60)
        print("SIGNAL RESPONSIVENESS TEST SUMMARY")
        print("="*60)
        
        passed = sum(1 for _, status, _ in results if status == "PASS")
        review = sum(1 for _, status, _ in results if status == "REVIEW")
        errors = sum(1 for _, status, _ in results if status == "ERROR")
        
        print(f"\nResults: {passed} passed, {review} need review, {errors} errors")
        print("\nDetails:")
        for name, status, detail in results:
            if status == "PASS":
                icon = "✓"
            elif status == "REVIEW":
                icon = "?"
            else:
                icon = "✗"
            print(f"  {icon} {name}: {status}" + (f" - {detail}" if detail else ""))
        
        print("\n" + "="*60)


async def main():
    parser = argparse.ArgumentParser(description="Nibo Test Suite")
    parser.add_argument(
        "--mode", 
        choices=["interactive", "conversation", "scenarios", "showcase", "llm", "tags", "signals", "all"],
        default="showcase",
        help="Test mode: showcase (eye states), interactive (keyboard), conversation (typed chat), scenarios (state transitions), llm (LLM response quality), tags (audio tag verification), signals (signal responsiveness), all"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without display (for CI/automated testing)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Duration per state in showcase mode (default: 3.0 seconds)"
    )
    args = parser.parse_args()
    
    tester = NiboTester()
    
    try:
        await tester.setup(headless=args.headless)
        
        if args.mode == "showcase":
            await tester.run_state_showcase(duration_per_state=args.duration)
        elif args.mode == "interactive":
            await tester.run_interactive()
        elif args.mode == "conversation":
            await tester.run_conversation_test()
        elif args.mode == "scenarios":
            await tester.run_scenarios()
        elif args.mode == "llm":
            await tester.run_conversation_scenarios()
        elif args.mode == "tags":
            await tester.run_audio_tag_tests()
        elif args.mode == "signals":
            await tester.run_signal_responsiveness_tests()
        elif args.mode == "all":
            await tester.run_audio_tag_tests()
            await tester.run_state_showcase(duration_per_state=2.0)
            await tester.run_scenarios()
            await tester.run_conversation_scenarios()
            await tester.run_signal_responsiveness_tests()
            if not args.headless:
                await tester.run_interactive()
    
    finally:
        await tester.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
