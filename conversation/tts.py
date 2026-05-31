"""
ElevenLabs Text-to-Speech with dynamic voice modulation.
Supports audio tags for emotional expression (Eleven v3).
"""
import asyncio
import io
import logging
from typing import Optional

import httpx
import numpy as np

import config
from state.states import RobotState, get_state_config

logger = logging.getLogger("nibo.conversation.tts")


# Audio tags to prepend based on robot state (Eleven v3 feature)
STATE_AUDIO_TAGS = {
    RobotState.LISTENING: "",  # Neutral, no tag
    RobotState.CURIOUS: "[curious]",
    RobotState.CONCERNED: "[sympathetic]",
    RobotState.SUPPORTIVE: "[warm]",
    RobotState.HELPER: "[helpful]",
    RobotState.FRUSTRATION_SUPPORT: "[calm]",
    RobotState.SKEPTICAL_USER: "[thoughtful]",
    RobotState.CELEBRATING: "[excited]",
    RobotState.PROTECTIVE: "[gentle]",
    RobotState.CONTENT: "[happy]",
    RobotState.THINKING: "",
    RobotState.RESTING: "",
}


class ElevenLabsTTS:
    """
    ElevenLabs TTS client with dynamic voice parameter control.
    Adjusts stability, similarity, style, and speed based on robot state.
    Uses audio tags for emotional expression with Eleven v3.
    """

    def __init__(self, api_key: str, voice_id: str):
        self.api_key = api_key
        self.voice_id = voice_id
        self.base_url = "https://api.elevenlabs.io/v1"
        self.client = httpx.AsyncClient(timeout=30.0)
        
        # Current voice parameters
        self.stability = 0.5
        self.similarity_boost = 0.75
        self.style = 0.3
        self.speed = 1.0
        
        # Current state for audio tags
        self.current_state = RobotState.LISTENING

    def set_state(self, state: RobotState):
        """Update voice parameters based on robot state."""
        self.current_state = state
        state_config = get_state_config(state)
        voice_config = state_config.voice
        
        self.stability = voice_config.stability
        self.similarity_boost = voice_config.similarity_boost
        self.style = voice_config.style
        self.speed = voice_config.speed
        
        logger.debug(f"Voice params for {state.name}: stability={self.stability}, "
                    f"style={self.style}, speed={self.speed}")

    def apply_cqi_modifiers(self, cqi: dict):
        """Apply CQI-based modifiers to voice parameters."""
        energy = cqi.get("cqi_energy", 50)
        rapport = cqi.get("cqi_rapport", 50)
        
        # High energy from user -> more expressive
        if energy > 70:
            self.style = min(1.0, self.style + 0.1)
            self.speed = min(1.3, self.speed + 0.05)
        elif energy < 30:
            self.speed = max(0.7, self.speed - 0.05)
            self.stability = min(1.0, self.stability + 0.1)
        
        # High rapport -> more natural variation
        if rapport > 70:
            self.stability = max(0.3, self.stability - 0.1)

    def _prepare_text(self, text: str) -> str:
        """Prepare text with audio tags based on current state."""
        audio_tag = STATE_AUDIO_TAGS.get(self.current_state, "")
        if audio_tag:
            return f"{audio_tag} {text}"
        return text

    async def synthesize(self, text: str) -> Optional[bytes]:
        """
        Synthesize speech from text.
        
        Returns:
            Audio data as bytes (MP3 format), or None on error
        """
        if not text.strip():
            return None
        
        # Add audio tag based on state
        prepared_text = self._prepare_text(text)
        
        try:
            response = await self.client.post(
                f"{self.base_url}/text-to-speech/{self.voice_id}",
                headers={
                    "xi-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": prepared_text,
                    "model_id": "eleven_v3",
                    "voice_settings": {
                        "stability": self.stability,
                        "similarity_boost": self.similarity_boost,
                        "style": self.style,
                        "use_speaker_boost": True,
                    }
                }
            )
            
            if response.status_code == 200:
                logger.debug(f"TTS synthesized {len(text)} chars with tag: {STATE_AUDIO_TAGS.get(self.current_state, 'none')}")
                return response.content
            else:
                logger.error(f"TTS API error: {response.status_code} - {response.text[:200]}")
                return None
        
        except Exception as e:
            logger.error(f"TTS error: {e}")
            return None

    async def synthesize_streaming(self, text: str):
        """
        Synthesize speech with streaming output.
        
        Yields:
            Audio chunks as bytes
        """
        if not text.strip():
            return
        
        # Add audio tag based on state
        prepared_text = self._prepare_text(text)
        
        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/text-to-speech/{self.voice_id}/stream",
                headers={
                    "xi-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": prepared_text,
                    "model_id": "eleven_v3",
                    "voice_settings": {
                        "stability": self.stability,
                        "similarity_boost": self.similarity_boost,
                        "style": self.style,
                        "use_speaker_boost": True,
                    },
                    "output_format": "mp3_44100_128",
                }
            ) as response:
                if response.status_code == 200:
                    async for chunk in response.aiter_bytes():
                        yield chunk
                else:
                    logger.error(f"TTS stream error: {response.status_code}")
        
        except Exception as e:
            logger.error(f"TTS streaming error: {e}")
        
        except Exception as e:
            logger.error(f"TTS streaming error: {e}")

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def speak(self, text: str, state: RobotState = None, on_interrupt_check: callable = None):
        """
        Synthesize and play speech.
        
        Args:
            text: Text to speak
            state: Optional robot state to set voice parameters
            on_interrupt_check: Optional callback that returns True if playback should stop
        """
        if state:
            self.set_state(state)
        
        audio_data = await self.synthesize(text)
        if audio_data:
            self._current_player = AudioPlayer()
            await self._current_player.play(audio_data)
            # Wait for playback to complete, checking for interrupts
            while self._current_player.is_playing:
                if on_interrupt_check and on_interrupt_check():
                    logger.info("Interruption detected - stopping playback")
                    await self._current_player.stop()
                    return True  # Was interrupted
                await asyncio.sleep(0.05)  # Check more frequently for responsiveness
        return False  # Completed normally

    async def stop_speaking(self):
        """Stop current speech playback."""
        if hasattr(self, '_current_player') and self._current_player:
            await self._current_player.stop()


class AudioPlayer:
    """Simple audio player for TTS output."""

    def __init__(self):
        self.is_playing = False
        self._play_task = None

    async def play(self, audio_data: bytes):
        """Play audio data (MP3 format)."""
        if self.is_playing:
            await self.stop()
        
        self.is_playing = True
        self._play_task = asyncio.create_task(self._play_audio(audio_data))

    async def _play_audio(self, audio_data: bytes):
        """Internal method to play audio."""
        try:
            # Use pygame mixer for audio playback
            import pygame
            
            # Initialize mixer if needed
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=2048)
            
            # Load and play
            audio_io = io.BytesIO(audio_data)
            pygame.mixer.music.load(audio_io, "mp3")
            pygame.mixer.music.play()
            
            # Wait for playback to complete
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.1)
        
        except Exception as e:
            logger.error(f"Audio playback error: {e}")
        
        finally:
            self.is_playing = False

    async def stop(self):
        """Stop current playback."""
        try:
            import pygame
            pygame.mixer.music.stop()
        except:
            pass
        
        self.is_playing = False
        
        if self._play_task:
            self._play_task.cancel()
            try:
                await self._play_task
            except asyncio.CancelledError:
                pass
