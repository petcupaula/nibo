"""
ElevenLabs Speech-to-Text with audio event detection.
Uses Scribe v2 for transcription with tag_audio_events enabled.
"""
import asyncio
import base64
import json
import logging
from typing import Callable, Optional

import httpx

import config

logger = logging.getLogger("nibo.conversation.stt")


class ElevenLabsSTT:
    """
    ElevenLabs Scribe v2 Speech-to-Text client.
    
    Detects:
    - Speech transcription with word-level timestamps
    - Audio events: [laughter], [sigh], [crying], [applause], etc.
    """

    def __init__(self, api_key: str, on_transcript: Optional[Callable] = None,
                 on_audio_event: Optional[Callable] = None):
        self.api_key = api_key
        self.on_transcript = on_transcript
        self.on_audio_event = on_audio_event
        self.base_url = "https://api.elevenlabs.io/v1"
        self.client = httpx.AsyncClient(timeout=30.0)
        
        # Buffer for accumulating audio
        self.audio_buffer = bytearray()
        self.buffer_duration = 0.0  # seconds
        self.min_buffer_duration = 2.0  # Process every 2 seconds

    async def process_audio(self, audio_data: bytes, sample_rate: int = 16000):
        """
        Add audio to buffer and process when enough is accumulated.
        audio_data should be PCM 16-bit signed little-endian.
        """
        self.audio_buffer.extend(audio_data)
        
        # Calculate duration (16-bit = 2 bytes per sample)
        samples = len(audio_data) // 2
        self.buffer_duration += samples / sample_rate
        
        # Process when we have enough audio
        if self.buffer_duration >= self.min_buffer_duration:
            await self._transcribe_buffer(sample_rate)

    async def _transcribe_buffer(self, sample_rate: int):
        """Transcribe the accumulated audio buffer."""
        if not self.audio_buffer:
            return
        
        try:
            # Convert buffer to WAV format for API
            wav_data = self._create_wav(bytes(self.audio_buffer), sample_rate)
            
            # Call ElevenLabs API
            response = await self.client.post(
                f"{self.base_url}/speech-to-text",
                headers={
                    "xi-api-key": self.api_key,
                },
                files={
                    "file": ("audio.wav", wav_data, "audio/wav"),
                },
                data={
                    "model_id": "scribe_v2",
                    "tag_audio_events": "true",
                    "language_code": "en",
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                self._process_result(result)
            else:
                logger.warning(f"STT API error: {response.status_code} - {response.text[:200]}")
        
        except Exception as e:
            logger.error(f"STT error: {e}")
        
        finally:
            # Clear buffer
            self.audio_buffer = bytearray()
            self.buffer_duration = 0.0

    def _create_wav(self, pcm_data: bytes, sample_rate: int) -> bytes:
        """Create a WAV file from PCM data."""
        import struct
        
        # WAV header
        channels = 1
        bits_per_sample = 16
        byte_rate = sample_rate * channels * bits_per_sample // 8
        block_align = channels * bits_per_sample // 8
        data_size = len(pcm_data)
        
        header = struct.pack(
            '<4sI4s4sIHHIIHH4sI',
            b'RIFF',
            36 + data_size,
            b'WAVE',
            b'fmt ',
            16,  # Subchunk1Size
            1,   # AudioFormat (PCM)
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b'data',
            data_size
        )
        
        return header + pcm_data

    def _process_result(self, result: dict):
        """Process transcription result."""
        words = result.get("words", [])
        
        transcript_parts = []
        
        for word_info in words:
            word_type = word_info.get("type", "word")
            text = word_info.get("text", "")
            
            if word_type == "audio_event":
                # Handle audio event
                event_name = text.strip("[]")
                logger.info(f"Audio event detected: {event_name}")
                
                if self.on_audio_event:
                    self.on_audio_event(event_name)
            
            elif word_type == "word":
                transcript_parts.append(text)
            
            elif word_type == "spacing":
                transcript_parts.append(text)
        
        # Combine into transcript
        transcript = "".join(transcript_parts).strip()
        
        if transcript and self.on_transcript:
            logger.debug(f"Transcript: {transcript}")
            self.on_transcript(transcript)

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def transcribe(self, audio_data, sample_rate: int = None) -> tuple[str, list]:
        """
        Transcribe audio data directly and return (transcript, audio_events).
        audio_data can be numpy array or bytes (PCM 16-bit).
        """
        import numpy as np
        
        if sample_rate is None:
            sample_rate = config.AUDIO_SAMPLE_RATE
        
        # Convert numpy array to bytes if needed
        if isinstance(audio_data, np.ndarray):
            # Ensure int16 format
            if audio_data.dtype != np.int16:
                audio_data = (audio_data * 32767).astype(np.int16)
            pcm_data = audio_data.tobytes()
        else:
            pcm_data = audio_data
        
        try:
            # Convert to WAV format for API
            wav_data = self._create_wav(pcm_data, sample_rate)
            
            # Call ElevenLabs API
            response = await self.client.post(
                f"{self.base_url}/speech-to-text",
                headers={
                    "xi-api-key": self.api_key,
                },
                files={
                    "file": ("audio.wav", wav_data, "audio/wav"),
                },
                data={
                    "model_id": "scribe_v2",
                    "tag_audio_events": "true",
                    "language_code": "en",
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                return self._parse_result(result)
            else:
                logger.warning(f"STT API error: {response.status_code} - {response.text[:200]}")
                return "", []
        
        except Exception as e:
            logger.error(f"STT error: {e}")
            return "", []

    def _parse_result(self, result: dict) -> tuple[str, list]:
        """Parse transcription result into (transcript, audio_events with timestamps)."""
        words = result.get("words", [])
        
        transcript_parts = []
        audio_events = []  # List of (timestamp, event_name)
        
        for word_info in words:
            word_type = word_info.get("type", "word")
            text = word_info.get("text", "")
            start_time = word_info.get("start", 0)  # Timestamp in seconds
            
            if word_type == "audio_event":
                event_name = text.strip("[]")
                audio_events.append((start_time, event_name))
                logger.info(f"Audio event detected: {event_name} at {start_time:.1f}s")
            
            elif word_type == "word":
                transcript_parts.append(text)
            
            elif word_type == "spacing":
                transcript_parts.append(text)
        
        transcript = "".join(transcript_parts).strip()
        
        if audio_events:
            logger.info(f"Audio events in this segment: {audio_events}")
        
        return transcript, audio_events


# Audio event to signal mapping
AUDIO_EVENT_SIGNALS = {
    "laughter": {"interest": 70, "engagement": 80},
    "nervous laugh": {"stress": 50, "hesitation": 60},
    "sigh": {"stress": 40, "engagement": 30},
    "crying": {"stress": 90},
    "applause": {"engagement": 90, "agreement": 80},
    "cough": {},  # Just note it, don't change signals
    "sniff": {"stress": 30},
}


def get_signals_for_audio_event(event_name: str) -> dict:
    """Get signal updates for an audio event."""
    # Normalize event name
    event_lower = event_name.lower()
    
    for key, signals in AUDIO_EVENT_SIGNALS.items():
        if key in event_lower:
            return signals
    
    return {}
