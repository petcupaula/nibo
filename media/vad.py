"""
Voice Activity Detection using Silero VAD.
Provides accurate speech detection for interruption handling.
"""
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("nibo.media.vad")

# Global model instance (loaded once)
_vad_model = None
_vad_iterator = None


def load_vad_model():
    """Load the Silero VAD model (lazy loading)."""
    global _vad_model, _vad_iterator
    
    if _vad_model is not None:
        return _vad_model
    
    try:
        import torch
        torch.set_num_threads(1)  # Optimize for single-threaded inference
        
        # Try pip package first, fall back to torch.hub
        try:
            from silero_vad import load_silero_vad, VADIterator
            _vad_model = load_silero_vad(onnx=False)
            _vad_iterator = VADIterator(
                _vad_model,
                sampling_rate=16000,
                threshold=0.5,
                min_silence_duration_ms=100,
                speech_pad_ms=30,
            )
            logger.info("Silero VAD loaded (pip package)")
        except ImportError:
            # Fall back to torch.hub
            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False
            )
            _vad_model = model
            VADIterator = utils[3]  # VADIterator is the 4th utility
            _vad_iterator = VADIterator(
                _vad_model,
                sampling_rate=16000,
                threshold=0.5,
                min_silence_duration_ms=100,
                speech_pad_ms=30,
            )
            logger.info("Silero VAD loaded (torch.hub)")
        
        return _vad_model
    
    except Exception as e:
        logger.warning(f"Failed to load Silero VAD: {e}")
        logger.warning("Falling back to energy-based VAD")
        return None


class SileroVAD:
    """
    Voice Activity Detector using Silero VAD model.
    
    Provides:
    - is_speech(): Check if audio chunk contains speech
    - get_speech_probability(): Get probability of speech in chunk
    """
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.model = load_vad_model()
        self._chunk_size = 512  # Required for 16kHz
        self._buffer = np.array([], dtype=np.float32)
        
        # For stateful streaming
        self._is_speaking = False
        self._speech_start_samples = 0
        
    def reset(self):
        """Reset VAD state for new audio stream."""
        global _vad_iterator
        if _vad_iterator is not None:
            _vad_iterator.reset_states()
        self._buffer = np.array([], dtype=np.float32)
        self._is_speaking = False
    
    def process_chunk(self, audio_data: bytes) -> dict:
        """
        Process an audio chunk and return VAD result.
        
        Args:
            audio_data: PCM 16-bit audio bytes
            
        Returns:
            dict with:
                - is_speech: bool
                - probability: float (0-1)
                - event: 'start', 'end', or None
        """
        # Convert bytes to float32 numpy array
        audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0
        
        # Add to buffer
        self._buffer = np.concatenate([self._buffer, audio_float])
        
        result = {
            'is_speech': False,
            'probability': 0.0,
            'event': None
        }
        
        # Process complete chunks
        while len(self._buffer) >= self._chunk_size:
            chunk = self._buffer[:self._chunk_size]
            self._buffer = self._buffer[self._chunk_size:]
            
            chunk_result = self._process_single_chunk(chunk)
            
            # Update result with latest chunk
            result['probability'] = max(result['probability'], chunk_result['probability'])
            result['is_speech'] = result['is_speech'] or chunk_result['is_speech']
            if chunk_result['event']:
                result['event'] = chunk_result['event']
        
        return result
    
    def _process_single_chunk(self, chunk: np.ndarray) -> dict:
        """Process a single 512-sample chunk."""
        result = {
            'is_speech': False,
            'probability': 0.0,
            'event': None
        }
        
        if self.model is None:
            # Fallback to energy-based detection
            energy = np.sqrt(np.mean(chunk ** 2))
            result['probability'] = min(1.0, energy * 10)  # Scale energy to 0-1
            result['is_speech'] = energy > 0.01
            return result
        
        try:
            import torch
            
            # Convert to tensor
            audio_tensor = torch.from_numpy(chunk)
            
            # Get speech probability
            prob = self.model(audio_tensor, self.sample_rate).item()
            result['probability'] = prob
            result['is_speech'] = prob > 0.5
            
            # Detect speech start/end events
            if result['is_speech'] and not self._is_speaking:
                self._is_speaking = True
                result['event'] = 'start'
                logger.debug(f"VAD: Speech started (prob={prob:.2f})")
            elif not result['is_speech'] and self._is_speaking:
                self._is_speaking = False
                result['event'] = 'end'
                logger.debug(f"VAD: Speech ended (prob={prob:.2f})")
                
        except Exception as e:
            logger.warning(f"VAD processing error: {e}")
            # Fallback to energy
            energy = np.sqrt(np.mean(chunk ** 2))
            result['probability'] = min(1.0, energy * 10)
            result['is_speech'] = energy > 0.01
        
        return result
    
    def is_speech(self, audio_data: bytes) -> bool:
        """Simple check if audio contains speech."""
        result = self.process_chunk(audio_data)
        return result['is_speech']
    
    def get_speech_probability(self, audio_data: bytes) -> float:
        """Get probability that audio contains speech (0-1)."""
        result = self.process_chunk(audio_data)
        return result['probability']


class InterruptionDetector:
    """
    Detects user interruptions during TTS playback.
    
    Uses Silero VAD with higher threshold during playback
    to distinguish user speech from TTS echo.
    """
    
    def __init__(self):
        self.vad = SileroVAD()
        
        # Thresholds
        self.normal_threshold = 0.5      # Normal speech detection
        self.interrupt_threshold = 0.7   # Higher threshold during TTS (user must speak clearly)
        
        # State
        self.is_tts_playing = False
        self.consecutive_speech_chunks = 0
        self.min_chunks_for_interrupt = 3  # Need 3 consecutive speech chunks (~96ms)
        
    def set_tts_playing(self, playing: bool):
        """Set whether TTS is currently playing."""
        self.is_tts_playing = playing
        if not playing:
            self.consecutive_speech_chunks = 0
            self.vad.reset()
    
    def process_audio(self, audio_data: bytes) -> dict:
        """
        Process audio and detect interruptions.
        
        Returns:
            dict with:
                - is_speech: bool
                - is_interruption: bool (True if user is interrupting TTS)
                - probability: float
        """
        result = self.vad.process_chunk(audio_data)
        
        threshold = self.interrupt_threshold if self.is_tts_playing else self.normal_threshold
        is_speech = result['probability'] > threshold
        
        # Track consecutive speech chunks for interruption detection
        if self.is_tts_playing:
            if is_speech:
                self.consecutive_speech_chunks += 1
            else:
                self.consecutive_speech_chunks = 0
        
        is_interruption = (
            self.is_tts_playing and 
            self.consecutive_speech_chunks >= self.min_chunks_for_interrupt
        )
        
        if is_interruption:
            logger.info(f"Interruption detected! (prob={result['probability']:.2f}, chunks={self.consecutive_speech_chunks})")
        
        return {
            'is_speech': is_speech,
            'is_interruption': is_interruption,
            'probability': result['probability'],
        }
