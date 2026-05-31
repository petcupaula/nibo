"""
Sound effects for Nibo - purring, snoring, etc.
Uses pygame mixer for playback.
"""
import asyncio
import logging
import math
import numpy as np
import pygame
import io
import wave

logger = logging.getLogger("nibo.sounds")


class SoundGenerator:
    """Generates and plays ambient sounds for Nibo."""
    
    def __init__(self):
        self._purr_playing = False
        self._snore_playing = False
        self._purr_channel = None
        self._snore_channel = None
        
        # Pre-generate sounds
        self._purr_sound = self._generate_purr()
        self._snore_sound = self._generate_snore()
        
        logger.info("Sound generator initialized")
    
    def _generate_purr(self) -> pygame.mixer.Sound:
        """Generate a cat-like purring sound."""
        sample_rate = 22050
        duration = 2.0  # 2 second loop
        samples = int(sample_rate * duration)
        
        t = np.linspace(0, duration, samples, dtype=np.float32)
        
        # Low frequency rumble (25-30 Hz) with amplitude modulation
        base_freq = 27
        purr = np.sin(2 * np.pi * base_freq * t)
        
        # Add harmonics
        purr += 0.5 * np.sin(2 * np.pi * base_freq * 2 * t)
        purr += 0.25 * np.sin(2 * np.pi * base_freq * 3 * t)
        
        # Amplitude modulation (the "rumble" effect)
        mod_freq = 4  # 4 Hz modulation
        modulation = 0.5 + 0.5 * np.sin(2 * np.pi * mod_freq * t)
        purr *= modulation
        
        # Normalize and convert to int16
        purr = purr / np.max(np.abs(purr)) * 0.3  # Keep it quiet
        purr_int = (purr * 32767).astype(np.int16)
        
        # Create pygame sound
        return self._array_to_sound(purr_int, sample_rate)
    
    def _generate_snore(self) -> pygame.mixer.Sound:
        """Generate a gentle snoring sound."""
        sample_rate = 22050
        duration = 3.0  # 3 second cycle
        samples = int(sample_rate * duration)
        
        t = np.linspace(0, duration, samples, dtype=np.float32)
        
        # Snore is inhale (rising) then exhale (falling)
        # Create envelope: rise for 1s, fall for 1.5s, pause for 0.5s
        envelope = np.zeros(samples)
        inhale_end = int(samples * 0.33)
        exhale_end = int(samples * 0.83)
        
        # Inhale envelope (rise)
        envelope[:inhale_end] = np.linspace(0, 1, inhale_end)
        # Exhale envelope (fall)
        envelope[inhale_end:exhale_end] = np.linspace(1, 0, exhale_end - inhale_end)
        # Pause (silence)
        envelope[exhale_end:] = 0
        
        # Base frequency varies (lower on exhale)
        freq = 80 + 40 * envelope  # 80-120 Hz
        
        # Generate the snore sound
        phase = np.cumsum(2 * np.pi * freq / sample_rate)
        snore = np.sin(phase)
        
        # Add some noise for breathiness
        noise = np.random.randn(samples) * 0.2
        snore = snore * 0.7 + noise * 0.3
        
        # Apply envelope
        snore *= envelope
        
        # Add a slight "flutter" for realism
        flutter = 1 + 0.1 * np.sin(2 * np.pi * 15 * t)
        snore *= flutter
        
        # Normalize and convert
        snore = snore / np.max(np.abs(snore) + 0.001) * 0.25
        snore_int = (snore * 32767).astype(np.int16)
        
        return self._array_to_sound(snore_int, sample_rate)
    
    def _array_to_sound(self, audio_array: np.ndarray, sample_rate: int) -> pygame.mixer.Sound:
        """Convert numpy array to pygame Sound."""
        # Create WAV in memory
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)  # 16-bit
            wav.setframerate(sample_rate)
            wav.writeframes(audio_array.tobytes())
        
        buffer.seek(0)
        return pygame.mixer.Sound(buffer)
    
    def start_purring(self):
        """Start playing purring sound (loops)."""
        if self._purr_playing:
            return
        
        self._purr_channel = self._purr_sound.play(loops=-1)  # Loop forever
        self._purr_playing = True
        logger.debug("Started purring")
    
    def stop_purring(self):
        """Stop purring sound."""
        if not self._purr_playing:
            return
        
        if self._purr_channel:
            self._purr_channel.fadeout(500)  # Fade out over 500ms
        self._purr_playing = False
        logger.debug("Stopped purring")
    
    def start_snoring(self):
        """Start playing snoring sound (loops)."""
        if self._snore_playing:
            return
        
        self._snore_channel = self._snore_sound.play(loops=-1)
        self._snore_playing = True
        logger.debug("Started snoring")
    
    def stop_snoring(self):
        """Stop snoring sound."""
        if not self._snore_playing:
            return
        
        if self._snore_channel:
            self._snore_channel.fadeout(500)
        self._snore_playing = False
        logger.debug("Stopped snoring")
    
    def stop_all(self):
        """Stop all sounds."""
        self.stop_purring()
        self.stop_snoring()
    
    @property
    def is_purring(self) -> bool:
        return self._purr_playing
    
    @property
    def is_snoring(self) -> bool:
        return self._snore_playing
