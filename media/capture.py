"""
Video and audio capture from USB camera.
"""
import asyncio
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger("nibo.media")


class VideoCapture:
    """Captures video frames from USB camera."""

    def __init__(self, device: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.running = False
        self.frame_queue: queue.Queue = queue.Queue(maxsize=5)
        self.thread: Optional[threading.Thread] = None

    def start(self):
        """Start video capture in background thread."""
        try:
            import cv2
            self.cap = cv2.VideoCapture(self.device)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open camera device {self.device}")
            
            self.running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            
            logger.info(f"Video capture started: {self.width}x{self.height}@{self.fps}fps")
        except ImportError:
            logger.error("OpenCV not installed. Run: pip install opencv-python-headless")
            raise

    def _capture_loop(self):
        """Background thread for capturing frames."""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Drop old frames if queue is full
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)
            else:
                time.sleep(0.01)

    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest frame (non-blocking)."""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        """Stop video capture."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        logger.info("Video capture stopped")


class AudioCapture:
    """Captures audio from USB microphone."""

    def __init__(self, device: Optional[int] = None, sample_rate: int = 16000, 
                 channels: int = 1, chunk_duration: float = 0.5):
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.running = False
        self.audio_queue: queue.Queue = queue.Queue(maxsize=10)
        self.stream = None

    def start(self):
        """Start audio capture."""
        try:
            import sounddevice as sd
            
            # Find the DELTACO device if no device specified
            if self.device is None:
                devices = sd.query_devices()
                for i, d in enumerate(devices):
                    if d['max_input_channels'] > 0:
                        if 'DELTACO' in d['name']:
                            self.device = i
                            break
                        elif self.device is None:
                            self.device = i  # Fallback to first input device
            
            if self.device is None:
                raise RuntimeError("No audio input device found")
            
            self.running = True
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    logger.warning(f"Audio status: {status}")
                if self.running:
                    # Convert to bytes for streaming
                    audio_data = (indata * 32767).astype(np.int16).tobytes()
                    if not self.audio_queue.full():
                        self.audio_queue.put(audio_data)
            
            self.stream = sd.InputStream(
                device=self.device,
                channels=self.channels,
                samplerate=self.sample_rate,
                blocksize=self.chunk_samples,
                callback=audio_callback,
                dtype=np.float32
            )
            self.stream.start()
            
            device_info = sd.query_devices(self.device)
            logger.info(f"Audio capture started: {device_info['name']} @ {self.sample_rate}Hz")
            
        except ImportError:
            logger.error("sounddevice not installed. Run: pip install sounddevice")
            raise

    def get_audio_chunk(self) -> Optional[bytes]:
        """Get the latest audio chunk (non-blocking)."""
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        """Stop audio capture."""
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        logger.info("Audio capture stopped")


class MediaCapture:
    """Combined video and audio capture."""

    def __init__(self, video_device: int = 0, audio_device: Optional[int] = None):
        self.video = VideoCapture(device=video_device)
        self.audio = AudioCapture(device=audio_device)

    def start(self):
        """Start both video and audio capture."""
        self.video.start()
        self.audio.start()

    def stop(self):
        """Stop both captures."""
        self.video.stop()
        self.audio.stop()

    def get_frame(self) -> Optional[np.ndarray]:
        """Get latest video frame."""
        return self.video.get_frame()

    def get_audio_chunk(self) -> Optional[bytes]:
        """Get latest audio chunk."""
        return self.audio.get_audio_chunk()
