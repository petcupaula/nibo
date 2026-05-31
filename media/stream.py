"""
WebSocket client for Interhuman AI Stream API.
Streams video/audio and receives social signals in real-time.
"""
import asyncio
import base64
import io
import json
import logging
import time
from typing import Callable, Optional

import numpy as np

import config

logger = logging.getLogger("nibo.media.stream")


class InterhumanStreamClient:
    """
    WebSocket client for Interhuman AI's stream/analyze API.
    
    Sends video segments (binary) and receives:
    - engagement_state: engaged/disengaged/neutral
    - signals: hesitation, agreement, confusion, etc.
    - conversation_quality: CQI metrics
    """

    def __init__(self, api_key: str, on_signals: Optional[Callable] = None):
        self.api_key = api_key
        self.ws_url = config.INTERHUMAN_WS_URL
        self.on_signals = on_signals
        self.ws = None
        self.running = False
        self.connected = False
        
        # Video segment recording
        self._segment_frames: list = []
        self._segment_start_time = 0
        self._segment_duration = 3.0  # Send 3-second segments per docs
        self._temp_segment_path = "/tmp/nibo_segment.mp4"

    async def connect(self):
        """Connect to the Interhuman stream API."""
        try:
            import websockets
            
            # For Python, use Authorization header (not subprotocol)
            # Per docs: https://docs.interhuman.ai/getting-started/stream-analyze-quickstart
            headers = {"Authorization": f"Bearer {self.api_key}"}
            
            logger.debug(f"Connecting to {self.ws_url}")
            
            self.ws = await websockets.connect(
                self.ws_url,
                additional_headers=headers,
                max_size=None,  # Allow large messages
                ping_interval=30,
                ping_timeout=10,
            )
            
            # Send session config as first message (text frame)
            session_config = {
                "include": [
                    "conversation_quality_overall",
                    "conversation_quality_timeline",
                ]
            }
            await self.ws.send(json.dumps(session_config))
            logger.debug(f"Sent session config: {session_config}")
            
            self.connected = True
            self.running = True
            logger.info("Connected to Interhuman API")
            
            # Start receiving messages
            asyncio.create_task(self._receive_loop())
            
        except ImportError:
            logger.error("websockets not installed. Run: pip install websockets")
            raise
        except Exception as e:
            logger.error(f"Failed to connect to Interhuman API: {e}")
            raise

    async def _receive_loop(self):
        """Receive and process messages from the API."""
        try:
            async for message in self.ws:
                try:
                    data = json.loads(message)
                    await self._handle_message(data)
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON from API: {message[:100]}")
        except Exception as e:
            if self.running:
                logger.error(f"WebSocket receive error: {e}")
            self.connected = False

    async def _handle_message(self, data: dict):
        """Handle a message from the API."""
        msg_type = data.get("type", "")
        logger.debug(f"Received message type: {msg_type}")
        
        if msg_type == "signal.detected":
            signals = data.get("data", {}).get("signals", [])
            logger.info(f"Signals detected: {signals}")
            if signals and self.on_signals:
                parsed = self._parse_signals(signals)
                logger.info(f"Parsed signals: {parsed}")
                self.on_signals(parsed)
                
        elif msg_type == "engagement.updated":
            engagement = data.get("data", {})
            logger.info(f"Engagement updated: {engagement}")
            if engagement and self.on_signals:
                parsed = self._parse_engagement(engagement)
                logger.info(f"Parsed engagement: {parsed}")
                self.on_signals(parsed)
                
        elif msg_type == "conversation_quality.updated":
            cqi = data.get("data", {})
            logger.debug(f"CQI updated: {cqi}")
            if cqi and self.on_signals:
                self.on_signals(self._parse_cqi(cqi))
                
        elif msg_type == "error":
            error = data.get("data", {})
            logger.error(f"API error: {error}")

    def _parse_signals(self, signals: list) -> dict:
        """Parse signal detections into state engine format."""
        result = {}
        
        # Known signal types from Interhuman API
        known_signals = {
            "agreement", "confidence", "confusion", "disagreement",
            "frustration", "hesitation", "interest", "skepticism",
            "stress", "uncertainty"
        }
        
        for signal in signals:
            signal_type = signal.get("type", "")
            probability = signal.get("probability", "medium")
            
            if signal_type in known_signals:
                result[signal_type] = probability  # Keep as low/medium/high
                
                # Log with rationale for debugging
                rationale = signal.get("rationale", "")
                logger.debug(f"Signal: {signal_type}={probability} - {rationale[:50]}")
        
        return result

    def _parse_engagement(self, engagement: dict) -> dict:
        """Parse engagement state."""
        state = engagement.get("state", "neutral")
        return {"engagement": state}  # Keep as engaged/disengaged/neutral

    def _parse_cqi(self, cqi: dict) -> dict:
        """Parse conversation quality metrics."""
        overall = cqi.get("overall", {})
        values = overall.get("values", {})
        
        # These can be used as modifiers in the state engine
        return {
            "cqi_quality_index": values.get("quality_index", 50),
            "cqi_clarity": values.get("clarity", 50),
            "cqi_authority": values.get("authority", 50),
            "cqi_energy": values.get("energy", 50),
            "cqi_rapport": values.get("rapport", 50),
            "cqi_learning": values.get("learning", 50),
        }

    async def send_frame(self, frame: np.ndarray):
        """
        Accumulate frames and send as video segment when enough time has passed.
        Per docs: send binary video segments (MP4), not individual frames.
        """
        if not self.connected or not self.ws:
            return
        
        now = time.time()
        
        # Initialize segment start time
        if self._segment_start_time == 0:
            self._segment_start_time = now
        
        # Accumulate frames
        self._segment_frames.append(frame.copy())
        
        # Check if segment duration reached
        if now - self._segment_start_time >= self._segment_duration:
            await self._send_segment()

    async def _send_segment(self):
        """Encode accumulated frames as MP4 and send as binary."""
        if not self._segment_frames or not self.ws:
            self._segment_frames = []
            self._segment_start_time = time.time()
            return
        
        # Ensure we have at least 3 seconds worth of frames (minimum API requirement)
        # At 30fps, that's ~90 frames; at 15fps, ~45 frames
        min_frames = 45  # Conservative minimum
        if len(self._segment_frames) < min_frames:
            logger.debug(f"Not enough frames for segment ({len(self._segment_frames)} < {min_frames}), skipping")
            self._segment_frames = []
            self._segment_start_time = time.time()
            return
        
        try:
            import cv2
            
            # Get frame dimensions from first frame
            height, width = self._segment_frames[0].shape[:2]
            fps = len(self._segment_frames) / self._segment_duration
            fps = max(10, min(30, fps))  # Clamp to reasonable range
            
            # Write frames to MP4 file
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self._temp_segment_path, fourcc, fps, (width, height))
            
            for frame in self._segment_frames:
                writer.write(frame)
            writer.release()
            
            # Read and send as binary
            with open(self._temp_segment_path, 'rb') as f:
                segment_data = f.read()
            
            if len(segment_data) > 0:
                await self.ws.send(segment_data)
                logger.debug(f"Sent video segment: {len(segment_data)} bytes, {len(self._segment_frames)} frames, ~{len(self._segment_frames)/fps:.1f}s")
        
        except Exception as e:
            logger.warning(f"Failed to send video segment: {e}")
        
        finally:
            # Reset for next segment
            self._segment_frames = []
            self._segment_start_time = time.time()

    async def disconnect(self):
        """Disconnect from the API."""
        self.running = False
        self.connected = False
        if self.ws:
            await self.ws.close()
        logger.info("Disconnected from Interhuman API")


class MockInterhumanClient:
    """
    Mock client for testing without API connection.
    Generates random signals for development.
    """

    def __init__(self, on_signals: Optional[Callable] = None):
        self.on_signals = on_signals
        self.running = False
        self._task = None

    async def connect(self):
        """Start generating mock signals."""
        self.running = True
        self._task = asyncio.create_task(self._generate_signals())
        logger.info("Mock Interhuman client started")

    async def _generate_signals(self):
        """Generate random signals periodically."""
        import random
        
        levels = ["low", "medium", "high"]
        engagement_states = ["engaged", "neutral", "disengaged"]
        
        while self.running:
            await asyncio.sleep(2.0)  # Generate signals every 2 seconds
            
            if self.on_signals:
                # Generate some random signals using string values
                signals = {
                    "engagement": random.choice(["engaged", "engaged", "neutral"]),  # Bias toward engaged
                    "interest": random.choice(levels),
                    "stress": random.choice(["low", "low", "medium"]),  # Bias toward low
                    "hesitation": random.choice(["low", "low", "medium"]),
                    "confusion": random.choice(["low", "low", "medium"]),
                    "confidence": random.choice(["medium", "medium", "high"]),
                }
                self.on_signals(signals)

    async def send_frame(self, frame: np.ndarray):
        """Mock: do nothing with frames."""
        pass

    async def disconnect(self):
        """Stop mock client."""
        self.running = False
        if self._task:
            self._task.cancel()
        logger.info("Mock Interhuman client stopped")
