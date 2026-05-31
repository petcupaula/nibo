#!/usr/bin/env python3
"""
Test hardware components on the Raspberry Pi.
Run this to verify camera, microphone, display, and speaker work.
"""
import sys
import time


def test_camera():
    """Test USB camera capture."""
    print("\n=== Testing Camera ===")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Failed to open camera")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            print(f"✅ Camera working: {frame.shape[1]}x{frame.shape[0]}")
            return True
        else:
            print("❌ Failed to capture frame")
            return False
    except Exception as e:
        print(f"❌ Camera error: {e}")
        return False


def test_microphone():
    """Test USB microphone."""
    print("\n=== Testing Microphone ===")
    try:
        import sounddevice as sd
        import numpy as np
        
        # List devices
        devices = sd.query_devices()
        print(f"Audio devices found: {len(devices)}")
        
        # Find input device
        input_device = None
        for i, d in enumerate(devices):
            if d['max_input_channels'] > 0:
                print(f"  Input {i}: {d['name']}")
                if 'DELTACO' in d['name'] or input_device is None:
                    input_device = i
        
        if input_device is None:
            print("❌ No input device found")
            return False
        
        # Record 1 second
        print(f"Recording from device {input_device}...")
        recording = sd.rec(int(16000 * 1), samplerate=16000, channels=1, device=input_device)
        sd.wait()
        
        # Check if we got audio
        max_amplitude = np.max(np.abs(recording))
        print(f"✅ Microphone working: max amplitude = {max_amplitude:.4f}")
        return True
    except Exception as e:
        print(f"❌ Microphone error: {e}")
        return False


def test_display():
    """Test Pygame display."""
    print("\n=== Testing Display ===")
    try:
        import pygame
        pygame.init()
        
        # Create a small window
        screen = pygame.display.set_mode((400, 300))
        pygame.display.set_caption("Nibo Display Test")
        
        # Draw something
        screen.fill((30, 30, 50))
        pygame.draw.circle(screen, (100, 150, 200), (200, 150), 80)
        pygame.draw.circle(screen, (20, 20, 20), (200, 150), 30)
        pygame.display.flip()
        
        print("✅ Display working - showing test pattern for 3 seconds")
        time.sleep(3)
        
        pygame.quit()
        return True
    except Exception as e:
        print(f"❌ Display error: {e}")
        return False


def test_speaker():
    """Test speaker output."""
    print("\n=== Testing Speaker ===")
    try:
        import numpy as np
        import sounddevice as sd
        
        # Generate a short beep
        duration = 0.5
        frequency = 440
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        tone = np.sin(2 * np.pi * frequency * t) * 0.3
        
        print("Playing test tone...")
        sd.play(tone, sample_rate)
        sd.wait()
        
        print("✅ Speaker test complete (did you hear a beep?)")
        return True
    except Exception as e:
        print(f"❌ Speaker error: {e}")
        return False


def test_touch():
    """Test touch input via Pygame."""
    print("\n=== Testing Touch/Mouse ===")
    try:
        import pygame
        pygame.init()
        
        screen = pygame.display.set_mode((400, 300))
        pygame.display.set_caption("Touch Test - Click anywhere (5 sec timeout)")
        
        font = pygame.font.Font(None, 36)
        screen.fill((30, 30, 50))
        text = font.render("Touch/Click anywhere", True, (255, 255, 255))
        screen.blit(text, (80, 130))
        pygame.display.flip()
        
        start_time = time.time()
        touched = False
        
        while time.time() - start_time < 5:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    break
                if event.type in (pygame.MOUSEBUTTONDOWN, pygame.FINGERDOWN):
                    pos = event.pos if hasattr(event, 'pos') else (event.x * 400, event.y * 300)
                    print(f"✅ Touch detected at {pos}")
                    touched = True
                    break
            if touched:
                break
            time.sleep(0.1)
        
        pygame.quit()
        
        if not touched:
            print("⚠️ No touch detected (timeout)")
        return touched
    except Exception as e:
        print(f"❌ Touch error: {e}")
        return False


def main():
    print("=" * 50)
    print("Nibo Hardware Test")
    print("=" * 50)
    
    results = {
        "Camera": test_camera(),
        "Microphone": test_microphone(),
        "Display": test_display(),
        "Speaker": test_speaker(),
        "Touch": test_touch(),
    }
    
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    
    all_passed = True
    for component, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"{status} {component}")
        if not passed:
            all_passed = False
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
