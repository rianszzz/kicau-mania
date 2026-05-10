"""
Pose-Triggered Video Player
============================
Real-time pose detection via webcam. Triggers .mp4 video playback
when a specific gesture is held for a configurable duration.

Usage:
    python pose_detector.py [--video path/to/video.mp4] [--threshold 0.15]

Runtime controls:
    Q / ESC  — Quit
    T        — Toggle detection on/off
    +  /  -  — Increase / decrease threshold sensitivity
    H        — Show/hide landmark overlay
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import threading
import subprocess
import sys
import os
from dataclasses import dataclass
from typing import Optional, List
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

@dataclass
class PoseConfig:
    """Defines one detectable pose and its associated video."""
    name: str
    video_path: str
    threshold: float = 0.15     # Normalized Euclidean distance
    hold_duration: float = 0.5  # Seconds pose must be sustained
    cooldown: float = 3.0       # Seconds before re-trigger is allowed
    enabled: bool = True


@dataclass
class AppConfig:
    frame_width: int = 640
    frame_height: int = 480
    fps_target: int = 30
    show_landmarks: bool = True
    cam_window: str = "Pose Detector - Press Q to quit"
    vid_window: str = "Video Player"


# ══════════════════════════════════════════════════════════════════════
# Pose definitions  ← Add new poses here
# ══════════════════════════════════════════════════════════════════════

def build_pose_list(video_path: str, threshold: float,
                    hold: float, cooldown: float) -> List[PoseConfig]:
    """
    Returns all configured poses.
    To add a new pose, append another PoseConfig entry.
    """
    return [
        PoseConfig(
            name="Kicau Mania",
            video_path="kicau-mania.mp4",  # Specific filename requested
            threshold=threshold,
            hold_duration=hold,
            cooldown=cooldown,
        ),
    ]


# ══════════════════════════════════════════════════════════════════════
# MediaPipe wrapper
# ══════════════════════════════════════════════════════════════════════

class PoseAnalyzer:
    """Runs Face Mesh + Hand tracking on each frame."""

    MOUTH_LANDMARKS = [13, 14, 78, 308]   # inner-lip indices

    def __init__(self):
        self.mp_face = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.draw = mp.solutions.drawing_utils

        self.face_mesh = self.mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.hands_detector = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._prev_hand_centers: List[np.ndarray] = []
        self._last_move_time: float = time.time()

    def process(self, rgb_frame: np.ndarray):
        face = self.face_mesh.process(rgb_frame)
        hands = self.hands_detector.process(rgb_frame)
        return face, hands

    def mouth_center(self, face_result, w: int, h: int) -> Optional[np.ndarray]:
        if not face_result.multi_face_landmarks:
            return None
        lms = face_result.multi_face_landmarks[0].landmark
        pts = np.array([[lms[i].x * w, lms[i].y * h]
                        for i in self.MOUTH_LANDMARKS])
        return pts.mean(axis=0)

    def hand_centers(self, hand_result, w: int, h: int) -> List[np.ndarray]:
        out = []
        if not hand_result.multi_hand_landmarks:
            self._prev_hand_centers = []
            return out
        for hand in hand_result.multi_hand_landmarks:
            pts = np.array([[lm.x * w, lm.y * h] for lm in hand.landmark])
            out.append(pts.mean(axis=0))
        return out

    def is_moving(self, current_centers: List[np.ndarray], diag: float) -> bool:
        """Checks if hands are moving significantly compared to last frame."""
        if not self._prev_hand_centers or not current_centers:
            self._prev_hand_centers = current_centers
            return False
        
        # Check movement of the first hand for simplicity
        move_dist = np.linalg.norm(current_centers[0] - self._prev_hand_centers[0])
        self._prev_hand_centers = current_centers
        
        # Threshold for 'moving' (normalized)
        return (move_dist / diag) > 0.005

    def draw_landmarks(self, frame: np.ndarray, face_result, hand_result):
        spec_pt = self.draw.DrawingSpec(color=(0, 200, 100), thickness=1, circle_radius=1)
        spec_cn = self.draw.DrawingSpec(color=(0, 140, 70), thickness=1)
        if face_result.multi_face_landmarks:
            for fl in face_result.multi_face_landmarks:
                self.draw.draw_landmarks(
                    frame, fl, self.mp_face.FACEMESH_CONTOURS, spec_pt, spec_cn)
        if hand_result.multi_hand_landmarks:
            h_pt = self.draw.DrawingSpec(color=(255, 100, 0), thickness=2, circle_radius=3)
            h_cn = self.draw.DrawingSpec(color=(200, 70, 0), thickness=2)
            for hl in hand_result.multi_hand_landmarks:
                self.draw.draw_landmarks(
                    frame, hl, self.mp_hands.HAND_CONNECTIONS, h_pt, h_cn)

    def close(self):
        self.face_mesh.close()
        self.hands_detector.close()


# ══════════════════════════════════════════════════════════════════════
# Per-pose state tracker
# ══════════════════════════════════════════════════════════════════════

class PoseTracker:
    def __init__(self, config: PoseConfig):
        self.config = config
        self._hold_start: Optional[float] = None
        self._last_trigger: float = 0.0

    @property
    def in_cooldown(self) -> bool:
        return (time.time() - self._last_trigger) < self.config.cooldown

    def cooldown_left(self) -> float:
        return max(0.0, self.config.cooldown - (time.time() - self._last_trigger))

    def hold_progress(self) -> float:
        if self._hold_start is None:
            return 0.0
        return min((time.time() - self._hold_start) / self.config.hold_duration, 1.0)

    def update(self, active: bool) -> bool:
        """Returns True exactly once when pose has been held long enough."""
        if not self.config.enabled or self.in_cooldown:
            self._hold_start = None
            return False
        now = time.time()
        if active:
            if self._hold_start is None:
                self._hold_start = now
            elif (now - self._hold_start) >= self.config.hold_duration:
                self._last_trigger = now
                self._hold_start = None
                return True
        else:
            self._hold_start = None
        return False


# ══════════════════════════════════════════════════════════════════════
# Background video player
# ══════════════════════════════════════════════════════════════════════

class VideoPlayer:
    def __init__(self, window_name: str):
        self.window_name = window_name
        self.playing = False
        self._process: Optional[subprocess.Popen] = None

    def play(self, video_path: str, x: int = 0, y: int = 0, height: int = 480):
        """Launches a separate process to play the video."""
        if not os.path.exists(video_path):
            print(f"[VideoPlayer] Error: File not found: {video_path}")
            return

        if self.playing and self._process and self._process.poll() is None:
            return
            
        self.playing = True
        # Launch ourselves with the --play-video flag, position, and target height
        cmd = [
            sys.executable, os.path.abspath(__file__), 
            "--play-video", video_path,
            "--x", str(x), "--y", str(y),
            "--height", str(height)
        ]
        self._process = subprocess.Popen(cmd)

    def stop(self):
        if self._process and self._process.poll() is None:
            self._process.terminate()

    def wait(self):
        if self._process:
            self._process.wait()

def play_standalone(video_path: str, x: int = 0, y: int = 0, target_h: int = 480):
    """Standalone video playback loop with resizing and positioning."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[VideoPlayer] Cannot open: {video_path}")
        return

    orig_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    orig_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if orig_h > 0:
        ratio = orig_w / orig_h
        new_w = int(target_h * ratio)
        new_h = target_h
    else:
        new_w, new_h = 640, 480

    window_name = f"Video Player: {Path(video_path).name}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = max(1, int(1000 / fps))
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.moveWindow(window_name, x, y)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize to match webcam height for perfect alignment
        frame = cv2.resize(frame, (new_w, new_h))
        
        cv2.putText(frame, Path(video_path).name, (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
        cv2.imshow(window_name, frame)
        if cv2.waitKey(delay) & 0xFF in (ord('q'), 27):
            break
            
    cap.release()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════
# HUD overlay
# ══════════════════════════════════════════════════════════════════════

def draw_hud(frame: np.ndarray, trackers: List[PoseTracker],
             distances: List[float], detection_on: bool, fps: float,
             show_lm: bool):
    h, w = frame.shape[:2]

    # Top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 38), (10, 10, 10), -1)
    cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"FPS {fps:.0f}", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1)

    label = "DETECT: ON" if detection_on else "DETECT: OFF"
    color = (0, 255, 100) if detection_on else (60, 60, 255)
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(frame, label, (w // 2 - tw // 2, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

    lm_hint = "H=Hide LM" if show_lm else "H=Show LM"
    cv2.putText(frame, f"Q=Quit  T=Toggle  +/-=Threshold  {lm_hint}",
                (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    # Per-pose cards
    for i, (tracker, dist) in enumerate(zip(trackers, distances)):
        cfg = tracker.config
        y = 55 + i * 72

        cv2.putText(frame, cfg.name, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)
        cv2.putText(frame, f"dist={dist:.3f}  thr={cfg.threshold:.3f}",
                    (8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1)

        bw = 220
        prog = tracker.hold_progress()
        fill = int(prog * bw)
        cv2.rectangle(frame, (8, y + 28), (8 + bw, y + 42), (50, 50, 50), -1)
        bcol = (0, 255, 90) if prog < 1.0 else (0, 200, 255)
        if fill > 0:
            cv2.rectangle(frame, (8, y + 28), (8 + fill, y + 42), bcol, -1)
        cv2.putText(frame, f"Hold {prog * 100:.0f}%",
                    (236, y + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

        if tracker.in_cooldown:
            cv2.putText(frame, f"Cooldown {tracker.cooldown_left():.1f}s",
                        (8, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 120, 255), 1)


# ══════════════════════════════════════════════════════════════════════
# Pose-specific detection functions
# ══════════════════════════════════════════════════════════════════════

def hand_to_mouth_distance(mouth: Optional[np.ndarray],
                            hands: List[np.ndarray],
                            diag: float) -> float:
    """Normalized distance from closest hand center to mouth center."""
    if mouth is None or not hands:
        return 1.0
    return min(np.linalg.norm(mouth - hc) for hc in hands) / diag


def both_hands_above_nose(face_result, hand_result, frame_h: int) -> bool:
    """True when two hands are both above the nose landmark."""
    if not face_result.multi_face_landmarks:
        return False
    if not hand_result.multi_hand_landmarks or \
       len(hand_result.multi_hand_landmarks) < 2:
        return False
    nose_y = face_result.multi_face_landmarks[0].landmark[1].y * frame_h
    return all(hl.landmark[0].y * frame_h < nose_y
               for hl in hand_result.multi_hand_landmarks)


# ══════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════

def run(poses: List[PoseConfig], app: AppConfig):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, app.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, app.frame_height)
    cap.set(cv2.CAP_PROP_FPS, app.fps_target)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your device connection.")

    analyzer = PoseAnalyzer()
    trackers = [PoseTracker(p) for p in poses]
    players = [VideoPlayer(f"{app.vid_window} [{p.name}]") for p in poses]

    diag = np.sqrt(app.frame_width ** 2 + app.frame_height ** 2)
    detection_on = True
    prev_t = time.time()
    fps_smooth = 30.0

    cv2.namedWindow(app.cam_window, cv2.WINDOW_NORMAL)
    cv2.moveWindow(app.cam_window, 100, 200) # Lower anchor for better desktop feel

    last_detected_time = 0.0
    release_delay = 0.0 # Zero delay requested

    print("\n" + "=" * 52)
    print("  Pose-Triggered Video Player")
    print("=" * 52)
    for p in poses:
        ok = "OK" if Path(p.video_path).exists() else "NOT FOUND"
        print(f"  [{ok}] {p.name}")
        print(f"        video={p.video_path}  thr={p.threshold}"
              f"  hold={p.hold_duration}s  cooldown={p.cooldown}s")
    print("=" * 52 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        now = time.time()
        fps_smooth = 0.9 * fps_smooth + 0.1 / max(now - prev_t, 1e-6)
        prev_t = now

        distances: List[float] = []

        if detection_on:
            face_res, hand_res = analyzer.process(rgb)

            if app.show_landmarks:
                analyzer.draw_landmarks(frame, face_res, hand_res)

            mouth = analyzer.mouth_center(face_res, app.frame_width, app.frame_height)
            hands = analyzer.hand_centers(hand_res, app.frame_width, app.frame_height)
            
            # Diagnostic states for terminal printing
            has_hands = len(hands)
            moving = analyzer.is_moving(hands, diag)
            near_face = hand_to_mouth_distance(mouth, hands, diag) < 0.25 # Generous near-face detection
            oh_pose = hand_to_mouth_distance(mouth, hands, diag) < trackers[0].config.threshold

            # Match reference image terminal output format
            print(f"{{'hands': {has_hands}, 'near_face': {1 if near_face else 0}, "
                  f"'moving': {moving}, 'oh!': {oh_pose}}}")

            if mouth is not None:
                cv2.circle(frame, tuple(mouth.astype(int)), 9, (0, 255, 255), -1)

            for i, (tracker, player) in enumerate(zip(trackers, players)):
                if tracker.config.name == "Kicau Mania":
                    dist = hand_to_mouth_distance(mouth, hands, diag)
                    # Direct boolean trigger for Zero-Delay "Maximum Results"
                    if oh_pose:
                        if not player.playing or (player._process and player._process.poll() is not None):
                            try:
                                rx, ry, rw, rh = cv2.getWindowImageRect(app.cam_window)
                                video_x, video_y = rx + rw, ry
                                target_h = rh
                            except:
                                video_x, video_y = 740, 200
                                target_h = 480
                            
                            print(f"[MAX] Triggered: {tracker.config.video_path}")
                            player.play(tracker.config.video_path, x=video_x, y=video_y, height=target_h)
                    else:
                        if player.playing:
                            print(f"[MAX] Released: Closing window")
                            player.stop()
                            player.playing = False
                else:
                    dist = 1.0
                
                distances.append(dist)
                # Note: tracker.update is bypassed for Kicau Mania as it's now state-driven
        else:
            distances = [1.0] * len(trackers)

        draw_hud(frame, trackers, distances, detection_on, fps_smooth, app.show_landmarks)
        cv2.imshow(app.cam_window, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            for p in players:
                p.stop()
            break
        elif key == ord('t'):
            detection_on = not detection_on
            print(f"[INFO] Detection {'ON' if detection_on else 'OFF'}")
        elif key in (ord('+'), ord('=')):
            for t in trackers:
                t.config.threshold = min(t.config.threshold + 0.01, 0.50)
            print(f"[INFO] Threshold -> {trackers[0].config.threshold:.3f}")
        elif key == ord('-'):
            for t in trackers:
                t.config.threshold = max(t.config.threshold - 0.01, 0.02)
            print(f"[INFO] Threshold -> {trackers[0].config.threshold:.3f}")
        elif key == ord('h'):
            app.show_landmarks = not app.show_landmarks

    cap.release()
    cv2.destroyAllWindows()
    analyzer.close()
    for p in players:
        p.wait()
    print("[INFO] Exited cleanly.")


# ══════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Pose-Triggered Video Player")
    p.add_argument("--video", default="trigger_video.mp4",
                   help="Path to .mp4 file triggered by hand-to-mouth pose")
    p.add_argument("--threshold", type=float, default=0.15,
                   help="Normalized distance threshold (lower = stricter). Default: 0.15")
    p.add_argument("--hold", type=float, default=0.5,
                   help="Seconds pose must be held. Default: 0.5")
    p.add_argument("--cooldown", type=float, default=3.0,
                   help="Cooldown seconds after trigger. Default: 3.0")
    p.add_argument("--no-landmarks", action="store_true",
                   help="Disable landmark drawing")
    p.add_argument("--play-video", type=str, default=None,
                   help="Internal: Play a video in standalone mode and exit")
    p.add_argument("--x", type=int, default=0)
    p.add_argument("--y", type=int, default=0)
    p.add_argument("--height", type=int, default=480)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    if args.play_video:
        play_standalone(args.play_video, x=args.x, y=args.y, target_h=args.height)
        sys.exit(0)
        
    poses = build_pose_list(args.video, args.threshold, args.hold, args.cooldown)
    cfg = AppConfig(show_landmarks=not args.no_landmarks)
    run(poses, cfg)
