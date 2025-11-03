"""
Dual-Model Exercise Classifier: Stance Detection + Pattern Recognition
=========================================================================
Features:
- Runs at 3fps (processes every 10th frame from 30fps source)
- Primary: Stance classifier with frame-based locking
- Secondary: LSTM pattern recognition for validation
- Hybrid confidence scoring
- Robust RTSP stream handling
- Real-time rep counting with validation
- Frame-based cooldown (12 frames = 4 seconds at 3fps)
- Configurable exercise exclusion

Workflow:
1. Stance detection -> 2. Partial lock -> 3. LSTM pattern verification
4. Count reps -> 5. Check frames without reps (cooldown)
6. If no reps for 12 frames (4 sec at 3fps) -> ready for new stance

Configuration:
- Add exercises to EXCLUDED_EXERCISES list to prevent detection
- Example: EXCLUDED_EXERCISES = ['rowing', 'idle']
"""

import cv2
import numpy as np
import pickle
import time
import queue
from threading import Thread, Lock
from collections import deque, Counter
from enum import Enum

import tensorflow as tf
from tensorflow.keras.models import load_model
from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

from model_manager import ModelManager

# =============================================================================
# CONFIGURATION
# =============================================================================
CONF_THRESH = 0.5

# Stance Classifier (Primary Detection)
STANCE_MODEL_PATH = "Stance training/exercise_classifier_enhanced.keras"  # or "best_exercise_model_enhanced.keras"
STANCE_ENCODER_PATH = "Stance training/label_encoder_enhanced.pkl"

# LSTM Pattern Recognizer (Validation)
LSTM_MODEL_PATH = "lstm/lstm_model_seq4.h5"
LSTM_ENCODER_PATH = "lstm/label_encoder_reps.pkl"

# Pattern recognition settings
SEQUENCE_LENGTH = 4  # Frames for LSTM
FEATURES_PER_FRAME = 51  # 17 keypoints * 3

# Processing FPS (production system runs at 3fps)reno
FPS_TARGET = 3
FPS_SOURCE = 24  
FRAME_SKIP_INTERVAL = FPS_SOURCE // FPS_TARGET  

# Cooldown frames (at 3fps: 12 frames = 4 seconds)
COOLDOWN_FRAMES = 12

# ===== STANCE TO EXERCISE MAPPING =====
STANCE_EXERCISES = {
    'bicep': ['bicep curls', 'triceps pushdown'],
    'biceps': ['bicep curls', 'triceps pushdown'],
    'triceps': ['triceps pushdown','bicep curls','None'],
    'tricep': ['triceps pushdown','bicep curls','None'],
    'shoulder': ['shoulder press','lat pulldown'],
    'shoulders': ['shoulder press','lat pulldown'],
    'facepulls': ['facepulls'],
    'chest': ['chest','chest press', 'chest fly'],
    'back': ['lat pulldown', ],
    'lat': ['lat pulldown', 'shoulder press' ],
    'latpulldown': ['lat pulldown','shoulder press' ],
}

MAX_EXERCISE_TIME = 120  # 2 minutes
MAX_EXERCISE_FRAMES = MAX_EXERCISE_TIME * FPS_TARGET  

# ===== EXERCISE FILTERING =====
EXCLUDED_EXERCISES = ['rowing', 'idle']

# ===== EXERCISE GROUPING (for combining similar exercises) =====
EXERCISE_GROUPS = {
    'biceps': ['bicep curls', 'hammer curl', 'concentration curl'],
    'triceps': ['triceps pushdown', 'overhead extension'],
    'shoulder': ['shoulder press', 'lateral raise'],
    'chest': ['chest','chest press', 'chest fly'],
    'back': ['lat pulldown', 'rowing', 'facepulls'],
}

# Number of consecutive frames both classifiers must agree to switch exercise
SWITCH_THRESHOLD = 5

# =============================================================================
# EXERCISE STATES
# =============================================================================
class ExerciseState(Enum):
    """Possible states for the exercise classifier"""
    IDLE = "idle"
    DETECTING = "detecting"
    LOCKED = "locked"
    VALIDATING = "validating"
    COOLDOWN = "cooldown"

# =============================================================================
# RTSP STREAM HANDLER
# =============================================================================
class RTSPStreamHandler:
    """Robust RTSP stream handler with buffering and error recovery"""
    
    def __init__(self, rtsp_url, buffer_size=1, reconnect_delay=2.0):
        self.rtsp_url = rtsp_url
        self.buffer_size = buffer_size
        self.reconnect_delay = reconnect_delay
        
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.running = False
        self.thread = None
        self.lock = Lock()
        
        self.last_frame = None
        self.frame_count = 0
        self.error_count = 0
        self.last_successful_read = time.time()
        

        
    def _create_capture(self):
        """Create VideoCapture with optimal RTSP settings"""
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;512000|"
            "max_delay;500000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer"
        )
        
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            return None
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    
    def _reader_thread(self):
        """Background thread for continuous frame reading"""
        consecutive_failures = 0
        max_failures = 30
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[RTSP] Reconnecting...")
                self.cap = self._create_capture()
                
                if self.cap is None:
                    time.sleep(self.reconnect_delay)
                    continue
                    
                print("[RTSP] Reconnected")
                consecutive_failures = 0
            
            ret, frame = self.cap.read()
            
            if ret:
                consecutive_failures = 0
                self.last_successful_read = time.time()
                self.frame_count += 1
                
                with self.lock:
                    self.last_frame = frame.copy()
                
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass
                    
            else:
                consecutive_failures += 1
                self.error_count += 1
                
                time_since_success = time.time() - self.last_successful_read
                
                if consecutive_failures >= max_failures or time_since_success > 5.0:
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    time.sleep(0.1)
                else:
                    time.sleep(0.01)
    
    def start(self):
        """Start the stream reader thread"""
        if self.running:
            return
        
        self.cap = self._create_capture()
        if self.cap is None:
            raise RuntimeError("Failed to connect to RTSP stream")
        
        self.running = True
        self.thread = Thread(target=self._reader_thread, daemon=True)
        self.thread.start()
        
        timeout = 5.0
        start = time.time()
        while self.last_frame is None and (time.time() - start) < timeout:
            time.sleep(0.1)
        
        if self.last_frame is None:
            self.stop()
            raise RuntimeError("No frames received within timeout")
        
        return True
    
    def read(self, timeout=1.0):
        """Read the latest frame"""
        if not self.running:
            return False, None
        
        try:
            frame = self.frame_queue.get(timeout=timeout)
            return True, frame
        except queue.Empty:
            with self.lock:
                if self.last_frame is not None:
                    return True, self.last_frame.copy()
            return False, None
    
    def stop(self):
        """Stop the stream reader"""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def get_stats(self):
        """Get stream statistics"""
        return {
            'frames': self.frame_count,
            'errors': self.error_count,
            'error_rate': self.error_count / max(self.frame_count, 1),
            'is_alive': self.running and (time.time() - self.last_successful_read) < 2.0
        }

# =============================================================================
# MOVEMENT DETECTOR (for LSTM validation timing)
# =============================================================================
class MovementDetector:
    """Detect if person is actively moving (improved detection)"""
    
    def __init__(self, movement_threshold=12, stability_frames=8):
        self.movement_threshold = movement_threshold
        self.stability_frames = stability_frames
        self.angle_history = deque(maxlen=stability_frames)
        self.position_history = deque(maxlen=stability_frames)
        
    def is_moving(self, left_elbow, right_elbow, keypoints=None):
        """Check if significant movement is happening"""
        avg_angle = (left_elbow + right_elbow) / 2
        self.angle_history.append(avg_angle)
        
        # Also track wrist positions for better movement detection
        if keypoints is not None:
            try:
                kps = keypoints.reshape(17, 3)
                left_wrist = kps[9][:2]  # Left wrist
                right_wrist = kps[10][:2]  # Right wrist
                avg_wrist_pos = (left_wrist + right_wrist) / 2
                self.position_history.append(avg_wrist_pos)
            except:
                pass
        
        if len(self.angle_history) < self.stability_frames:
            return True
        
        # Check angle changes
        angles = list(self.angle_history)
        angle_range = max(angles) - min(angles)
        
        # Check position changes
        position_movement = False
        if len(self.position_history) >= self.stability_frames:
            positions = np.array(list(self.position_history))
            position_range = np.max(positions, axis=0) - np.min(positions, axis=0)
            position_movement = np.linalg.norm(position_range) > 30  # pixels
        
        return angle_range > self.movement_threshold or position_movement
    
    def reset(self):
        """Reset movement history"""
        self.angle_history.clear()
        self.position_history.clear()

# =============================================================================
# REP COUNTER
# =============================================================================
class RepCounter:
    """Enhanced rep counter with exercise-specific thresholds"""
    
    def __init__(self):
        self.reset()
        
        # Exercise-specific angle thresholds
        self.exercise_thresholds = {
            'biceps': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'bicep curls': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'triceps': {'min_angle': 30, 'max_angle': 170, 'range_threshold': 70},
            'triceps pushdown': {'min_angle': 30, 'max_angle': 170, 'range_threshold': 70},
            'shoulder': {'min_angle': 30, 'max_angle': 180, 'range_threshold': 80},
            'shoulder press': {'min_angle': 30, 'max_angle': 180, 'range_threshold': 80},
            'lat pulldown': {'min_angle': 40, 'max_angle': 180, 'range_threshold': 70},
            'chest': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'facepulls': {'min_angle': 60, 'max_angle': 160, 'range_threshold': 50},
            'rowing': {'min_angle': 50, 'max_angle': 160, 'range_threshold': 60},
        }
        
    def reset(self):
        """Reset rep counter"""
        self.rep_count = 0
        self.current_phase = "extended"
        self.angle_history = deque(maxlen=10)
        
    def calculate_elbow_angles(self, keypoints):
        """Calculate left and right elbow angles"""
        try:
            kps = keypoints.reshape(17, 3)
            
            def calculate_angle(p1, p2, p3):
                """Calculate angle between three points"""
                if not all(kps[i, 2] > 0.3 for i in [p1, p2, p3]):
                    return 150.0
                v1 = np.array(kps[p1][:2]) - np.array(kps[p2][:2])
                v2 = np.array(kps[p3][:2]) - np.array(kps[p2][:2])
                dot = np.dot(v1, v2)
                norms = np.linalg.norm(v1) * np.linalg.norm(v2)
                if norms == 0:
                    return 150.0
                cos_angle = np.clip(dot / norms, -1.0, 1.0)
                return np.degrees(np.arccos(cos_angle))
            
            left_angle = calculate_angle(5, 7, 9)
            right_angle = calculate_angle(6, 8, 10)
            
            return left_angle, right_angle
            
        except:
            return 150.0, 150.0
    
    def update(self, exercise, keypoints):
        """Update rep count and return (rep_count, phase, rep_completed)"""
        if exercise not in self.exercise_thresholds:
            return self.rep_count, self.current_phase, False
        
        left_angle, right_angle = self.calculate_elbow_angles(keypoints)
        avg_angle = (left_angle + right_angle) / 2
        self.angle_history.append(avg_angle)
        
        if len(self.angle_history) < 5:
            return self.rep_count, self.current_phase, False
        
        thresholds = self.exercise_thresholds[exercise]
        rep_completed = False
        
        recent_angles = list(self.angle_history)[-30:]
        current_min = min(recent_angles)
        current_max = max(recent_angles)
        angle_range = current_max - current_min
        
        if avg_angle < thresholds['min_angle'] + 20 and self.current_phase == "extended":
            self.current_phase = "contracted"
            
        elif avg_angle > thresholds['max_angle'] - 20 and self.current_phase == "contracted":
            if angle_range >= thresholds['range_threshold']:
                self.rep_count += 1
                self.current_phase = "extended"
                rep_completed = True
                print(f"Rep {self.rep_count} - Range: {angle_range:.1f}°")
            else:
                self.current_phase = "extended"
        
        return self.rep_count, self.current_phase, rep_completed

# =============================================================================
# LSTM PATTERN VALIDATOR
# =============================================================================
class LSTMPatternValidator:
    """LSTM-based pattern recognition for exercise validation"""
    
    def __init__(self, model_path, encoder_path):
        """Initialize LSTM validator"""
        self.model = load_model(model_path)
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        self.keypoint_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.buffer_size = SEQUENCE_LENGTH
        
        print(f"[LSTM] Loaded model: {model_path}")
        print(f"[LSTM] Classes: {self.label_encoder.classes_}")
    
    def normalize_keypoints_for_lstm(self, keypoints, frame_width, frame_height):
        """Normalize keypoints for LSTM input (matches training format)"""
        try:
            kps = keypoints.reshape(17, 3).astype(np.float32)
            
            # Zero out low confidence keypoints
            low_conf_mask = kps[:, 2] < 0.3
            kps[low_conf_mask] = 0.0
            
            # Normalize by frame dimensions
            kps[:, 0] = kps[:, 0] / frame_width
            kps[:, 1] = kps[:, 1] / frame_height
            
            # Body-relative normalization
            left_shoulder = kps[5]
            right_shoulder = kps[6]
            left_hip = kps[11]
            right_hip = kps[12]
            
            essential_points = [left_shoulder, right_shoulder, left_hip, right_hip]
            if not all(self._is_keypoint_valid(point) for point in essential_points):
                return None
            
            shoulder_center = [(kps[5, 0] + kps[6, 0]) / 2, (kps[5, 1] + kps[6, 1]) / 2]
            hip_center = [(kps[11, 0] + kps[12, 0]) / 2, (kps[11, 1] + kps[12, 1]) / 2]
            body_center = [(shoulder_center[0] + hip_center[0]) / 2, (shoulder_center[1] + hip_center[1]) / 2]
            
            shoulder_width = np.linalg.norm(np.array([kps[5, 0], kps[5, 1]]) - np.array([kps[6, 0], kps[6, 1]]))
            torso_height = np.linalg.norm(np.array(shoulder_center) - np.array(hip_center))
            
            if shoulder_width < 0.01 or torso_height < 0.01:
                return None
            
            # Normalize relative to body
            normalized = []
            for kp in kps:
                if self._is_keypoint_valid(kp):
                    norm_x = (kp[0] - body_center[0]) / shoulder_width
                    norm_y = (kp[1] - body_center[1]) / torso_height
                    confidence = kp[2]
                    normalized.extend([norm_x, norm_y, confidence])
                else:
                    normalized.extend([0.0, 0.0, 0.0])
            
            return np.array(normalized)
            
        except Exception as e:
            return None
    
    def _is_keypoint_valid(self, keypoint):
        """Check if keypoint is valid"""
        if len(keypoint) < 2:
            return False
        if len(keypoint) >= 3 and keypoint[2] < 0.3:
            return False
        return keypoint[0] > 0 and keypoint[1] > 0
    
    def update(self, keypoints, frame_width, frame_height):
        """
        Update buffer and predict exercise pattern
        
        Returns:
            Tuple of (predicted_exercise, confidence, buffer_fill_percentage)
        """
        normalized_kp = self.normalize_keypoints_for_lstm(keypoints, frame_width, frame_height)
        
        if normalized_kp is None:
            return None, 0.0, len(self.keypoint_buffer) / self.buffer_size
        
        self.keypoint_buffer.append(normalized_kp)
        
        buffer_fill = len(self.keypoint_buffer) / self.buffer_size
        
        if len(self.keypoint_buffer) < self.buffer_size:
            return "Buffering...", 0.0, buffer_fill
        
        # Prepare sequence for prediction
        sequence = np.array(list(self.keypoint_buffer)).reshape(1, self.buffer_size, -1)
        
        # Predict
        predictions = self.model.predict(sequence, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        predicted_exercise = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        return predicted_exercise, confidence, buffer_fill
    
    def reset(self):
        """Reset buffer"""
        self.keypoint_buffer.clear()

# =============================================================================
# DUAL-MODEL EXERCISE CLASSIFIER (OPTIMIZED FOR 3FPS)
# =============================================================================
class DualModelExerciseClassifier:
    """
    Combines stance classifier and LSTM pattern recognition
    Optimized for 3fps processing with frame-based cooldown
    
    Workflow:
    1. Stance classifier detects exercise (fast, frame-by-frame)
    2. During movement, LSTM validates pattern (slower, sequence-based)
    3. Hybrid confidence score combines both models
    4. Rep counting tracks exercise execution
    5. Cooldown based on frames without new reps (12 frames = 4s at 3fps)
    """
    
    def __init__(self, stance_model, stance_encoder, lstm_validator,
                lock_frames=20, confidence_threshold=0.7, cooldown_frames=12,
                validation_threshold=0.6, excluded_exercises=None, fps_target=3):
        """
        Initialize classifier with dual-model architecture
        
        Args:
            stance_model: Trained stance classification model
            stance_encoder: Label encoder for stance model
            lstm_validator: LSTM pattern validator
            lock_frames: Frames required for full lock (default: 20)
            confidence_threshold: Minimum confidence to consider detection
            cooldown_frames: Frames to wait before allowing exercise change
            validation_threshold: Minimum LSTM confidence for validation
            excluded_exercises: List of exercises to exclude from detection
            fps_target: Target FPS for cooldown calculations
        """
        self.stance_model = stance_model
        self.stance_encoder = stance_encoder
        self.lstm_validator = lstm_validator
        
        # Locking parameters
        self.partial_lock_frames = 5  # NEW: Partial lock after 5 frames
        self.lock_frames = lock_frames  # Full lock after 20 frames
        self.confidence_threshold = confidence_threshold
        self.validation_threshold = validation_threshold
        self.cooldown_frames = cooldown_frames
        self.fps_target = fps_target
        self.excluded_exercises = excluded_exercises or []
        
        # State
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.partially_locked_exercise = None  # NEW: Track partial lock
        self.stance_confidence = 0.0
        self.lstm_confidence = 0.0
        self.hybrid_confidence = 0.0
        self.detection_buffer = deque(maxlen=lock_frames)
        
        # Pattern validation status
        self.pattern_validated = False
        self.pattern_mismatch_count = 0
        self.max_mismatches = 5
        
        # Cooldown tracking (ONLY counts processed frames at target FPS)
        self.frames_without_rep = 0
        self.last_rep_detected = False  # NEW: Track if rep was detected in last frame
        
        # Movement detector (for LSTM validation timing only)
        self.movement_detector = MovementDetector(movement_threshold=12, stability_frames=8)
        
        # Rep counter
        self.rep_counter = RepCounter()
        # NEW: Exercise re-validation tracking
        self.stance_history = deque(maxlen=SWITCH_THRESHOLD)
        self.lstm_history = deque(maxlen=SWITCH_THRESHOLD)
        self.consecutive_different = 0
        
        # NEW: Max time tracking
        self.exercise_start_frame = 0  # Frame when exercise was locked
        self.current_frame_count = 0   # Total frames processed
        # Smoothing
        self.stance_smoother = PredictionSmoother(window_size=5)
        
        # Frame dimensions
        self.frame_width = 640
        self.frame_height = 480
    
    def _validate_exercise_match(self, stance_exercise, lstm_exercise):
        """
        Check if LSTM-detected exercise matches the stance-detected muscle group
        
        Args:
            stance_exercise: Exercise/muscle detected by stance classifier
            lstm_exercise: Specific exercise detected by LSTM
            
        Returns:
            bool: True if LSTM exercise is valid for the stance muscle group
        """
        # Direct match
        if stance_exercise == lstm_exercise:
            return True
        
        # Check if stance exercise is a muscle group with mapped exercises
        if stance_exercise in STANCE_EXERCISES:
            valid_exercises = STANCE_EXERCISES[stance_exercise]
            if lstm_exercise in valid_exercises:
                return True
        
        return False
    
    def _get_exercise_group(self, exercise):
            """Get the group name for an exercise (for combining similar exercises)"""
            for group, exercises in EXERCISE_GROUPS.items():
                if exercise in exercises:
                    return group
            return exercise  # Return as-is if not in any group
        
    def _should_switch_exercise(self, current_locked, stance_pred, lstm_pred):
        """
        Check if we should switch to a different exercise based on consecutive agreement
        
        Returns:
            (should_switch, new_exercise) tuple
        """
        # Both must predict something
        if not stance_pred or not lstm_pred or stance_pred == "idle" or lstm_pred == "idle":
            self.consecutive_different = 0
            return False, None
        
        # Check if both agree on same exercise
        if stance_pred != lstm_pred:
            self.consecutive_different = 0
            return False, None
        
        # Both agree - is it different from locked?
        agreed_exercise = stance_pred
        
        # Check if it's same group (e.g., bicep curl vs hammer curl = same group = no switch)
        current_group = self._get_exercise_group(current_locked)
        new_group = self._get_exercise_group(agreed_exercise)
        
        if current_group == new_group:
            self.consecutive_different = 0
            return False, None
        
        # Different group - track consecutive frames
        self.consecutive_different += 1
        
        if self.consecutive_different >= SWITCH_THRESHOLD:
            print(f"[SWITCH DETECTED] Both models agree on {agreed_exercise} for {SWITCH_THRESHOLD} frames")
            return True, agreed_exercise
        
        return False, None    
    def update(self, keypoints, frame):
        """
        Update classifier with dual-model validation
        
        Args:
            keypoints: Detected keypoints
            frame: Current video frame
            
        Returns:
            Dict with comprehensive stats
        """
        self.current_frame_count += 1
        # Process this frame
        if keypoints is None:
            return self._create_result("No Person", 0.0, 0.0, 0.0, 0, "extended", 
                                      self.cooldown_frames, 0.0, False)
        
        # Store frame dimensions
        self.frame_height, self.frame_width = frame.shape[:2]
        
        # Calculate elbow angles for movement detection
        left_angle, right_angle = self.rep_counter.calculate_elbow_angles(keypoints)
        is_moving = self.movement_detector.is_moving(left_angle, right_angle, keypoints)

        # PRIMARY: Stance classification
        X_inputs = preprocess_keypoints(keypoints, frame, CONF_THRESH)  # Returns [raw, geometric]
        pred_probs = self.stance_model.predict(X_inputs, verbose=0)[0]
        pred_probs = self.stance_smoother.update(pred_probs)

        pred_class_idx = np.argmax(pred_probs)
        stance_exercise = self.stance_encoder.inverse_transform([pred_class_idx])[0]
        self.stance_confidence = pred_probs[pred_class_idx]

        # Filter out excluded exercises
        if stance_exercise in self.excluded_exercises:
            stance_exercise = "idle"
            sorted_indices = np.argsort(pred_probs)[::-1]
            for idx in sorted_indices:
                alt_exercise = self.stance_encoder.inverse_transform([idx])[0]
                if alt_exercise not in self.excluded_exercises:
                    self.stance_confidence = pred_probs[idx]
                    break

        # SECONDARY: LSTM pattern validation (during movement)
        lstm_exercise = None
        lstm_buffer_fill = 0.0

        if is_moving:
            lstm_exercise, self.lstm_confidence, lstm_buffer_fill = self.lstm_validator.update(
                keypoints, self.frame_width, self.frame_height
            )
            
            # Filter out excluded exercises from LSTM too
            if lstm_exercise and lstm_exercise in self.excluded_exercises:
                lstm_exercise = "idle"

        print(f"LSTM: {lstm_exercise} | Stance: {stance_exercise}")

        # Calculate hybrid confidence
        self._calculate_hybrid_confidence(stance_exercise, lstm_exercise, lstm_buffer_fill)
        print(f'stance: {stance_exercise} ({self.stance_confidence:.2%}), LSTM: {lstm_exercise} ({self.lstm_confidence:.2%}), Hybrid: {self.hybrid_confidence:.2%}')
        cooldown_remaining = max(0, self.cooldown_frames - self.frames_without_rep)

        # ===== IMPROVED STATE MACHINE =====
        if self.state == ExerciseState.IDLE:
            if self.stance_confidence > self.confidence_threshold and stance_exercise != "idle":
                self.state = ExerciseState.DETECTING
                self.detection_buffer.clear()
                self.lstm_validator.reset()
                self.frames_without_rep = 0
                print(f"[DETECT] Detecting: {stance_exercise}")
                    
        elif self.state == ExerciseState.DETECTING:
            if self.stance_confidence > self.confidence_threshold:
                self.detection_buffer.append(stance_exercise)
            
            # PARTIAL LOCK after 5 consistent frames
            if len(self.detection_buffer) >= self.partial_lock_frames:
                most_common = Counter(self.detection_buffer).most_common(1)[0]
                if most_common[1] >= self.partial_lock_frames * 0.8:  # 4 out of 5 frames
                    self.partially_locked_exercise = most_common[0]
                    self.state = ExerciseState.VALIDATING
                    self.pattern_validated = False
                    self.pattern_mismatch_count = 0
                    self.frames_without_rep = 0
                    self.rep_counter.reset()
                    self.movement_detector.reset()
                    print(f"[PARTIAL LOCK] Exercise partially locked: {self.partially_locked_exercise}")
                    print(f"[VALID] Waiting for LSTM pattern validation...")
                    
        elif self.state == ExerciseState.VALIDATING:
            # Use partially locked exercise for rep counting
            current_exercise = self.partially_locked_exercise
            rep_count, phase, rep_completed = self.rep_counter.update(current_exercise, keypoints)
            
            # Track frames without rep - ONLY increment if no movement AND no rep
            if rep_completed:
                self.frames_without_rep = 0
                self.last_rep_detected = True
            # elif is_moving:
            #     # Person is moving but no rep detected yet - don't count as cooldown
            #     self.frames_without_rep = 0
            #     self.last_rep_detected = False
            else:
                # No movement and no rep
                self.frames_without_rep += 1
                self.last_rep_detected = False
            
            cooldown_remaining = max(0, self.cooldown_frames - self.frames_without_rep)
            
            # Enter cooldown if no activity for threshold frames
            if self.frames_without_rep >= self.cooldown_frames:
                self.state = ExerciseState.COOLDOWN
                print(f"[COOLDOWN] No activity for {self.cooldown_frames} frames ({self.cooldown_frames/self.fps_target:.1f}s)")
            
            # Check LSTM pattern validation for FULL LOCK
            if lstm_buffer_fill >= 0.9:
                if lstm_exercise and self.lstm_confidence > self.validation_threshold:
                    if self._validate_exercise_match(current_exercise, lstm_exercise):
                        self.pattern_validated = True
                        self.locked_exercise = current_exercise  # FULL LOCK
                        self.state = ExerciseState.LOCKED
                        self.exercise_start_frame = self.current_frame_count  # Record start time
                        print(f"[FULL LOCK] ✓ Pattern validated! Exercise fully locked: {lstm_exercise} ({self.lstm_confidence:.2%})")
                    else:
                        self.pattern_mismatch_count += 1
                        print(f"[VALID] ✗ Pattern mismatch: Stance={current_exercise}, LSTM={lstm_exercise}")
                        
                        if self.pattern_mismatch_count >= self.max_mismatches:
                            print(f"[VALID] ⚠ Too many mismatches, unlocking...")
                            self.state = ExerciseState.IDLE
                            self.partially_locked_exercise = None
            
            return self._create_result(
                current_exercise, self.stance_confidence, self.lstm_confidence,
                self.hybrid_confidence, self.rep_counter.rep_count, 
                self.rep_counter.current_phase, cooldown_remaining, lstm_buffer_fill,
                self.pattern_validated
            )
                
        elif self.state == ExerciseState.LOCKED:
                    # Fully validated and locked
                    rep_count, phase, rep_completed = self.rep_counter.update(
                        self.locked_exercise, keypoints
                    )
                    
                    # Check if max time exceeded
                    frames_in_exercise = self.current_frame_count - self.exercise_start_frame
                    time_in_exercise = frames_in_exercise / self.fps_target
                    
                    if frames_in_exercise >= MAX_EXERCISE_FRAMES:
                        # Max time reached - save and force cooldown
                        # self._save_exercise_session(
                        #     self.locked_exercise, 
                        #     self.rep_counter.rep_count,
                        #     f"MAX_TIME ({MAX_EXERCISE_TIME}s)"
                        # )
                        
                        print(f"[TIMEOUT] Max time ({MAX_EXERCISE_TIME}s) reached for {self.locked_exercise}")
                        self.state = ExerciseState.COOLDOWN
                        self.frames_without_rep = self.cooldown_frames  # Force immediate cooldown
                        
                        return self._create_result(
                            self.locked_exercise, self.stance_confidence, self.lstm_confidence,
                            self.hybrid_confidence, self.rep_counter.rep_count, 
                            self.rep_counter.current_phase, 0, lstm_buffer_fill,
                            self.pattern_validated
                        )
                    
                    # Check if both classifiers agree on different exercise
                    should_switch, new_exercise = self._should_switch_exercise(
                        self.locked_exercise, stance_exercise, lstm_exercise
                    )
                    
                    if should_switch:
                        # Save current exercise reps before switching
                        # self._save_exercise_session(
                        #     self.locked_exercise,
                        #     self.rep_counter.rep_count,
                        #     f"SWITCH to {new_exercise}"
                        # )
                        
                        # Switch to new exercise
                        old_exercise = self.locked_exercise
                        self.locked_exercise = new_exercise
                        self.rep_counter.reset()
                        self.consecutive_different = 0
                        self.exercise_start_frame = self.current_frame_count  # Reset timer
                        
                        print(f"[SWITCHED] {old_exercise} → {new_exercise}")
                    
                    # Track frames without rep - ONLY increment if no movement AND no rep
                    if rep_completed:
                        self.frames_without_rep = 0
                        self.last_rep_detected = True
                        self.consecutive_different = 0  # Reset switch counter on rep
                    # elif is_moving:
                    #     # Person is moving - reset cooldown counter
                    #     self.frames_without_rep = 0
                    #     self.last_rep_detected = False
                    else:
                        # No movement and no rep
                        self.frames_without_rep += 1
                        self.last_rep_detected = False
                    
                    cooldown_remaining = max(0, self.cooldown_frames - self.frames_without_rep)
                    
                    # Enter cooldown if no activity
                    if self.frames_without_rep >= self.cooldown_frames:
                        self.state = ExerciseState.COOLDOWN
                        print(f"[COOLDOWN] No activity for {self.cooldown_frames} frames ({self.cooldown_frames/self.fps_target:.1f}s)")
                    
                    return self._create_result(
                        self.locked_exercise, self.stance_confidence, self.lstm_confidence,
                        self.hybrid_confidence, self.rep_counter.rep_count, 
                        self.rep_counter.current_phase, cooldown_remaining, lstm_buffer_fill,
                        self.pattern_validated
                    )
        elif self.state == ExerciseState.COOLDOWN:
            # In cooldown - check if new exercise detected OR resumed activity
            
            # Check if resumed same exercise
            if is_moving and self.locked_exercise:
                # Check if any rep detected
                rep_count, phase, rep_completed = self.rep_counter.update(
                    self.locked_exercise, keypoints
                )
                if rep_completed:
                    self.state = ExerciseState.LOCKED
                    self.frames_without_rep = 0
                    print(f"[RESUME] Resumed: {self.locked_exercise}")
                    
            # Check if new exercise detected
            elif self.stance_confidence > self.confidence_threshold and stance_exercise != "idle":
                if stance_exercise != self.locked_exercise:
                    # Save previous exercise session
                    # self._save_exercise_session(
                    #     self.locked_exercise,
                    #     self.rep_counter.rep_count,
                    #     "SESSION_END"
                    # )
                    
                    print(f"[SESSION END] {self.locked_exercise} - Total reps: {self.rep_counter.rep_count}")
                    self.state = ExerciseState.DETECTING
                    self.locked_exercise = None
                    self.partially_locked_exercise = None
                    self.frames_without_rep = 0
                    self.consecutive_different = 0
                    self.detection_buffer.clear()
                    self.lstm_validator.reset()
                    self.detection_buffer.append(stance_exercise)
                    print(f"[NEW DETECT] Starting detection: {stance_exercise}")

        # Return current state
        exercise = self.locked_exercise if self.locked_exercise else (
            self.partially_locked_exercise if self.partially_locked_exercise else stance_exercise
        )
        conf_stance = self.stance_confidence
        conf_lstm = self.lstm_confidence
        conf_hybrid = self.hybrid_confidence

        return self._create_result(
            exercise, conf_stance, conf_lstm, conf_hybrid,
            self.rep_counter.rep_count, self.rep_counter.current_phase,
            cooldown_remaining, lstm_buffer_fill, self.pattern_validated
        )
    
    def _calculate_hybrid_confidence(self, stance_exercise, lstm_exercise, lstm_buffer_fill):
        """Calculate hybrid confidence combining both models"""
        if lstm_buffer_fill < 0.5:
            # Not enough LSTM data, use stance only
            self.hybrid_confidence = self.stance_confidence
        elif stance_exercise == lstm_exercise:
            # Both models agree - boost confidence
            self.hybrid_confidence = 0.6 * self.stance_confidence + 0.4 * self.lstm_confidence
            self.hybrid_confidence = min(1.0, self.hybrid_confidence * 1.1)  # 10% boost
        else:
            # Models disagree - reduce confidence
            self.hybrid_confidence = 0.7 * self.stance_confidence + 0.3 * self.lstm_confidence
            self.hybrid_confidence *= 0.8  # 20% penalty
    
    def _create_result(self, exercise, stance_conf, lstm_conf, hybrid_conf, 
                      reps, phase, cooldown, lstm_buffer, validated):
        """Create standardized result dictionary"""
        return {
            'exercise': exercise,
            'stance_confidence': stance_conf,
            'lstm_confidence': lstm_conf,
            'hybrid_confidence': hybrid_conf,
            'rep_count': reps,
            'phase': phase,
            'state': self.state,
            'cooldown_remaining': cooldown,
            'lstm_buffer_fill': lstm_buffer,
            'pattern_validated': validated
        }
    
    def reset(self):
        """Manual reset"""
        print(f"[RESET] Total reps: {self.rep_counter.rep_count}")
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.partially_locked_exercise = None  # NEW
        self.stance_confidence = 0.0
        self.lstm_confidence = 0.0
        self.hybrid_confidence = 0.0
        self.detection_buffer.clear()
        self.frames_without_rep = 0
        self.last_rep_detected = False  # NEW
        self.pattern_validated = False
        self.pattern_mismatch_count = 0
        self.rep_counter.reset()
        self.movement_detector.reset()
        self.stance_smoother.reset()
        self.lstm_validator.reset()

# =============================================================================
# PREDICTION SMOOTHER
# =============================================================================

class PredictionSmoother:
    """Smooth predictions over time using moving average"""
    
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.predictions = []
        
    def update(self, pred_probs):
        """Update with new prediction and return smoothed result"""
        self.predictions.append(pred_probs)
        if len(self.predictions) > self.window_size:
            self.predictions.pop(0)
        return np.mean(self.predictions, axis=0)
    
    def reset(self):
        """Reset prediction history"""
        self.predictions = []

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_geometric_features(kps):
    """
    Extract rich geometric features from normalized keypoints
    
    Args:
        kps: numpy array of shape (17, 3) with NORMALIZED coordinates [x, y, confidence]
        
    Returns:
        numpy array of geometric features (~51 features)
    """
    # Helper functions
    def calculate_angle(p1, p2, p3):
        """Calculate angle at point p2"""
        if np.any(p1 == 0) or np.any(p2 == 0) or np.any(p3 == 0):
            return 0.0
        v1 = p1[:2] - p2[:2]
        v2 = p3[:2] - p2[:2]
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))
    
    def calculate_distance(p1, p2):
        """Calculate Euclidean distance"""
        if np.any(p1 == 0) or np.any(p2 == 0):
            return 0.0
        return np.linalg.norm(p1[:2] - p2[:2])
    
    features = []
    
    # Skeleton connections
    SKELETON_CONNECTIONS = [
        (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    # 1. BONE LENGTHS (19 features)
    for i, j in SKELETON_CONNECTIONS:
        features.append(calculate_distance(kps[i], kps[j]))
    
    # 2. JOINT ANGLES (10 features)
    angles = [
        calculate_angle(kps[5], kps[7], kps[9]),   # left arm
        calculate_angle(kps[6], kps[8], kps[10]),  # right arm
        calculate_angle(kps[11], kps[13], kps[15]), # left leg
        calculate_angle(kps[12], kps[14], kps[16]), # right leg
        calculate_angle(kps[5], kps[6], kps[12]),   # shoulder angles
        calculate_angle(kps[6], kps[5], kps[11]),
        calculate_angle(kps[11], kps[12], kps[14]), # hip angles
        calculate_angle(kps[12], kps[11], kps[13]),
        calculate_angle(kps[5], kps[11], kps[13]),  # torso angles
        calculate_angle(kps[6], kps[12], kps[14])
    ]
    features.extend(angles)
    
    # 3. BODY RATIOS (7 features)
    shoulder_width = calculate_distance(kps[5], kps[6])
    hip_width = calculate_distance(kps[11], kps[12])
    torso_height = (calculate_distance(kps[5], kps[11]) + calculate_distance(kps[6], kps[12])) / 2
    
    if torso_height > 1e-6:
        features.extend([
            shoulder_width / torso_height,
            hip_width / torso_height
        ])
    else:
        features.extend([0.0, 0.0])
    
    if shoulder_width > 1e-6:
        features.append(hip_width / shoulder_width)
    else:
        features.append(0.0)
    
    left_arm_len = calculate_distance(kps[5], kps[7]) + calculate_distance(kps[7], kps[9])
    right_arm_len = calculate_distance(kps[6], kps[8]) + calculate_distance(kps[8], kps[10])
    left_leg_len = calculate_distance(kps[11], kps[13]) + calculate_distance(kps[13], kps[15])
    right_leg_len = calculate_distance(kps[12], kps[14]) + calculate_distance(kps[14], kps[16])
    
    if torso_height > 1e-6:
        features.extend([
            left_arm_len / torso_height,
            right_arm_len / torso_height,
            left_leg_len / torso_height,
            right_leg_len / torso_height
        ])
    else:
        features.extend([0.0, 0.0, 0.0, 0.0])
    
    # 4. SYMMETRY FEATURES (5 features)
    if left_arm_len + right_arm_len > 1e-6:
        features.append(abs(left_arm_len - right_arm_len) / (left_arm_len + right_arm_len))
    else:
        features.append(0.0)
    
    if left_leg_len + right_leg_len > 1e-6:
        features.append(abs(left_leg_len - right_leg_len) / (left_leg_len + right_leg_len))
    else:
        features.append(0.0)
    
    features.extend([
        abs(kps[5][0] - kps[6][0]),   # shoulders
        abs(kps[11][0] - kps[12][0]), # hips
        abs(kps[13][0] - kps[14][0])  # knees
    ])
    
    # 5. SPATIAL FEATURES (8 features) - relative to body center
    valid_points = []
    for idx in [5, 6, 11, 12]:
        if np.any(kps[idx] != 0):
            valid_points.append(kps[idx][:2])
    
    if len(valid_points) > 0:
        body_center = np.mean(valid_points, axis=0)
        for idx in [9, 10, 15, 16]:  # wrists and ankles
            if np.any(kps[idx] != 0):
                rel_pos = kps[idx][:2] - body_center
                features.extend([rel_pos[0], rel_pos[1]])
            else:
                features.extend([0.0, 0.0])
    else:
        features.extend([0.0] * 8)
    
    # 6. SPANS (2 features)
    valid_y = [kps[i][1] for i in range(17) if np.any(kps[i] != 0)]
    valid_x = [kps[i][0] for i in range(17) if np.any(kps[i] != 0)]
    
    if len(valid_y) > 0:
        features.append(max(valid_y) - min(valid_y))
    else:
        features.append(0.0)
    
    if len(valid_x) > 0:
        features.append(max(valid_x) - min(valid_x))
    else:
        features.append(0.0)
    
    return np.array(features, dtype=np.float32)


def preprocess_keypoints(keypoints, frame, conf_thresh=0.5):
    """
    Preprocess keypoints for ENHANCED stance model input
    Returns both raw keypoints and geometric features
    """
    kps = np.array(keypoints).reshape(17, 3).astype(np.float32)
    
    # Confidence filtering
    low_conf_mask = kps[:, 2] < conf_thresh
    kps[low_conf_mask] = 0.0
    
    # Normalize coordinates
    h, w = frame.shape[:2]
    kps[:, 0] /= w
    kps[:, 1] /= h
    
    # Extract raw features (51)
    raw_features = kps.reshape(-1)  # (51,)
    
    # Extract geometric features (51)
    geometric_features = extract_geometric_features(kps)  # (~51,)
    
    # For dual-input model: return as list of [raw, geometric]
    return [raw_features.reshape(1, -1), geometric_features.reshape(1, -1)]


def get_keypoints_from_frame(frame, model_manager):
    """Extract keypoints from frame using detection and pose estimation"""
    try:
        init_default_scope('mmdet')
        #det_result = inference_detector(model_manager.get_detection_model(), frame)
        det_model = model_manager.get_detection_model()
        if model_manager.is_using_onnx('det'):
            det_result = det_model(frame)
        else:
            det_result = inference_detector(det_model, frame)
        pred = det_result.pred_instances
        
        bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
        scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
        labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
        
        person_mask = (labels == 0) & (scores >= 0.3)
        if not np.any(person_mask):
            return None
        
        best_idx = np.argmax(scores[person_mask])
        best_bbox = bboxes[person_mask][best_idx]
        
        person_results = [[int(best_bbox[0]), int(best_bbox[1]),
                          int(best_bbox[2] - best_bbox[0]), 
                          int(best_bbox[3] - best_bbox[1])]]
        
        init_default_scope('mmpose')
        # pose_results = inference_topdown(
        #     model_manager.get_pose_model(), frame, person_results, bbox_format='xywh'
        # )
        
        # if not pose_results or not hasattr(pose_results[0].pred_instances, "keypoints"):
        #     return None
        
        # keypoints_raw = pose_results[0].pred_instances.keypoints[0]
        pose_model = model_manager.get_pose_model()

        if model_manager.is_using_onnx('pose'):
            # Convert xywh to xyxy for ONNX
            x, y, w, h = person_results[0]
            bboxes_xyxy = [[x, y, x+w, y+h]]
            pose_results = pose_model(frame, bboxes_xyxy)
        else:
            pose_results = inference_topdown(
                pose_model, frame, person_results, bbox_format='xywh'
            )

        # Handle both ONNX dict and PyTorch object formats
        if not pose_results:
            return None

        if isinstance(pose_results[0], dict):
            # ONNX format
            keypoints_raw = pose_results[0]['keypoints']
            print(f"[DEBUG-STANCE] ONNX keypoints shape from dict: {keypoints_raw.shape}")  # ADD T
        else:
            # PyTorch format
            if not hasattr(pose_results[0].pred_instances, "keypoints"):
                return None
            keypoints_raw = pose_results[0].pred_instances.keypoints[0]
        #keypoints = keypoints_raw.cpu().numpy() if hasattr(keypoints_raw, 'cpu') else keypoints_raw
        if hasattr(keypoints_raw, 'cpu'):
            keypoints = keypoints_raw.cpu().numpy()
        elif isinstance(keypoints_raw, np.ndarray):
            keypoints = keypoints_raw
        else:
            keypoints = np.array(keypoints_raw)

        # if keypoints.shape[1] == 2:
        #     conf = np.ones((keypoints.shape[0], 1)) * 0.8
        #     keypoints = np.hstack([keypoints, conf])
        # Ensure keypoints are (17, 3)
        if keypoints.shape == (17, 2):
            conf = np.ones((17, 1)) * 0.8
            keypoints = np.hstack([keypoints, conf])
        elif keypoints.shape == (17, 3):
            pass  # Already correct shape
        else:
            print(f"[WARNING] Unexpected keypoints shape: {keypoints.shape}")
            return None
        
        return keypoints
    except Exception as e:
        return None

# =============================================================================
# VISUALIZATION
# =============================================================================
def draw_dual_model_results(frame, result, fps=0, video_info=None, recording=False):
    """Draw comprehensive stats for dual-model classifier"""
    h, w = frame.shape[:2]

    state_colors = {
        ExerciseState.IDLE: (128, 128, 128),
        ExerciseState.DETECTING: (0, 255, 255),
        ExerciseState.VALIDATING: (0, 165, 255),
        ExerciseState.LOCKED: (0, 255, 0),
        ExerciseState.COOLDOWN: (255, 165, 0)
    }

    color = state_colors.get(result['state'], (255, 255, 255))

    # Recording indicator
    if recording:
        import time as time_mod
        if int(time_mod.time() * 2) % 2 == 0:  # Blink every 0.5 seconds
            cv2.circle(frame, (w - 30, 30), 8, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (w - 75, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Main info box
    cv2.rectangle(frame, (10, 10), (w-10, 280), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (w-10, 280), color, 3)
    
    # Exercise name
    cv2.putText(frame, f"Exercise: {result['exercise']}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    # State with context
    state_text = result['state'].value.upper()
    if result['state'] == ExerciseState.LOCKED and result['cooldown_remaining'] < COOLDOWN_FRAMES:
        frames_left = result['cooldown_remaining']
        sec_left = frames_left / FPS_TARGET
        state_text = f"LOCKED ({frames_left}f/{sec_left:.1f}s to change)"
    elif result['state'] == ExerciseState.VALIDATING:
        state_text = f"VALIDATING (LSTM: {result['lstm_buffer_fill']:.0%})"
    elif result['state'] == ExerciseState.COOLDOWN:
        state_text = "READY TO CHANGE"
    
    cv2.putText(frame, f"[{state_text}]", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Confidence scores
    cv2.putText(frame, f"Stance: {result['stance_confidence']:.2%}", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    lstm_color = (0, 255, 0) if result['lstm_confidence'] > 0.6 else (255, 255, 255)
    cv2.putText(frame, f"LSTM: {result['lstm_confidence']:.2%}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, lstm_color, 1)
    
    cv2.putText(frame, f"Hybrid: {result['hybrid_confidence']:.2%}", (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Pattern validation status
    validation_text = "✓ VALIDATED" if result['pattern_validated'] else "○ PENDING"
    validation_color = (0, 255, 0) if result['pattern_validated'] else (200, 200, 200)
    cv2.putText(frame, f"Pattern: {validation_text}", (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, validation_color, 1)
    
    # Reps (when locked or validating)
    if result['state'] in [ExerciseState.LOCKED, ExerciseState.VALIDATING, ExerciseState.COOLDOWN]:
        rep_color = (0, 255, 255) if result['phase'] == "contracted" else (255, 255, 255)
        cv2.putText(frame, f"Reps: {result['rep_count']}", (20, 230),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, rep_color, 2)
        
        cv2.putText(frame, result['phase'].upper(), (20, 260),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, rep_color, 1)
    
    # FPS
    if fps > 0:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Processing FPS indicator
    cv2.putText(frame, f"Processing: {FPS_TARGET}fps", (w - 200, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    # Show excluded exercises if any
    if hasattr(draw_dual_model_results, 'excluded_list') and draw_dual_model_results.excluded_list:
        excluded_text = f"Excluded: {', '.join(draw_dual_model_results.excluded_list)}"
        cv2.putText(frame, excluded_text, (w - 300, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
    
    # Video progress bar (if video source)
    if video_info and 'current_frame' in video_info and 'total_frames' in video_info:
        progress = video_info['current_frame'] / max(video_info['total_frames'], 1)
        bar_width = 300
        bar_height = 10
        bar_x = w - bar_width - 10
        bar_y = h - 45
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        # Progress
        progress_width = int(bar_width * progress)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (0, 255, 0), -1)
        # Border
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (200, 200, 200), 1)
        
        # Progress text
        progress_text = f"{video_info['current_frame']}/{video_info['total_frames']} ({progress:.1%})"
        cv2.putText(frame, progress_text, (bar_x, bar_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return frame

def draw_keypoints(frame, keypoints, conf_thresh=0.5):
    """Draw skeleton keypoints on frame"""
    if keypoints is None:
        return frame
    
    kps = keypoints.reshape(17, 3)
    
    connections = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    for start_idx, end_idx in connections:
        if kps[start_idx, 2] > conf_thresh and kps[end_idx, 2] > conf_thresh:
            start = (int(kps[start_idx, 0]), int(kps[start_idx, 1]))
            end = (int(kps[end_idx, 0]), int(kps[end_idx, 1]))
            cv2.line(frame, start, end, (0, 255, 0), 2)
    
    for i in range(17):
        if kps[i, 2] > conf_thresh:
            cv2.circle(frame, (int(kps[i, 0]), int(kps[i, 1])), 4, (0, 0, 255), -1)
    
    return frame

# =============================================================================
# MAIN INFERENCE LOOP
# =============================================================================
def run_dual_model_inference(source="rtsp", video_path=None, show_skeleton=True, loop_video=True, save_video=True, output_path="output_exercise.mp4"):
    """
    Main inference loop with dual-model classification at 3fps

    Args:
        source: "rtsp", "webcam", or "video"
        video_path: Path to video file (if source="video")
        show_skeleton: Show skeleton overlay
        loop_video: Loop video when it ends (only for video source)
        save_video: Whether to save the output video
        output_path: Path to save the output video
    """
    
    print("\n" + "="*60)
    print("LOADING MODELS...")
    print("="*60)
    
    # Load models
    print("[1/3] Loading stance classifier...")
    stance_model = load_model(STANCE_MODEL_PATH)
    with open(STANCE_ENCODER_PATH, "rb") as f:
        stance_encoder = pickle.load(f)
    print(f"      Classes: {stance_encoder.classes_}")
    
    print("[2/3] Loading LSTM pattern validator...")
    lstm_validator = LSTMPatternValidator(LSTM_MODEL_PATH, LSTM_ENCODER_PATH)
    
    print("[3/3] Loading detection/pose models...")
    model_manager = ModelManager()
    
    # Initialize video source
    stream = None
    cap = None
    video_writer = None

    if source == "rtsp":
        # RTSP Configuration
        username = "Saicharan12"
        password = "Saicharan%40123"
        ip = "192.168.0.131"
        rtsp_url = f"rtsp://{username}:{password}@{ip}:554/stream2"
        
        stream = RTSPStreamHandler(rtsp_url, buffer_size=1, reconnect_delay=2.0)
        
        try:
            stream.start()
            print("[RTSP] Stream started successfully")
        except RuntimeError as e:
            print(f"[ERROR] Failed to start stream: {e}")
            return
    
    elif source == "video":
        if not video_path:
            print("[ERROR] Video path required when source='video'")
            return
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[VIDEO] Loaded: {video_path}")
        print(f"[VIDEO] Total frames: {total_frames}, FPS: {fps:.1f}")
        print(f"[VIDEO] Loop mode: {'ON' if loop_video else 'OFF'}")
    
    elif source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam")
            return
        print("[WEBCAM] Webcam opened successfully")
    
    else:
        print(f"[ERROR] Unknown source: {source}")
        return
    
    print("\n" + "="*60)
    print("DUAL-MODEL EXERCISE CLASSIFIER (3FPS OPTIMIZED)")
    print("="*60)
    print("PRIMARY: Stance Classification (frame-by-frame)")
    print("SECONDARY: LSTM Pattern Recognition (sequence validation)")
    print(f"\nSource: {source.upper()}")
    if source == "video":
        print(f"File: {video_path}")
    print(f"\nProcessing: {FPS_TARGET}fps (every {FRAME_SKIP_INTERVAL}th frame)")
    print(f"Cooldown: {COOLDOWN_FRAMES} frames = {COOLDOWN_FRAMES/FPS_TARGET:.1f}s")
    if save_video:
        print(f"\n📹 Recording: {output_path}")
    print("\nWorkflow:")
    print("1. Stance detector locks exercise")
    print("2. LSTM validates pattern")
    print("3. Count reps during exercise")
    print("4. Cooldown after no reps for 12 frames (4s)")
    print("5. Ready for new stance detection")
    if EXCLUDED_EXERCISES:
        print(f"\n⚠️  EXCLUDED: {', '.join(EXCLUDED_EXERCISES)}")
    print("\nControls:")
    print("  q = Quit")
    print("  s = Toggle skeleton")
    print("  r = Reset classifier")
    print("  i = Show info/stats")
    if source == "video":
        print("  SPACE = Pause/Resume")
    print("="*60 + "\n")
    
    # Initialize classifier
    classifier = DualModelExerciseClassifier(
        stance_model, stance_encoder, lstm_validator,
        lock_frames=20, confidence_threshold=0.7, 
        cooldown_frames=COOLDOWN_FRAMES, validation_threshold=0.6,
        excluded_exercises=EXCLUDED_EXERCISES
    )
    
    # Store excluded list for display
    draw_dual_model_results.excluded_list = EXCLUDED_EXERCISES
    
    # FPS calculation
    fps_start = cv2.getTickCount()
    fps_counter = 0
    fps_display = 0
    
    # Frame management
    frame_skip_count = 0
    max_frame_skip = 5
    current_frame = 0
    paused = False

    # Frame processing counter (for 3fps processing)
    frame_process_counter = 0

    # Flag to indicate if video writer has been initialized
    video_writer_initialized = False

    cv2.namedWindow("Dual-Model Exercise Classifier", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dual-Model Exercise Classifier", 800, 600)
    
    try:
        while True:
            # Handle pause for video
            if paused and source == "video":
                key = cv2.waitKey(100) & 0xFF
                if key == ord(' '):
                    paused = False
                    print("[VIDEO] Resumed")
                elif key == ord('q'):
                    break
                continue
            
            # Read frame based on source
            if source == "rtsp":
                ret, frame = stream.read(timeout=1.0)
            else:
                ret, frame = cap.read()
                if ret and source == "video":
                    current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                # Handle video end
                if source == "video" and not ret:
                    if loop_video:
                        print("[VIDEO] End reached, looping...")
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        current_frame = 0
                        frame_process_counter = 0
                        classifier.reset()
                        continue
                    else:
                        print("[VIDEO] End reached, stopping...")
                        break
            
            if not ret or frame is None:
                frame_skip_count += 1
                
                if frame_skip_count > max_frame_skip:
                    if source == "rtsp":
                        print(f"[WARNING] {frame_skip_count} consecutive frame drops")
                        stats = stream.get_stats()
                        print(f"[STATS] Frames: {stats['frames']}, Errors: {stats['errors']}, "
                              f"Alive: {stats['is_alive']}")
                    else:
                        print(f"[WARNING] {frame_skip_count} consecutive frame read failures")
                    frame_skip_count = 0
                
                time.sleep(0.01)
                continue
            
            frame_skip_count = 0

            # Initialize video writer on first valid frame
            if save_video and not video_writer_initialized and frame is not None:
                frame_height, frame_width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(output_path, fourcc, FPS_TARGET, (frame_width, frame_height))
                video_writer_initialized = True
                print(f"[VIDEO WRITER] Initialized: {output_path} ({frame_width}x{frame_height} @ {FPS_TARGET}fps)")

            # Frame skipping for 3fps processing (process every 10th frame)
            frame_process_counter += 1
            if frame_process_counter % FRAME_SKIP_INTERVAL != 0:
                # Skip this frame - don't process
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] Quitting...")
                    break
                elif key == ord('r'):
                    classifier.reset()
                    frame_process_counter = 0
                    print("[INFO] Classifier reset")
                continue

            # Process frame (only every 10th frame) (classifier handles frame skipping internally)
            keypoints = get_keypoints_from_frame(frame, model_manager)
            result = classifier.update(keypoints, frame)

            # Draw visualizations
            if show_skeleton and keypoints is not None:
                frame = draw_keypoints(frame, keypoints, CONF_THRESH)

            # Prepare video info if video source
            video_info = None
            if source == "video":
                video_info = {
                    'current_frame': current_frame,
                    'total_frames': total_frames
                }

            frame = draw_dual_model_results(frame, result, fps_display, video_info, recording=save_video)

            # Write frame to output video
            if save_video and video_writer is not None:
                video_writer.write(frame)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 10:
                fps_end = cv2.getTickCount()
                fps_display = fps_counter / ((fps_end - fps_start) / cv2.getTickFrequency())
                fps_counter = 0
                fps_start = cv2.getTickCount()
            
            cv2.imshow("Dual-Model Exercise Classifier", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Quitting...")
                break
            elif key == ord('s'):
                show_skeleton = not show_skeleton
                print(f"[INFO] Skeleton: {'ON' if show_skeleton else 'OFF'}")
            elif key == ord('r'):
                classifier.reset()
                print("[INFO] Classifier reset")
            elif key == ord('i'):
                print(f"\n[SYSTEM STATS]")
                print(f"  Source: {source}")
                print(f"  Processing: {FPS_TARGET}fps (every {FRAME_SKIP_INTERVAL}th frame)")
                print(f"  Frames processed: {frame_process_counter // FRAME_SKIP_INTERVAL}")
                print(f"  Cooldown: {COOLDOWN_FRAMES} frames = {COOLDOWN_FRAMES/FPS_TARGET:.1f}s")
                print(f"  Recording: {'ON' if save_video else 'OFF'}")
                if save_video:
                    print(f"  Output file: {output_path}")

                if source == "rtsp":
                    stats = stream.get_stats()
                    print(f"  Stream frames: {stats['frames']}")
                    print(f"  Stream errors: {stats['errors']}")
                    print(f"  Error rate: {stats['error_rate']:.2%}")
                    print(f"  Stream alive: {stats['is_alive']}")
                elif source == "video":
                    print(f"  Current frame: {current_frame} / {total_frames}")
                    print(f"  Progress: {current_frame/total_frames:.1%}")
                    print(f"  Loop mode: {'ON' if loop_video else 'OFF'}")

                print(f"  Display FPS: {fps_display:.1f}")
                print(f"  Current state: {result['state'].value}")
                print(f"  Pattern validated: {result['pattern_validated']}")
                print(f"  LSTM buffer: {result['lstm_buffer_fill']:.0%}")
                if EXCLUDED_EXERCISES:
                    print(f"  Excluded exercises: {', '.join(EXCLUDED_EXERCISES)}")
                print()
            elif key == ord(' ') and source == "video":
                paused = True
                print("[VIDEO] Paused")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")

    finally:
        # Cleanup
        if stream:
            stream.stop()
        if cap:
            cap.release()
        if video_writer is not None:
            video_writer.release()
            print(f"[VIDEO WRITER] Saved to: {output_path}")
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")

# =============================================================================
# ENTRY POINT
# =============================================================================


if __name__ == "__main__":
    # ========== CONFIGURATION ==========
    # Choose your video source:

    # Option 1: RTSP Stream (IP Camera) - Save video
    # run_dual_model_inference(
    #     source="rtsp",
    #     show_skeleton=True,
    #     save_video=True,
    #     output_path="output_rtsp.mp4"
    # )

    # Option 2: Video File - Save video
    run_dual_model_inference(
        source="video",
        video_path=r"D:\GYM 2 data\sets.mov",
        show_skeleton=True,
        loop_video=True,
        save_video=True,
        output_path="output_processed.mp4"
    )

    # Option 3: Webcam - Save video
    # run_dual_model_inference(
    #     source="webcam",
    #     show_skeleton=True,
    #     save_video=True,
    #     output_path="output_webcam.mp4"
    # )

    # Option 4: Disable video saving
    # run_dual_model_inference(
    #     source="rtsp",
    #     show_skeleton=True,
    #     save_video=False
    # )