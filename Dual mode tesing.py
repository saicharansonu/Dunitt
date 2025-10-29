"""
Combined Exercise Classifier with Stance Detection and LSTM Pattern Matching
================================================================================
Two-stage locking mechanism:
1. Stance Detection → Partial Lock (identifies body position)
2. LSTM Pattern Matching → Full Lock (confirms movement pattern)

Features:
- Stance-based exercise filtering
- LSTM pattern validation for rep confirmation
- Compatibility checking between stance and pattern
- Cooldown period for exercise changes
- Automatic stance re-detection on pattern mismatch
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
class Config:
    # Stance Detection Model
    STANCE_MODEL_PATH  = "exercise_classifier_final2.keras"
    STANCE_ENCODER_PATH  = "label_encoder2.pkl"
    
    # LSTM Pattern Model
    LSTM_MODEL_PATH = "lstm/lstm_model_seq4.h5"
    LSTM_ENCODER_PATH = "lstm/label_encoder_reps.pkl"
    LSTM_SEQUENCE_LENGTH = 4
    
    # Thresholds
    STANCE_CONFIDENCE_THRESHOLD = 0.65
    LSTM_CONFIDENCE_THRESHOLD = 0.60
    KEYPOINT_CONF_THRESH = 0.5
    
    # Locking parameters
    STANCE_LOCK_FRAMES = 20  # Frames to lock stance
    PATTERN_LOCK_FRAMES = 15  # Frames to lock pattern
    COOLDOWN_DURATION = 7.0   # Seconds to wait before allowing exercise change
    PATTERN_RETRY_DELAY = 1.5 # Seconds before retrying stance detection
    
    # Stance-Exercise Compatibility
    STANCE_EXERCISES = {
        'bicep': ['bicep curls', 'triceps pushdown'],
        'biceps': ['bicep curls', 'triceps pushdown'],
        'shoulder': ['shoulder press'],
        'shoulders': ['shoulder press'],
        'chest': ['chest press', 'chest fly'],
        'back': ['lat pulldown', 'rowing', 'facepulls'],
        'lat': ['lat pulldown', 'rowing', 'facepulls'],
        'latpulldown': ['lat pulldown', 'rowing', 'facepulls'],
    }

# =============================================================================
# EXERCISE STATES
# =============================================================================
class ExerciseState(Enum):
    """State machine for exercise classification"""
    IDLE = "idle"                    # No detection yet
    STANCE_DETECTING = "detecting_stance"  # Detecting stance
    STANCE_LOCKED = "stance_locked"        # Stance locked, waiting for pattern
    PATTERN_MATCHING = "pattern_matching"  # Validating LSTM pattern
    FULLY_LOCKED = "fully_locked"          # Both stance and pattern confirmed
    COOLDOWN = "cooldown"                  # Resting period to change exercise
    PATTERN_RETRY = "pattern_retry"        # Pattern mismatch, retrying stance

# =============================================================================
# STANCE DETECTOR
# =============================================================================
class StanceDetector:
    """Detects body stance/position for exercise classification"""
    
    def __init__(self, model_path, encoder_path, confidence_threshold=0.65):
        self.confidence_threshold = confidence_threshold
        
        # Load stance classification model
        print(f"[STANCE] Loading model: {model_path}")
        self.model = load_model(model_path)
        
        # Load label encoder
        print(f"[STANCE] Loading encoder: {encoder_path}")
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"[STANCE] Initialized with {len(self.label_encoder.classes_)} classes")
    
    def normalize_keypoints(self, keypoints):
        """Normalize keypoints for stance model"""
        if keypoints is None or len(keypoints) != 51:
            return None
        
        kps = keypoints.reshape(17, 3)
        
        # Check essential points
        essential_indices = [5, 6, 11, 12]  # shoulders and hips
        for idx in essential_indices:
            if kps[idx, 2] < 0.3:
                return None
        
        # Calculate body center
        shoulder_center = (kps[5, :2] + kps[6, :2]) / 2
        hip_center = (kps[11, :2] + kps[12, :2]) / 2
        body_center = (shoulder_center + hip_center) / 2
        
        # Calculate body scale
        shoulder_width = np.linalg.norm(kps[5, :2] - kps[6, :2])
        torso_height = np.linalg.norm(shoulder_center - hip_center)
        body_scale = (shoulder_width + torso_height) / 2
        
        if body_scale < 10:
            return None
        
        # Normalize
        normalized = []
        for i in range(17):
            if kps[i, 2] > 0.3:
                norm_x = (kps[i, 0] - body_center[0]) / body_scale
                norm_y = (kps[i, 1] - body_center[1]) / body_scale
                normalized.extend([norm_x, norm_y, kps[i, 2]])
            else:
                normalized.extend([0.0, 0.0, 0.0])
        
        return np.array(normalized)
    
    def detect_stance(self, keypoints):
        """
        Detect stance from keypoints
        
        Returns:
            (stance_name, confidence) or (None, 0.0)
        """
        normalized = self.normalize_keypoints(keypoints)
        if normalized is None:
            return None, 0.0
        
        # Predict
        features = normalized.reshape(1, -1)
        predictions = self.model.predict(features, verbose=0)
        
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx])
        
        if confidence < self.confidence_threshold:
            return None, confidence
        
        stance = self.label_encoder.inverse_transform([predicted_idx])[0]
        return stance, confidence

# =============================================================================
# PATTERN MATCHER (LSTM)
# =============================================================================
class PatternMatcher:
    """LSTM-based pattern matching for exercise validation"""
    
    def __init__(self, model_path, encoder_path, sequence_length, confidence_threshold=0.60):
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        
        # Load LSTM model
        print(f"[PATTERN] Loading LSTM model: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        
        # Load label encoder
        print(f"[PATTERN] Loading encoder: {encoder_path}")
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"[PATTERN] Initialized with sequence length {sequence_length}")
        
        # Buffer for sequences
        self.keypoint_buffer = deque(maxlen=sequence_length)
        self.prediction_history = deque(maxlen=5)
    
    def normalize_keypoints(self, keypoints, frame_width, frame_height):
        """Normalize keypoints for LSTM model (frame-aware)"""
        try:
            kps = keypoints.reshape(17, 3)
            
            # Essential points
            left_shoulder = kps[5]
            right_shoulder = kps[6]
            left_hip = kps[11]
            right_hip = kps[12]
            
            # Validity check
            essential_points = [left_shoulder, right_shoulder, left_hip, right_hip]
            if not all(kp[2] > 0.3 for kp in essential_points):
                return None
            
            # Normalize to frame dimensions
            frame_norm = kps.copy()
            frame_norm[:, 0] = kps[:, 0] / frame_width
            frame_norm[:, 1] = kps[:, 1] / frame_height
            
            # Body reference points
            shoulder_center = (frame_norm[5, :2] + frame_norm[6, :2]) / 2
            hip_center = (frame_norm[11, :2] + frame_norm[12, :2]) / 2
            body_center = (shoulder_center + hip_center) / 2
            
            # Body measurements
            shoulder_width = np.linalg.norm(frame_norm[5, :2] - frame_norm[6, :2])
            torso_height = np.linalg.norm(shoulder_center - hip_center)
            
            if shoulder_width < 0.01 or torso_height < 0.01:
                return None
            
            # Normalize relative to body
            normalized = []
            for kp in frame_norm:
                if kp[2] > 0.3:
                    norm_x = (kp[0] - body_center[0]) / shoulder_width
                    norm_y = (kp[1] - body_center[1]) / torso_height
                    normalized.extend([norm_x, norm_y, kp[2]])
                else:
                    normalized.extend([0.0, 0.0, 0.0])
            
            return np.array(normalized)
            
        except Exception:
            return None
    
    def add_frame(self, keypoints, frame_width, frame_height):
        """Add frame to buffer"""
        normalized = self.normalize_keypoints(keypoints, frame_width, frame_height)
        if normalized is not None:
            self.keypoint_buffer.append(normalized)
    
    def match_pattern(self, expected_exercise=None):
        """
        Match pattern from buffered sequence
        
        Args:
            expected_exercise: Expected exercise name from stance (for validation)
        
        Returns:
            (exercise_name, confidence, matches_expected) or (None, 0.0, False)
        """
        # Need full sequence
        if len(self.keypoint_buffer) < self.sequence_length:
            return None, 0.0, False
        
        # Prepare sequence
        sequence = np.array(list(self.keypoint_buffer)).reshape(1, self.sequence_length, -1)
        
        # Predict
        predictions = self.model.predict(sequence, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx])
        
        if confidence < self.confidence_threshold:
            return None, confidence, False
        
        predicted_exercise = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        # Smooth predictions
        self.prediction_history.append(predicted_exercise)
        
        # Check if matches expected
        matches_expected = True
        if expected_exercise is not None:
            matches_expected = self._check_compatibility(expected_exercise, predicted_exercise)
        
        return predicted_exercise, confidence, matches_expected
    
    def _check_compatibility(self, stance_exercise, pattern_exercise):
        """Check if pattern matches the expected stance"""
        # Normalize names for comparison
        stance_lower = stance_exercise.lower()
        pattern_lower = pattern_exercise.lower()
        
        # Direct match
        if stance_lower == pattern_lower:
            return True
        
        # Check if pattern is in stance's compatible exercises
        for stance_key, compatible_exercises in Config.STANCE_EXERCISES.items():
            if stance_key in stance_lower:
                for compatible in compatible_exercises:
                    if compatible.lower() in pattern_lower:
                        return True
        
        return False
    
    def reset_buffer(self):
        """Clear the buffer"""
        self.keypoint_buffer.clear()
        self.prediction_history.clear()

# =============================================================================
# REP COUNTER
# =============================================================================
class RepCounter:
    """Count reps based on elbow angles"""
    
    def __init__(self, contracted_threshold=90, extended_threshold=150):
        self.contracted_threshold = contracted_threshold
        self.extended_threshold = extended_threshold
        self.phase = "extended"
        self.rep_count = 0
        
    def calculate_angle(self, shoulder, elbow, wrist):
        """Calculate angle at elbow"""
        try:
            v1 = shoulder[:2] - elbow[:2]
            v2 = wrist[:2] - elbow[:2]
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            
            return angle
        except:
            return None
    
    def update(self, keypoints):
        """Update rep count based on keypoints"""
        if keypoints is None or len(keypoints) != 51:
            return self.rep_count, self.phase
        
        kps = keypoints.reshape(17, 3)
        
        # Calculate both elbow angles
        left_angle = self.calculate_angle(kps[5], kps[7], kps[9])
        right_angle = self.calculate_angle(kps[6], kps[8], kps[10])
        
        if left_angle is None or right_angle is None:
            return self.rep_count, self.phase
        
        # Use average angle
        avg_angle = (left_angle + right_angle) / 2
        
        # State machine
        if self.phase == "extended" and avg_angle < self.contracted_threshold:
            self.phase = "contracted"
        elif self.phase == "contracted" and avg_angle > self.extended_threshold:
            self.phase = "extended"
            self.rep_count += 1
        
        return self.rep_count, self.phase
    
    def reset(self):
        """Reset counter"""
        self.rep_count = 0
        self.phase = "extended"

# =============================================================================
# COMBINED CLASSIFIER
# =============================================================================
class CombinedExerciseClassifier:
    """Two-stage exercise classifier with stance detection and pattern matching"""
    
    def __init__(self, stance_detector, pattern_matcher):
        self.stance_detector = stance_detector
        self.pattern_matcher = pattern_matcher
        self.rep_counter = RepCounter()
        
        # State management
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.stance_exercise = None
        self.pattern_exercise = None
        
        self.stance_confidence = 0.0
        self.pattern_confidence = 0.0
        
        # Timing
        self.stance_lock_time = 0
        self.pattern_lock_time = 0
        self.cooldown_start = 0
        self.pattern_retry_time = 0
        self.last_movement_time = time.time()
        
        # Counters
        self.stance_consistent_frames = 0
        self.pattern_consistent_frames = 0
        
        # Movement detection
        self.angle_history = deque(maxlen=10)
        
    def _detect_movement(self, keypoints):
        """Check if person is actively moving"""
        if keypoints is None or len(keypoints) != 51:
            return False
        
        kps = keypoints.reshape(17, 3)
        
        # Calculate elbow angles
        left_angle = self._calculate_angle(kps[5], kps[7], kps[9])
        right_angle = self._calculate_angle(kps[6], kps[8], kps[10])
        
        if left_angle is None or right_angle is None:
            return False
        
        avg_angle = (left_angle + right_angle) / 2
        self.angle_history.append(avg_angle)
        
        if len(self.angle_history) < 5:
            return False
        
        # Check angle variation
        angle_range = max(self.angle_history) - min(self.angle_history)
        is_moving = angle_range > 15
        
        if is_moving:
            self.last_movement_time = time.time()
        
        return is_moving
    
    def _calculate_angle(self, shoulder, elbow, wrist):
        """Helper to calculate angle"""
        try:
            v1 = shoulder[:2] - elbow[:2]
            v2 = wrist[:2] - elbow[:2]
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        except:
            return None
    
    def _get_compatible_exercises(self, stance):
        """Get list of compatible exercises for a stance"""
        stance_lower = stance.lower()
        for key, exercises in Config.STANCE_EXERCISES.items():
            if key in stance_lower:
                return exercises
        return []
    
    def update(self, keypoints, frame):
        """
        Update classifier with new frame
        
        Returns:
            (exercise, stance_conf, pattern_conf, rep_count, phase, state, cooldown_remaining)
        """
        current_time = time.time()
        frame_height, frame_width = frame.shape[:2]
        
        # Detect movement
        is_moving = self._detect_movement(keypoints)
        time_since_movement = current_time - self.last_movement_time
        
        # State machine
        if self.state == ExerciseState.IDLE:
            self._handle_idle_state(keypoints, is_moving)
        
        elif self.state == ExerciseState.STANCE_DETECTING:
            self._handle_stance_detecting(keypoints, is_moving)
        
        elif self.state == ExerciseState.STANCE_LOCKED:
            self._handle_stance_locked(keypoints, frame_width, frame_height, is_moving)
        
        elif self.state == ExerciseState.PATTERN_MATCHING:
            self._handle_pattern_matching(keypoints, frame_width, frame_height, is_moving)
        
        elif self.state == ExerciseState.FULLY_LOCKED:
            self._handle_fully_locked(keypoints, time_since_movement)
        
        elif self.state == ExerciseState.COOLDOWN:
            self._handle_cooldown(current_time)
        
        elif self.state == ExerciseState.PATTERN_RETRY:
            self._handle_pattern_retry(current_time, keypoints, is_moving)
        
        # Calculate cooldown remaining
        cooldown_remaining = 0
        if self.state == ExerciseState.FULLY_LOCKED:
            cooldown_remaining = max(0, Config.COOLDOWN_DURATION - time_since_movement)
        
        # Update rep counter if fully locked
        if self.state == ExerciseState.FULLY_LOCKED:
            self.rep_counter.update(keypoints)
        
        return (
            self.locked_exercise or self.stance_exercise or "Detecting...",
            self.stance_confidence,
            self.pattern_confidence,
            self.rep_counter.rep_count,
            self.rep_counter.phase,
            self.state,
            cooldown_remaining
        )
    
    def _handle_idle_state(self, keypoints, is_moving):
        """Handle IDLE state"""
        if is_moving:
            self.state = ExerciseState.STANCE_DETECTING
            print("[STATE] → STANCE_DETECTING")
    
    def _handle_stance_detecting(self, keypoints, is_moving):
        """Handle STANCE_DETECTING state"""
        stance, confidence = self.stance_detector.detect_stance(keypoints)
        
        if stance is not None:
            self.stance_confidence = confidence
            
            # Check consistency
            if stance == self.stance_exercise:
                self.stance_consistent_frames += 1
            else:
                self.stance_exercise = stance
                self.stance_consistent_frames = 1
            
            # Lock stance if consistent
            if self.stance_consistent_frames >= Config.STANCE_LOCK_FRAMES:
                self.state = ExerciseState.STANCE_LOCKED
                self.stance_lock_time = time.time()
                self.pattern_matcher.reset_buffer()
                compatible = self._get_compatible_exercises(stance)
                print(f"[STATE] → STANCE_LOCKED: {stance} (compatible: {compatible})")
        else:
            self.stance_consistent_frames = 0
    
    def _handle_stance_locked(self, keypoints, frame_width, frame_height, is_moving):
        """Handle STANCE_LOCKED state"""
        # Add frames to pattern buffer
        self.pattern_matcher.add_frame(keypoints, frame_width, frame_height)
        
        # Try to match pattern
        if len(self.pattern_matcher.keypoint_buffer) >= Config.LSTM_SEQUENCE_LENGTH:
            self.state = ExerciseState.PATTERN_MATCHING
            print("[STATE] → PATTERN_MATCHING")
    
    def _handle_pattern_matching(self, keypoints, frame_width, frame_height, is_moving):
        """Handle PATTERN_MATCHING state"""
        # Continue adding frames
        self.pattern_matcher.add_frame(keypoints, frame_width, frame_height)
        
        # Match pattern
        pattern, confidence, matches = self.pattern_matcher.match_pattern(self.stance_exercise)
        
        if pattern is not None:
            self.pattern_confidence = confidence
            
            if matches:
                # Pattern matches stance - check consistency
                if pattern == self.pattern_exercise:
                    self.pattern_consistent_frames += 1
                else:
                    self.pattern_exercise = pattern
                    self.pattern_consistent_frames = 1
                
                # Fully lock if consistent
                if self.pattern_consistent_frames >= Config.PATTERN_LOCK_FRAMES:
                    self.state = ExerciseState.FULLY_LOCKED
                    self.locked_exercise = pattern
                    self.rep_counter.reset()
                    print(f"[STATE] → FULLY_LOCKED: {pattern}")
            else:
                # Pattern doesn't match stance - retry
                print(f"[WARNING] Pattern mismatch: stance={self.stance_exercise}, pattern={pattern}")
                self.state = ExerciseState.PATTERN_RETRY
                self.pattern_retry_time = time.time()
                print("[STATE] → PATTERN_RETRY")
        else:
            self.pattern_consistent_frames = 0
    
    def _handle_fully_locked(self, keypoints, time_since_movement):
        """Handle FULLY_LOCKED state"""
        # Check if user has been resting long enough to change exercise
        if time_since_movement >= Config.COOLDOWN_DURATION:
            self.state = ExerciseState.COOLDOWN
            self.cooldown_start = time.time()
            print("[STATE] → COOLDOWN (Ready to change exercise)")
    
    def _handle_cooldown(self, current_time):
        """Handle COOLDOWN state"""
        # User can change exercise now - wait for new movement
        if current_time - self.last_movement_time < 1.0:  # Movement detected
            self.reset()
            print("[STATE] → IDLE (Exercise change)")
    
    def _handle_pattern_retry(self, current_time, keypoints, is_moving):
        """Handle PATTERN_RETRY state"""
        # Wait before retrying stance detection
        if current_time - self.pattern_retry_time >= Config.PATTERN_RETRY_DELAY:
            self.stance_exercise = None
            self.pattern_exercise = None
            self.stance_consistent_frames = 0
            self.pattern_consistent_frames = 0
            self.pattern_matcher.reset_buffer()
            self.state = ExerciseState.STANCE_DETECTING
            print("[STATE] → STANCE_DETECTING (Retry)")
    
    def reset(self):
        """Reset the classifier"""
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.stance_exercise = None
        self.pattern_exercise = None
        self.stance_confidence = 0.0
        self.pattern_confidence = 0.0
        self.stance_consistent_frames = 0
        self.pattern_consistent_frames = 0
        self.pattern_matcher.reset_buffer()
        self.rep_counter.reset()
        self.angle_history.clear()
        print("[RESET] Classifier reset")

# =============================================================================
# VISUALIZATION
# =============================================================================
def draw_results(frame, exercise, stance_conf, pattern_conf, rep_count, phase, state, cooldown):
    """Draw classification results on frame"""
    h, w = frame.shape[:2]
    
    # State colors
    state_colors = {
        ExerciseState.IDLE: (128, 128, 128),
        ExerciseState.STANCE_DETECTING: (0, 255, 255),
        ExerciseState.STANCE_LOCKED: (255, 165, 0),
        ExerciseState.PATTERN_MATCHING: (255, 255, 0),
        ExerciseState.FULLY_LOCKED: (0, 255, 0),
        ExerciseState.COOLDOWN: (0, 165, 255),
        ExerciseState.PATTERN_RETRY: (255, 0, 255)
    }
    
    color = state_colors.get(state, (255, 255, 255))
    
    # Background
    cv2.rectangle(frame, (10, 10), (w-10, 240), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (w-10, 240), color, 3)
    
    # Exercise name
    cv2.putText(frame, f"Exercise: {exercise}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    # State
    state_text = state.value.upper().replace('_', ' ')
    if state == ExerciseState.FULLY_LOCKED and cooldown < Config.COOLDOWN_DURATION:
        state_text = f"LOCKED - Rest {cooldown:.1f}s to change"
    elif state == ExerciseState.COOLDOWN:
        state_text = "READY TO CHANGE"
    
    cv2.putText(frame, f"[{state_text}]", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Confidences
    cv2.putText(frame, f"Stance: {stance_conf:.2%}", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Pattern: {pattern_conf:.2%}", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Reps
    if state in [ExerciseState.FULLY_LOCKED, ExerciseState.COOLDOWN]:
        rep_color = (0, 255, 255) if phase == "contracted" else (255, 255, 255)
        cv2.putText(frame, f"Reps: {rep_count}", (20, 190),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, rep_color, 2)
        cv2.putText(frame, phase.upper(), (20, 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, rep_color, 1)
    
    return frame

def draw_keypoints(frame, keypoints, conf_thresh=0.5):
    """Draw skeleton on frame"""
    if keypoints is None:
        return frame
    
    if len(keypoints) == 34:  # Only x,y coordinates
        kps = keypoints.reshape(17, 2)
        # Add default confidence column
        kps = np.column_stack([kps, np.ones(17)])
    elif len(keypoints) == 51:  # x,y,confidence
        kps = keypoints.reshape(17, 3)
    else:
        return frame  # Invalid size
        
    # Connections
    connections = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    for start, end in connections:
        if kps[start, 2] > conf_thresh and kps[end, 2] > conf_thresh:
            pt1 = (int(kps[start, 0]), int(kps[start, 1]))
            pt2 = (int(kps[end, 0]), int(kps[end, 1]))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
    
    for i in range(17):
        if kps[i, 2] > conf_thresh:
            cv2.circle(frame, (int(kps[i, 0]), int(kps[i, 1])), 4, (0, 0, 255), -1)
    
    return frame

# =============================================================================
# POSE EXTRACTION
# =============================================================================
def get_keypoints_from_frame(frame, model_manager):
    """Extract keypoints from frame"""
    try:
        print("[DEBUG] Starting keypoint extraction...")
        
        # Detection
        init_default_scope('mmdet')
        det_model = model_manager.get_detection_model()
        result = inference_detector(det_model, frame)
        pred = result.pred_instances
        
        bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
        scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
        labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
        
        print(f"[DEBUG] Detected {len(bboxes)} objects")
        
        # Find best person
        person_mask = (labels == 0) & (scores >= 0.3)
        print(f"[DEBUG] Found {np.sum(person_mask)} persons")
        
        if not np.any(person_mask):
            print("[DEBUG] No person detected!")
            return None
        
        best_idx = np.argmax(scores[person_mask])
        bbox = bboxes[person_mask][best_idx]
        print(f"[DEBUG] Best person bbox: {bbox}, score: {scores[person_mask][best_idx]:.2f}")
        
        # Pose estimation
        init_default_scope('mmpose')
        pose_model = model_manager.get_pose_model()
        x1, y1, x2, y2 = map(int, bbox)
        person_results = [[x1, y1, x2-x1, y2-y1]]
        
        pose_results = inference_topdown(pose_model, frame, person_results, bbox_format='xywh')
        #print(f"[DEBUG] Pose results: {len(pose_results)}")
        
        if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
            kp_raw = pose_results[0].pred_instances.keypoints[0]
            kp = kp_raw.cpu().numpy() if hasattr(kp_raw, 'cpu') else kp_raw
            #print(f"[DEBUG] Keypoints shape: {kp.shape}")
            
            # Ensure proper format
            if kp.shape[1] == 2:
                confidence = np.ones((kp.shape[0], 1))
                kp = np.concatenate([kp, confidence], axis=1)
            
            #print(f"[DEBUG] Final keypoints shape: {kp.flatten().shape}")
            return kp.flatten()
        
        print("[DEBUG] No keypoints in pose results!")
        return None
    
    except Exception as e:
        print(f"[DEBUG ERROR] {e}")
        import traceback
        traceback.print_exc()
        return None

# =============================================================================
# MAIN INFERENCE LOOP
# =============================================================================
def run_combined_inference(camera_id=0, show_skeleton=True):
    """Run combined stance + pattern classifier"""
    
    print("\n" + "="*70)
    print("COMBINED EXERCISE CLASSIFIER")
    print("Stance Detection + LSTM Pattern Matching")
    print("="*70)
    print("\nHow it works:")
    print("1. Detects stance (body position)")
    print("2. Locks stance when consistent")
    print("3. Validates with LSTM pattern matching")
    print("4. Fully locks when pattern matches stance")
    print("5. Rest 7 seconds to change exercise")
    print("\nControls: q=Quit | s=Skeleton | r=Reset")
    print("="*70 + "\n")
    
    # Initialize models
    print("[INIT] Loading models...")
    model_manager = ModelManager()
    
    stance_detector = StanceDetector(
        Config.STANCE_MODEL_PATH,
        Config.STANCE_ENCODER_PATH,
        Config.STANCE_CONFIDENCE_THRESHOLD
    )
    
    pattern_matcher = PatternMatcher(
        Config.LSTM_MODEL_PATH,
        Config.LSTM_ENCODER_PATH,
        Config.LSTM_SEQUENCE_LENGTH,
        Config.LSTM_CONFIDENCE_THRESHOLD
    )
    
    classifier = CombinedExerciseClassifier(stance_detector, pattern_matcher)
    
    # Open camera
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        return
    
    cv2.namedWindow("Combined Classifier", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Combined Classifier", 800, 600)
    
    fps_counter = 0
    fps_start = cv2.getTickCount()
    fps_display = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract keypoints
            keypoints = get_keypoints_from_frame(frame, model_manager)

            # if keypoints is None:
            #     print("[WARNING] No keypoints detected this frame")
            #     # Draw a message on frame
            #     cv2.putText(frame, "NO PERSON DETECTED", (50, 50),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            # else:
            #     print(f"[INFO] Keypoints detected: shape {keypoints.shape}")

            # Update classifier
            exercise, stance_conf, pattern_conf, reps, phase, state, cooldown = classifier.update(keypoints, frame)
            
            # Draw visualizations
            if show_skeleton and keypoints is not None:
                frame = draw_keypoints(frame, keypoints)
            
            frame = draw_results(frame, exercise, stance_conf, pattern_conf, reps, phase, state, cooldown)
            
            # FPS
            fps_counter += 1
            if fps_counter >= 10:
                fps_end = cv2.getTickCount()
                fps_display = fps_counter / ((fps_end - fps_start) / cv2.getTickFrequency())
                fps_counter = 0
                fps_start = cv2.getTickCount()
            
            cv2.putText(frame, f"FPS: {fps_display:.1f}", (frame.shape[1] - 120, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Combined Classifier", frame)
            
            # Keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                show_skeleton = not show_skeleton
            elif key == ord('r'):
                classifier.reset()
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")

# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    run_combined_inference(camera_id=0, show_skeleton=True)