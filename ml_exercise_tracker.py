"""
ML-Based Exercise Tracker for Multi-Camera Multi-Person System
Integrates stance classification with movement-based locking
Supports: bicep curls, triceps pushdown, shoulder press, lat pulldown, face pulls, chest press, rowing
"""

import cv2
import numpy as np
import pickle
import time
import threading
from collections import deque, Counter, defaultdict
from enum import Enum
from datetime import datetime, date
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import load_model

from config import Config

# =============================================================================
# EXERCISE STATES
# =============================================================================
class ExerciseState(Enum):
    """Possible states for the exercise classifier"""
    IDLE = "idle"
    DETECTING = "detecting"
    LOCKED = "locked"
    COOLDOWN = "cooldown"

# =============================================================================
# MOVEMENT DETECTOR
# =============================================================================
class MovementDetector:
    """Detect if person is actively moving or resting"""
    
    def __init__(self, movement_threshold=15, stability_frames=10):
        self.movement_threshold = movement_threshold
        self.stability_frames = stability_frames
        self.angle_history = deque(maxlen=stability_frames)
        
    def is_moving(self, left_elbow, right_elbow):
        """Check if significant movement is happening"""
        avg_angle = (left_elbow + right_elbow) / 2
        self.angle_history.append(avg_angle)
        
        if len(self.angle_history) < self.stability_frames:
            return True  # Assume moving if not enough data
        
        angles = list(self.angle_history)
        angle_range = max(angles) - min(angles)
        
        return angle_range > self.movement_threshold
    
    def reset(self):
        """Reset movement history"""
        self.angle_history.clear()

# =============================================================================
# REP COUNTER
# =============================================================================
class MLRepCounter:
    """ML-based rep counter with exercise-specific thresholds"""
    
    def __init__(self):
        self.reset()

        self.exercise_angle_methods = {
            'bicep curls': self.calculate_elbow_angles,
            'triceps pushdown': self.calculate_elbow_angles,
            'shoulder press': self.calculate_shoulder_angles,
            'lat pulldown': self.calculate_elbow_angles,
            'chest press': self.calculate_elbow_angles,
            'face pulls': self.calculate_elbow_angles,
            'rowing': self.calculate_elbow_angles,
        }
        
        # Exercise-specific angle thresholds
        self.exercise_thresholds = {
            'bicep curls': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'triceps pushdown': {'min_angle': 30, 'max_angle': 170, 'range_threshold': 70},
            'shoulder press': {'min_angle': 30, 'max_angle': 180, 'range_threshold': 80},
            'lat pulldown': {'min_angle': 40, 'max_angle': 180, 'range_threshold': 70},
            'chest press': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'face pulls': {'min_angle': 60, 'max_angle': 160, 'range_threshold': 50},
            'rowing': {'min_angle': 50, 'max_angle': 160, 'range_threshold': 60},
        }
        
    def reset(self):
        """Reset rep counter"""
        self.rep_count = 0
        self.current_phase = "extended"
        self.angle_history = deque(maxlen=10)
        
    def calculate_elbow_angles(self, keypoints):
        """Calculate elbow angles - handles both (17,2) and (17,3) formats"""
        try:
            # Handle different formats
            if keypoints.ndim == 2:
                if keypoints.shape == (17, 2):
                    # Add default confidence scores
                    kps = keypoints.copy()
                    conf = np.ones((17, 1)) * 0.9
                    kps = np.hstack([kps, conf])
                elif keypoints.shape == (17, 3):
                    kps = keypoints
                else:
                    #print(f"[ANGLE-CALC] Unexpected shape: {keypoints.shape}")
                    return 150.0, 150.0
            else:
                #print(f"[ANGLE-CALC] Wrong dimensions: {keypoints.ndim}")
                return 150.0, 150.0
            
            # Now kps is guaranteed to be (17, 3)
            # Left elbow: shoulder(5) -> elbow(7) -> wrist(9)
            left_angle = self.calculate_angle(kps, 5, 7, 9, conf_threshold=0.1)
            
            # Right elbow: shoulder(6) -> elbow(8) -> wrist(10)
            right_angle = self.calculate_angle(kps, 6, 8, 10, conf_threshold=0.1)
            
            # Handle None values
            if left_angle is None and right_angle is None:
                return 150.0, 150.0
            
            if left_angle is None:
                left_angle = right_angle
            if right_angle is None:
                right_angle = left_angle
            
            #print(f"[ANGLE-CALC] Left: {left_angle:.1f}°, Right: {right_angle:.1f}°")
            return left_angle, right_angle
            
        except Exception as e:
            #print(f"[ANGLE-CALC] Error: {e}")
            import traceback
            traceback.print_exc()
            return 150.0, 150.0

    def calculate_shoulder_angles(self, keypoints):
        """Calculate shoulder angles - handles both (17,2) and (17,3) formats"""
        try:
            # Handle different formats
            if keypoints.ndim == 2:
                if keypoints.shape == (17, 2):
                    # Add default confidence scores
                    kps = keypoints.copy()
                    conf = np.ones((17, 1)) * 0.9
                    kps = np.hstack([kps, conf])
                elif keypoints.shape == (17, 3):
                    kps = keypoints
                else:
                    #print(f"[SHOULDER-ANGLE] Unexpected shape: {keypoints.shape}")
                    return 150.0, 150.0
            else:
                #print(f"[SHOULDER-ANGLE] Wrong dimensions: {keypoints.ndim}")
                return 150.0, 150.0
            
            # Left side: hip(11) -> shoulder(5) -> elbow(7)
            left_angle = self.calculate_angle(kps, 11, 5, 7, conf_threshold=0.1)
            
            # Right side: hip(12) -> shoulder(6) -> elbow(8)  
            right_angle = self.calculate_angle(kps, 12, 6, 8, conf_threshold=0.1)
            
            # Handle None values
            if left_angle is None and right_angle is None:
                return 150.0, 150.0
            
            if left_angle is None:
                left_angle = right_angle
            if right_angle is None:
                right_angle = left_angle
            
            #print(f"[SHOULDER-ANGLE] Left: {left_angle:.1f}°, Right: {right_angle:.1f}°")
            return left_angle, right_angle
            
        except Exception as e:
            #print(f"[SHOULDER-ANGLE] Error: {e}")
            import traceback
            traceback.print_exc()
            return 150.0, 150.0

    def calculate_angle(self, kps, p1, p2, p3, conf_threshold=0.1):
        """
        Calculate angle - ASSUMES kps is (17, 3)
        Lower confidence threshold to 0.1
        """
        try:
            # Check confidence (very low threshold now)
            if not all(kps[i, 2] > conf_threshold for i in [p1, p2, p3]):
                print(f"[ANGLE] Low conf for points {p1},{p2},{p3}: "
                    f"{kps[p1,2]:.2f}, {kps[p2,2]:.2f}, {kps[p3,2]:.2f}")
                return None
            
            v1 = np.array(kps[p1][:2]) - np.array(kps[p2][:2])
            v2 = np.array(kps[p3][:2]) - np.array(kps[p2][:2])
            
            dot = np.dot(v1, v2)
            norms = np.linalg.norm(v1) * np.linalg.norm(v2)
            
            if norms == 0:
                #print(f"[ANGLE] Zero norm for points {p1},{p2},{p3}")
                return None
            
            cos_angle = np.clip(dot / norms, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            
            return angle
            
        except Exception as e:
            #print(f"[ANGLE] Error: {e}")
            return None   
    def update(self, exercise, keypoints):
        """Update with exercise-specific angle calculation"""
        if exercise not in self.exercise_thresholds:
            print('[Debug] NO Exercise Detected')
            return self.rep_count, self.current_phase, False
        
        #print(keypoints)
        #print(f'[Debug] Exercise Detected & Locked {exercise}')
        # Get the appropriate angle calculation method
        angle_method = self.exercise_angle_methods.get(exercise, self.calculate_elbow_angles)
        
        # Calculate angles using exercise-specific method
        left_angle, right_angle = angle_method(keypoints)
        avg_angle = (left_angle + right_angle) / 2
        
        #print(f"Calculating for exercise {exercise}")
        #print(f"Left: {left_angle:.1f}°, Right: {right_angle:.1f}°, Avg: {avg_angle:.1f}°")
        
        self.angle_history.append(avg_angle)
        #print(self.angle_history)
        
        if len(self.angle_history) < 5:
            return self.rep_count, self.current_phase, False
        
        thresholds = self.exercise_thresholds[exercise]
        rep_completed = False
        
        recent_angles = list(self.angle_history)[-5:]
        current_min = min(recent_angles)
        current_max = max(recent_angles)
        angle_range = current_max - current_min
        
        #print(f"[REP-DEBUG] {exercise}: Angle={avg_angle:.1f}°, Range(5fr)={angle_range:.1f}°, Phase={self.current_phase}")
        
        # Rest of the update logic stays the same...
        if avg_angle < thresholds['min_angle'] + 20 and self.current_phase == "extended":
            self.current_phase = "contracted"
            #print(f"[REP-PHASE] → CONTRACTED")
            
        elif avg_angle > thresholds['max_angle'] - 20 and self.current_phase == "contracted":
            if angle_range >= thresholds['range_threshold']:
                self.rep_count += 1
                self.current_phase = "extended"
                rep_completed = True
                print(f"[REP-COMPLETE] ✅ Rep #{self.rep_count}")
            else:
                self.current_phase = "extended"
        
        return self.rep_count, self.current_phase, rep_completed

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
# SINGLE PERSON EXERCISE CLASSIFIER
# =============================================================================
class PersonExerciseClassifier:
    """Exercise classifier for a single person with movement-based locking"""
    
    def __init__(self, model, label_encoder, global_id, camera_id,
                 lock_frames=5, confidence_threshold=0.7, cooldown_duration=7.0):
        """
        Initialize classifier for one person
        
        Args:
            model: TensorFlow model for exercise classification
            label_encoder: Label encoder for exercise classes
            global_id: Global ID of person
            camera_id: Camera ID
            lock_frames: Frames needed for consistent detection before locking
            confidence_threshold: Minimum confidence for detection
            cooldown_duration: Seconds to rest before allowing exercise change
        """
        self.model = model
        self.label_encoder = label_encoder
        self.global_id = global_id
        self.camera_id = camera_id
        self.lock_frames = lock_frames
        self.confidence_threshold = confidence_threshold
        self.cooldown_duration = cooldown_duration
        
        # State
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.locked_confidence = 0.0
        self.detection_buffer = deque(maxlen=lock_frames)
        
        # Movement and cooldown
        self.movement_detector = MovementDetector(movement_threshold=15, stability_frames=10)
        self.cooldown_start_time = None
        
        # Rep counter
        self.rep_counter = MLRepCounter()
        
        # Smoothing
        self.prediction_smoother = PredictionSmoother(window_size=5)
        
        # Metrics tracking
        self.session_start_time = None
        self.total_reps = 0
        self.exercise_history = []  # [(exercise, reps, duration)]
        
    def preprocess_keypoints(self, keypoints, frame_width, frame_height, conf_thresh=0.3):
        """
        Preprocess keypoints with frame-based normalization
        MUST pass frame_width and frame_height every time
        """
        try:
            # Handle different input shapes
            if keypoints.ndim == 1:
                if len(keypoints) == 34:  # (17, 2) flattened
                    kps = keypoints.reshape(17, 2)
                    conf = np.ones((17, 1)) * 0.8
                    kps = np.hstack([kps, conf])
                elif len(keypoints) == 51:  # (17, 3) flattened
                    kps = keypoints.reshape(17, 3)
                else:
                    print(f"[ML-PREPROCESS] Unexpected shape: {len(keypoints)}")
                    return None
            elif keypoints.ndim == 2:
                if keypoints.shape == (17, 2):
                    conf = np.ones((17, 1)) * 0.8
                    kps = np.hstack([keypoints, conf])
                elif keypoints.shape == (17, 3):
                    kps = keypoints
                else:
                    print(f"[ML-PREPROCESS] Unexpected shape: {keypoints.shape}")
                    return None
            else:
                print(f"[ML-PREPROCESS] Wrong dimensions: {keypoints.ndim}")
                return None
            
            kps = kps.astype(np.float32)
            
            # CRITICAL: Normalize by frame dimensions
            if frame_width and frame_height and frame_width > 0 and frame_height > 0:
                # Normalize x by width, y by height
                kps[:, 0] = kps[:, 0] / frame_width
                kps[:, 1] = kps[:, 1] / frame_height
                
                # Only log occasionally
                if np.random.random() < 0.01:  # 1% of frames
                    print(f"[ML-NORM] {self.camera_id} ID {self.global_id}: "
                        f"Frame {frame_width}x{frame_height}, "
                        f"Sample: ({kps[0,0]:.3f}, {kps[0,1]:.3f})")
            else:
                print(f"[ML-NORM] WARNING: Invalid dimensions {frame_width}x{frame_height}")
                return None
            
            # Zero out low confidence keypoints
            low_conf_mask = kps[:, 2] < conf_thresh
            kps[low_conf_mask] = 0.0
            
            return kps.reshape(1, -1)
            
        except Exception as e:
            print(f"[ML-PREPROCESS] Error: {e}")
            return None
        
    def update(self, keypoints, current_frame, frame_width, frame_height):
        """
        Update classifier - only allows exercise change during rest periods
        
        Args:
            keypoints: Detected keypoints (17, 3)
            current_frame: Current frame number
            
        Returns:
            Dict with exercise info: {
                'exercise': str,
                'confidence': float,
                'rep_count': int,
                'phase': str,
                'state': ExerciseState,
                'cooldown_remaining': float,
                'is_locked': bool,
                'rep_completed': bool
            }
        """
        if keypoints is None or frame_width is None or frame_height is None:
            return self._get_default_result()

        
        # Calculate elbow angles for movement detection
        left_angle, right_angle = self.rep_counter.calculate_elbow_angles(keypoints)
        is_moving = self.movement_detector.is_moving(left_angle, right_angle)
        
        # Preprocess and predict
        X_input = self.preprocess_keypoints(keypoints, frame_width, frame_height)
        if X_input is None:
            return self._get_default_result()
        
        try:
            pred_probs = self.model.predict(X_input, verbose=0)[0]
            #print(pred_probs)
            pred_probs = self.prediction_smoother.update(pred_probs)
            
            pred_class_idx = np.argmax(pred_probs)
            pred_exercise = self.label_encoder.inverse_transform([pred_class_idx])[0]
            #print(pred_exercise)
            confidence = pred_probs[pred_class_idx]
        except Exception as e:
            print(f"[ML-PREDICT] Error: {e}")
            return self._get_default_result()
        
        exercise_name_mapping = {
            'biceps': 'bicep curls',
            'shoulder': 'shoulder press',
            'chest': 'chest press',
            'facepulls': 'face pulls',
            'triceps': 'triceps pushdown',
            'back': 'lat pulldown',
        }

        pred_exercise = exercise_name_mapping.get(pred_exercise.lower(), pred_exercise.lower())
        
        cooldown_remaining = 0.0
        rep_completed = False
        
        # State machine
        if self.state == ExerciseState.IDLE:
            if confidence > self.confidence_threshold and pred_exercise != "idle":
                self.state = ExerciseState.DETECTING
                self.detection_buffer.clear()
                print(f"[ML-DETECT] {self.camera_id} Global ID {self.global_id}: Detecting {pred_exercise}")
                
        elif self.state == ExerciseState.DETECTING:
            if confidence > self.confidence_threshold:
                self.detection_buffer.append(pred_exercise)
                #print(pred_exercise)
            # Lock if consistent
            if len(self.detection_buffer) >= self.lock_frames:
                most_common = Counter(self.detection_buffer).most_common(1)[0]
                if most_common[1] >= self.lock_frames * 0.8:
                    self.locked_exercise = most_common[0]
                    self.locked_confidence = confidence
                    self.state = ExerciseState.LOCKED
                    self.rep_counter.reset()
                    self.movement_detector.reset()
                    self.session_start_time = time.time()
                    print(f"[ML-LOCKED] {self.camera_id} Global ID {self.global_id}: LOCKED on {self.locked_exercise}")
                    
        elif self.state == ExerciseState.LOCKED:
            # Count reps for locked exercise
            rep_count, phase, rep_completed = self.rep_counter.update(
                self.locked_exercise, keypoints
            )
            
            if rep_completed:
                self.total_reps += 1
                print(f"[ML-REP] {self.camera_id} Global ID {self.global_id}: {self.locked_exercise} - Rep {rep_count}")
            
            # Only allow exercise change when NOT moving
            if not is_moving:
                if self.cooldown_start_time is None:
                    self.cooldown_start_time = time.time()
                    print(f"[ML-REST] {self.camera_id} Global ID {self.global_id}: Rest detected - Cooldown started")
                
                elapsed = time.time() - self.cooldown_start_time
                cooldown_remaining = max(0, self.cooldown_duration - elapsed)
                
                # Cooldown complete
                if elapsed >= self.cooldown_duration:
                    self.state = ExerciseState.COOLDOWN
                    print(f"[ML-COOLDOWN] {self.camera_id} Global ID {self.global_id}: Can change exercise")
            else:
                # Person is moving - stay locked
                self.cooldown_start_time = None
                cooldown_remaining = self.cooldown_duration
            
            return {
                'exercise': self.locked_exercise,
                'confidence': self.locked_confidence,
                'rep_count': self.rep_counter.rep_count,
                'phase': self.rep_counter.current_phase,
                'state': self.state,
                'cooldown_remaining': cooldown_remaining,
                'is_locked': True,
                'rep_completed': rep_completed,
                'total_session_reps': self.total_reps
            }
            
        elif self.state == ExerciseState.COOLDOWN:
            # In cooldown - can detect new exercise
            if confidence > self.confidence_threshold and pred_exercise != self.locked_exercise:
                # Save session
                if self.session_start_time and self.rep_counter.rep_count > 0:
                    session_duration = time.time() - self.session_start_time
                    self.exercise_history.append({
                        'exercise': self.locked_exercise,
                        'reps': self.rep_counter.rep_count,
                        'duration': session_duration,
                        'timestamp': datetime.now()
                    })
                
                print(f"[ML-SESSION-END] {self.camera_id} Global ID {self.global_id}: "
                      f"{self.locked_exercise} - Total reps: {self.rep_counter.rep_count}")
                
                # Start new detection
                self.state = ExerciseState.DETECTING
                self.locked_exercise = None
                self.cooldown_start_time = None
                self.session_start_time = None
                self.detection_buffer.clear()
                self.detection_buffer.append(pred_exercise)
            elif not is_moving:
                # Still resting in same exercise
                pass
            else:
                # Started moving again with same exercise
                self.state = ExerciseState.LOCKED
                self.cooldown_start_time = None
                print(f"[ML-RESUME] {self.camera_id} Global ID {self.global_id}: Resumed {self.locked_exercise}")
        
        # Return current state
        exercise = self.locked_exercise if self.locked_exercise else pred_exercise
        conf = self.locked_confidence if self.locked_exercise else confidence
        
        return {
            'exercise': exercise,
            'confidence': conf,
            'rep_count': self.rep_counter.rep_count,
            'phase': self.rep_counter.current_phase,
            'state': self.state,
            'cooldown_remaining': cooldown_remaining,
            'is_locked': self.locked_exercise is not None,
            'rep_completed': rep_completed,
            'total_session_reps': self.total_reps
        }
    
    def _get_default_result(self):
        """Return default result when no person detected"""
        return {
            'exercise': 'No Person',
            'confidence': 0.0,
            'rep_count': 0,
            'phase': 'extended',
            'state': self.state,
            'cooldown_remaining': 0.0,
            'is_locked': False,
            'rep_completed': False,
            'total_session_reps': self.total_reps
        }
    
    def reset(self):
        """Manual reset"""
        if self.rep_counter.rep_count > 0:
            print(f"[ML-RESET] {self.camera_id} Global ID {self.global_id}: "
                  f"Manual reset - Total reps: {self.rep_counter.rep_count}")
        
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.locked_confidence = 0.0
        self.detection_buffer.clear()
        self.cooldown_start_time = None
        self.session_start_time = None
        self.rep_counter.reset()
        self.movement_detector.reset()
        self.prediction_smoother.reset()
    
    def get_session_summary(self):
        """Get summary of completed exercise sessions"""
        return {
            'global_id': self.global_id,
            'camera_id': self.camera_id,
            'total_reps': self.total_reps,
            'current_exercise': self.locked_exercise,
            'current_reps': self.rep_counter.rep_count,
            'exercise_history': self.exercise_history
        }

# =============================================================================
# MULTI-PERSON ML EXERCISE MANAGER
# =============================================================================
class MLExerciseManager:
    """Manages ML-based exercise classification for multiple people across cameras"""
    
    def __init__(self, face_recognition_manager=None):
        """
        Initialize ML Exercise Manager
        
        Args:
            face_recognition_manager: Reference to face recognition manager
        """
        self.face_recognition_manager = face_recognition_manager
        
        # Load ML model
        print("[ML-INIT] Loading ML exercise classification model...")
        try:
            model_path = Path(Config.ML_MODEL_PATH)
            label_encoder_path = Path(Config.ML_LABEL_ENCODER_PATH)
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            if not label_encoder_path.exists():
                raise FileNotFoundError(f"Label encoder not found: {label_encoder_path}")
            
            self.model = load_model(str(model_path))
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            print(f"[ML-INIT] Model loaded successfully")
            print(f"[ML-INIT] Supported exercises: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"[ML-INIT] ERROR loading model: {e}")
            raise
        
        # Track classifiers per person per camera
        # Structure: {camera_id: {global_id: PersonExerciseClassifier}}
        self.classifiers = defaultdict(dict)
        
        # Exercise metrics per person per camera
        # Structure: {global_id: {camera_id: {...metrics...}}}
        self.arm_metrics = defaultdict(lambda: defaultdict(lambda: self._init_arm_metrics()))
        
        # Thread safety
        self.lock = threading.Lock()
        
        print("[ML-INIT] ML Exercise Manager initialized")
    
    def _init_arm_metrics(self):
        """Initialize arm exercise metrics structure"""
        return {
            # ML-specific fields
            'current_exercise': 'unknown',
            'exercise_state': ExerciseState.IDLE,
            'is_locked': False,
            'confidence': 0.0,
            'phase': 'extended',
            
            # Rep tracking
            'total_exercise_reps': 0,
            'current_set_reps': 0,
            'total_sets': 0,
            
            # Exercise-specific rep counts
            'bicep_curls_reps': 0,
            'triceps_pushdown_reps': 0,
            'shoulder_press_reps': 0,
            'lat_pulldown_reps': 0,
            'face_pulls_reps': 0,
            'chest_press_reps': 0,
            'rowing_reps': 0,
            
            # Calories
            'calories_burned': 0.0,
            
            # Timing
            'last_rep_frame': 0,
            'session_start_time': None,
            
            # Legacy compatibility
            'casual_movements': 0
        }
    
    def _get_or_create_classifier(self, global_id, camera_id):
        """Get existing classifier or create new one for person/camera"""
        with self.lock:
            if global_id not in self.classifiers[camera_id]:
                self.classifiers[camera_id][global_id] = PersonExerciseClassifier(
                    model=self.model,
                    label_encoder=self.label_encoder,
                    global_id=global_id,
                    camera_id=camera_id,
                    lock_frames=Config.ML_LOCK_FRAMES,
                    confidence_threshold=Config.ML_CONFIDENCE_THRESHOLD,
                    cooldown_duration=Config.ML_COOLDOWN_DURATION
                )
                print(f"[ML-CLASSIFIER] Created new classifier for Global ID {global_id} on {camera_id}")
            
            return self.classifiers[camera_id][global_id]
    
    def update_arm_exercise(self, global_id, camera_id, keypoints, current_frame,frame_width, frame_height):
        """
        Update arm exercise tracking using ML classifier
        
        Args:
            global_id: Global ID of person
            camera_id: Camera ID
            keypoints: Person's keypoints (17, 3)
            current_frame: Current frame number
            
        Returns:
            Dict with exercise information
        """
        # Get or create classifier for this person/camera
        classifier = self._get_or_create_classifier(global_id, camera_id)
        
        # Update classifier
        result = classifier.update(keypoints, current_frame, frame_width, frame_height)
        
        # Update metrics
        metrics = self.arm_metrics[global_id][camera_id]
        
        # Update from ML result
        metrics['current_exercise'] = result['exercise']
        metrics['exercise_state'] = result['state']
        metrics['is_locked'] = result['is_locked']
        metrics['confidence'] = result['confidence']
        metrics['phase'] = result['phase']
        
        # Update rep count

        if result['rep_completed']:
            metrics['total_exercise_reps'] += 1
            metrics['current_set_reps'] += 1
            
            # Update exercise-specific counter
            exercise_key = result['exercise'].lower().replace(' ', '_') + '_reps'
            
            # Debug: Show what key we're trying to update
            print(f"[ML-REP-UPDATE] {camera_id} ID {global_id}: "
                f"Exercise='{result['exercise']}' → Key='{exercise_key}'")
            
            if exercise_key in metrics:
                metrics[exercise_key] += 1
                print(f"[ML-REP-UPDATE] ✅ Updated {exercise_key} = {metrics[exercise_key]}")
            else:
                print(f"[ML-REP-UPDATE] ❌ KEY NOT FOUND! Available keys: {list(metrics.keys())}")
            
            # Calculate calories (simple formula)
            calories_per_rep = Config.ARM_CALORIES_PER_REP.get(
                result['exercise'].lower().replace(' ', '_'), 0.5
            )
            metrics['calories_burned'] += calories_per_rep
            
            metrics['last_rep_frame'] = current_frame
        
        # Return result for display
        return result
    
    def get_arm_metrics(self):
        """Get all arm exercise metrics - compatible with existing system"""
        with self.lock:
            return dict(self.arm_metrics)
    
    def get_exercise_status(self, global_id, camera_id):
        """Get current exercise status for person on camera"""
        if global_id in self.classifiers.get(camera_id, {}):
            classifier = self.classifiers[camera_id][global_id]
            return classifier.get_session_summary()
        return None
    
    def finalize_incomplete_sets(self):
        """Finalize all incomplete exercise sessions"""
        print("[ML-FINALIZE] Finalizing all exercise sessions...")
        
        with self.lock:
            for camera_id, camera_classifiers in self.classifiers.items():
                for global_id, classifier in camera_classifiers.items():
                    summary = classifier.get_session_summary()
                    if summary['current_reps'] > 0:
                        print(f"[ML-FINALIZE] {camera_id} Global ID {global_id}: "
                              f"{summary['current_exercise']} - {summary['current_reps']} reps")
    
    def print_ml_exercise_summary(self):
        """Print summary of ML-tracked exercises"""
        print("\n" + "="*80)
        print("ML EXERCISE TRACKING SUMMARY")
        print("="*80)
        
        with self.lock:
            for camera_id in sorted(self.classifiers.keys()):
                print(f"\n{camera_id}:")
                for global_id in sorted(self.classifiers[camera_id].keys()):
                    metrics = self.arm_metrics[global_id][camera_id]
                    classifier = self.classifiers[camera_id][global_id]
                    summary = classifier.get_session_summary()
                    
                    display_name = self.face_recognition_manager.get_display_name(global_id) if self.face_recognition_manager else f"Person {global_id}"
                    
                    print(f"  {display_name} (Global ID {global_id}):")
                    print(f"    Total Exercise Reps: {metrics['total_exercise_reps']}")
                    print(f"    Calories Burned: {metrics['calories_burned']:.1f}")
                    print(f"    Current Exercise: {metrics['current_exercise']}")
                    
                    # Per-exercise breakdown
                    exercise_counts = {
                        'Bicep Curls': metrics['bicep_curls_reps'],
                        'Triceps Pushdown': metrics['triceps_pushdown_reps'],
                        'Shoulder Press': metrics['shoulder_press_reps'],
                        'Lat Pulldown': metrics['lat_pulldown_reps'],
                        'Face Pulls': metrics['face_pulls_reps'],
                        'Chest Press': metrics['chest_press_reps'],
                        'Rowing': metrics['rowing_reps']
                    }
                    
                    active_exercises = {k: v for k, v in exercise_counts.items() if v > 0}
                    if active_exercises:
                        print(f"    Exercise Breakdown:")
                        for ex_name, reps in active_exercises.items():
                            print(f"      - {ex_name}: {reps} reps")
        
        print("="*80)
