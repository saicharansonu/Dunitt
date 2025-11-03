"""
Dual-Model Exercise Classifier: Stance Detection + LSTM Pattern Recognition
===========================================================================
Adapted for multi-person real-time tracking in production environment.

Features:
- Per-person state management (IDLE → DETECTING → LOCKED → VALIDATING → COOLDOWN)
- Primary: Stance classifier with frame-based locking
- Secondary: LSTM pattern recognition for validation
- Hybrid confidence scoring
- Real-time rep counting with validation
- Frame-based cooldown (configurable)
- Per-person exercise tracking

Workflow per person:
1. Stance detection → 2. Partial lock → 3. LSTM pattern verification
4. Count reps → 5. Check frames without reps (cooldown)
6. If no reps for N frames → ready for new stance
"""


import numpy as np
import pickle
from collections import deque
from enum import Enum
import tensorflow as tf
from tensorflow.keras.models import load_model


# =============================================================================
# CONFIGURATION
# =============================================================================
# Model paths (hardcoded)
# STANCE_MODEL_PATH = "exercise_classifier_final2.keras"
# STANCE_ENCODER_PATH = "label_encoder2.pkl"
STANCE_MODEL_PATH = "Stance training/exercise_classifier_enhanced.keras"  # or "best_exercise_model_enhanced.keras"
STANCE_ENCODER_PATH = "Stance training/label_encoder_enhanced.pkl"

LSTM_MODEL_PATH = "lstm/lstm_model_seq4.h5"
LSTM_ENCODER_PATH = "lstm/label_encoder_reps.pkl"

# Pattern recognition settings
SEQUENCE_LENGTH = 4  # Frames for LSTM
FEATURES_PER_FRAME = 51  # 17 keypoints * 3


# Cooldown frames (default: 12 frames = 4 seconds at 3fps)
DEFAULT_COOLDOWN_FRAMES = 12
DEFAULT_LOCK_FRAMES = 5
PARTIAL_LOCK_FRAMES = 5

# Confidence thresholds
DEFAULT_CONFIDENCE_THRESHOLD = 0.7
DEFAULT_VALIDATION_THRESHOLD = 0.6

# Stance to exercise mapping
STANCE_EXERCISES = {
    'bicep': ['bicep curls', 'triceps pushdown'],
    'biceps': ['bicep curls', 'triceps pushdown'],
    'triceps': ['triceps pushdown', 'bicep curls', 'None'],
    'tricep': ['triceps pushdown', 'bicep curls', 'None'],
    'shoulder': ['shoulder press', 'lat pulldown'],
    'shoulders': ['shoulder press', 'lat pulldown'],
    'facepulls': ['facepulls'],
    'chest': ['chest', 'chest press', 'chest fly'],
    'back': ['lat pulldown', 'rowing'],
    'lat': ['lat pulldown', 'rowing'],
    'latpulldown': ['lat pulldown', 'rowing', 'facepulls'],
}

# Exercise to muscle group mapping
EXERCISE_MUSCLE_GROUPS = {
    'bicep curls': 'biceps',
    'triceps pushdown': 'triceps',
    'shoulder press': 'shoulders',
    'lat pulldown': 'back',
    'chest press': 'chest',
    'chest fly': 'chest',
    'chest': 'chest',
    'rowing': 'back',
    'facepulls': 'shoulders',
    'hammer curl': 'biceps',
    'concentration curl': 'biceps',
    'overhead extension': 'triceps',
    'lateral raise': 'shoulders',
}

# Calories per rep (rough estimates)
CALORIES_PER_REP = {
    'bicep curls': 0.3,
    'triceps pushdown': 0.3,
    'shoulder press': 0.5,
    'lat pulldown': 0.6,
    'chest press': 0.5,
    'chest fly': 0.4,
    'chest': 0.5,
    'rowing': 0.6,
    'facepulls': 0.3,
    'hammer curl': 0.3,
    'concentration curl': 0.3,
    'overhead extension': 0.3,
    'lateral raise': 0.3,
}

# Excluded exercises (can be configured)
DEFAULT_EXCLUDED_EXERCISES = ['rowing', 'idle']

# =============================================================================
# GEOMETRIC FEATURE EXTRACTION (for dual-input stance model)
# =============================================================================
def extract_geometric_features(kps):
    """
    Extract rich geometric features from keypoints:
    - Joint angles
    - Bone lengths (distances between connected joints)
    - Body part ratios
    - Symmetry features
    - Spatial relationships
    
    Must produce exactly 50 features to match the trained model
    """
    features = []
    
    # Helper functions
    def calculate_angle(p1, p2, p3):
        """Calculate angle at point p2 formed by p1-p2-p3"""
        if np.any(p1 == 0) or np.any(p2 == 0) or np.any(p3 == 0):
            return 0.0
        
        v1 = p1[:2] - p2[:2]
        v2 = p3[:2] - p2[:2]
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def calculate_distance(p1, p2):
        """Calculate Euclidean distance between two points"""
        if np.any(p1 == 0) or np.any(p2 == 0):
            return 0.0
        return np.linalg.norm(p1[:2] - p2[:2])
    
    # COCO Keypoint connections (17 keypoints)
    SKELETON_CONNECTIONS = [
        (0, 1), (0, 2),      # nose to eyes
        (1, 3), (2, 4),      # eyes to ears
        (0, 5), (0, 6),      # nose to shoulders
        (5, 6),              # shoulders
        (5, 7), (7, 9),      # left arm
        (6, 8), (8, 10),     # right arm
        (5, 11), (6, 12),    # shoulders to hips
        (11, 12),            # hips
        (11, 13), (13, 15),  # left leg
        (12, 14), (14, 16)   # right leg
    ]
    
    # --- 1. BONE LENGTHS (18 features) ---
    bone_lengths = []
    for i, j in SKELETON_CONNECTIONS:
        dist = calculate_distance(kps[i], kps[j])
        bone_lengths.append(dist)
    features.extend(bone_lengths)
    
    # --- 2. JOINT ANGLES (10 features) ---
    joint_angles = []
    
    # Left arm angles
    joint_angles.append(calculate_angle(kps[5], kps[7], kps[9]))   # left shoulder-elbow-wrist
    # Right arm angles
    joint_angles.append(calculate_angle(kps[6], kps[8], kps[10]))  # right shoulder-elbow-wrist
    
    # Left leg angles
    joint_angles.append(calculate_angle(kps[11], kps[13], kps[15])) # left hip-knee-ankle
    # Right leg angles
    joint_angles.append(calculate_angle(kps[12], kps[14], kps[16])) # right hip-knee-ankle
    
    # Shoulder angles (shoulder-shoulder-hip)
    joint_angles.append(calculate_angle(kps[5], kps[6], kps[12]))   # left shoulder-right shoulder-right hip
    joint_angles.append(calculate_angle(kps[6], kps[5], kps[11]))   # right shoulder-left shoulder-left hip
    
    # Hip angles (hip-hip-knee)
    joint_angles.append(calculate_angle(kps[11], kps[12], kps[14])) # left hip-right hip-right knee
    joint_angles.append(calculate_angle(kps[12], kps[11], kps[13])) # right hip-left hip-left knee
    
    # Torso angles
    joint_angles.append(calculate_angle(kps[5], kps[11], kps[13]))  # left shoulder-left hip-left knee
    joint_angles.append(calculate_angle(kps[6], kps[12], kps[14]))  # right shoulder-right hip-right knee
    
    features.extend(joint_angles)
    
    # --- 3. BODY PART RATIOS (7 features) ---
    ratios = []
    
    # Torso dimensions
    shoulder_width = calculate_distance(kps[5], kps[6])
    hip_width = calculate_distance(kps[11], kps[12])
    torso_height = (calculate_distance(kps[5], kps[11]) + calculate_distance(kps[6], kps[12])) / 2
    
    if torso_height > 1e-6:
        ratios.append(shoulder_width / torso_height)
        ratios.append(hip_width / torso_height)
    else:
        ratios.extend([0.0, 0.0])
    
    if shoulder_width > 1e-6:
        ratios.append(hip_width / shoulder_width)
    else:
        ratios.append(0.0)
    
    # Limb ratios
    left_arm_len = calculate_distance(kps[5], kps[7]) + calculate_distance(kps[7], kps[9])
    right_arm_len = calculate_distance(kps[6], kps[8]) + calculate_distance(kps[8], kps[10])
    left_leg_len = calculate_distance(kps[11], kps[13]) + calculate_distance(kps[13], kps[15])
    right_leg_len = calculate_distance(kps[12], kps[14]) + calculate_distance(kps[14], kps[16])
    
    if torso_height > 1e-6:
        ratios.append(left_arm_len / torso_height)
        ratios.append(right_arm_len / torso_height)
        ratios.append(left_leg_len / torso_height)
        ratios.append(right_leg_len / torso_height)
    else:
        ratios.extend([0.0, 0.0, 0.0, 0.0])
    
    features.extend(ratios)
    
    # --- 4. SYMMETRY FEATURES (5 features) ---
    symmetry = []
    
    # Arm symmetry
    if left_arm_len + right_arm_len > 1e-6:
        symmetry.append(abs(left_arm_len - right_arm_len) / (left_arm_len + right_arm_len))
    else:
        symmetry.append(0.0)
    
    # Leg symmetry
    if left_leg_len + right_leg_len > 1e-6:
        symmetry.append(abs(left_leg_len - right_leg_len) / (left_leg_len + right_leg_len))
    else:
        symmetry.append(0.0)
    
    # Vertical alignment (x-coordinate differences)
    symmetry.append(abs(kps[5][0] - kps[6][0]))  # shoulders
    symmetry.append(abs(kps[11][0] - kps[12][0]))  # hips
    symmetry.append(abs(kps[13][0] - kps[14][0]))  # knees
    
    features.extend(symmetry)
    
    # --- 5. CENTER OF MASS & SPATIAL FEATURES (8 features) ---
    spatial = []
    
    # Body center (average of shoulders and hips)
    valid_points = []
    for idx in [5, 6, 11, 12]:
        if np.any(kps[idx] != 0):
            valid_points.append(kps[idx][:2])
    
    if len(valid_points) > 0:
        body_center = np.mean(valid_points, axis=0)
        
        # Relative positions to body center
        for idx in [9, 10, 15, 16]:  # wrists and ankles
            if np.any(kps[idx] != 0):
                rel_pos = kps[idx][:2] - body_center
                spatial.extend([rel_pos[0], rel_pos[1]])
            else:
                spatial.extend([0.0, 0.0])
    else:
        spatial.extend([0.0] * 8)
    
    features.extend(spatial)
    
    # --- 6. VERTICAL & HORIZONTAL SPANS (2 features) ---
    spans = []
    
    # Vertical span (head to feet)
    valid_y = [kps[i][1] for i in range(17) if np.any(kps[i] != 0)]
    if len(valid_y) > 0:
        spans.append(max(valid_y) - min(valid_y))
    else:
        spans.append(0.0)
    
    # Horizontal span (left to right extent)
    valid_x = [kps[i][0] for i in range(17) if np.any(kps[i] != 0)]
    if len(valid_x) > 0:
        spans.append(max(valid_x) - min(valid_x))
    else:
        spans.append(0.0)
    
    features.extend(spans)
    
    # Total: 18 + 10 + 7 + 5 + 8 + 2 = 50 features
    return np.array(features, dtype=np.float32)

# =============================================================================
# MOVEMENT DETECTOR
# =============================================================================
class MovementDetector:
    """Detect if person is actively moving (for LSTM validation timing)"""
    
    def __init__(self, movement_threshold=12, stability_frames=8):
        self.movement_threshold = movement_threshold
        self.stability_frames = stability_frames
        self.angle_history = deque(maxlen=stability_frames)
        self.position_history = deque(maxlen=stability_frames)
        
    def is_moving(self, left_elbow, right_elbow, keypoints=None):
            """Check if significant movement is happening"""
            avg_angle = (left_elbow + right_elbow) / 2
            self.angle_history.append(avg_angle)
            
            # Track wrist positions for better movement detection
            if keypoints is not None:
                try:
                    kps_array = np.array(keypoints, dtype=np.float32)
                    
                    # Handle different formats
                    if kps_array.shape == (17, 2):
                        kps = kps_array
                    elif kps_array.shape == (17, 3):
                        kps = kps_array[:, :2]  # Take only x, y
                    elif kps_array.shape == (34,) or kps_array.size == 34:
                        kps = kps_array.reshape(17, 2)
                    elif kps_array.shape == (51,) or kps_array.size == 51:
                        kps = kps_array.reshape(17, 3)[:, :2]
                    else:
                        kps = None
                    
                    if kps is not None:
                        left_wrist = kps[9][:2]  # Left wrist
                        right_wrist = kps[10][:2]  # Right wrist
                        avg_wrist_pos = (left_wrist + right_wrist) / 2
                        self.position_history.append(avg_wrist_pos)
                except Exception as e:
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
            'chest press': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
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
            # Handle different keypoint formats
            kps_array = np.array(keypoints, dtype=np.float32)
            
            # DEBUG: Log input shape
            if not hasattr(self, '_logged_kp_shape'):
                print(f"[DEBUG-ELBOW] Input keypoints shape: {kps_array.shape}")
                print(f"[DEBUG-ELBOW] Input keypoints size: {kps_array.size}")
                self._logged_kp_shape = True
            
            if kps_array.shape == (17, 2):
                # Add confidence scores
                conf = np.ones((17, 1), dtype=np.float32) * 0.8
                kps = np.hstack([kps_array, conf])
            elif kps_array.shape == (17, 3):
                kps = kps_array
            elif kps_array.shape == (34,) or kps_array.size == 34:
                kps = kps_array.reshape(17, 2)
                conf = np.ones((17, 1), dtype=np.float32) * 0.8
                kps = np.hstack([kps, conf])
            elif kps_array.shape == (51,) or kps_array.size == 51:
                kps = kps_array.reshape(17, 3)
            else:
                print(f"[DEBUG-ELBOW] ⚠️ Unexpected shape: {kps_array.shape}, returning defaults")
                return 150.0, 150.0
            
            kps = kps.reshape(17, 3)
            
            # DEBUG: Check if keypoints have valid confidence
            if not hasattr(self, '_logged_confidence'):
                print(f"[DEBUG-ELBOW] Keypoint confidences: {kps[:, 2]}")
                print(f"[DEBUG-ELBOW] Left shoulder (5): {kps[5]}")
                print(f"[DEBUG-ELBOW] Left elbow (7): {kps[7]}")
                print(f"[DEBUG-ELBOW] Left wrist (9): {kps[9]}")
                self._logged_confidence = True
            
            def calculate_angle(p1, p2, p3):
                """Calculate angle between three points"""
                # Check confidence threshold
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
            
            left_angle = calculate_angle(5, 7, 9)  # shoulder-elbow-wrist
            right_angle = calculate_angle(6, 8, 10)
            
            return left_angle, right_angle
            
        except Exception as e:
            print(f"[ERROR] Angle calculation failed: {e}")
            import traceback
            traceback.print_exc()
            return 150.0, 150.0
            
    # def update(self, exercise, keypoints):
    #     """Update rep count and return (rep_count, phase, rep_completed)"""
    #     if exercise not in self.exercise_thresholds:
    #         return self.rep_count, self.current_phase, False
        
    #     left_angle, right_angle = self.calculate_elbow_angles(keypoints)
    #     avg_angle = (left_angle + right_angle) / 2
    #     self.angle_history.append(avg_angle)
        
    #     if len(self.angle_history) < 3:
    #         return self.rep_count, self.current_phase, False
        
    #     thresholds = self.exercise_thresholds[exercise]
    #     rep_completed = False
        
    #     recent_angles = list(self.angle_history)[-30:]
    #     current_min = min(recent_angles)
    #     current_max = max(recent_angles)
    #     angle_range = current_max - current_min
        
    #     # Detect contraction phase
    #     if avg_angle < thresholds['min_angle'] + 20 and self.current_phase == "extended":
    #         self.current_phase = "contracted"
            
    #     # Detect extension phase and count rep
    #     elif avg_angle > thresholds['max_angle'] - 20 and self.current_phase == "contracted":
    #         if angle_range >= thresholds['range_threshold']:
    #             self.rep_count += 1
    #             self.current_phase = "extended"
    #             rep_completed = True
    #             print(f"[REP] Rep {self.rep_count} - Range: {angle_range:.1f}°")
    #         else:
    #             self.current_phase = "extended"
        
    #     return self.rep_count, self.current_phase, rep_completed

    def update(self, exercise, keypoints):
        """Update rep count and return (rep_count, phase, rep_completed)"""
        if exercise not in self.exercise_thresholds:
            return self.rep_count, self.current_phase, False
        
        left_angle, right_angle = self.calculate_elbow_angles(keypoints)
        avg_angle = (left_angle + right_angle) / 2
        self.angle_history.append(avg_angle)
        
        # REDUCED from 5 to 3
        if len(self.angle_history) < 3:
            return self.rep_count, self.current_phase, False
        
        thresholds = self.exercise_thresholds[exercise]
        rep_completed = False
        
        recent_angles = list(self.angle_history)[-30:]
        current_min = min(recent_angles)
        current_max = max(recent_angles)
        angle_range = current_max - current_min
        
        # FIX: Initialize phase based on current angle if this is first detection
        if len(self.angle_history) == 3 and self.rep_count == 0:
            if avg_angle < (thresholds['min_angle'] + thresholds['max_angle']) / 2:
                self.current_phase = "contracted"
                print(f"[REP-INIT] Starting in contracted phase (angle: {avg_angle:.1f}°)")
            else:
                self.current_phase = "extended"
                print(f"[REP-INIT] Starting in extended phase (angle: {avg_angle:.1f}°)")
        
        # Detect contraction phase
        if avg_angle < thresholds['min_angle'] + 20 and self.current_phase == "extended":
            self.current_phase = "contracted"
            print(f"[REP-PHASE] Contracted at {avg_angle:.1f}°")
            
        # Detect extension phase and count rep
        elif avg_angle > thresholds['max_angle'] - 20 and self.current_phase == "contracted":
            if angle_range >= thresholds['range_threshold']:
                self.rep_count += 1
                self.current_phase = "extended"
                rep_completed = True
                print(f"[REP] Rep {self.rep_count} - Range: {angle_range:.1f}°")
            else:
                self.current_phase = "extended"
                print(f"[REP-PHASE] Extended at {avg_angle:.1f}° (range too small: {angle_range:.1f}°)")
        
        return self.rep_count, self.current_phase, rep_completed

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
# LSTM PATTERN VALIDATOR
# =============================================================================
class LSTMPatternValidator:
    """LSTM-based pattern validator for exercise recognition"""
    
    def __init__(self, model_path, encoder_path, sequence_length=4):
        print(f"[LSTM] Loading model from {model_path}")
        self.model = load_model(model_path)
        
        print(f"[LSTM] Loading encoder from {encoder_path}")
        with open(encoder_path, 'rb') as f:
            self.encoder = pickle.load(f)
        
        self.sequence_length = sequence_length
        self.classes = self.encoder.classes_
        print(f"[LSTM] Loaded {len(self.classes)} classes: {list(self.classes)}")
    
    def preprocess_keypoints(self, keypoints):
        """Convert keypoints to feature vector (17 keypoints * 3 coords = 51 features)"""
        if keypoints is None:
            return np.zeros(FEATURES_PER_FRAME)
        
        # Flatten keypoints array
        features = keypoints.flatten()[:FEATURES_PER_FRAME]
        
        # Pad if necessary
        if len(features) < FEATURES_PER_FRAME:
            features = np.pad(features, (0, FEATURES_PER_FRAME - len(features)))
        
        return features
    
    def predict(self, sequence):
        """
        Predict exercise from sequence of keypoint frames
        Args:
            sequence: List of keypoint arrays (length = sequence_length)
        Returns:
            (predicted_class, confidence)
        """
        if len(sequence) < self.sequence_length:
            return None, 0.0
        
        # Take last sequence_length frames
        frames = sequence[-self.sequence_length:]
        
        # Preprocess each frame
        feature_sequence = np.array([self.preprocess_keypoints(kp) for kp in frames])
        
        # Reshape for model input: (1, sequence_length, features_per_frame)
        X = feature_sequence.reshape(1, self.sequence_length, FEATURES_PER_FRAME)
        
        # Predict
        predictions = self.model.predict(X, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_class = self.classes[predicted_idx]
        
        return predicted_class, confidence


# =============================================================================
# PER-PERSON EXERCISE CLASSIFIER
# =============================================================================
class PersonExerciseClassifier:
    """Exercise classifier for a single person with state management"""
    
    def __init__(self, person_id, stance_model, stance_encoder, lstm_validator,
                 lock_frames=DEFAULT_LOCK_FRAMES,
                 confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                 cooldown_frames=DEFAULT_COOLDOWN_FRAMES,
                 validation_threshold=DEFAULT_VALIDATION_THRESHOLD,
                 excluded_exercises=None):
        # Tracking
        self.frames_in_current_exercise = 0
        self.frames_since_last_rep = 0
        self.total_calories = 0.0
        
        # ADD THESE NEW LINES:
        self.rep_counter = RepCounter()
        self.movement_detector = MovementDetector()
        self.last_rep_detected = False

        self.person_id = person_id
        self.stance_model = stance_model
        self.stance_encoder = stance_encoder
        self.lstm_validator = lstm_validator
        
        # Configuration
        self.partial_lock_frames = PARTIAL_LOCK_FRAMES
        self.lock_frames = lock_frames
        self.confidence_threshold = confidence_threshold
        self.cooldown_frames = cooldown_frames
        self.validation_threshold = validation_threshold
        self.excluded_exercises = excluded_exercises or DEFAULT_EXCLUDED_EXERCISES
        
        # State management
        self.state = ExerciseState.IDLE
        self.current_stance = None
        self.current_exercise = None
        self.stance_confidence = 0.0
        self.pattern_validated = False
        
        # Counters
        self.lock_counter = 0
        self.cooldown_counter = 0
        self.total_reps = 0
        self.current_set_reps = 0
        self.last_rep_count = 0
        
        # Buffers
        self.lstm_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.stance_history = deque(maxlen=5)
        
        # Tracking
        self.frames_in_current_exercise = 0
        self.frames_since_last_rep = 0
        self.total_calories = 0.0
    
    def reset(self):
            """Reset classifier to IDLE state"""
            self.state = ExerciseState.IDLE
            self.current_stance = None
            self.current_exercise = None
            self.stance_confidence = 0.0
            self.pattern_validated = False
            self.lock_counter = 0
            self.cooldown_counter = 0
            self.lstm_buffer.clear()
            self.stance_history.clear()
            self.frames_in_current_exercise = 0
            self.frames_since_last_rep = 0
            
            # ADD THESE NEW LINES:
            self.rep_counter.reset()
            self.movement_detector.reset()
            self.last_rep_detected = False
    
    def _preprocess_keypoints(self, keypoints, conf_thresh=0.5):
            """
            Preprocess keypoints for DUAL-INPUT stance model
            Handles multiple input formats: (17,2), (17,3), (51,), (34,)
            Returns [raw_features, geometric_features] for the model
            """
            if keypoints is None:
                return None
            
            try:
                # Convert to numpy array
                kps = np.array(keypoints, dtype=np.float32)
                
                # Handle different input shapes
                if kps.shape == (17, 3):
                    # Already in correct format
                    pass
                elif kps.shape == (17, 2):
                    # Add confidence scores (default to 0.8)
                    conf = np.ones((17, 1), dtype=np.float32) * 0.8
                    kps = np.hstack([kps, conf])
                elif kps.shape == (51,):
                    # Flattened (17, 3)
                    kps = kps.reshape(17, 3)
                elif kps.shape == (34,) or (len(kps.shape) == 1 and kps.size == 34):
                    # Flattened (17, 2) - reshape and add confidence
                    kps = kps.reshape(17, 2)
                    conf = np.ones((17, 1), dtype=np.float32) * 0.8
                    kps = np.hstack([kps, conf])
                else:
                    print(f"[WARNING] Unexpected keypoints shape: {kps.shape}, attempting reshape...")
                    # Try to handle as flat array
                    if kps.size == 34:
                        kps = kps.reshape(17, 2)
                        conf = np.ones((17, 1), dtype=np.float32) * 0.8
                        kps = np.hstack([kps, conf])
                    elif kps.size == 51:
                        kps = kps.reshape(17, 3)
                    else:
                        print(f"[ERROR] Cannot process keypoints of size {kps.size}")
                        return None
                
                # Ensure (17, 3) shape
                kps = kps.reshape(17, 3).astype(np.float32)
                
                # Confidence filtering (only if confidence scores exist)
                low_conf_mask = kps[:, 2] < conf_thresh
                kps[low_conf_mask] = 0.0
                
                # Normalize coordinates
                frame_width = 640
                frame_height = 480
                
                kps_normalized = kps.copy()
                kps_normalized[:, 0] /= frame_width
                kps_normalized[:, 1] /= frame_height
                
                # Extract raw features (51)
                raw_features = kps_normalized.reshape(-1)  # (51,)
                
                # Extract geometric features
                geometric_features = extract_geometric_features(kps_normalized)
                
# FIXED: Model expects exactly 50 geometric features, not 51
                if len(geometric_features) < 50:
                    geometric_features = np.pad(
                        geometric_features, 
                        (0, 50 - len(geometric_features)), 
                        'constant'
                    )
                elif len(geometric_features) > 50:
                    geometric_features = geometric_features[:50]  # Truncate to 50
                
                # Return as list for dual-input model
                return [
                    raw_features.reshape(1, 51).astype(np.float32),  # Raw: 51 features
                    geometric_features.reshape(1, 50).astype(np.float32)  # Geometric: 50 features
                ]
                
            except Exception as e:
                print(f"[ERROR] Keypoint preprocessing failed: {e}")
                import traceback
                traceback.print_exc()
                return None
    def _predict_stance(self, keypoints):
            """Predict stance using dual-input stance classifier"""
            features = self._preprocess_keypoints(keypoints)
            if features is None:
                return None, 0.0
            
            # Predict with dual inputs [raw, geometric]
            predictions = self.stance_model.predict(features, verbose=0)[0]
            predicted_idx = np.argmax(predictions)
            confidence = predictions[predicted_idx]
            stance = self.stance_encoder.classes_[predicted_idx]
            
            return stance, confidence
    
    def _get_exercises_for_stance(self, stance):
        """Get possible exercises for a given stance"""
        stance_lower = stance.lower()
        return STANCE_EXERCISES.get(stance_lower, [stance_lower])
    
    def _validate_with_lstm(self):
        """Validate current exercise using LSTM pattern recognition"""
        if len(self.lstm_buffer) < SEQUENCE_LENGTH:
            return False, None, 0.0
        
        predicted_exercise, confidence = self.lstm_validator.predict(list(self.lstm_buffer))
        print("LSTM predicted exercise",predicted_exercise,confidence)
        if predicted_exercise is None:
            return False, None, 0.0
        
        # Check if LSTM prediction matches possible exercises from stance
        possible_exercises = self._get_exercises_for_stance(self.current_stance)
        
        # Check if predicted exercise is in possible exercises
        if predicted_exercise.lower() in [ex.lower() for ex in possible_exercises]:
            return True, predicted_exercise, confidence
        
        return False, predicted_exercise, confidence
    
    def _update_rep_count(self, lstm_exercise, lstm_confidence):
        """
        Update rep count based on LSTM predictions
        Simple heuristic: if LSTM detects the exercise with high confidence,
        and we haven't counted a rep recently, count it as a rep
        """
        if lstm_confidence >= self.validation_threshold:
            if lstm_exercise and lstm_exercise.lower() == self.current_exercise.lower():
                # Count rep if we haven't counted one in the last few frames
                if self.frames_since_last_rep > 3:  # Minimum 3 frames between reps
                    self.current_set_reps += 1
                    self.total_reps += 1
                    self.frames_since_last_rep = 0
                    
                    # Update calories
                    calories = CALORIES_PER_REP.get(self.current_exercise.lower(), 0.3)
                    self.total_calories += calories
                    
                    return True
        
        return False
    
    def update(self, keypoints):
            """
            Update classifier with new keypoints
            Returns: dict with current state and metrics
            """
            if keypoints is None:
                return self._get_result()
            
            # Normalize keypoints to (17, 3) format before adding to LSTM buffer
            try:
                kps_array = np.array(keypoints, dtype=np.float32)
                
                if kps_array.shape == (17, 2):
                    conf = np.ones((17, 1), dtype=np.float32) * 0.8
                    normalized_kps = np.hstack([kps_array, conf])
                elif kps_array.shape == (17, 3):
                    normalized_kps = kps_array
                elif kps_array.size == 34:
                    kps_reshaped = kps_array.reshape(17, 2)
                    conf = np.ones((17, 1), dtype=np.float32) * 0.8
                    normalized_kps = np.hstack([kps_reshaped, conf])
                elif kps_array.size == 51:
                    normalized_kps = kps_array.reshape(17, 3)
                else:
                    normalized_kps = keypoints
                
                # Add to LSTM buffer
                self.lstm_buffer.append(normalized_kps)
            except:
                self.lstm_buffer.append(keypoints)
            
            # Predict stance
            stance, stance_conf = self._predict_stance(keypoints)
            self.stance_history.append((stance, stance_conf))
            
            # Increment frame counters
            self.frames_since_last_rep += 1
            
            
            # State machine
            if self.state == ExerciseState.IDLE:
                self._handle_idle_state(stance, stance_conf)
            
            elif self.state == ExerciseState.DETECTING:
                self._handle_detecting_state(stance, stance_conf)
            
            elif self.state == ExerciseState.LOCKED:
                self._handle_locked_state(normalized_kps)
            
            elif self.state == ExerciseState.VALIDATING:
                self._handle_validating_state()
            
            elif self.state == ExerciseState.COOLDOWN:
                self._handle_cooldown_state()
            
            return self._get_result()
    
    def _handle_idle_state(self, stance, stance_conf):
        """Handle IDLE state - waiting for exercise detection"""
        if stance and stance_conf >= self.confidence_threshold:
            # Check if stance is not in excluded list
            if stance.lower() not in self.excluded_exercises:
                self.current_stance = stance
                self.stance_confidence = stance_conf
                self.state = ExerciseState.DETECTING
                self.lock_counter = 0
    
    def _handle_detecting_state(self, stance, stance_conf):
        """Handle DETECTING state - confirming stance"""
        if stance == self.current_stance and stance_conf >= self.confidence_threshold:
            self.lock_counter += 1
            
            if self.lock_counter >= self.partial_lock_frames:
                # Stance confirmed, move to LOCKED
                print(f'[DETECTING] Stance confirmed, locking exercise.{self.current_stance}')
                self.state = ExerciseState.LOCKED
                self.frames_in_current_exercise = 0
                self.current_set_reps = 0
                
                # Set initial exercise from stance (will be refined by LSTM)
                possible_exercises = self._get_exercises_for_stance(self.current_stance)
                self.current_exercise = possible_exercises[0] if possible_exercises else self.current_stance
        else:
            # Lost the stance, reset
            self.state = ExerciseState.IDLE
            self.lock_counter = 0
            self.current_stance = None
        
    def _handle_locked_state(self, keypoints):
        """Handle LOCKED state - exercise in progress, counting reps with angle-based detection"""
        self.frames_in_current_exercise += 1
        
        # DEBUG: Log on first frame
        if self.frames_in_current_exercise == 1:
            print(f"[DEBUG-LOCKED] Current exercise: '{self.current_exercise}'")
            print(f"[DEBUG-LOCKED] Exercise in thresholds: {self.current_exercise in self.rep_counter.exercise_thresholds}")
            print(f"[DEBUG-LOCKED] Keypoints shape: {np.array(keypoints).shape}")
            print(f"[DEBUG-LOCKED] Keypoints dtype: {np.array(keypoints).dtype}")
            # Print first few keypoints
            kp_arr = np.array(keypoints)
            if kp_arr.size >= 6:
                print(f"[DEBUG-LOCKED] First 2 keypoints: {kp_arr.flatten()[:6]}")
        
        # Calculate elbow angles for movement detection
        left_angle, right_angle = self.rep_counter.calculate_elbow_angles(keypoints)
        
        # DEBUG: Log angles EVERY frame for first 20 frames
        #if self.frames_in_current_exercise <= 20:
        avg_angle = (left_angle + right_angle) / 2
        print(f"[DEBUG-ANGLES] Frame {self.frames_in_current_exercise}: "
            f"Left={left_angle:.1f}°, Right={right_angle:.1f}°, Avg={avg_angle:.1f}°")
        
        # Check if angles are default error values
        if left_angle == 150.0 and right_angle == 150.0:
            print(f"[DEBUG-ERROR] ⚠️ Both angles are 150° (error default) - keypoints likely invalid!")
    
        is_moving = self.movement_detector.is_moving(left_angle, right_angle, keypoints)
        print(f"[DEBUG-MOVE-HOLD] Moving={is_moving}, FramesSinceLastRep={self.frames_since_last_rep}")
        if is_moving:
            self.frames_since_last_rep = 0
            self.cooldown_counter = 0

        # Count reps using angle-based detection
        rep_count, phase, rep_completed = self.rep_counter.update(
            self.current_exercise, keypoints
        )

        # DEBUG: Log phase and angle history
        #if self.frames_in_current_exercise <= 20:
        angle_hist = list(self.rep_counter.angle_history) if hasattr(self.rep_counter, 'angle_history') else []
        print(f"[DEBUG-PHASE] Frame {self.frames_in_current_exercise}: Phase={phase}, "
            f"Angle history len={len(angle_hist)}, Rep count={rep_count}")
    
        # Track frames without rep
        if rep_completed:
            self.frames_since_last_rep = 0
            self.last_rep_detected = True
            self.total_reps = rep_count
            self.current_set_reps = rep_count
            
            # Update calories
            calories = CALORIES_PER_REP.get(self.current_exercise.lower(), 0.3)
            self.total_calories += calories
            print(f"[REP-DETECTED] ✅ Rep #{rep_count} completed!")
        else:
            self.frames_since_last_rep += 1
            self.last_rep_detected = False
        
        # Try LSTM validation for pattern confirmation
        if len(self.lstm_buffer) >= SEQUENCE_LENGTH:
            validated, lstm_exercise, lstm_conf = self._validate_with_lstm()
            
            if validated:
                self.pattern_validated = True
                if lstm_exercise and lstm_exercise.lower() != self.current_exercise.lower():
                    # LSTM suggests different exercise in same stance
                    print(f"[LSTM-REFINE] Exercise refined: {self.current_exercise} → {lstm_exercise}")
                    # Reset rep counter when exercise changes
                    self.rep_counter.reset()
                    self.current_exercise = lstm_exercise
        
        # Check for cooldown (no reps for N frames)
        if self.frames_since_last_rep >= self.cooldown_frames:
            self.state = ExerciseState.COOLDOWN
            self.cooldown_counter = 0
            print(f"[COOLDOWN] No reps for {self.cooldown_frames} frames")


    def _handle_validating_state(self):
            """Handle VALIDATING state - this state is no longer used, transition to LOCKED"""
            # In the new model, we go directly from DETECTING to LOCKED
            # This state is kept for compatibility but transitions immediately
            self.state = ExerciseState.LOCKED

    def _handle_cooldown_state(self):
        """Handle COOLDOWN state - waiting before accepting new stance"""
        self.cooldown_counter += 1
        
        if self.cooldown_counter >= self.cooldown_frames:
            # Reset to IDLE
            self.reset()
    
    def _get_result(self):
            """Get current classifier result"""
            muscle_group = EXERCISE_MUSCLE_GROUPS.get(
                self.current_exercise.lower() if self.current_exercise else '', 
                'unknown'
            )
            
            return {
                'person_id': self.person_id,
                'state': self.state,
                'current_stance': self.current_stance,
                'current_exercise': self.current_exercise or 'unknown',
                'stance_confidence': float(self.stance_confidence),
                'pattern_validated': self.pattern_validated,
                'total_reps': self.rep_counter.rep_count,  # CHANGED: use rep_counter
                'current_set_reps': self.rep_counter.rep_count,  # CHANGED: use rep_counter
                'muscle_group': muscle_group,
                'calories_burned': round(self.total_calories, 2),
                'lstm_buffer_fill': len(self.lstm_buffer) / SEQUENCE_LENGTH,
                'frames_in_exercise': self.frames_in_current_exercise,
                'frames_since_last_rep': self.frames_since_last_rep,
                'is_exercising': self.state in [ExerciseState.LOCKED, ExerciseState.VALIDATING],
                'current_phase': self.rep_counter.current_phase,  # ADDED
                'last_rep_detected': self.last_rep_detected  # ADDED
            }


# =============================================================================
# MULTI-PERSON EXERCISE CLASSIFIER MANAGER
# =============================================================================
class DualModelExerciseClassifierManager:
    """Manages exercise classification for multiple people simultaneously"""
    
    def __init__(self, 
                 lock_frames=DEFAULT_LOCK_FRAMES,
                 confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                 cooldown_frames=DEFAULT_COOLDOWN_FRAMES,
                 validation_threshold=DEFAULT_VALIDATION_THRESHOLD,
                 excluded_exercises=None):
        
        print("[DUAL-MODEL] Initializing Dual-Model Exercise Classifier Manager")
        
        # Load stance classifier
        print(f"[DUAL-MODEL] Loading stance model: {STANCE_MODEL_PATH}")
        self.stance_model = load_model(STANCE_MODEL_PATH)
        
        print(f"[DUAL-MODEL] Loading stance encoder: {STANCE_ENCODER_PATH}")
        with open(STANCE_ENCODER_PATH, 'rb') as f:
            self.stance_encoder = pickle.load(f)
        
        # Load LSTM validator
        print(f"[DUAL-MODEL] Loading LSTM validator")
        self.lstm_validator = LSTMPatternValidator(LSTM_MODEL_PATH, LSTM_ENCODER_PATH)
        
        # Configuration
        self.lock_frames = lock_frames
        self.confidence_threshold = confidence_threshold
        self.cooldown_frames = cooldown_frames
        self.validation_threshold = validation_threshold
        self.excluded_exercises = excluded_exercises or DEFAULT_EXCLUDED_EXERCISES
        
        # Per-person classifiers
        self.person_classifiers = {}
        
        print(f"[DUAL-MODEL] ✅ Initialized with {len(self.stance_encoder.classes_)} stance classes")
        print(f"[DUAL-MODEL] Lock frames: {lock_frames}, Cooldown: {cooldown_frames}")
        print(f"[DUAL-MODEL] Excluded exercises: {self.excluded_exercises}")
    
    def update_person(self, person_id, keypoints):
        """
        Update exercise classification for a person
        Args:
            person_id: Unique identifier for the person
            keypoints: numpy array of keypoints (17, 3)
        Returns:
            dict with classification result
        """
        # Create classifier for new person
        if person_id not in self.person_classifiers:
            self.person_classifiers[person_id] = PersonExerciseClassifier(
                person_id=person_id,
                stance_model=self.stance_model,
                stance_encoder=self.stance_encoder,
                lstm_validator=self.lstm_validator,
                lock_frames=self.lock_frames,
                confidence_threshold=self.confidence_threshold,
                cooldown_frames=self.cooldown_frames,
                validation_threshold=self.validation_threshold,
                excluded_exercises=self.excluded_exercises
            )
        
        # Update classifier
        result = self.person_classifiers[person_id].update(keypoints)
        return result
    
    def reset_person(self, person_id):
        """Reset classifier for a specific person"""
        if person_id in self.person_classifiers:
            self.person_classifiers[person_id].reset()
    
    def remove_person(self, person_id):
        """Remove classifier for a person (cleanup)"""
        if person_id in self.person_classifiers:
            del self.person_classifiers[person_id]
    
    def get_person_metrics(self, person_id):
        """Get current metrics for a person"""
        if person_id in self.person_classifiers:
            return self.person_classifiers[person_id]._get_result()
        return None
    
    def get_all_metrics(self):
        """Get metrics for all tracked people"""
        return {
            person_id: classifier._get_result()
            for person_id, classifier in self.person_classifiers.items()
        }
    
    def cleanup_inactive_people(self, active_person_ids):
        """Remove classifiers for people no longer being tracked"""
        inactive_ids = set(self.person_classifiers.keys()) - set(active_person_ids)
        for person_id in inactive_ids:
            self.remove_person(person_id)


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("Testing Dual-Model Exercise Classifier Manager")
    
    try:
        manager = DualModelExerciseClassifierManager(
            lock_frames=10,
            cooldown_frames=12,
            excluded_exercises=['idle', 'rowing']
        )
        
        print("\n✅ Manager initialized successfully")
        print(f"Active people: {len(manager.person_classifiers)}")
        
        # Simulate tracking 2 people
        dummy_keypoints = np.random.rand(17, 3)
        
        result1 = manager.update_person('person_1', dummy_keypoints)
        result2 = manager.update_person('person_2', dummy_keypoints)
        
        print(f"\nPerson 1: {result1['state'].value}")
        print(f"Person 2: {result2['state'].value}")
        
        all_metrics = manager.get_all_metrics()
        print(f"\nTracking {len(all_metrics)} people")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
