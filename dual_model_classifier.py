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
STANCE_MODEL_PATH = "exercise_classifier_final2.keras"
STANCE_ENCODER_PATH = "label_encoder2.pkl"
LSTM_MODEL_PATH = "lstm/lstm_model_seq4.h5"
LSTM_ENCODER_PATH = "lstm/label_encoder_reps.pkl"

# Pattern recognition settings
SEQUENCE_LENGTH = 4  # Frames for LSTM
FEATURES_PER_FRAME = 51  # 17 keypoints * 3

# Cooldown frames (default: 12 frames = 4 seconds at 3fps)
DEFAULT_COOLDOWN_FRAMES = 12
DEFAULT_LOCK_FRAMES = 20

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
        
        self.person_id = person_id
        self.stance_model = stance_model
        self.stance_encoder = stance_encoder
        self.lstm_validator = lstm_validator
        
        # Configuration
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
    
    def _preprocess_keypoints(self, keypoints):
        """Preprocess keypoints for stance classifier"""
        if keypoints is None:
            return None
        
        # Flatten and normalize
        features = keypoints.flatten()[:FEATURES_PER_FRAME]
        
        # Pad if necessary
        if len(features) < FEATURES_PER_FRAME:
            features = np.pad(features, (0, FEATURES_PER_FRAME - len(features)))
        
        return features.reshape(1, -1)
    
    def _predict_stance(self, keypoints):
        """Predict stance using stance classifier"""
        features = self._preprocess_keypoints(keypoints)
        if features is None:
            return None, 0.0
        
        # Predict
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
        
        # Add to LSTM buffer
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
            self._handle_locked_state(keypoints)
        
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
            
            if self.lock_counter >= self.lock_frames:
                # Stance confirmed, move to LOCKED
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
    
    def _handle_locked_state(self, keypoints):
        """Handle LOCKED state - exercise in progress, validating with LSTM"""
        self.frames_in_current_exercise += 1
        
        # Try LSTM validation
        if len(self.lstm_buffer) >= SEQUENCE_LENGTH:
            validated, lstm_exercise, lstm_conf = self._validate_with_lstm()
            
            if validated:
                self.pattern_validated = True
                if lstm_exercise:
                    self.current_exercise = lstm_exercise
                self.state = ExerciseState.VALIDATING
            else:
                # If LSTM doesn't validate after some frames, move to cooldown
                if self.frames_in_current_exercise > 60:  # ~20 seconds at 3fps
                    self.state = ExerciseState.COOLDOWN
                    self.cooldown_counter = 0
    
    def _handle_validating_state(self):
        """Handle VALIDATING state - counting reps"""
        self.frames_in_current_exercise += 1
        
        # Continue validating with LSTM
        if len(self.lstm_buffer) >= SEQUENCE_LENGTH:
            _, lstm_exercise, lstm_conf = self._validate_with_lstm()
            
            # Count reps
            rep_counted = self._update_rep_count(lstm_exercise, lstm_conf)
            
            # Check for cooldown (no reps for N frames)
            if self.frames_since_last_rep >= self.cooldown_frames:
                self.state = ExerciseState.COOLDOWN
                self.cooldown_counter = 0
    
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
            'total_reps': self.total_reps,
            'current_set_reps': self.current_set_reps,
            'muscle_group': muscle_group,
            'calories_burned': round(self.total_calories, 2),
            'lstm_buffer_fill': len(self.lstm_buffer) / SEQUENCE_LENGTH,
            'frames_in_exercise': self.frames_in_current_exercise,
            'frames_since_last_rep': self.frames_since_last_rep,
            'is_exercising': self.state in [ExerciseState.LOCKED, ExerciseState.VALIDATING]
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
