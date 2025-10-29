"""
Integrated Real-time Exercise Classification with Setup-Based Detection
Combines LSTM fallback with setup-based classification for improved accuracy
"""

import cv2
import numpy as np
import tensorflow as tf
import pickle
import time
from collections import deque, Counter
from enum import Enum

# Import pose estimation
try:
    from mmdet.apis import inference_detector
    from mmpose.apis import inference_topdown
    from mmengine.registry import init_default_scope
    POSE_AVAILABLE = True
except ImportError:
    print("⚠️ Pose estimation not available")
    POSE_AVAILABLE = False

class ExerciseState(Enum):
    IDLE = "idle"
    SETUP_ANALYSIS = "setup_analysis" 
    REP_ACTIVE = "rep_active"
    REP_COMPLETE = "rep_complete"

class ImprovedRepSegmentor:
    def __init__(self, setup_frames=15, min_rep_frames=20):
        self.setup_frames = setup_frames
        self.min_rep_frames = min_rep_frames
        
        # State tracking
        self.state = ExerciseState.IDLE
        self.setup_buffer = deque(maxlen=setup_frames)
        self.frames_in_current_state = 0
        
        # Movement tracking
        self.angle_history = deque(maxlen=10)
        self.movement_started = False
        
        # Thresholds (adaptive)
        self.movement_threshold = 15  # degrees change to detect movement
        self.stability_threshold = 5   # frames of stability to confirm setup
        
    def update(self, left_elbow, right_elbow, keypoints=None):
        """
        Updated segmentation with proper setup detection
        Returns: (state_change, new_state, setup_data)
        """
        avg_elbow = (left_elbow + right_elbow) / 2
        self.angle_history.append(avg_elbow)
        self.frames_in_current_state += 1
        
        # Detect if significant movement is happening
        movement_detected = self._detect_movement()
        
        if self.state == ExerciseState.IDLE:
            # Look for stable position that could be exercise setup
            if not movement_detected and self.frames_in_current_state >= self.stability_threshold:
                self.state = ExerciseState.SETUP_ANALYSIS
                self.setup_buffer.clear()
                self.frames_in_current_state = 0
                return True, ExerciseState.SETUP_ANALYSIS, None
                
        elif self.state == ExerciseState.SETUP_ANALYSIS:
            # Collect setup frames during stable period
            if keypoints is not None:
                self.setup_buffer.append(keypoints.copy())
            
            if movement_detected:
                # Movement started - classify the setup and begin rep
                if len(self.setup_buffer) >= 5:  # Have enough setup data
                    setup_data = list(self.setup_buffer)
                    self.state = ExerciseState.REP_ACTIVE
                    self.frames_in_current_state = 0
                    return True, ExerciseState.REP_ACTIVE, setup_data
                else:
                    # Not enough setup data, go back to idle
                    self.state = ExerciseState.IDLE
                    self.frames_in_current_state = 0
                    return True, ExerciseState.IDLE, None
                    
        elif self.state == ExerciseState.REP_ACTIVE:
            # Monitor for rep completion (return to stable position)
            if (not movement_detected and 
                self.frames_in_current_state >= self.min_rep_frames):
                
                self.state = ExerciseState.REP_COMPLETE
                self.frames_in_current_state = 0
                return True, ExerciseState.REP_COMPLETE, None
                
        elif self.state == ExerciseState.REP_COMPLETE:
            # Brief pause, then back to idle for next rep
            if self.frames_in_current_state >= 3:
                self.state = ExerciseState.IDLE
                self.frames_in_current_state = 0
                return True, ExerciseState.IDLE, None
        
        return False, self.state, None
    
    def _detect_movement(self):
        """Detect if significant movement is happening"""
        if len(self.angle_history) < 5:
            return False
            
        recent_angles = list(self.angle_history)[-5:]
        angle_range = max(recent_angles) - min(recent_angles)
        
        return angle_range > self.movement_threshold

class SetupClassifier:
    """Classify exercise based on setup position"""
    
    def __init__(self):
        self.setup_rules = self._define_setup_rules()
    
    def _define_setup_rules(self):
        """Define rules for identifying exercises by setup position"""
        return {
            'shoulder_press': {
                'wrist_height_range': (-0.2, 0.1),      # Near shoulder level
                'elbow_angle_range': (60, 120),          # Elbows bent
                'arms_spread_min': 0.3,                  # Arms apart
                'wrist_above_elbows': False              # Wrists not high above elbows
            },
            'lat_pulldown': {
                'wrist_height_range': (-0.8, -0.3),     # Arms overhead
                'elbow_angle_range': (140, 180),         # Arms extended
                'arms_spread_min': 0.5,                  # Wide grip
                'wrist_above_elbows': True               # Wrists above elbows
            },
            'bicep_curl': {
                'wrist_height_range': (0.2, 0.6),       # Arms down
                'elbow_angle_range': (160, 180),         # Arms straight
                'arms_spread_max': 0.4,                  # Arms close to body
                'elbows_close_to_torso': True
            },
            'tricep_pushdown': {
                'wrist_height_range': (-0.1, 0.2),      # Near chest level
                'elbow_angle_range': (45, 90),          # Elbows bent up
                'arms_spread_max': 0.3,                  # Narrow grip
                'elbows_forward': True                   # Elbows in front
            }
        }
    
    def classify_setup(self, setup_keypoints):
        """
        Classify exercise based on setup position
        setup_keypoints: list of keypoint arrays from setup phase
        """
        if not setup_keypoints or len(setup_keypoints) < 3:
            return "unknown", 0.0
        
        # Average the setup frames to get stable measurements
        avg_measurements = self._calculate_avg_measurements(setup_keypoints)
        
        # Score each exercise type
        scores = {}
        for exercise, rules in self.setup_rules.items():
            scores[exercise] = self._score_exercise(avg_measurements, rules)
        
        # Get best match
        best_exercise = max(scores, key=scores.get)
        best_score = scores[best_exercise]
        
        # Require minimum confidence
        if best_score < 0.6:
            return "unknown", best_score
            
        return best_exercise, best_score
    
    def _calculate_avg_measurements(self, setup_keypoints):
        """Calculate average measurements from setup frames"""
        measurements = {
            'left_wrist_height': [],
            'right_wrist_height': [], 
            'left_elbow_angle': [],
            'right_elbow_angle': [],
            'arms_spread': [],
            'left_elbow_height': [],
            'right_elbow_height': []
        }
        
        for kpts_flat in setup_keypoints:
            kpts = kpts_flat.reshape(17, 3)
            
            # Wrist heights
            measurements['left_wrist_height'].append(kpts[9][1] if kpts[9][2] >= 0.3 else 0)
            measurements['right_wrist_height'].append(kpts[10][1] if kpts[10][2] >= 0.3 else 0)
            
            # Elbow angles
            left_elbow_angle = self._calc_angle(kpts[5], kpts[7], kpts[9]) if all(kpts[i][2] >= 0.3 for i in [5,7,9]) else 150
            right_elbow_angle = self._calc_angle(kpts[6], kpts[8], kpts[10]) if all(kpts[i][2] >= 0.3 for i in [6,8,10]) else 150
            
            measurements['left_elbow_angle'].append(left_elbow_angle)
            measurements['right_elbow_angle'].append(right_elbow_angle)
            
            # Arms spread
            if kpts[9][2] >= 0.3 and kpts[10][2] >= 0.3:
                spread = abs(kpts[9][0] - kpts[10][0])
                measurements['arms_spread'].append(spread)
                
            # Elbow heights
            measurements['left_elbow_height'].append(kpts[7][1] if kpts[7][2] >= 0.3 else 0)
            measurements['right_elbow_height'].append(kpts[8][1] if kpts[8][2] >= 0.3 else 0)
        
        # Return averages
        avg_measurements = {}
        for key, values in measurements.items():
            avg_measurements[key] = np.mean(values) if values else 0
            
        return avg_measurements
    
    def _calc_angle(self, p1, p2, p3):
        """Calculate angle at p2"""
        try:
            v1 = np.array(p1[:2]) - np.array(p2[:2])
            v2 = np.array(p3[:2]) - np.array(p2[:2])
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        except:
            return 150.0
    
    def _score_exercise(self, measurements, rules):
        """Score how well measurements match exercise rules"""
        score = 0.0
        total_rules = 0
        
        # Check wrist height
        if 'wrist_height_range' in rules:
            avg_wrist_height = (measurements['left_wrist_height'] + measurements['right_wrist_height']) / 2
            min_h, max_h = rules['wrist_height_range']
            if min_h <= avg_wrist_height <= max_h:
                score += 1.0
            total_rules += 1
        
        # Check elbow angles
        if 'elbow_angle_range' in rules:
            avg_elbow_angle = (measurements['left_elbow_angle'] + measurements['right_elbow_angle']) / 2
            min_a, max_a = rules['elbow_angle_range']
            if min_a <= avg_elbow_angle <= max_a:
                score += 1.0
            total_rules += 1
        
        # Check arms spread
        if 'arms_spread_min' in rules:
            if measurements['arms_spread'] >= rules['arms_spread_min']:
                score += 1.0
            total_rules += 1
        elif 'arms_spread_max' in rules:
            if measurements['arms_spread'] <= rules['arms_spread_max']:
                score += 1.0
            total_rules += 1
        
        return score / total_rules if total_rules > 0 else 0.0

class ExerciseRepClassifier:
    """Main class combining rep segmentation with setup classification"""
    
    def __init__(self):
        self.rep_segmentor = ImprovedRepSegmentor()
        self.setup_classifier = SetupClassifier()
        
        # Current state
        self.current_exercise = None
        self.current_confidence = 0.0
        self.rep_count = 0
        
    def update(self, left_elbow, right_elbow, keypoints=None):
        """
        Process frame and return current exercise classification
        """
        state_changed, new_state, setup_data = self.rep_segmentor.update(
            left_elbow, right_elbow, keypoints
        )
        
        if state_changed:
            if new_state == ExerciseState.REP_ACTIVE and setup_data:
                # Classify the exercise based on setup
                exercise, confidence = self.setup_classifier.classify_setup(setup_data)
                
                self.current_exercise = exercise
                self.current_confidence = confidence
                
                print(f"🎯 Exercise detected: {exercise} (confidence: {confidence:.2f})")
                
            elif new_state == ExerciseState.REP_COMPLETE:
                if self.current_exercise and self.current_exercise != "unknown":
                    self.rep_count += 1
                    print(f"✅ Rep {self.rep_count} completed: {self.current_exercise}")
                
            elif new_state == ExerciseState.IDLE:
                # Reset for next rep
                pass
        
        return self.current_exercise, self.current_confidence, new_state

class RealTimeExerciseClassifier:
    """Integrated real-time exercise classifier with setup-based detection and LSTM fallback"""
    
    def __init__(self, model_manager, 
                 model_path='best_exercise_lstm_model.h5',
                 encoder_path='exercise_label_encoder.pkl',
                 scaler_path='exercise_scaler.pkl',
                 sequence_length=30):
        
        if not POSE_AVAILABLE:
            raise ImportError("Pose estimation modules not available")
        
        self.model_manager = model_manager
        self.sequence_length = sequence_length
        
        # Load trained model and preprocessing for LSTM fallback
        self.load_model_and_preprocessing(model_path, encoder_path, scaler_path)
        
        # NEW: Initialize setup-based classification
        self.rep_classifier = ExerciseRepClassifier()
        
        # Initialize buffers for LSTM fallback
        self.keypoint_buffer = deque(maxlen=sequence_length)
        self.angle_sequence_buffer = deque(maxlen=sequence_length)
        self.prediction_history = deque(maxlen=10)
        
        # Classification mode tracking
        self.classification_mode = "setup_based"  # "setup_based" or "lstm_fallback"
        self.setup_result = (None, 0.0)
        
        # Current state
        self.current_exercise = "Initializing..."
        self.current_confidence = 0.0
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        
        # Thresholds
        self.confidence_threshold = 0.6
        self.setup_confidence_threshold = 0.6
        
        print("✅ Integrated real-time classifier initialized!")
        print("   - Setup-based classification: PRIMARY")
        print("   - LSTM fallback: SECONDARY (for unknown setups)")
    
    def load_model_and_preprocessing(self, model_path, encoder_path, scaler_path):
        """Load trained model and preprocessing objects for LSTM fallback"""
        print("📁 Loading LSTM model for fallback classification...")
        
        try:
            self.model = tf.keras.models.load_model(model_path)
            
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
                
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
                
            try:
                with open('exercise_feature_names.pkl', 'rb') as f:
                    self.feature_names = pickle.load(f)
            except:
                self.feature_names = [f"feature_{i}" for i in range(18)]
            
            print("✅ LSTM fallback model loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading LSTM model: {e}")
            raise
    
    def normalize_keypoints(self, keypoints):
        """Normalize keypoints for both setup classification and LSTM"""
        try:
            # Add confidence scores if missing
            if keypoints.shape[1] == 2:
                confidence_col = np.full((keypoints.shape[0], 1), 0.9)
                keypoints = np.hstack([keypoints, confidence_col])

            # Key points for normalization
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_hip = keypoints[11]
            right_hip = keypoints[12]

            def is_valid(kp, threshold=0.2):
                return len(kp) >= 3 and kp[2] >= threshold

            if not all(is_valid(kp) for kp in [left_shoulder, right_shoulder, left_hip, right_hip]):
                return None

            # Calculate centers
            shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2]
            hip_center = [(left_hip[0] + right_hip[0]) / 2,
                         (left_hip[1] + right_hip[1]) / 2]

            # Body measurements with minimum thresholds
            shoulder_width = max(20.0, np.linalg.norm(np.array(left_shoulder[:2]) - np.array(right_shoulder[:2])))
            torso_height = max(30.0, np.linalg.norm(np.array(shoulder_center) - np.array(hip_center)))

            body_center = [(shoulder_center[0] + hip_center[0]) / 2,
                          (shoulder_center[1] + hip_center[1]) / 2]

            # Normalize all keypoints
            normalized = []
            for kp in keypoints:
                if is_valid(kp, threshold=0.1):
                    norm_x = np.clip((kp[0] - body_center[0]) / shoulder_width, -3.0, 3.0)
                    norm_y = np.clip((kp[1] - body_center[1]) / torso_height, -3.0, 3.0)
                    normalized.extend([norm_x, norm_y, kp[2]])
                else:
                    normalized.extend([0.0, 0.0, 0.0])

            return np.array(normalized)

        except Exception as e:
            return None

    def _is_keypoint_valid(self, keypoint, conf_threshold=0.3):
        """Check if keypoint is valid"""
        if len(keypoint) < 3:
            return False
        return keypoint[2] >= conf_threshold
    
    def calculate_frame_angles(self, normalized_keypoints):
        """Calculate angles for current frame"""
        try:
            kpts = normalized_keypoints.reshape(17, 3)
            
            def calculate_angle_3points(p1, p2, p3):
                try:
                    p1, p2, p3 = np.array(p1[:2]), np.array(p2[:2]), np.array(p3[:2])
                    v1 = p1 - p2
                    v2 = p3 - p2
                    dot_product = np.dot(v1, v2)
                    norms = np.linalg.norm(v1) * np.linalg.norm(v2)
                    if norms == 0:
                        return 0.0
                    cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
                    return np.degrees(np.arccos(cos_angle))
                except:
                    return 0.0
            
            angles = {}
            
            # Calculate angles
            if all(self._is_keypoint_valid(kpts[i]) for i in [5, 7, 9]):
                angles['left_elbow'] = calculate_angle_3points(kpts[5], kpts[7], kpts[9])
            else:
                angles['left_elbow'] = 150.0
            
            if all(self._is_keypoint_valid(kpts[i]) for i in [6, 8, 10]):
                angles['right_elbow'] = calculate_angle_3points(kpts[6], kpts[8], kpts[10])
            else:
                angles['right_elbow'] = 150.0
            
            if all(self._is_keypoint_valid(kpts[i]) for i in [11, 5, 7]):
                angles['left_shoulder'] = calculate_angle_3points(kpts[11], kpts[5], kpts[7])
            else:
                angles['left_shoulder'] = 120.0
            
            if all(self._is_keypoint_valid(kpts[i]) for i in [12, 6, 8]):
                angles['right_shoulder'] = calculate_angle_3points(kpts[12], kpts[6], kpts[8])
            else:
                angles['right_shoulder'] = 120.0
            
            return [angles['left_elbow'], angles['right_elbow'], 
                   angles['left_shoulder'], angles['right_shoulder']]
            
        except Exception as e:
            return [150.0, 150.0, 120.0, 120.0]
    
    def lstm_fallback_prediction(self):
        """LSTM prediction as fallback when setup classification fails"""
        if len(self.angle_sequence_buffer) < self.sequence_length:
            frames_needed = self.sequence_length - len(self.angle_sequence_buffer)
            return f"LSTM Collecting Data... ({frames_needed})", 0.0
        
        try:
            # Prepare sequence data
            sequence_data = np.array(list(self.angle_sequence_buffer))
            sequence_data = sequence_data.reshape(1, self.sequence_length, 4)
            
            # Calculate position features
            first_kpts = list(self.keypoint_buffer)[0].reshape(17, 3)
            last_kpts = list(self.keypoint_buffer)[-1].reshape(17, 3)
            
            position_features = self.calculate_position_features(first_kpts, last_kpts)
            position_features = np.array(position_features).reshape(1, -1)
            position_features = self.scaler.transform(position_features)
            
            # Make prediction
            predictions = self.model.predict([sequence_data, position_features], verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            predicted_exercise = self.label_encoder.inverse_transform([predicted_class_idx])[0]
            
            # Smooth predictions
            if confidence > self.confidence_threshold:
                self.prediction_history.append(predicted_exercise)
                
                if len(self.prediction_history) >= 3:
                    most_common = Counter(list(self.prediction_history)).most_common(1)[0][0]
                    return most_common, confidence
            
            return predicted_exercise, confidence
            
        except Exception as e:
            return f"LSTM Error: {str(e)[:15]}", 0.0
    
    def calculate_position_features(self, first_frame_kpts, last_frame_kpts):
        """Calculate position features for LSTM"""
        def safe_angle(p1, p2, p3):
            try:
                p1, p2, p3 = np.array(p1[:2]), np.array(p2[:2]), np.array(p3[:2])
                v1, v2 = p1 - p2, p3 - p2
                dot_product = np.dot(v1, v2)
                norms = np.linalg.norm(v1) * np.linalg.norm(v2)
                if norms == 0:
                    return 150.0
                cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
                return np.degrees(np.arccos(cos_angle))
            except:
                return 150.0
        
        # Calculate all position features for LSTM
        start_left_elbow = safe_angle(first_frame_kpts[5], first_frame_kpts[7], first_frame_kpts[9])
        start_right_elbow = safe_angle(first_frame_kpts[6], first_frame_kpts[8], first_frame_kpts[10])
        start_left_shoulder = safe_angle(first_frame_kpts[11], first_frame_kpts[5], first_frame_kpts[7])
        start_right_shoulder = safe_angle(first_frame_kpts[12], first_frame_kpts[6], first_frame_kpts[8])
        
        end_left_elbow = safe_angle(last_frame_kpts[5], last_frame_kpts[7], last_frame_kpts[9])
        end_right_elbow = safe_angle(last_frame_kpts[6], last_frame_kpts[8], last_frame_kpts[10])
        end_left_shoulder = safe_angle(last_frame_kpts[11], last_frame_kpts[5], last_frame_kpts[7])
        end_right_shoulder = safe_angle(last_frame_kpts[12], last_frame_kpts[6], last_frame_kpts[8])
        
        start_left_wrist_y = first_frame_kpts[9][1] if self._is_keypoint_valid(first_frame_kpts[9]) else 0.0
        end_left_wrist_y = last_frame_kpts[9][1] if self._is_keypoint_valid(last_frame_kpts[9]) else 0.0
        start_right_wrist_y = first_frame_kpts[10][1] if self._is_keypoint_valid(first_frame_kpts[10]) else 0.0
        end_right_wrist_y = last_frame_kpts[10][1] if self._is_keypoint_valid(last_frame_kpts[10]) else 0.0
        
        start_arms_spread = abs(first_frame_kpts[9][0] - first_frame_kpts[10][0]) if (
            self._is_keypoint_valid(first_frame_kpts[9]) and self._is_keypoint_valid(first_frame_kpts[10])
        ) else 0.8
        
        end_arms_spread = abs(last_frame_kpts[9][0] - last_frame_kpts[10][0]) if (
            self._is_keypoint_valid(last_frame_kpts[9]) and self._is_keypoint_valid(last_frame_kpts[10])
        ) else 0.8
        
        left_elbow_change = end_left_elbow - start_left_elbow
        right_elbow_change = end_right_elbow - start_right_elbow
        left_wrist_height_change = end_left_wrist_y - start_left_wrist_y
        right_wrist_height_change = end_right_wrist_y - start_right_wrist_y
        
        return [
            start_left_elbow, end_left_elbow, start_right_elbow, end_right_elbow,
            start_left_shoulder, end_left_shoulder, start_right_shoulder, end_right_shoulder,
            start_left_wrist_y, end_left_wrist_y, start_right_wrist_y, end_right_wrist_y,
            start_arms_spread, end_arms_spread,
            left_elbow_change, right_elbow_change, left_wrist_height_change, right_wrist_height_change
        ]
    
    def predict_exercise(self, frame):
        """Enhanced prediction with setup-based classification and LSTM fallback"""
        try:
            # Pose detection and estimation (unchanged)
            init_default_scope('mmdet')
            det_result = inference_detector(self.model_manager.get_detection_model(), frame)
            pred = det_result.pred_instances
            
            if hasattr(pred.bboxes, 'cpu'):
                bboxes = pred.bboxes.cpu().numpy()
                scores = pred.scores.cpu().numpy()
                labels = pred.labels.cpu().numpy()
            else:
                bboxes = pred.bboxes
                scores = pred.scores
                labels = pred.labels
            
            person_mask = (labels == 0) & (scores >= 0.5)
            if not np.any(person_mask):
                return "No Person Detected", 0.0
            
            best_person_idx = np.argmax(scores[person_mask])
            best_bbox = bboxes[person_mask][best_person_idx]
            
            person_results = [[int(best_bbox[0]), int(best_bbox[1]), 
                             int(best_bbox[2] - best_bbox[0]), 
                             int(best_bbox[3] - best_bbox[1])]]
            
            init_default_scope('mmpose')
            pose_results = inference_topdown(
                self.model_manager.get_pose_model(), 
                frame, 
                person_results, 
                bbox_format='xywh'
            )
            
            if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                keypoints_raw = pose_results[0].pred_instances.keypoints[0]
                if hasattr(keypoints_raw, 'cpu'):
                    keypoints = keypoints_raw.cpu().numpy()
                else:
                    keypoints = keypoints_raw
                
                normalized_kp = self.normalize_keypoints(keypoints)
                if normalized_kp is None:
                    return "Keypoints Invalid", 0.0
                
                frame_angles = self.calculate_frame_angles(normalized_kp)
                
                # Add to buffers (for LSTM fallback)
                self.keypoint_buffer.append(normalized_kp)
                self.angle_sequence_buffer.append(frame_angles)
                
                # PRIMARY: Setup-based classification
                exercise, confidence, state = self.rep_classifier.update(
                    frame_angles[0], frame_angles[1], normalized_kp
                )
                
                # Handle different states
                if state == ExerciseState.SETUP_ANALYSIS:
                    return "Analyzing Setup...", 0.0
                
                elif state == ExerciseState.REP_ACTIVE:
                    if exercise and exercise != "unknown" and confidence >= self.setup_confidence_threshold:
                        # Use setup-based result
                        self.classification_mode = "setup_based"
                        self.setup_result = (exercise, confidence)
                        return f"{exercise} [Setup]", confidence
                    else:
                        # FALLBACK: Use LSTM when setup classification is uncertain
                        self.classification_mode = "lstm_fallback"
                        lstm_exercise, lstm_confidence = self.lstm_fallback_prediction()
                        return f"{lstm_exercise} [LSTM]", lstm_confidence
                
                elif state == ExerciseState.REP_COMPLETE:
                    # Rep completed, return the locked result
                    if self.classification_mode == "setup_based" and self.setup_result[0]:
                        return f"{self.setup_result[0]} [Setup Complete]", self.setup_result[1]
                    else:
                        lstm_exercise, lstm_confidence = self.lstm_fallback_prediction()
                        return f"{lstm_exercise} [LSTM Complete]", lstm_confidence
                
                elif state == ExerciseState.IDLE:
                    # Between reps - show last known result or fallback
                    if self.setup_result[0] and self.setup_result[1] >= self.setup_confidence_threshold:
                        return f"Ready for next rep {self.setup_result[0]}", self.setup_result[1]
                    else:
                        return "Ready for Exercise", 0.0
                
                # Default case - use LSTM fallback
                lstm_exercise, lstm_confidence = self.lstm_fallback_prediction()
                return f"{lstm_exercise} [LSTM Default]", lstm_confidence


            
        except Exception as e:
            return f"Error: {str(e)[:20]}", 0.0

    def run_realtime_classification(self):
        """Run real-time exercise classification with integrated setup detection"""
        print("Starting integrated real-time exercise classification...")
        print("Press 'q' to quit, 'r' to reset buffers, 's' to show state details")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Update FPS
            current_time = time.time()
            self.fps = 1.0 / (current_time - self.last_time) if (current_time - self.last_time) > 0 else 0
            self.last_time = current_time
            self.frame_count += 1
            
            # Predict exercise
            exercise, confidence = self.predict_exercise(frame)
            
            # Update current state
            if confidence > self.confidence_threshold:
                self.current_exercise = exercise
                self.current_confidence = confidence
            
            # Draw results on frame
            self.draw_integrated_results(frame, exercise, confidence)
            
            # Show frame
            cv2.imshow('Integrated Exercise Classification', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reset all buffers
                self.keypoint_buffer.clear()
                self.angle_sequence_buffer.clear()
                self.prediction_history.clear()
                self.rep_classifier = ExerciseRepClassifier()
                self.setup_result = (None, 0.0)
                print("All buffers reset!")
            elif key == ord('s'):
                print(f"\n=== STATE ===")
                print(f"Mode: {self.classification_mode}")
                print(f"Rep State: {self.rep_classifier.rep_segmentor.state.value}")
                print(f"Setup Result: {self.setup_result}")
                print(f"Rep Count: {self.rep_classifier.rep_count}")
        
        cap.release()
        cv2.destroyAllWindows()

    def draw_integrated_results(self, frame, exercise, confidence):
        """Draw integrated classification results"""
        height, width = frame.shape[:2]
        
        # Color based on confidence and mode
        if "[Setup]" in exercise:
            color = (0, 255, 0)  # Green for setup-based
        elif "[LSTM]" in exercise:
            color = (0, 255, 255)  # Yellow for LSTM
        elif confidence > 0.8:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)
        
        # Draw background
        cv2.rectangle(frame, (10, 10), (width-10, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (width-10, 100), color, 2)
        
        # Draw text
        cv2.putText(frame, f"Exercise: {exercise}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(frame, f"State: {self.rep_classifier.rep_segmentor.state.value}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def run_integrated_realtime_classifier(model_manager):
    """Start the integrated real-time classifier"""
    try:
        classifier = RealTimeExerciseClassifier(model_manager)
        classifier.run_realtime_classification()
    except Exception as e:
        print(f"Error starting classifier: {e}")
        
from model_manager import ModelManager
model_manager = ModelManager()

# Run the integrated classifier
run_integrated_realtime_classifier(model_manager)