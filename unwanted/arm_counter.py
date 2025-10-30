import numpy as np
import math
from collections import deque
from enum import Enum
from config import Config

class ExerciseType(Enum):
    BICEP_CURLS = "bicep_curls"
    OVERHEAD_PRESS = "overhead_press"
    LATERAL_RAISES = "lateral_raises"
    TRICEP_EXTENSIONS = "tricep_extensions"
    FRONT_RAISES = "front_raises"
    CHEST_PRESS = "chest_press"
    ROWING = "rowing"
    UNKNOWN = "unknown"

class MuscleGroup(Enum):
    BICEPS = "biceps"
    TRICEPS = "triceps"
    SHOULDERS = "shoulders"
    CHEST = "chest"
    BACK = "back"
    UNKNOWN = "unknown"

class CCTVArmExerciseTracker:
    def __init__(self,
                 angle_thresh=Config.ARM_ANGLE_THRESH,          # Minimum angle change for rep detection
                 movement_thresh=Config.ARM_MOVEMENT_THRESH,       # Minimum movement distance
                 min_rep_interval=Config.MIN_REP_INTERVAL,        # Minimum frames between reps
                 confidence_thresh=0.4,      # Keypoint confidence threshold
                 smoothing_window=3,         # Smoothing window size
                 position_variance_thresh=30.0,  # Position variance threshold
                 min_continuous_reps=Config.MIN_CONTINUOUS_REPS,      # Minimum continuous reps to count as exercise
                 casual_movement_timeout=Config.CASUAL_MOVEMENT_TIMEOUT): # Frames to wait before resetting casual movement counter
        
        self.angle_thresh = angle_thresh
        self.movement_thresh = movement_thresh
        self.min_rep_interval = min_rep_interval
        self.confidence_thresh = confidence_thresh
        self.smoothing_window = smoothing_window
        self.position_variance_thresh = position_variance_thresh
        self.min_continuous_reps = min_continuous_reps
        self.casual_movement_timeout = casual_movement_timeout
        
        self.person_states = {}
        
        # Exercise to muscle group mapping
        self.exercise_muscle_map = {
            ExerciseType.BICEP_CURLS: MuscleGroup.BICEPS,
            ExerciseType.TRICEP_EXTENSIONS: MuscleGroup.TRICEPS,
            ExerciseType.OVERHEAD_PRESS: MuscleGroup.SHOULDERS,
            ExerciseType.LATERAL_RAISES: MuscleGroup.SHOULDERS,
            ExerciseType.FRONT_RAISES: MuscleGroup.SHOULDERS,
            ExerciseType.CHEST_PRESS: MuscleGroup.CHEST,
            ExerciseType.ROWING: MuscleGroup.BACK,
            ExerciseType.UNKNOWN: MuscleGroup.UNKNOWN
        }
    
    def _init_person(self, person_id):
        """Initialize tracking state for a new person"""
        self.person_states[person_id] = {
            # Combined arm tracking (using most visible arm)
            "total_reps": 0,
            "casual_movements": 0,  # Track casual movements separately
            "continuous_rep_count": 0,  # Count continuous reps
            "frames_since_last_movement": 0,
            "is_exercising": False,  # Flag to indicate if person is actively exercising
            
            "exercise_reps": {
            "bicep_curls": 0,
            "overhead_press": 0,
            "lateral_raises": 0,
            "tricep_extensions": 0,
            "front_raises": 0,
            "chest_press": 0,
            "rowing": 0,},

            "rep_state": {
            "peak": None,
            "valley": None, 
            "history": deque(maxlen=20),
            "frames_since_rep": 0
        },
            # Movement tracking for both arms to choose most visible
            "left_arm_visibility": 0.0,
            "right_arm_visibility": 0.0,
            "active_arm": "none",  # "left", "right", or "none"
            
            # Position history for smoothing (both arms)
            "left_wrist_history": deque(maxlen=self.smoothing_window),
            "right_wrist_history": deque(maxlen=self.smoothing_window),
            "left_elbow_history": deque(maxlen=self.smoothing_window),
            "right_elbow_history": deque(maxlen=self.smoothing_window),
            "left_shoulder_history": deque(maxlen=self.smoothing_window),
            "right_shoulder_history": deque(maxlen=self.smoothing_window),

                    # Ã¢Å“â€¦ Add these missing ones
            "left_peak_angle": None,
            "left_valley_angle": None,
            "right_peak_angle": None,
            "right_valley_angle": None,
            
            # Angle history for pattern recognition (both arms)
            "left_elbow_angles": deque(maxlen=20),
            "right_elbow_angles": deque(maxlen=20),
            
            # Exercise detection
            "current_exercise": ExerciseType.UNKNOWN,
            "exercise_confidence": 0.0,
            "movement_pattern": deque(maxlen=30),
            
            # Reference measurements
            "shoulder_width": None,
            "arm_length": None,
            "torso_height": None,
            "rep_buffer": 0,
            # Peak tracking for rep detection (most visible arm)
            "peak_angle": None,
            "valley_angle": None,
            "movement_direction": "none",  # "up", "down", "none"
            
            # Casual movement filtering
            "last_exercise_time": 0,
            "movement_consistency": deque(maxlen=10),  # Track movement consistency
        }
    
    def _is_keypoint_valid(self, keypoint):
        """Check if keypoint is valid with confidence check"""
        if len(keypoint) < 2:
            return False
        if len(keypoint) >= 3 and keypoint[2] < self.confidence_thresh:
            return False
        return keypoint[0] > 0 and keypoint[1] > 0
    
    def _smooth_position(self, history, new_pos):
        """Apply smoothing to position data"""
        history.append(new_pos)
        if len(history) == 0:
            return new_pos
        return np.mean(list(history), axis=0)
    
    def _calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points (point2 is the vertex)"""
        try:
            # Convert to numpy arrays
            p1 = np.array(point1[:2])
            p2 = np.array(point2[:2])
            p3 = np.array(point3[:2])
            
            # Calculate vectors
            v1 = p1 - p2
            v2 = p3 - p2
            
            # Calculate angle
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle) * 180 / np.pi
            
            return angle
        except:
            return None
    
    def _calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.linalg.norm(np.array(point1[:2]) - np.array(point2[:2]))
    
    def _calculate_arm_visibility(self, left_keypoints, right_keypoints):
        """Calculate which arm is more visible and reliable for tracking"""
        left_visibility = 0.0
        right_visibility = 0.0
        
        # Check left arm keypoints (shoulder, elbow, wrist)
        left_points = [left_keypoints[0], left_keypoints[1], left_keypoints[2]]  # shoulder, elbow, wrist
        for point in left_points:
            if self._is_keypoint_valid(point):
                confidence = point[2] if len(point) >= 3 else 1.0
                left_visibility += confidence
        
        # Check right arm keypoints
        right_points = [right_keypoints[0], right_keypoints[1], right_keypoints[2]]
        for point in right_points:
            if self._is_keypoint_valid(point):
                confidence = point[2] if len(point) >= 3 else 1.0
                right_visibility += confidence
        
        return left_visibility, right_visibility
    
    def _calculate_person_metrics(self, keypoints):
        """Calculate lower-body measurements for step normalization"""
        try:
            left_hip, right_hip = keypoints[11], keypoints[12]
            left_knee, right_knee = keypoints[13], keypoints[14]
            left_ankle, right_ankle = keypoints[15], keypoints[16]

            # Hip width
            if self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(right_hip):
                hip_width = self._calculate_distance(left_hip, right_hip)
            else:
                hip_width = None

            # Leg length (hip to ankle)
            leg_length = None
            if self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(left_ankle):
                leg_length = self._calculate_distance(left_hip, left_ankle)
            elif self._is_keypoint_valid(right_hip) and self._is_keypoint_valid(right_ankle):
                leg_length = self._calculate_distance(right_hip, right_ankle)

            # Torso height (hip center to knee center) Ã¢â‚¬â€œ optional reference
            torso_height = None
            if (self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(right_hip) and
                self._is_keypoint_valid(left_knee) and self._is_keypoint_valid(right_knee)):
                hip_center = [(left_hip[0] + right_hip[0]) / 2,
                            (left_hip[1] + right_hip[1]) / 2]
                knee_center = [(left_knee[0] + right_knee[0]) / 2,
                            (left_knee[1] + right_knee[1]) / 2]
                torso_height = self._calculate_distance(hip_center, knee_center)

            return hip_width, leg_length, torso_height
        except:
            return None, None, None

    def _select_active_arm(self, keypoints, state):
        """Select the most visible arm for tracking"""
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_elbow = keypoints[7]
        right_elbow = keypoints[8]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]
        
        # Calculate visibility for both arms
        left_arm_points = [left_shoulder, left_elbow, left_wrist]
        right_arm_points = [right_shoulder, right_elbow, right_wrist]
        
        left_visibility, right_visibility = self._calculate_arm_visibility(left_arm_points, right_arm_points)
        
        # Update visibility tracking
        state["left_arm_visibility"] = left_visibility
        state["right_arm_visibility"] = right_visibility
        
        # Choose active arm based on visibility
        if left_visibility > right_visibility and left_visibility > 1.5:  # Threshold for reliability
            return "left", left_shoulder, left_elbow, left_wrist
        elif right_visibility > 1.5:
            return "right", right_shoulder, right_elbow, right_wrist
        else:
            return "none", None, None, None
    
    def _detect_bicep_curl_rep(self, elbow_angle, state):
        """Detect bicep curl reps - focus on elbow angle"""
        if elbow_angle is None:
            return False
        
        # Add angle to active arm history
        if state["active_arm"] == "left":
            state["left_elbow_angles"].append(elbow_angle)
            angles = list(state["left_elbow_angles"])
        elif state["active_arm"] == "right":
            state["right_elbow_angles"].append(elbow_angle)
            angles = list(state["right_elbow_angles"])
        else:
            return False
        
        if len(angles) < 3:
            return False
        
        current_angle = angles[-1]
        prev_angle = angles[-2]
        
        movement_detected = False
        
        # Peak detection (flexion - smaller angle, typically 30-50 degrees for bicep curl)
        if (angles[-2] < angles[-1] and angles[-2] < angles[-3] and
            abs(current_angle - prev_angle) > self.angle_thresh and
            angles[-2] < 80):  # Bicep curls typically flex to less than 60 degrees
            
            if state["peak_angle"] is None or abs(angles[-2] - state["peak_angle"]) > self.angle_thresh:
                state["peak_angle"] = angles[-2]
                
                # Check for rep completion
                if (state["valley_angle"] is not None and 
                    abs(state["peak_angle"] - state["valley_angle"]) > 25 and  # Bicep curls have ~40-80 degree range
                    state["frames_since_last_movement"] >= self.min_rep_interval):
                    
                    movement_detected = True
                    state["valley_angle"] = None
        
        # Valley detection (extension - larger angle, typically 120-160 degrees)
        elif (angles[-2] > angles[-1] and angles[-2] > angles[-3] and
            abs(current_angle - prev_angle) > self.angle_thresh and
            angles[-2] > 90):  # Arms extended but not necessarily fully straight
            
            if state["valley_angle"] is None or abs(angles[-2] - state["valley_angle"]) > self.angle_thresh:
                state["valley_angle"] = angles[-2]
        
        # Handle rep detection
        if movement_detected:
            state["frames_since_last_movement"] = 0
            state.setdefault("rep_buffer", 0)
            state["rep_buffer"] += 1
            
            if state["rep_buffer"] >= self.min_continuous_reps:
                if not state["is_exercising"]:
                    state["is_exercising"] = True
                    state["total_reps"] += state["rep_buffer"]
                    print(f"[BICEP CURLS STARTED] Counted {state['rep_buffer']} reps")
                else:
                    state["total_reps"] += 1
                
                state["last_exercise_time"] = 0
                state["rep_buffer"] = 0
                return True
        
        # Timeout check
        state["frames_since_last_movement"] += 1
        if state["frames_since_last_movement"] > self.casual_movement_timeout:
            if state.get("rep_buffer", 0) > 0:
                if state["rep_buffer"] < self.min_continuous_reps:
                    state["casual_movements"] += state["rep_buffer"]
                state["rep_buffer"] = 0
                state["is_exercising"] = False
        
        return False

    def _detect_lateral_raise_rep(self, wrist, shoulder, elbow, state):
        """Detect lateral raises - focus on wrist height relative to shoulder"""
        # Track wrist Y position relative to shoulder
        wrist_shoulder_height_diff = shoulder[1] - wrist[1]  # Negative when wrist is above
        
        # Initialize history if needed
        if "lateral_raise_history" not in state:
            state["lateral_raise_history"] = deque(maxlen=20)
            state["lateral_raise_peak"] = None
            state["lateral_raise_valley"] = None
        
        state["lateral_raise_history"].append(wrist_shoulder_height_diff)
        
        if len(state["lateral_raise_history"]) < 3:
            return False
        
        heights = list(state["lateral_raise_history"])
        
        movement_detected = False
        
        # Peak detection (wrist at shoulder level or above)
        if (heights[-2] < heights[-1] and heights[-2] < heights[-3] and
            heights[-2] < 30):  # Wrist near or above shoulder
            
            if state["lateral_raise_peak"] is None or abs(heights[-2] - state["lateral_raise_peak"]) > 20:
                state["lateral_raise_peak"] = heights[-2]
                
                # Check for rep completion
                if (state["lateral_raise_valley"] is not None and 
                    abs(state["lateral_raise_peak"] - state["lateral_raise_valley"]) > 50 and
                    state["frames_since_last_movement"] >= self.min_rep_interval):
                    
                    movement_detected = True
                    state["lateral_raise_valley"] = None
        
        # Valley detection (wrist down at side)
        elif (heights[-2] > heights[-1] and heights[-2] > heights[-3] and
            heights[-2] > 80):  # Wrist well below shoulder
            
            if state["lateral_raise_valley"] is None or abs(heights[-2] - state["lateral_raise_valley"]) > 20:
                state["lateral_raise_valley"] = heights[-2]
        
        # Handle rep detection
        if movement_detected:
            state["frames_since_last_movement"] = 0
            state.setdefault("rep_buffer", 0)
            state["rep_buffer"] += 1
            
            if state["rep_buffer"] >= self.min_continuous_reps:
                if not state["is_exercising"]:
                    state["is_exercising"] = True
                    state["total_reps"] += state["rep_buffer"]
                    print(f"[LATERAL RAISES STARTED] Counted {state['rep_buffer']} reps")
                else:
                    state["total_reps"] += 1
                
                state["last_exercise_time"] = 0
                state["rep_buffer"] = 0
                return True
        
        # Timeout check
        state["frames_since_last_movement"] += 1
        if state["frames_since_last_movement"] > self.casual_movement_timeout:
            if state.get("rep_buffer", 0) > 0:
                if state["rep_buffer"] < self.min_continuous_reps:
                    state["casual_movements"] += state["rep_buffer"]
                state["rep_buffer"] = 0
                state["is_exercising"] = False
        
        return False

    def _detect_overhead_movement_rep(self, wrist, shoulder, elbow_angle, state):
        """Detect overhead press/front raises - track wrist position above head"""
        # Track wrist Y position (smaller Y = higher in image)
        wrist_y = wrist[1]
        shoulder_y = shoulder[1]
        
        # Initialize history if needed
        if "overhead_history" not in state:
            state["overhead_history"] = deque(maxlen=20)
            state["overhead_peak"] = None
            state["overhead_valley"] = None
        
        state["overhead_history"].append(wrist_y)
        
        if len(state["overhead_history"]) < 3:
            return False
        
        positions = list(state["overhead_history"])
        
        movement_detected = False
        
        # Peak detection (wrist high above shoulder)
        if (positions[-2] < positions[-1] and positions[-2] < positions[-3] and
            positions[-2] < shoulder_y - 80):  # Wrist well above shoulder
            
            if state["overhead_peak"] is None or abs(positions[-2] - state["overhead_peak"]) > 30:
                state["overhead_peak"] = positions[-2]
                
                # Check for rep completion
                if (state["overhead_valley"] is not None and 
                    abs(state["overhead_peak"] - state["overhead_valley"]) > 60 and
                    state["frames_since_last_movement"] >= self.min_rep_interval):
                    
                    movement_detected = True
                    state["overhead_valley"] = None
        
        # Valley detection (wrist at shoulder level)
        elif (positions[-2] > positions[-1] and positions[-2] > positions[-3] and
            abs(positions[-2] - shoulder_y) < 50):
            
            if state["overhead_valley"] is None or abs(positions[-2] - state["overhead_valley"]) > 30:
                state["overhead_valley"] = positions[-2]
        
        # Handle rep detection
        if movement_detected:
            state["frames_since_last_movement"] = 0
            state.setdefault("rep_buffer", 0)
            state["rep_buffer"] += 1
            
            if state["rep_buffer"] >= self.min_continuous_reps:
                if not state["is_exercising"]:
                    state["is_exercising"] = True
                    state["total_reps"] += state["rep_buffer"]
                    exercise_name = "OVERHEAD PRESS" if elbow_angle < 90 else "FRONT RAISES"
                    print(f"[{exercise_name} STARTED] Counted {state['rep_buffer']} reps")
                else:
                    state["total_reps"] += 1
                
                state["last_exercise_time"] = 0
                state["rep_buffer"] = 0
                return True
        
        # Timeout check
        state["frames_since_last_movement"] += 1
        if state["frames_since_last_movement"] > self.casual_movement_timeout:
            if state.get("rep_buffer", 0) > 0:
                if state["rep_buffer"] < self.min_continuous_reps:
                    state["casual_movements"] += state["rep_buffer"]
                state["rep_buffer"] = 0
                state["is_exercising"] = False
        
        return False

    def _detect_generic_arm_rep(self, elbow_angle, state):
        """Fallback generic arm rep detection using elbow angle"""
        # This is essentially your original _detect_rep_with_filtering logic
        return self._detect_bicep_curl_rep(elbow_angle, state)

    def _detect_rep_with_filtering(self, elbow_angle, wrist, shoulder, elbow, state):
        """Enhanced rep detection with improved bicep curl and shoulder press logic"""
        if state["active_arm"] == "none":
            return False
        
        exercise_type = state.get("current_exercise", ExerciseType.UNKNOWN)
        if exercise_type == ExerciseType.UNKNOWN:
            return False
        
        # Initialize rep_state if needed
        if "rep_state" not in state:
            state["rep_state"] = {
                "peak": None,
                "valley": None,
                "history": deque(maxlen=20),
                "frames_since_rep": 0,
                "exercise_type": None
            }
        
        rep_state = state["rep_state"]
        rep_state["frames_since_rep"] += 1
        
        # Clear history if exercise type changed
        if rep_state.get("exercise_type") != exercise_type:
            rep_state["history"].clear()
            rep_state["exercise_type"] = exercise_type
            rep_state["peak"] = None
            rep_state["valley"] = None
        
        # Calculate key distances
        wrist_shoulder_dist = self._calculate_distance(wrist, shoulder)
        elbow_shoulder_dist = self._calculate_distance(elbow, shoulder)
        wrist_elbow_dist = self._calculate_distance(wrist, elbow)
        
        # IMPROVED BICEP CURLS
        if exercise_type == ExerciseType.BICEP_CURLS:
            # Use wrist-shoulder distance as primary metric
            rep_state["history"].append(wrist_shoulder_dist)
            if len(rep_state["history"]) < 3:
                return False
            
            distances = list(rep_state["history"])
            
            # Get baseline measurements
            shoulder_width = state.get("shoulder_width", 120)
            arm_length = state.get("arm_length", 200)
            
            # Relaxed elbow stability check - allow some elbow movement
            if "elbow_baseline" not in rep_state:
                rep_state["elbow_baseline"] = elbow_shoulder_dist
            
            elbow_movement = abs(elbow_shoulder_dist - rep_state["elbow_baseline"])
            
            # Allow more elbow movement for bicep curls (relaxed from 30 to 50)
            if elbow_movement < 50:
                # Peak detection (wrist close to shoulder - flexed position)
                if len(distances) >= 3 and distances[-2] < distances[-1] and distances[-2] < distances[-3]:
                    # More generous threshold for bicep curl flexion
                    flex_threshold = min(shoulder_width * 0.7, arm_length * 0.4)
                    
                    if distances[-2] < flex_threshold:
                        rep_state["peak"] = distances[-2]
                        
                        if rep_state["valley"] is not None:
                            range_of_motion = rep_state["valley"] - rep_state["peak"]
                            # Reduced minimum ROM requirement
                            min_rom = max(arm_length * 0.25, 40)  
                            
                            if (range_of_motion > min_rom and 
                                rep_state["frames_since_rep"] > self.min_rep_interval):
                                
                                rep_state["valley"] = None
                                rep_state["frames_since_rep"] = 0
                                print(f"[BICEP CURL] ROM: {range_of_motion:.1f}, Threshold: {min_rom:.1f}")
                                return self._register_rep(state, "BICEP CURL")
                
                # Valley detection (wrist far from shoulder - extended position)  
                elif len(distances) >= 3 and distances[-2] > distances[-1] and distances[-2] > distances[-3]:
                    # More generous threshold for extension
                    extend_threshold = arm_length * 0.65  # Reduced from 0.8
                    
                    if distances[-2] > extend_threshold:
                        rep_state["valley"] = distances[-2]
        
        # IMPROVED OVERHEAD PRESS
        elif exercise_type == ExerciseType.OVERHEAD_PRESS:
            # Combine Y-position with elbow angle for better detection
            wrist_y = wrist[1]
            shoulder_y = shoulder[1]
            
            # Create composite metric: Y-position weighted by arm extension
            if elbow_angle is not None:
                # Higher elbow angles indicate more extension
                extension_factor = min(elbow_angle / 150.0, 1.0)  # Normalize to 0-1
                # Adjust effective height based on arm extension
                effective_height = (shoulder_y - wrist_y) * extension_factor
            else:
                effective_height = shoulder_y - wrist_y
            
            rep_state["history"].append(effective_height)
            if len(rep_state["history"]) < 3:
                return False
            
            heights = list(rep_state["history"])
            
            # Peak detection (arms extended overhead)
            if len(heights) >= 3 and heights[-2] > heights[-1] and heights[-2] > heights[-3]:
                # More reasonable threshold for overhead position
                overhead_threshold = 60  # Reduced from 100
                
                if heights[-2] > overhead_threshold:
                    rep_state["peak"] = heights[-2]
                    
                    if rep_state["valley"] is not None:
                        vertical_range = rep_state["peak"] - rep_state["valley"]
                        # Reduced minimum vertical range requirement
                        min_vertical_range = 50  # Reduced from 80
                        
                        if (vertical_range > min_vertical_range and 
                            rep_state["frames_since_rep"] > self.min_rep_interval):
                            
                            rep_state["valley"] = None
                            rep_state["frames_since_rep"] = 0
                            print(f"[OVERHEAD PRESS] Vertical range: {vertical_range:.1f}, Extension: {extension_factor:.2f}")
                            return self._register_rep(state, "OVERHEAD PRESS")
            
            # Valley detection (arms at shoulder level or below)
            elif len(heights) >= 3 and heights[-2] < heights[-1] and heights[-2] < heights[-3]:
                # More generous starting position threshold
                if heights[-2] < 30:  # Reduced from abs(positions[-2] - shoulder_y) < 50
                    rep_state["valley"] = heights[-2]
        
        # LATERAL RAISES (keep existing logic - it's working)
        elif exercise_type == ExerciseType.LATERAL_RAISES:
            hip = None
            if hasattr(self, 'last_keypoints'):
                left_hip = self.last_keypoints[11]
                right_hip = self.last_keypoints[12]
                hip = left_hip if state["active_arm"] == "left" else right_hip
            
            if hip is not None and self._is_keypoint_valid(hip):
                wrist_hip_dist = self._calculate_distance(wrist, hip[:2])
                
                # Check if arm is relatively straight
                arm_straightness = abs(wrist_elbow_dist + elbow_shoulder_dist - wrist_shoulder_dist)
                is_straight = arm_straightness < 30
                
                if is_straight:
                    rep_state["history"].append(wrist_hip_dist)
                    if len(rep_state["history"]) < 3:
                        return False
                    
                    distances = list(rep_state["history"])
                    
                    if len(distances) >= 3:
                        # Peak detection (wrist far from hip - raised)
                        if distances[-2] > distances[-1] and distances[-2] > distances[-3]:
                            if distances[-2] > state.get("torso_height", 150) * 1.2:
                                rep_state["peak"] = distances[-2]
                                
                                if rep_state["valley"] is not None:
                                    range_of_motion = rep_state["peak"] - rep_state["valley"]
                                    if range_of_motion > state.get("torso_height", 150) * 0.5:
                                        if rep_state["frames_since_rep"] > self.min_rep_interval:
                                            rep_state["valley"] = None
                                            rep_state["frames_since_rep"] = 0
                                            print(f"[LATERAL RAISE] Hip distance change: {range_of_motion:.1f}")
                                            return self._register_rep(state, "LATERAL RAISE")
                        
                        # Valley detection (wrist close to hip - lowered)
                        elif distances[-2] < distances[-1] and distances[-2] < distances[-3]:
                            if distances[-2] < state.get("torso_height", 150) * 0.8:
                                rep_state["valley"] = distances[-2]
        
        return False

    def _detect_exercise_type(self, keypoints, state):
        """Improved exercise detection with better bicep curl and shoulder press recognition"""
        try:
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_elbow = keypoints[7]
            right_elbow = keypoints[8]
            left_wrist = keypoints[9]
            right_wrist = keypoints[10]
            left_hip = keypoints[11]
            right_hip = keypoints[12]   
            self.last_keypoints = keypoints
            
            required_points = [left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist]
            if not all(self._is_keypoint_valid(point) for point in required_points):
                return ExerciseType.UNKNOWN, 0.0
            
            # Calculate elbow angles for better bicep curl detection
            left_elbow_angle = self._calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = self._calculate_angle(right_shoulder, right_elbow, right_wrist)
            
            # Calculate metrics
            left_wrist_shoulder_dist = self._calculate_distance(left_wrist[:2], left_shoulder[:2])
            right_wrist_shoulder_dist = self._calculate_distance(right_wrist[:2], right_shoulder[:2])
            left_elbow_shoulder_dist = self._calculate_distance(left_elbow[:2], left_shoulder[:2])
            right_elbow_shoulder_dist = self._calculate_distance(right_elbow[:2], right_shoulder[:2])
            
            # Arm straightness
            left_arm_straight = abs(
                self._calculate_distance(left_wrist[:2], left_elbow[:2]) + 
                left_elbow_shoulder_dist - 
                left_wrist_shoulder_dist
            )
            right_arm_straight = abs(
                self._calculate_distance(right_wrist[:2], right_elbow[:2]) + 
                right_elbow_shoulder_dist - 
                right_wrist_shoulder_dist
            )
            
            # Positions
            left_wrist_rel_y = left_wrist[1] - left_shoulder[1]
            right_wrist_rel_y = right_wrist[1] - right_shoulder[1]
            left_elbow_rel_y = left_elbow[1] - left_shoulder[1]
            right_elbow_rel_y = right_elbow[1] - right_shoulder[1]
        
            # Hip distances
            left_wrist_hip_dist = self._calculate_distance(left_wrist[:2], left_hip[:2]) if self._is_keypoint_valid(left_hip) else 0
            right_wrist_hip_dist = self._calculate_distance(right_wrist[:2], right_hip[:2]) if self._is_keypoint_valid(right_hip) else 0
            
            # Initialize exercise scores
            scores = {
                ExerciseType.OVERHEAD_PRESS: 0.0,
                ExerciseType.LATERAL_RAISES: 0.0,
                ExerciseType.BICEP_CURLS: 0.0,
                ExerciseType.TRICEP_EXTENSIONS: 0.0,
                ExerciseType.FRONT_RAISES: 0.0
            }
            
            # IMPROVED OVERHEAD PRESS SCORING
            # Look for high wrists with extended arms
            if left_wrist_rel_y < -40 or right_wrist_rel_y < -40:  # Wrists elevated (reduced from -50)
                scores[ExerciseType.OVERHEAD_PRESS] += 0.3
            if left_elbow[1] < left_shoulder[1] or right_elbow[1] < right_shoulder[1]:  # Elbows up
                scores[ExerciseType.OVERHEAD_PRESS] += 0.2
            # Bonus for arm extension (elbow angles)
            if left_elbow_angle and left_elbow_angle > 120:  # Extended left arm
                scores[ExerciseType.OVERHEAD_PRESS] += 0.25
            if right_elbow_angle and right_elbow_angle > 120:  # Extended right arm
                scores[ExerciseType.OVERHEAD_PRESS] += 0.25
            
            # IMPROVED BICEP CURLS SCORING  
            # Look for bent elbows close to torso
            if left_elbow_shoulder_dist < 60 or right_elbow_shoulder_dist < 60:  # Elbows close (reduced from 80)
                scores[ExerciseType.BICEP_CURLS] += 0.3
            # Bonus for flexed elbow angles
            if left_elbow_angle and left_elbow_angle < 90:  # Flexed left arm
                scores[ExerciseType.BICEP_CURLS] += 0.3
            if right_elbow_angle and right_elbow_angle < 90:  # Flexed right arm
                scores[ExerciseType.BICEP_CURLS] += 0.3
            # Wrists in curling range
            if left_wrist_shoulder_dist < 100 or right_wrist_shoulder_dist < 100:  # Closer wrists (reduced from 120)
                scores[ExerciseType.BICEP_CURLS] += 0.1
            
            # TRICEP EXTENSIONS SCORING (Added)
            # Elbows elevated above shoulder level
            if left_elbow_rel_y < -10 or right_elbow_rel_y < -10:
                scores[ExerciseType.TRICEP_EXTENSIONS] += 0.3

            # Arms extended (large angles)
            if left_elbow_angle and left_elbow_angle > 140:
                scores[ExerciseType.TRICEP_EXTENSIONS] += 0.3

            if right_elbow_angle and right_elbow_angle > 140:
                scores[ExerciseType.TRICEP_EXTENSIONS] += 0.3

            # Wrists further from shoulders
            # if left_wrist_shoulder_dist > 150 or right_wrist_shoulder_dist > 150:
            #     scores[ExerciseType.TRICEP_EXTENSIONS] += 0.1
            
            if "pause_detection" not in state:
                state["pause_detection"] = {
                    "position_history": deque(maxlen=8),
                    "angle_history": deque(maxlen=8),
                    "pause_frames": 0,
                    "last_significant_movement": 0
                }

            pause_state = state["pause_detection"]

            # Store current frame data
            current_wrist_pos = left_wrist[:2] if state.get("active_arm") == "left" else right_wrist[:2]
            current_angle = left_elbow_angle if state.get("active_arm") == "left" else right_elbow_angle

            pause_state["position_history"].append(current_wrist_pos)
            pause_state["angle_history"].append(current_angle)

            if len(pause_state["position_history"]) >= 5:
                # Check for pause (minimal movement over last 4-5 frames)
                recent_positions = list(pause_state["position_history"])[-5:]
                recent_angles = list(pause_state["angle_history"])[-5:]
                
                # Calculate position variance (low = paused)
                pos_variance = np.var(recent_positions, axis=0).sum() if len(recent_positions) > 1 else 0
                
                # Calculate angle variance (low = paused)
                angle_variance = np.var([a for a in recent_angles if a is not None]) if recent_angles else 0
                
                # Detect pause (low movement)
                is_paused = pos_variance < 25 and angle_variance < 15
                
                if is_paused:
                    pause_state["pause_frames"] += 1
                    
                    # If paused for 3+ frames, analyze the pause position
                    if pause_state["pause_frames"] >= 3:
                        current_angle = recent_angles[-1]
                        current_wrist_y = current_wrist_pos[1]
                        shoulder_y = left_shoulder[1] if state.get("active_arm") == "left" else right_shoulder[1]
                        
                        if current_angle is not None:
                            # BICEP CURL PAUSE PATTERN: Paused at shoulder level with small angle (flexed)
                            if (abs(current_wrist_y - shoulder_y) < 30 and  # Wrist near shoulder level
                                current_angle < 80):  # Flexed elbow
                                scores[ExerciseType.BICEP_CURLS] += 0.2
                                # Reduce tricep score if it was high
                                scores[ExerciseType.TRICEP_EXTENSIONS] = max(0, scores[ExerciseType.TRICEP_EXTENSIONS] - 0.15)
                            
                            # TRICEP EXTENSION PAUSE PATTERN: Paused in extended position with large angle
                            elif (current_angle > 140 and  # Extended elbow
                                current_wrist_y > shoulder_y + 20):  # Wrist below shoulder (extended down)
                                scores[ExerciseType.TRICEP_EXTENSIONS] += 0.2
                                # Reduce bicep score if it was high
                                scores[ExerciseType.BICEP_CURLS] = max(0, scores[ExerciseType.BICEP_CURLS] - 0.15)
                else:
                    # Reset pause counter if movement detected
                    pause_state["pause_frames"] = 0

                    
            # LATERAL RAISES (keep existing logic)
            if left_arm_straight < 40 or right_arm_straight < 40:  # Straight arms
                scores[ExerciseType.LATERAL_RAISES] += 0.3
            if left_wrist_hip_dist > 120 or right_wrist_hip_dist > 120:  # Away from body
                scores[ExerciseType.LATERAL_RAISES] += 0.3
            if -40 < left_wrist_rel_y < 40 and -40 < right_wrist_rel_y < 40:  # Shoulder height
                scores[ExerciseType.LATERAL_RAISES] += 0.4
            
            # FRONT RAISES (keep existing logic)
            if abs(left_wrist[0] - left_shoulder[0]) < 40:  # Wrists in front
                scores[ExerciseType.FRONT_RAISES] += 0.25
            if abs(right_wrist[0] - right_shoulder[0]) < 40:
                scores[ExerciseType.FRONT_RAISES] += 0.25
            if -60 < left_wrist_rel_y < -10 or -60 < right_wrist_rel_y < -10:  # Moderate elevation
                scores[ExerciseType.FRONT_RAISES] += 0.5
            
            # Find the best match
            best_exercise = ExerciseType.UNKNOWN
            best_score = 0.4  # Reduced threshold from 0.5 to 0.4
            
            for exercise, score in scores.items():
                if score > best_score:
                    best_score = score
                    best_exercise = exercise
            
            # Add hysteresis to prevent rapid switching
            current_exercise = state.get("current_exercise", ExerciseType.UNKNOWN)
            if current_exercise != ExerciseType.UNKNOWN and current_exercise != best_exercise:
                # Require higher confidence to switch
                if best_score < scores.get(current_exercise, 0) + 0.15:  # Reduced from 0.2
                    return current_exercise, scores.get(current_exercise, 0)
            
            return best_exercise, best_score
            
        except Exception as e:
            print(f"[Error] Exercise detection failed: {e}")
            return ExerciseType.UNKNOWN, 0.0
        
    def _detect_exercise_switch(self, current_exercise, new_exercise, confidence, state):
        """Improved exercise switching with better transition logic"""
        if "exercise_switch_frames" not in state:
            state["exercise_switch_frames"] = 0
            state["pending_exercise"] = None
            state["stable_frames"] = 0
            state["last_switch_time"] = 0
        
        # Increment frame counter
        state["last_switch_time"] += 1
        
        # First exercise detection - immediate
        if current_exercise == ExerciseType.UNKNOWN and new_exercise != ExerciseType.UNKNOWN and confidence > 0.5:
            print(f"[EXERCISE DETECTED] {new_exercise.value} (confidence: {confidence:.2f})")
            state["last_switch_time"] = 0
            return True
        
        # Same exercise - maintain stability
        if current_exercise == new_exercise:
            state["stable_frames"] = min(state["stable_frames"] + 1, 20)
            state["exercise_switch_frames"] = 0
            state["pending_exercise"] = None
            return False
        
        # Prevent too frequent switching
        if state["last_switch_time"] < 15:  # Wait at least 3 seconds at 5 FPS
            return False
        
        # New exercise detected with good confidence
        if new_exercise != ExerciseType.UNKNOWN and confidence > 0.6:
            if state["pending_exercise"] == new_exercise:
                state["exercise_switch_frames"] += 1
                print(f"[SWITCH PENDING] {new_exercise.value} ({state['exercise_switch_frames']}/3)")
                
                if state["exercise_switch_frames"] >= 3:
                    print(f"[SWITCH CONFIRMED] {current_exercise.value} -> {new_exercise.value}")
                    state["stable_frames"] = 0
                    state["last_switch_time"] = 0
                    return True
            else:
                state["pending_exercise"] = new_exercise
                state["exercise_switch_frames"] = 1
        else:
            # Reset if lost detection
            state["exercise_switch_frames"] = 0
            state["pending_exercise"] = None
        
        return False

    def _register_rep(self, state, exercise_name):
        """Register a detected rep - update both total and exercise-specific counter"""
        state["frames_since_last_movement"] = 0
        state["total_reps"] += 1
        state["is_exercising"] = True
        
        # Also update the exercise-specific counter
        exercise_key = state["current_exercise"].value
        state["exercise_reps"][exercise_key] = state["total_reps"]
        
        print(f"[{exercise_name}] Rep {state['total_reps']} (Total for {exercise_key}: {state['exercise_reps'][exercise_key]})")
        return True
        
    def _detect_arm_rep(self, arm_side, elbow_angle, wrist_pos, shoulder_pos, state):
        """Detect repetition for a specific arm"""
        if elbow_angle is None:
            return False
        
        arm_key = f"{arm_side}_arm"
        angle_history_key = f"{arm_side}_elbow_angles"
        peak_key = f"{arm_side}_peak_angle"
        valley_key = f"{arm_side}_valley_angle"
        
        # Add angle to history
        state[angle_history_key].append(elbow_angle)
        
        # Need at least 3 angles for trend analysis
        if len(state[angle_history_key]) < 3:
            return False
        
        angles = list(state[angle_history_key])
        current_angle = angles[-1]
        prev_angle = angles[-2]
        
        # Detect peaks and valleys
        rep_detected = False
        
        # Peak detection (flexion - smaller angle)
        if (len(angles) >= 3 and 
            angles[-2] < angles[-1] and angles[-2] < angles[-3] and
            abs(current_angle - prev_angle) > self.angle_thresh):
            
            # Check if this is a significant peak
            if state[peak_key] is None or abs(angles[-2] - state[peak_key]) > self.angle_thresh:
                state[peak_key] = angles[-2]
                
                # Check for rep completion (peak followed by valley)
                if (state[valley_key] is not None and 
                    abs(state[peak_key] - state[valley_key]) > self.angle_thresh * 2 and
                    state["frames_since_last_movement"] >= self.min_rep_interval):
                    
                    rep_detected = True
                    state[valley_key] = None  # Reset valley
        
        # Valley detection (extension - larger angle)
        elif (len(angles) >= 3 and 
              angles[-2] > angles[-1] and angles[-2] > angles[-3] and
              abs(current_angle - prev_angle) > self.angle_thresh):
            
            if state[valley_key] is None or abs(angles[-2] - state[valley_key]) > self.angle_thresh:
                state[valley_key] = angles[-2]
        
        return rep_detected
    

    def _calculate_upper_body_metrics(self, keypoints):
        """Calculate upper-body proportions for arm exercise normalization"""
        try:
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_wrist = keypoints[9]
            right_wrist = keypoints[10]
            left_hip = keypoints[11]
            right_hip = keypoints[12]

            # Shoulder width
            if (self._is_keypoint_valid(left_shoulder) and 
                self._is_keypoint_valid(right_shoulder)):
                shoulder_width = self._calculate_distance(left_shoulder, right_shoulder)
            else:
                shoulder_width = None

            # Arm length (shoulder Ã¢â€ â€™ wrist)
            arm_length = None
            if (self._is_keypoint_valid(left_shoulder) and self._is_keypoint_valid(left_wrist)):
                arm_length = self._calculate_distance(left_shoulder, left_wrist)
            elif (self._is_keypoint_valid(right_shoulder) and self._is_keypoint_valid(right_wrist)):
                arm_length = self._calculate_distance(right_shoulder, right_wrist)

            # Torso height (shoulder center Ã¢â€ â€™ hip center)
            torso_height = None
            if (self._is_keypoint_valid(left_shoulder) and self._is_keypoint_valid(right_shoulder) and
                self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(right_hip)):
                shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                                (left_shoulder[1] + right_shoulder[1]) / 2]
                hip_center = [(left_hip[0] + right_hip[0]) / 2,
                            (left_hip[1] + right_hip[1]) / 2]
                torso_height = self._calculate_distance(shoulder_center, hip_center)

            return shoulder_width, arm_length, torso_height
        except:
            return None, None, None
        
    def _calculate_lower_body_metrics(self, keypoints):
        """Calculate lower-body proportions for step exercise normalization"""
        try:
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            left_knee = keypoints[13]
            right_knee = keypoints[14]
            left_ankle = keypoints[15]
            right_ankle = keypoints[16]

            # Hip width
            if self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(right_hip):
                hip_width = self._calculate_distance(left_hip, right_hip)
            else:
                hip_width = None

            # Leg length (hip Ã¢â€ â€™ ankle)
            leg_length = None
            if self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(left_ankle):
                leg_length = self._calculate_distance(left_hip, left_ankle)
            elif self._is_keypoint_valid(right_hip) and self._is_keypoint_valid(right_ankle):
                leg_length = self._calculate_distance(right_hip, right_ankle)

            # Torso-to-knee height (hip center Ã¢â€ â€™ knee center)
            torso_height = None
            if (self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(right_hip) and
                self._is_keypoint_valid(left_knee) and self._is_keypoint_valid(right_knee)):
                hip_center = [(left_hip[0] + right_hip[0]) / 2,
                            (left_hip[1] + right_hip[1]) / 2]
                knee_center = [(left_knee[0] + right_knee[0]) / 2,
                            (left_knee[1] + right_knee[1]) / 2]
                torso_height = self._calculate_distance(hip_center, knee_center)

            return hip_width, leg_length, torso_height
        except:
            return None, None, None

    def _handle_exercise_transition(self, old_exercise, new_exercise, state):
        """Handle transition between exercises - preserve separate counts"""
        print(f"[TRANSITION] {old_exercise.value} -> {new_exercise.value}")
        
        # Save current exercise's reps to its specific counter
        if old_exercise != ExerciseType.UNKNOWN:
            old_exercise_key = old_exercise.value
            state["exercise_reps"][old_exercise_key] = state["total_reps"]
            print(f"[SAVED] {old_exercise.value}: {state['total_reps']} reps")
        
        # Load the new exercise's existing count
        new_exercise_key = new_exercise.value
        state["total_reps"] = state["exercise_reps"].get(new_exercise_key, 0)
        print(f"[LOADED] {new_exercise.value}: {state['total_reps']} reps")
        
        # Clear rep detection state for new exercise
        if "rep_state" in state:
            state["rep_state"] = {
                "peak": None,
                "valley": None,
                "history": deque(maxlen=20),
                "frames_since_rep": 0,
                "exercise_type": new_exercise
            }
        
        # Reset exercise-specific tracking
        state["peak_angle"] = None
        state["valley_angle"] = None
        state["frames_since_last_movement"] = 0
        
        # Clear angle histories
        state["left_elbow_angles"].clear()
        state["right_elbow_angles"].clear()
        
        # Reset switch tracking
        state["exercise_switch_frames"] = 0
        state["pending_exercise"] = None
        
    def update(self, person_id: str, keypoints: np.ndarray):
        """Main update function for arm exercise tracking"""
        if person_id not in self.person_states:
            self._init_person(person_id)
        
        state = self.person_states[person_id]
        
        try:
            # Get required keypoints
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_elbow = keypoints[7]
            right_elbow = keypoints[8]
            left_wrist = keypoints[9]
            right_wrist = keypoints[10]
            
            # Validate keypoints
            required_points = [left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist]
            if not all(self._is_keypoint_valid(point) for point in required_points):
                return {
                    "total_reps": state["total_reps"],
                    "casual_movements": state["casual_movements"],
                    "continuous_rep_count": state["continuous_rep_count"],
                    "current_exercise": state["current_exercise"].value,
                    "muscle_group": self.exercise_muscle_map[state["current_exercise"]].value,
                    "is_exercising": state["is_exercising"],
                    "active_arm": state.get("active_arm", "none"),
                    "status": "invalid_keypoints"
                }
            
            # Calculate person metrics
            shoulder_width, arm_length, torso_height = self._calculate_upper_body_metrics(keypoints)
            if shoulder_width is not None:
                state["shoulder_width"] = shoulder_width
            if arm_length is not None:
                state["arm_length"] = arm_length
            if torso_height is not None:
                state["torso_height"] = torso_height
            
            # Select the most visible arm for tracking
            active_arm, shoulder, elbow, wrist = self._select_active_arm(keypoints, state)
            state["active_arm"] = active_arm
            
            if active_arm == "none":
                return {
                    "total_reps": state["total_reps"],
                    "casual_movements": state["casual_movements"],
                    "continuous_rep_count": state["continuous_rep_count"],
                    "current_exercise": state["current_exercise"].value,
                    "muscle_group": self.exercise_muscle_map[state["current_exercise"]].value,
                    "is_exercising": state["is_exercising"],
                    "active_arm": "none",
                    "status": "no_visible_arm"
                }
            
            # Smooth positions for the active arm
            if active_arm == "left":
                smooth_wrist = self._smooth_position(state["left_wrist_history"], wrist[:2])
                smooth_elbow = self._smooth_position(state["left_elbow_history"], elbow[:2])
            else:
                smooth_wrist = self._smooth_position(state["right_wrist_history"], wrist[:2])
                smooth_elbow = self._smooth_position(state["right_elbow_history"], elbow[:2])
            
            # Calculate elbow angle for active arm
            elbow_angle = self._calculate_angle(shoulder, smooth_elbow, smooth_wrist)
            
            # Detect exercise type
            detected_exercise, confidence = self._detect_exercise_type(keypoints, state)
            
             # Get current exercise
            current_exercise = state.get("current_exercise", ExerciseType.UNKNOWN)
            
            # CHECK FOR EXERCISE SWITCH - This is where you call it
            should_switch = self._detect_exercise_switch(
                current_exercise, 
                detected_exercise, 
                confidence, 
                state
            )

            if should_switch:
                if current_exercise == ExerciseType.UNKNOWN:
                    # First exercise detected
                    state["current_exercise"] = detected_exercise
                    state["exercise_confidence"] = confidence
                    print(f"[EXERCISE STARTED] Now tracking: {detected_exercise.value}")
                else:
                    # Switching from one exercise to another
                    self._handle_exercise_transition(
                        current_exercise,
                        detected_exercise,
                        state
                    )
                    state["current_exercise"] = detected_exercise
                    state["exercise_confidence"] = confidence
            

            # Only detect reps if we have a confirmed exercise
            rep_detected = False
            if state["current_exercise"] != ExerciseType.UNKNOWN:
                rep_detected = self._detect_rep_with_filtering(
                    elbow_angle,
                    smooth_wrist,
                    shoulder[:2],
                    smooth_elbow,
                    state
                )

            arm_rep = self._detect_arm_rep(active_arm,elbow_angle,smooth_wrist,shoulder[:2],state)
            #print(f'arm rep : {arm_rep}')
            
            if rep_detected:
                state["frames_since_last_movement"] = 0
                if not state["is_exercising"]:
                    state["is_exercising"] = True
                state["total_reps"] += 1
                print(f"[REP DETECTED] Person {person_id} - {active_arm} arm rep! Total exercise reps: {state['total_reps']}")
            
            # Get current muscle group
            current_muscle_group = self.exercise_muscle_map[state["current_exercise"]]
            
            return {
                'rep_detected': rep_detected,
                "total_reps": state["total_reps"],
                "exercise_reps": state["exercise_reps"],
                "casual_movements": state["casual_movements"],
                "continuous_rep_count": state["continuous_rep_count"],
                "current_exercise": state["current_exercise"].value,
                "muscle_group": current_muscle_group.value,
                "exercise_confidence": state["exercise_confidence"],
                "active_arm": state["active_arm"],
                "is_exercising": state["is_exercising"],
                "elbow_angle": elbow_angle,
                "left_arm_visibility": state["left_arm_visibility"],
                "right_arm_visibility": state["right_arm_visibility"],
                "status": "tracking"
            }
            
        except Exception as e:
            print(f"[Error] Person ID {person_id}: {e}")
            import traceback
            traceback.print_exc()
            return {
                "total_reps": state["total_reps"],
                "casual_movements": state["casual_movements"],
                "continuous_rep_count": state["continuous_rep_count"],
                "current_exercise": state["current_exercise"].value,
                "muscle_group": self.exercise_muscle_map[state["current_exercise"]].value,
                "is_exercising": state["is_exercising"],
                "status": "error",
                "error": str(e)
            }
    
    def get_person_stats(self, person_id):
        """Get detailed statistics for a person"""
        if person_id not in self.person_states:
            return None
        
        state = self.person_states[person_id]
        return {
            "total_reps": state["total_reps"],
            "casual_movements": state["casual_movements"],
            "continuous_rep_count": state["continuous_rep_count"],
            "current_exercise": state["current_exercise"].value,
            "muscle_group": self.exercise_muscle_map[state["current_exercise"]].value,
            "exercise_confidence": state["exercise_confidence"],
            "active_arm": state["active_arm"],
            "is_exercising": state["is_exercising"],
            "left_arm_visibility": state["left_arm_visibility"],
            "right_arm_visibility": state["right_arm_visibility"],
            "frames_since_last_movement": state["frames_since_last_movement"],
            "shoulder_width": state.get("shoulder_width", "unknown"),
            "arm_length": state.get("arm_length", "unknown")
        }
    
    def reset_person(self, person_id):
        """Reset tracking for a specific person"""
        if person_id in self.person_states:
            del self.person_states[person_id]
    
    def reset_all(self):
        """Reset all tracking data"""
        self.person_states = {}
    
    def get_supported_exercises(self):
        """Get list of supported exercises and their target muscle groups"""
        return {exercise.value: muscle.value for exercise, muscle in self.exercise_muscle_map.items()}


# Usage function for integration with CCTV pipeline
def process_arm_exercises(arm_tracker, frame_data_list):
    """
    Process arm exercises from CCTV frame data
    frame_data_list: list of (person_id, keypoints)
    """
    results = {}
    id_entries = {}
    
    # Handle duplicate person IDs
    for person_id, keypoints in frame_data_list:
        if person_id not in id_entries:
            id_entries[person_id] = []
        id_entries[person_id].append(keypoints)
    
    # Pick most visible detection per ID
    filtered_entries = {}
    for person_id, keypoints_list in id_entries.items():
        if len(keypoints_list) == 1:
            filtered_entries[person_id] = keypoints_list[0]
        else:
            # Pick detection with highest confidence (assuming keypoints include confidence)
            best_keypoints = None
            best_confidence = 0
            for kp in keypoints_list:
                if kp is not None and len(kp) > 0:
                    # Calculate average confidence if available
                    if len(kp[0]) >= 3:
                        avg_confidence = np.mean([point[2] for point in kp if len(point) >= 3])
                        if avg_confidence > best_confidence:
                            best_confidence = avg_confidence
                            best_keypoints = kp
                    else:
                        best_keypoints = kp
            filtered_entries[person_id] = best_keypoints
    

    # Process each person
    for person_id, keypoints in filtered_entries.items():
        if keypoints is not None:
            result = arm_tracker.update(person_id, keypoints)
            results[person_id] = result
    
    return results


# Example usage
if __name__ == "__main__":
    # Initialize arm exercise tracker with updated parameters
    arm_tracker = CCTVArmExerciseTracker(
        angle_thresh=Config.ARM_ANGLE_THRESH,
        movement_thresh=Config.ARM_MOVEMENT_THRESH,
        min_rep_interval=Config.MIN_REP_INTERVAL,
        confidence_thresh=0.4,
        min_continuous_reps=Config.MIN_CONTINUOUS_REPS,      # Require continuous reps to count as exercise
        casual_movement_timeout=Config.CASUAL_MOVEMENT_TIMEOUT   # Reset if no movement for 30 frames
    )
    
    # Print supported exercises
    print("Supported Exercises:")
    for exercise, muscle in arm_tracker.get_supported_exercises().items():
        print(f"  {exercise.replace('_', ' ').title()} -> {muscle.title()}")
    
    print(f"\nFiltering Rules:")
    print(f"  - Minimum continuous reps to count as exercise: {arm_tracker.min_continuous_reps}")
    print(f"  - Casual movements are tracked separately and not counted as exercise reps")
    print(f"  - Only the most visible arm is used for tracking (no individual arm counting)")
    
    # Example frame processing
    sample_keypoints = np.random.rand(17, 3) * 100  # Replace with actual keypoints
    
    result = arm_tracker.update("person_1", sample_keypoints)
    print(f"\nTracking Result:")
    print(f"Exercise Reps: {result['total_reps']}")
    print(f"Casual Movements: {result['casual_movements']}")
    print(f"Current Progress: {result['continuous_rep_count']}/{arm_tracker.min_continuous_reps}")
    print(f"Is Exercising: {result['is_exercising']}")
    print(f"Active Arm: {result['active_arm']}")
    print(f"Exercise: {result['current_exercise'].replace('_', ' ').title()}")
    print(f"Muscle Group: {result['muscle_group'].title()}")
    print(f"Status: {result['status']}")
    
    # Print supported exercises
    print("Supported Exercises:")
    for exercise, muscle in arm_tracker.get_supported_exercises().items():
        print(f"  {exercise.replace('_', ' ').title()} -> {muscle.title()}")
    
    # Example frame processing
    sample_keypoints = np.random.rand(17, 3) * 100  # Replace with actual keypoints
    
    result = arm_tracker.update("person_1", sample_keypoints)
    print(f"\nTracking Result:")
    print(f"Total Reps: {result['total_reps']}")
    print(f"Exercise: {result['current_exercise'].replace('_', ' ').title()}")
    print(f"Muscle Group: {result['muscle_group'].title()}")
    print(f"Status: {result['status']}")