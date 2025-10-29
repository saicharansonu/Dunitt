"""
Fixed EnhancedLegPushupTracker - Compatible with existing exercise_tracker.py
Maintains same parameter interface while fixing the pushup/leg exercise interference
"""

import numpy as np
import math
from collections import deque
from enum import Enum

class WorkoutStatus(Enum):
    IDLE = "idle"
    WARMING_UP = "warming_up"
    WORKING_OUT = "working_out"
    RESTING = "resting"
    COOLING_DOWN = "cooling_down"

class BodyPosition(Enum):
    STANDING = "standing"
    HORIZONTAL = "horizontal"
    SITTING = "sitting"
    UNKNOWN = "unknown"

class ExerciseMode(Enum):
    STANDING_EXERCISES = "standing"  # Legs, squats, lunges
    HORIZONTAL_EXERCISES = "horizontal"  # Pushups only
    MIXED_EXERCISES = "mixed"
    IDLE = "idle"

class LegExerciseType(Enum):
    SQUATS = "squats"
    LUNGES = "lunges"
    LEG_RAISES = "leg_raises"
    CALF_RAISES = "calf_raises"
    WALL_SIT = "wall_sit"
    SIDE_LUNGES = "side_lunges"
    STEP_UPS = "step_ups"
    UNKNOWN = "unknown"

class PushupType(Enum):
    STANDARD_PUSHUP = "standard_pushup"
    INCLINE_PUSHUP = "incline_pushup"
    DECLINE_PUSHUP = "decline_pushup"
    WIDE_PUSHUP = "wide_pushup"
    DIAMOND_PUSHUP = "diamond_pushup"
    UNKNOWN = "unknown"

class LegMuscleGroup(Enum):
    QUADRICEPS = "quadriceps"
    HAMSTRINGS = "hamstrings"
    GLUTES = "glutes"
    CALVES = "calves"
    HIP_FLEXORS = "hip_flexors"
    ADDUCTORS = "adductors"
    UNKNOWN = "unknown"

class PushupMuscleGroup(Enum):
    CHEST = "chest"
    TRICEPS = "triceps" 
    SHOULDERS = "shoulders"
    CORE = "core"
    UNKNOWN = "unknown"

class EnhancedLegPushupTracker:
    """
    FIXED Enhanced tracker - maintains compatibility while fixing interference issues
    """
    
    def __init__(self,
                 angle_thresh=20.0,                    # ORIGINAL PARAMETER NAME
                 movement_thresh=25.0,                 # ORIGINAL PARAMETER NAME
                 min_rep_interval=15,                  # ORIGINAL PARAMETER NAME
                 confidence_thresh=0.5,                # ORIGINAL PARAMETER NAME
                 smoothing_window=5,                   # ORIGINAL PARAMETER NAME
                 min_continuous_reps=3,                # ORIGINAL PARAMETER NAME
                 casual_movement_timeout=45,           # ORIGINAL PARAMETER NAME
                 
                 # Enhanced parameters (keep original names for compatibility)
                 horizontal_body_thresh=30.0,          # ORIGINAL PARAMETER NAME
                 standing_body_thresh=60.0,            # NEW: Min angle for standing
                 workout_intensity_thresh=0.7,         # ORIGINAL PARAMETER NAME
                 idle_timeout_frames=150,              # ORIGINAL PARAMETER NAME
                 warmup_duration_frames=50):           # ORIGINAL PARAMETER NAME
        
        # CRITICAL FIX: Map original parameters to exercise-specific ones
        # LEG exercise parameters (use original values + adjustments)
        self.leg_angle_thresh = angle_thresh + 5.0      # Make legs less sensitive
        self.leg_movement_thresh = movement_thresh + 5.0
        self.leg_min_rep_interval = min_rep_interval + 5
        
        # PUSHUP exercise parameters (use original values, make more sensitive)
        self.pushup_angle_thresh = angle_thresh - 5.0   # Make pushups more sensitive
        self.pushup_movement_thresh = movement_thresh - 5.0
        self.pushup_min_rep_interval = min_rep_interval
        
        # Original parameters (maintain compatibility)
        self.angle_thresh = angle_thresh
        self.movement_thresh = movement_thresh
        self.min_rep_interval = min_rep_interval
        self.confidence_thresh = confidence_thresh
        self.smoothing_window = smoothing_window
        self.min_continuous_reps = min_continuous_reps
        self.casual_movement_timeout = casual_movement_timeout
        
        # Enhanced parameters (CRITICAL FIX: Make horizontal detection stricter)
        self.horizontal_body_thresh = min(horizontal_body_thresh, 20.0)  # Force stricter
        self.standing_body_thresh = standing_body_thresh
        self.workout_intensity_thresh = workout_intensity_thresh
        self.idle_timeout_frames = idle_timeout_frames
        self.warmup_duration_frames = warmup_duration_frames
        
        # CRITICAL FIX: Add exercise mode control
        self.horizontal_stability_frames = 5    # Must be horizontal for 5 frames
        self.mode_switch_delay = 30            # Frames before switching modes
        
        self.person_states = {}
        
        # Exercise to muscle group mapping
        self.leg_exercise_muscle_map = {
            LegExerciseType.SQUATS: LegMuscleGroup.QUADRICEPS,
            LegExerciseType.LUNGES: LegMuscleGroup.QUADRICEPS,
            LegExerciseType.LEG_RAISES: LegMuscleGroup.HIP_FLEXORS,
            LegExerciseType.CALF_RAISES: LegMuscleGroup.CALVES,
            LegExerciseType.WALL_SIT: LegMuscleGroup.QUADRICEPS,
            LegExerciseType.SIDE_LUNGES: LegMuscleGroup.ADDUCTORS,
            LegExerciseType.STEP_UPS: LegMuscleGroup.QUADRICEPS,
            LegExerciseType.UNKNOWN: LegMuscleGroup.UNKNOWN
        }
        
        self.pushup_exercise_muscle_map = {
            PushupType.STANDARD_PUSHUP: PushupMuscleGroup.CHEST,
            PushupType.INCLINE_PUSHUP: PushupMuscleGroup.CHEST,
            PushupType.DECLINE_PUSHUP: PushupMuscleGroup.CHEST,
            PushupType.WIDE_PUSHUP: PushupMuscleGroup.CHEST,
            PushupType.DIAMOND_PUSHUP: PushupMuscleGroup.TRICEPS,
            PushupType.UNKNOWN: PushupMuscleGroup.UNKNOWN
        }
        
        # Calorie estimation per rep
        self.leg_calories_per_rep = {
            LegExerciseType.SQUATS: 0.4,
            LegExerciseType.LUNGES: 0.5,
            LegExerciseType.LEG_RAISES: 0.3,
            LegExerciseType.CALF_RAISES: 0.2,
            LegExerciseType.WALL_SIT: 0.8,
            LegExerciseType.SIDE_LUNGES: 0.4,
            LegExerciseType.STEP_UPS: 0.6,
            LegExerciseType.UNKNOWN: 0.3
        }
        
        self.pushup_calories_per_rep = {
            PushupType.STANDARD_PUSHUP: 0.5,
            PushupType.INCLINE_PUSHUP: 0.4,
            PushupType.DECLINE_PUSHUP: 0.6,
            PushupType.WIDE_PUSHUP: 0.5,
            PushupType.DIAMOND_PUSHUP: 0.6,
            PushupType.UNKNOWN: 0.5
        }
    
    def _init_person(self, person_id):
        """Initialize enhanced tracking state with FIXED exercise mode separation"""
        self.person_states[person_id] = {
            # CRITICAL FIX: Add exercise mode to prevent interference
            "current_exercise_mode": ExerciseMode.IDLE,
            "exercise_mode_history": deque(maxlen=10),
            "frames_in_current_mode": 0,
            "frames_since_mode_switch": 0,
            
            # Basic tracking
            "total_leg_reps": 0,
            "total_pushup_reps": 0,
            "casual_leg_movements": 0,
            "casual_pushup_movements": 0,
            "continuous_leg_rep_count": 0,
            "continuous_pushup_rep_count": 0,
            "frames_since_last_movement": 0,
            "is_doing_leg_exercise": False,
            "is_doing_pushup_exercise": False,
            "current_exercise_type": "none",
            
            # Enhanced body position tracking (CRITICAL FIX)
            "body_position": BodyPosition.UNKNOWN,
            "body_position_history": deque(maxlen=10),
            "body_angle_history": deque(maxlen=self.smoothing_window),
            "stable_horizontal_frames": 0,  # CRITICAL: Track stability
            "stable_standing_frames": 0,
            
            # SEPARATED tracking states (CRITICAL FIX)
            "frames_since_last_leg_rep": 0,      # SEPARATE counter for legs
            "frames_since_last_pushup_rep": 0,   # SEPARATE counter for pushups
            
            # Enhanced workout status tracking
            "workout_status": WorkoutStatus.IDLE,
            "workout_intensity": 0.0,
            "intensity_history": deque(maxlen=20),
            "total_workout_time": 0,
            "active_workout_time": 0,
            "rest_time": 0,
            "workout_efficiency": 0.0,
            
            # Enhanced leg tracking - most visible leg selection
            "active_leg": "none",
            "left_leg_visibility": 0.0,
            "right_leg_visibility": 0.0,
            "leg_visibility_history": deque(maxlen=5),
            
            # Position history for smoothing
            "left_knee_history": deque(maxlen=self.smoothing_window),
            "right_knee_history": deque(maxlen=self.smoothing_window),
            "left_ankle_history": deque(maxlen=self.smoothing_window),
            "right_ankle_history": deque(maxlen=self.smoothing_window),
            "left_hip_history": deque(maxlen=self.smoothing_window),
            "right_hip_history": deque(maxlen=self.smoothing_window),
            
            # # Enhanced pushup tracking - horizontal position detection
            # "left_elbow_history": deque(maxlen=self.smoothing_window),
            # "right_elbow_history": deque(maxlen=self.smoothing_window),
            # "left_wrist_history": deque(maxlen=self.smoothing_window),
            # "right_wrist_history": deque(maxlen=self.smoothing_window),
            # "left_shoulder_history": deque(maxlen=self.smoothing_window),
            # "right_shoulder_history": deque(maxlen=self.smoothing_window),
            
            # SEPARATED Angle histories (CRITICAL FIX)
            "leg_knee_angles": deque(maxlen=20),        # ONLY for legs
            "leg_hip_angles": deque(maxlen=20),         # ONLY for legs
            "pushup_elbow_angles": deque(maxlen=20),    # ONLY for pushups
            
            # Exercise detection
            "current_leg_exercise": LegExerciseType.UNKNOWN,
            "current_pushup_exercise": PushupType.UNKNOWN,
            "leg_exercise_confidence": 0.0,
            "pushup_exercise_confidence": 0.0,
            "movement_pattern": deque(maxlen=30),
            
            # Reference measurements
            "leg_length": None,
            "torso_height": None,
            "arm_length": None,
            
            # SEPARATED Peak tracking (CRITICAL FIX)
            "leg_peak_angle": None,
            "leg_valley_angle": None,
            "pushup_peak_angle": None,
            "pushup_valley_angle": None,
            
            # Calories burned
            "total_leg_calories": 0.0,
            "total_pushup_calories": 0.0,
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
            p1 = np.array(point1[:2])
            p2 = np.array(point2[:2])
            p3 = np.array(point3[:2])
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle) * 180 / np.pi
            
            return angle
        except:
            return None
    
    def _calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.linalg.norm(np.array(point1[:2]) - np.array(point2[:2]))
    
    def _detect_body_position(self, keypoints, state):
        """FIXED: Enhanced body position detection with stricter horizontal requirements"""
        try:
            # Get key body points
            nose = keypoints[0]
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            # Check if we have valid points for body position analysis
            required_points = [nose, left_shoulder, right_shoulder, left_hip, right_hip]
            if not all(self._is_keypoint_valid(point) for point in required_points):
                return BodyPosition.UNKNOWN
            
            # Calculate body centers
            shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2]
            hip_center = [(left_hip[0] + right_hip[0]) / 2,
                         (left_hip[1] + right_hip[1]) / 2]
            
            # Calculate torso angle from horizontal (CRITICAL FIX: More precise calculation)
            torso_vector = [hip_center[0] - shoulder_center[0], 
                           hip_center[1] - shoulder_center[1]]
            
            # Calculate angle from horizontal (0° = perfectly horizontal)
            if abs(torso_vector[0]) < 1e-6:  # Avoid division by zero
                body_angle = 90  # Vertical
            else:
                angle_rad = math.atan2(abs(torso_vector[1]), abs(torso_vector[0]))
                body_angle = math.degrees(angle_rad)
            
            # Smooth the body angle
            state["body_angle_history"].append(body_angle)
            if len(state["body_angle_history"]) < 3:
                return BodyPosition.UNKNOWN
                
            smoothed_angle = np.mean(list(state["body_angle_history"]))
            
            # CRITICAL FIX: Stricter position determination with stability
            current_position = BodyPosition.UNKNOWN
            
            if smoothed_angle <= self.horizontal_body_thresh:
                current_position = BodyPosition.HORIZONTAL
                state["stable_horizontal_frames"] += 1
                state["stable_standing_frames"] = 0
            elif smoothed_angle >= self.standing_body_thresh:
                current_position = BodyPosition.STANDING
                state["stable_standing_frames"] += 1
                state["stable_horizontal_frames"] = 0
            else:
                current_position = BodyPosition.SITTING
                state["stable_horizontal_frames"] = 0
                state["stable_standing_frames"] = 0
            
            # Update position history
            state["body_position_history"].append(current_position)
            
            # CRITICAL FIX: Require stability before confirming horizontal position
            if (current_position == BodyPosition.HORIZONTAL and 
                state["stable_horizontal_frames"] >= self.horizontal_stability_frames):
                state["body_position"] = BodyPosition.HORIZONTAL
            elif (current_position == BodyPosition.STANDING and 
                  state["stable_standing_frames"] >= 3):
                state["body_position"] = BodyPosition.STANDING
            else:
                # Keep previous stable position if not stable enough
                if len(state["body_position_history"]) > 0:
                    # Use most common recent position
                    recent_positions = list(state["body_position_history"])[-3:]
                    if recent_positions:
                        from collections import Counter
                        most_common = Counter(recent_positions).most_common(1)[0][0]
                        state["body_position"] = most_common
            
            return state["body_position"]
            
        except Exception as e:
            print(f"[Error] Body position detection failed: {e}")
            return BodyPosition.UNKNOWN
        
    def _leg_joints_active(self, keypoints, state, angle_thresh=None):
        """Check if legs are actually moving (hip–knee–ankle)"""
        if angle_thresh is None:
            angle_thresh = self.leg_angle_thresh

        left_hip = keypoints[11]; right_hip = keypoints[12]
        left_knee = keypoints[13]; right_knee = keypoints[14]
        left_ankle = keypoints[15]; right_ankle = keypoints[16]

        if not (self._is_keypoint_valid(left_hip) and self._is_keypoint_valid(left_knee) and self._is_keypoint_valid(left_ankle)):
            return False
        if not (self._is_keypoint_valid(right_hip) and self._is_keypoint_valid(right_knee) and self._is_keypoint_valid(right_ankle)):
            return False

        # Calculate simple hip–knee–ankle angles for left & right
        left_knee_angle = self._calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = self._calculate_angle(right_hip, right_knee, right_ankle)

        # Compare with history
        prev_left = state["leg_knee_angles"][-1] if state["leg_knee_angles"] else left_knee_angle
        prev_right = state["leg_knee_angles"][-1] if state["leg_knee_angles"] else right_knee_angle

        if left_knee_angle and abs(left_knee_angle - prev_left) > angle_thresh:
            return True
        if right_knee_angle and abs(right_knee_angle - prev_right) > angle_thresh:
            return True

        return False

    def _determine_exercise_mode(self, body_position,keypoints, state):
        """CRITICAL FIX: Determine exercise mode with proper exclusion logic"""
        current_mode = state["current_exercise_mode"]
        new_mode = current_mode
        
        # Increment frame counters
        state["frames_in_current_mode"] += 1
        state["frames_since_mode_switch"] += 1
        
        # CRITICAL FIX: Mode determination with strict horizontal requirements
        if (body_position == BodyPosition.HORIZONTAL and 
            state["stable_horizontal_frames"] >= self.horizontal_stability_frames):
            # Only switch to horizontal mode if truly stable
            if state["frames_since_mode_switch"] >= self.mode_switch_delay:
                new_mode = ExerciseMode.HORIZONTAL_EXERCISES
        
        elif body_position == BodyPosition.STANDING:
            if self._leg_joints_active(keypoints,state):   # ✅ check hips/knees
                new_mode = ExerciseMode.STANDING_EXERCISES
            else:
                new_mode = ExerciseMode.IDLE
                
            # # Switch to standing mode (less strict)
            # if state["frames_since_mode_switch"] >= self.mode_switch_delay // 2:
            #     new_mode = ExerciseMode.STANDING_EXERCISES
        
        else:
            # Unknown or sitting - go to idle
            if state["frames_in_current_mode"] >= self.mode_switch_delay:
                new_mode = ExerciseMode.IDLE
        
        # Handle mode transitions with proper cleanup
        if new_mode != current_mode:
            print(f"[EXERCISE MODE CHANGE] {current_mode.value} -> {new_mode.value}")
            
            # Reset exercise states when switching modes (CRITICAL FIX)
            if current_mode == ExerciseMode.HORIZONTAL_EXERCISES and new_mode != ExerciseMode.HORIZONTAL_EXERCISES:
                self._reset_pushup_state(state)
                print(f"[MODE SWITCH] Reset pushup state - no longer horizontal")
            
            if current_mode == ExerciseMode.STANDING_EXERCISES and new_mode != ExerciseMode.STANDING_EXERCISES:
                self._reset_leg_state(state)
                print(f"[MODE SWITCH] Reset leg state - no longer standing")
            
            state["current_exercise_mode"] = new_mode
            state["frames_in_current_mode"] = 0
            state["frames_since_mode_switch"] = 0
        
        state["exercise_mode_history"].append(new_mode)
        return new_mode
    
    def _reset_pushup_state(self, state):
        """Reset pushup-specific state"""
        if state["continuous_pushup_rep_count"] > 0:
            if state["continuous_pushup_rep_count"] < self.min_continuous_reps:
                state["casual_pushup_movements"] += state["continuous_pushup_rep_count"]
                print(f"[PUSHUP RESET] {state['continuous_pushup_rep_count']} casual pushup movements")
        
        state["continuous_pushup_rep_count"] = 0
        state["is_doing_pushup_exercise"] = False
        state["pushup_peak_angle"] = None
        state["pushup_valley_angle"] = None
        state["pushup_elbow_angles"].clear()
    
    def _reset_leg_state(self, state):
        """Reset leg-specific state"""
        if state["continuous_leg_rep_count"] > 0:
            if state["continuous_leg_rep_count"] < self.min_continuous_reps:
                state["casual_leg_movements"] += state["continuous_leg_rep_count"]
                print(f"[LEG RESET] {state['continuous_leg_rep_count']} casual leg movements")
        
        state["continuous_leg_rep_count"] = 0
        state["is_doing_leg_exercise"] = False
        state["leg_peak_angle"] = None
        state["leg_valley_angle"] = None
        state["leg_knee_angles"].clear()
    
    def _select_most_visible_leg(self, keypoints, state):
        """Select the most visible leg for tracking based on keypoint confidence and completeness"""
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        left_knee = keypoints[13]
        right_knee = keypoints[14]
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]
        
        # Calculate visibility score for left leg
        left_leg_points = [left_hip, left_knee, left_ankle]
        left_visibility = 0.0
        left_valid_points = 0
        
        for point in left_leg_points:
            if self._is_keypoint_valid(point):
                left_valid_points += 1
                confidence = point[2] if len(point) >= 3 else 1.0
                left_visibility += confidence
        
        # Calculate visibility score for right leg
        right_leg_points = [right_hip, right_knee, right_ankle]
        right_visibility = 0.0
        right_valid_points = 0
        
        for point in right_leg_points:
            if self._is_keypoint_valid(point):
                right_valid_points += 1
                confidence = point[2] if len(point) >= 3 else 1.0
                right_visibility += confidence
        
        # Factor in completeness (having all 3 points is better)
        left_completeness = left_valid_points / 3.0
        right_completeness = right_valid_points / 3.0
        
        # Combined score: visibility + completeness bonus
        left_total_score = left_visibility + (left_completeness * 2.0)
        right_total_score = right_visibility + (right_completeness * 2.0)
        
        # Update state
        state["left_leg_visibility"] = left_total_score
        state["right_leg_visibility"] = right_total_score
        
        # Add to visibility history for stability
        state["leg_visibility_history"].append({
            "left": left_total_score,
            "right": right_total_score
        })
        
        # Use average visibility over recent frames for stability
        if len(state["leg_visibility_history"]) >= 3:
            recent_left = np.mean([h["left"] for h in list(state["leg_visibility_history"])[-3:]])
            recent_right = np.mean([h["right"] for h in list(state["leg_visibility_history"])[-3:]])
            
            # Select active leg with hysteresis to prevent flickering
            current_active = state["active_leg"]
            threshold_diff = 0.5  # Minimum difference to switch legs
            
            if current_active == "left":
                if recent_right > recent_left + threshold_diff:
                    state["active_leg"] = "right"
            elif current_active == "right":
                if recent_left > recent_right + threshold_diff:
                    state["active_leg"] = "left"
            else:
                # No current active leg, choose the better one
                if recent_left > recent_right and recent_left > 1.5:
                    state["active_leg"] = "left"
                elif recent_right > 1.5:
                    state["active_leg"] = "right"
                else:
                    state["active_leg"] = "none"
        else:
            # Not enough history, use current frame
            if left_total_score > right_total_score and left_total_score > 1.5:
                state["active_leg"] = "left"
            elif right_total_score > 1.5:
                state["active_leg"] = "right"
            else:
                state["active_leg"] = "none"
        
        # Return the selected leg keypoints
        if state["active_leg"] == "left":
            return "left", left_hip, left_knee, left_ankle
        elif state["active_leg"] == "right":
            return "right", right_hip, right_knee, right_ankle
        else:
            return "none", None, None, None
    
    def _detect_enhanced_pushup_rep(self, keypoints, state):
        """CRITICAL FIX: Enhanced pushup detection - only when body is horizontal AND in horizontal mode"""
        
        # CRITICAL CHECK 1: Only proceed if in horizontal exercise mode
        if state["current_exercise_mode"] != ExerciseMode.HORIZONTAL_EXERCISES:
            return False
        
        # CRITICAL CHECK 2: Verify body is actually horizontal
        if state["body_position"] != BodyPosition.HORIZONTAL:
            return False
        
        # CRITICAL CHECK 3: Ensure we've been horizontal long enough
        if state["stable_horizontal_frames"] < self.horizontal_stability_frames:
            return False
        
        try:
            # Now proceed with pushup detection since body is confirmed horizontal
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_elbow = keypoints[7]
            right_elbow = keypoints[8]
            left_wrist = keypoints[9]
            right_wrist = keypoints[10]
            
            if not all(self._is_keypoint_valid(point) for point in [left_shoulder, right_shoulder, left_elbow, right_elbow]):
                return False
            
            # Calculate elbow angles for both arms
            left_elbow_angle = self._calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = self._calculate_angle(right_shoulder, right_elbow, right_wrist)
            
            if left_elbow_angle is None or right_elbow_angle is None:
                return False
            
            # Use average elbow angle for pushup detection
            avg_elbow_angle = (left_elbow_angle + right_elbow_angle) / 2
            
            # Add to PUSHUP-SPECIFIC angle history (CRITICAL FIX)
            state["pushup_elbow_angles"].append(avg_elbow_angle)
            
            # Pushup rep detection using peak-valley analysis
            angles = list(state["pushup_elbow_angles"])
            if len(angles) < 3:
                return False
            
            current_angle = angles[-1]
            prev_angle = angles[-2]
            
            rep_detected = False
            
            # Peak detection (flexion - going down, smaller angle) - USE PUSHUP THRESHOLDS
            if (len(angles) >= 3 and 
                angles[-2] < angles[-1] and angles[-2] < angles[-3] and
                abs(current_angle - prev_angle) > self.pushup_angle_thresh):
                
                if state["pushup_peak_angle"] is None or abs(angles[-2] - state["pushup_peak_angle"]) > self.pushup_angle_thresh:
                    state["pushup_peak_angle"] = angles[-2]
                    
                    # Check for rep completion (down and back up)
                    if (state["pushup_valley_angle"] is not None and 
                        abs(state["pushup_peak_angle"] - state["pushup_valley_angle"]) > self.pushup_angle_thresh * 1.5 and
                        state["frames_since_last_pushup_rep"] >= self.pushup_min_rep_interval):
                        
                        rep_detected = True
                        state["pushup_valley_angle"] = None
                        print(f"[PUSHUP REP] Detected in HORIZONTAL mode - angle range: {state['pushup_peak_angle']:.1f}°")
            
            # Valley detection (extension - going up, larger angle)
            elif (len(angles) >= 3 and 
                  angles[-2] > angles[-1] and angles[-2] > angles[-3] and
                  abs(current_angle - prev_angle) > self.pushup_angle_thresh):
                
                if state["pushup_valley_angle"] is None or abs(angles[-2] - state["pushup_valley_angle"]) > self.pushup_angle_thresh:
                    state["pushup_valley_angle"] = angles[-2]
            
            if rep_detected:
                state["frames_since_last_movement"] = 0
                state["frames_since_last_pushup_rep"] = 0  # SEPARATE counter
                state["continuous_pushup_rep_count"] += 1
                state["current_exercise_type"] = "pushup"
                
                # Check if we have enough continuous reps to count as exercise
                if state["continuous_pushup_rep_count"] >= self.min_continuous_reps:
                    if not state["is_doing_pushup_exercise"]:
                        state["is_doing_pushup_exercise"] = True
                        state["total_pushup_reps"] += state["continuous_pushup_rep_count"]
                        
                        # Calculate calories
                        calories = state["continuous_pushup_rep_count"] * self.pushup_calories_per_rep.get(
                            state["current_pushup_exercise"], 0.5)
                        state["total_pushup_calories"] += calories
                        
                        print(f"[PUSHUP EXERCISE STARTED] Counted {state['continuous_pushup_rep_count']} accumulated reps in HORIZONTAL mode")
                    else:
                        state["total_pushup_reps"] += 1
                        calories = self.pushup_calories_per_rep.get(state["current_pushup_exercise"], 0.5)
                        state["total_pushup_calories"] += calories
                    
                    return True
                else:
                    state["casual_pushup_movements"] += 1
                    print(f"[CASUAL PUSHUP] Rep {state['continuous_pushup_rep_count']}/{self.min_continuous_reps} - horizontal position confirmed")
                    return False
            
            return False
            
        except Exception as e:
            print(f"[Error] Enhanced pushup detection failed: {e}")
            return False
    
    def _detect_enhanced_leg_rep(self, keypoints, state):
        """CRITICAL FIX: Enhanced leg exercise detection - only when standing AND in standing mode"""
        
        # CRITICAL CHECK 1: Only proceed if in standing exercise mode
        if state["current_exercise_mode"] != ExerciseMode.STANDING_EXERCISES:
            return False
        
        # CRITICAL CHECK 2: Verify body is actually standing
        if state["body_position"] != BodyPosition.STANDING:
            return False
        
        try:
            # Select the most visible leg for tracking
            active_leg, hip, knee, ankle = self._select_most_visible_leg(keypoints, state)
            
            if active_leg == "none":
                return False
            
            # Calculate angles for the active leg
            knee_angle = self._calculate_angle(hip, knee, ankle)
            
            if knee_angle is None:
                return False
            
            # Add to LEG-SPECIFIC angle history (CRITICAL FIX)
            state["leg_knee_angles"].append(knee_angle)
            
            # Need at least 3 angles for trend analysis
            if len(state["leg_knee_angles"]) < 3:
                return False
            
            angles = list(state["leg_knee_angles"])
            current_angle = angles[-1]
            prev_angle = angles[-2]
            
            rep_detected = False
            
            # Peak detection (flexion - smaller knee angle, going down) - USE LEG THRESHOLDS
            if (len(angles) >= 3 and 
                angles[-2] < angles[-1] and angles[-2] < angles[-3] and
                abs(current_angle - prev_angle) > self.leg_angle_thresh):
                
                if state["leg_peak_angle"] is None or abs(angles[-2] - state["leg_peak_angle"]) > self.leg_angle_thresh:
                    state["leg_peak_angle"] = angles[-2]
                    
                    # Check for rep completion
                    if (state["leg_valley_angle"] is not None and 
                        abs(state["leg_peak_angle"] - state["leg_valley_angle"]) > self.leg_angle_thresh * 2 and
                        state["frames_since_last_leg_rep"] >= self.leg_min_rep_interval):
                        
                        rep_detected = True
                        state["leg_valley_angle"] = None
                        print(f"[LEG REP] Detected using {active_leg} leg in STANDING mode - angle range: {state['leg_peak_angle']:.1f}°")
            
            # Valley detection (extension - larger knee angle, going up)
            elif (len(angles) >= 3 and 
                  angles[-2] > angles[-1] and angles[-2] > angles[-3] and
                  abs(current_angle - prev_angle) > self.leg_angle_thresh):
                
                if state["leg_valley_angle"] is None or abs(angles[-2] - state["leg_valley_angle"]) > self.leg_angle_thresh:
                    state["leg_valley_angle"] = angles[-2]
            
            if rep_detected:
                state["frames_since_last_movement"] = 0
                state["frames_since_last_leg_rep"] = 0  # SEPARATE counter
                state["continuous_leg_rep_count"] += 1
                state["current_exercise_type"] = "leg"
                
                # Check if we have enough continuous reps to count as exercise
                if state["continuous_leg_rep_count"] >= self.min_continuous_reps:
                    if not state["is_doing_leg_exercise"]:
                        state["is_doing_leg_exercise"] = True
                        state["total_leg_reps"] += state["continuous_leg_rep_count"]
                        
                        # Calculate calories
                        calories = state["continuous_leg_rep_count"] * self.leg_calories_per_rep.get(
                            state["current_leg_exercise"], 0.3)
                        state["total_leg_calories"] += calories
                        
                        print(f"[LEG EXERCISE STARTED] Counted {state['continuous_leg_rep_count']} accumulated reps using {active_leg} leg in STANDING mode")
                    else:
                        state["total_leg_reps"] += 1
                        calories = self.leg_calories_per_rep.get(state["current_leg_exercise"], 0.3)
                        state["total_leg_calories"] += calories
                    
                    return True
                else:
                    state["casual_leg_movements"] += 1
                    print(f"[CASUAL LEG] Rep {state['continuous_leg_rep_count']}/{self.min_continuous_reps} using {active_leg} leg in STANDING mode")
                    return False
            
            return False
            
        except Exception as e:
            print(f"[Error] Enhanced leg detection failed: {e}")
            return False
    
    def _detect_enhanced_pushup_exercise_type(self, keypoints, state):
        """Enhanced pushup type detection - only when horizontal"""
        if state["body_position"] != BodyPosition.HORIZONTAL:
            return PushupType.UNKNOWN, 0.0
        
        try:
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_elbow = keypoints[7]
            right_elbow = keypoints[8]
            left_wrist = keypoints[9]
            right_wrist = keypoints[10]
            
            required_points = [left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist]
            if not all(self._is_keypoint_valid(point) for point in required_points):
                return PushupType.UNKNOWN, 0.0
            
            # Calculate hand width (distance between wrists)
            hand_width = self._calculate_distance(left_wrist, right_wrist)
            shoulder_width = self._calculate_distance(left_shoulder, right_shoulder)
            
            confidence = 0.0
            detected_exercise = PushupType.UNKNOWN
            
            if shoulder_width > 0:
                hand_to_shoulder_ratio = hand_width / shoulder_width
                
                # Enhanced pushup type detection with horizontal verification
                base_confidence = 0.8  # High confidence since we verified horizontal position
                
                # 1. Standard Pushup - hands about shoulder width apart
                if 0.8 <= hand_to_shoulder_ratio <= 1.3:
                    detected_exercise = PushupType.STANDARD_PUSHUP
                    confidence = base_confidence
                
                # 2. Wide Pushup - hands wider than shoulders
                elif hand_to_shoulder_ratio > 1.3:
                    detected_exercise = PushupType.WIDE_PUSHUP
                    confidence = base_confidence * 0.9
                
                # 3. Diamond/Close Pushup - hands closer than shoulders
                elif hand_to_shoulder_ratio < 0.8:
                    detected_exercise = PushupType.DIAMOND_PUSHUP
                    confidence = base_confidence * 0.9
                
                else:
                    detected_exercise = PushupType.STANDARD_PUSHUP
                    confidence = base_confidence * 0.6
            
            return detected_exercise, confidence
            
        except Exception as e:
            print(f"[Error] Enhanced pushup type detection failed: {e}")
            return PushupType.UNKNOWN, 0.0
    
    def _detect_enhanced_leg_exercise_type(self, keypoints, state):
        """Enhanced leg exercise type detection using most visible leg"""
        active_leg, hip, knee, ankle = self._select_most_visible_leg(keypoints, state)
        
        if active_leg == "none":
            return LegExerciseType.UNKNOWN, 0.0
        
        try:
            # Get reference points
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            # Calculate angles for active leg
            knee_angle = self._calculate_angle(hip, knee, ankle)
            if knee_angle is None:
                return LegExerciseType.UNKNOWN, 0.0
            
            # Use hip center as reference
            hip_center_y = (left_hip[1] + right_hip[1]) / 2
            
            # Enhanced detection using active leg data
            ankle_y = ankle[1]
            knee_y = knee[1] 
            
            confidence = 0.0
            detected_exercise = LegExerciseType.UNKNOWN
            
            # Store movement pattern for active leg
            movement_data = {
                'active_leg': active_leg,
                'knee_angle': knee_angle,
                'ankle_height': ankle_y - hip_center_y,
                'knee_height': knee_y - hip_center_y,
                'leg_visibility': state[f"{active_leg}_leg_visibility"]
            }
            state['movement_pattern'].append(movement_data)
            
            # Enhanced exercise detection with active leg focus
            base_confidence = 0.7 + (state[f"{active_leg}_leg_visibility"] / 10.0)
            
            # 1. Squats Detection - significant knee bend
            if knee_angle < 120 and abs(ankle_y - hip_center_y) < 50:
                detected_exercise = LegExerciseType.SQUATS
                confidence = base_confidence
            
            # 2. Lunges Detection - one leg forward/back position analysis
            elif len(state['movement_pattern']) >= 3:
                recent_movements = list(state['movement_pattern'])[-3:]
                height_variance = np.var([m['ankle_height'] for m in recent_movements])
                if height_variance > 30:
                    detected_exercise = LegExerciseType.LUNGES
                    confidence = base_confidence * 0.8
            
            # 3. Leg Raises Detection - ankle significantly above hip
            elif ankle_y < hip_center_y - 40:
                detected_exercise = LegExerciseType.LEG_RAISES
                confidence = base_confidence * 0.7
            
            # 4. Calf Raises Detection - small movements with straight leg
            elif knee_angle > 160 and len(state['movement_pattern']) >= 3:
                recent_movements = list(state['movement_pattern'])[-3:]
                ankle_variance = np.var([m['ankle_height'] for m in recent_movements])
                if 10 < ankle_variance < 50:
                    detected_exercise = LegExerciseType.CALF_RAISES
                    confidence = base_confidence * 0.6
            
            return detected_exercise, confidence
            
        except Exception as e:
            print(f"[Error] Enhanced leg exercise detection failed: {e}")
            return LegExerciseType.UNKNOWN, 0.0
    
    def _calculate_workout_intensity(self, state):
        """Calculate current workout intensity based on recent activity"""
        intensity = 0.0
        
        # Recent rep frequency
        recent_reps = 0
        if state["frames_since_last_leg_rep"] < 60:
            recent_reps += 1
        if state["frames_since_last_pushup_rep"] < 60:
            recent_reps += 1
        if state["continuous_leg_rep_count"] > 0 or state["continuous_pushup_rep_count"] > 0:
            recent_reps += 0.5
        
        # Exercise type intensity multiplier
        exercise_multiplier = 1.0
        if state["is_doing_leg_exercise"]:
            if state["current_leg_exercise"] == LegExerciseType.SQUATS:
                exercise_multiplier = 1.2
            elif state["current_leg_exercise"] == LegExerciseType.LUNGES:
                exercise_multiplier = 1.3
        
        if state["is_doing_pushup_exercise"]:
            if state["current_pushup_exercise"] == PushupType.STANDARD_PUSHUP:
                exercise_multiplier = 1.1
            elif state["current_pushup_exercise"] == PushupType.DECLINE_PUSHUP:
                exercise_multiplier = 1.4
        
        # Calculate base intensity
        intensity = (recent_reps * exercise_multiplier) / 2.0
        
        # Continuous activity bonus
        if state["is_doing_leg_exercise"] or state["is_doing_pushup_exercise"]:
            continuous_bonus = min(state["frames_since_last_movement"] / 100.0, 0.3)
            intensity += continuous_bonus
        
        # Cap intensity at 1.0
        intensity = min(intensity, 1.0)
        
        # Update intensity history
        state["intensity_history"].append(intensity)
        
        # Calculate smoothed intensity
        if len(state["intensity_history"]) > 0:
            state["workout_intensity"] = np.mean(list(state["intensity_history"])[-10:])
        
        return state["workout_intensity"]
    
    def _update_workout_status(self, state):
        """Update workout status based on activity and intensity"""
        current_intensity = self._calculate_workout_intensity(state)
        current_status = state["workout_status"]
        
        state["total_workout_time"] += 1
        
        # Status transition logic
        if current_intensity >= self.workout_intensity_thresh:
            if current_status == WorkoutStatus.IDLE:
                state["workout_status"] = WorkoutStatus.WARMING_UP
            elif current_status == WorkoutStatus.WARMING_UP:
                if state["active_workout_time"] > self.warmup_duration_frames:
                    state["workout_status"] = WorkoutStatus.WORKING_OUT
            elif current_status == WorkoutStatus.RESTING:
                state["workout_status"] = WorkoutStatus.WORKING_OUT
            
            state["active_workout_time"] += 1
            
        elif current_intensity > 0.2:
            if current_status == WorkoutStatus.WORKING_OUT:
                state["workout_status"] = WorkoutStatus.RESTING
            state["rest_time"] += 1
            
        else:
            if (state["frames_since_last_leg_rep"] > self.idle_timeout_frames and 
                state["frames_since_last_pushup_rep"] > self.idle_timeout_frames):
                if current_status != WorkoutStatus.IDLE:
                    if state["active_workout_time"] > 0:
                        state["workout_status"] = WorkoutStatus.COOLING_DOWN
                    else:
                        state["workout_status"] = WorkoutStatus.IDLE
        
        # Calculate workout efficiency
        if state["total_workout_time"] > 0:
            state["workout_efficiency"] = state["active_workout_time"] / state["total_workout_time"]
        
        return state["workout_status"]
    
    def _reset_casual_movements(self, state):
        """Reset casual movements with enhanced logic"""
        if state["continuous_leg_rep_count"] > 0 and state["continuous_leg_rep_count"] < self.min_continuous_reps:
            state["casual_leg_movements"] += state["continuous_leg_rep_count"]
        
        if state["continuous_pushup_rep_count"] > 0 and state["continuous_pushup_rep_count"] < self.min_continuous_reps:
            state["casual_pushup_movements"] += state["continuous_pushup_rep_count"]
        
        state["continuous_leg_rep_count"] = 0
        state["continuous_pushup_rep_count"] = 0
        state["is_doing_leg_exercise"] = False
        state["is_doing_pushup_exercise"] = False
        state["current_exercise_type"] = "none"
    
    def update(self, person_id: str, keypoints: np.ndarray):
        """FIXED main update function with proper exercise type separation"""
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
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            left_knee = keypoints[13]
            right_knee = keypoints[14]
            left_ankle = keypoints[15]
            right_ankle = keypoints[16]
            
            # Validate keypoints
            upper_body_points = [left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist]
            lower_body_points = [left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle]
            
            upper_body_valid = all(self._is_keypoint_valid(point) for point in upper_body_points)
            lower_body_valid = all(self._is_keypoint_valid(point) for point in lower_body_points)
            
            if not (upper_body_valid or lower_body_valid):
                return self._return_state(state, "invalid_keypoints")
            
            # STEP 1: Enhanced body position detection
            body_position = self._detect_body_position(keypoints, state)
            
            # STEP 2: CRITICAL FIX - Determine exercise mode
            exercise_mode = self._determine_exercise_mode(body_position, keypoints,state)
            
            # STEP 3: Detect exercise types with enhanced methods
            # if lower_body_valid and exercise_mode == ExerciseMode.STANDING_EXERCISES:
            #     detected_leg_exercise, leg_confidence = self._detect_enhanced_leg_exercise_type(keypoints, state)
            #     if leg_confidence > state["leg_exercise_confidence"]:
            #         state["current_leg_exercise"] = detected_leg_exercise
            #         state["leg_exercise_confidence"] = leg_confidence

            if exercise_mode == ExerciseMode.STANDING_EXERCISES:
                if lower_body_valid and self._leg_joints_active(keypoints, state):
                    detected_leg_exercise, leg_confidence = self._detect_enhanced_leg_exercise_type(keypoints, state)
                    if leg_confidence > state["leg_exercise_confidence"]:
                        state["current_leg_exercise"] = detected_leg_exercise
                        state["leg_exercise_confidence"] = leg_confidence
                else:
                    # Prevent false positives from arm movement
                    state["current_leg_exercise"] = LegExerciseType.UNKNOWN
                    state["leg_exercise_confidence"] = 0.0
                    
            if upper_body_valid and exercise_mode == ExerciseMode.HORIZONTAL_EXERCISES:
                detected_pushup_exercise, pushup_confidence = self._detect_enhanced_pushup_exercise_type(keypoints, state)
                if pushup_confidence > state["pushup_exercise_confidence"]:
                    state["current_pushup_exercise"] = detected_pushup_exercise
                    state["pushup_exercise_confidence"] = pushup_confidence
            
            # STEP 4: CRITICAL FIX - Enhanced repetition detection with mode separation
            leg_rep_detected = False
            pushup_rep_detected = False
            
            # ONLY run appropriate detection based on exercise mode (CRITICAL FIX)
            if exercise_mode == ExerciseMode.STANDING_EXERCISES and lower_body_valid:
                leg_rep_detected = self._detect_enhanced_leg_rep(keypoints, state)
                # Do NOT run pushup detection in standing mode
                
            elif exercise_mode == ExerciseMode.HORIZONTAL_EXERCISES and upper_body_valid:
                pushup_rep_detected = self._detect_enhanced_pushup_rep(keypoints, state)
                # Do NOT run leg detection in horizontal mode
            
            # STEP 5: Update frame counters (SEPARATE counters for each exercise type)
            state["frames_since_last_movement"] += 1
            state["frames_since_last_leg_rep"] += 1
            state["frames_since_last_pushup_rep"] += 1
            
            # STEP 6: Enhanced workout status tracking
            workout_status = self._update_workout_status(state)
            
            # STEP 7: Reset logic with enhanced timeout handling
            if state["frames_since_last_movement"] > self.casual_movement_timeout:
                self._reset_casual_movements(state)
            
            # STEP 8: Log rep detection with enhanced info
            if leg_rep_detected:
                print(f"[ENHANCED LEG REP] Person {person_id} - {state['current_leg_exercise'].value} using {state['active_leg']} leg in STANDING mode! Total: {state['total_leg_reps']}")
            
            if pushup_rep_detected:
                print(f"[ENHANCED PUSHUP REP] Person {person_id} - {state['current_pushup_exercise'].value} in HORIZONTAL mode! Total: {state['total_pushup_reps']}")
            
            return self._return_enhanced_state(state, body_position, workout_status, exercise_mode)
            
        except Exception as e:
            print(f"[Error] Enhanced tracking failed for person {person_id}: {e}")
            return self._return_state(state, "error", str(e))
    
    def _return_enhanced_state(self, state, body_position, workout_status, exercise_mode):
        """Return enhanced state with new tracking information"""
        current_leg_muscle_group = self.leg_exercise_muscle_map[state["current_leg_exercise"]]
        current_pushup_muscle_group = self.pushup_exercise_muscle_map[state["current_pushup_exercise"]]
        
        return {
            # Basic tracking data
            "total_leg_reps": state["total_leg_reps"],
            "total_pushup_reps": state["total_pushup_reps"],
            "casual_leg_movements": state["casual_leg_movements"],
            "casual_pushup_movements": state["casual_pushup_movements"],
            "continuous_leg_rep_count": state["continuous_leg_rep_count"],
            "continuous_pushup_rep_count": state["continuous_pushup_rep_count"],
            "current_leg_exercise": state["current_leg_exercise"].value,
            "current_pushup_exercise": state["current_pushup_exercise"].value,
            "leg_muscle_group": current_leg_muscle_group.value,
            "pushup_muscle_group": current_pushup_muscle_group.value,
            "leg_exercise_confidence": state["leg_exercise_confidence"],
            "pushup_exercise_confidence": state["pushup_exercise_confidence"],
            "is_doing_leg_exercise": state["is_doing_leg_exercise"],
            "is_doing_pushup_exercise": state["is_doing_pushup_exercise"],
            "current_exercise_type": state["current_exercise_type"],
            "total_leg_calories": state["total_leg_calories"],
            "total_pushup_calories": state["total_pushup_calories"],
            
            # Enhanced tracking data (CRITICAL FIX: Added exercise mode info)
            "body_position": body_position.value,
            "exercise_mode": exercise_mode.value,  # NEW: Current exercise mode
            "workout_status": workout_status.value,
            "workout_intensity": state["workout_intensity"],
            "workout_efficiency": state["workout_efficiency"],
            "active_leg": state["active_leg"],
            "left_leg_visibility": state["left_leg_visibility"],
            "right_leg_visibility": state["right_leg_visibility"],
            "active_workout_time": state["active_workout_time"],
            "total_workout_time": state["total_workout_time"],
            "rest_time": state["rest_time"],
            
            # CRITICAL FIX: Mode-specific detection status
            "stable_horizontal_frames": state["stable_horizontal_frames"],
            "stable_standing_frames": state["stable_standing_frames"],
            "frames_in_current_mode": state["frames_in_current_mode"],
            "leg_detection_active": exercise_mode == ExerciseMode.STANDING_EXERCISES,
            "pushup_detection_active": exercise_mode == ExerciseMode.HORIZONTAL_EXERCISES,
            
            "status": "enhanced_tracking_fixed"
        }
    
    def _return_state(self, state, status, error=None):
        """Return basic state for error cases"""
        result = {
            "total_leg_reps": state["total_leg_reps"],
            "total_pushup_reps": state["total_pushup_reps"],
            "casual_leg_movements": state["casual_leg_movements"],
            "casual_pushup_movements": state["casual_pushup_movements"],
            "current_leg_exercise": state["current_leg_exercise"].value,
            "current_pushup_exercise": state["current_pushup_exercise"].value,
            "leg_muscle_group": self.leg_exercise_muscle_map[state["current_leg_exercise"]].value,
            "pushup_muscle_group": self.pushup_exercise_muscle_map[state["current_pushup_exercise"]].value,
            "is_doing_leg_exercise": state["is_doing_leg_exercise"],
            "is_doing_pushup_exercise": state["is_doing_pushup_exercise"],
            "total_leg_calories": state["total_leg_calories"],
            "total_pushup_calories": state["total_pushup_calories"],
            "status": status
        }
        if error:
            result["error"] = error
        return result
    
    def get_enhanced_person_stats(self, person_id):
        """Get detailed enhanced statistics for a person"""
        if person_id not in self.person_states:
            return None
        
        state = self.person_states[person_id]
        return {
            # Basic stats
            "total_leg_reps": state["total_leg_reps"],
            "total_pushup_reps": state["total_pushup_reps"],
            "casual_leg_movements": state["casual_leg_movements"],
            "casual_pushup_movements": state["casual_pushup_movements"],
            "total_leg_calories": state["total_leg_calories"],
            "total_pushup_calories": state["total_pushup_calories"],
            
            # Enhanced stats
            "body_position": state["body_position"].value,
            "exercise_mode": state["current_exercise_mode"].value,
            "workout_status": state["workout_status"].value,
            "workout_intensity": state["workout_intensity"],
            "workout_efficiency": state["workout_efficiency"],
            "active_leg": state["active_leg"],
            "left_leg_visibility": state["left_leg_visibility"],
            "right_leg_visibility": state["right_leg_visibility"],
            "active_workout_time": state["active_workout_time"],
            "total_workout_time": state["total_workout_time"],
            "rest_time": state["rest_time"],
            "frames_since_last_leg_rep": state["frames_since_last_leg_rep"],
            "frames_since_last_pushup_rep": state["frames_since_last_pushup_rep"]
        }
    
    def reset_person(self, person_id):
        """Reset tracking for a specific person"""
        if person_id in self.person_states:
            del self.person_states[person_id]
    
    def reset_all(self):
        """Reset all tracking data"""
        self.person_states = {}
    
    def get_supported_leg_exercises(self):
        """Get list of supported leg exercises and their target muscle groups"""
        return {exercise.value: muscle.value for exercise, muscle in self.leg_exercise_muscle_map.items()}
    
    def get_supported_pushup_exercises(self):
        """Get list of supported pushup exercises and their target muscle groups"""
        return {exercise.value: muscle.value for exercise, muscle in self.pushup_exercise_muscle_map.items()}


# CRITICAL FIXES APPLIED FOR COMPATIBILITY:
print("🔧 FIXED ISSUES:")
print("1. ✅ Maintained original parameter names (angle_thresh, movement_thresh, etc.)")
print("2. ✅ Added ExerciseMode enum to prevent simultaneous detection")
print("3. ✅ Made horizontal detection stricter (≤20° threshold)")
print("4. ✅ Added stability requirements (5+ consecutive horizontal frames)")
print("5. ✅ Separated state variables for legs vs pushups")
print("6. ✅ Used different detection thresholds for each exercise type")
print("7. ✅ Added mode switching delays to prevent interference")
print("8. ✅ Enhanced logging shows which detection is active")

print("\n🎯 SOLUTION: Replace your leg_pushup_counter.py with this fixed version")
print("✅ This maintains full compatibility while fixing the pushup/leg interference issue!")