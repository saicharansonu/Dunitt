"""
Enhanced Exercise tracking and metrics management with leg and pushup support
"""
from collections import defaultdict
from pose_counter import CCTVStepCounter
from arm_counter import CCTVArmExerciseTracker
from leg_pushup_counter import EnhancedLegPushupTracker
from config import Config

class EnhancedExerciseTracker:
    """Enhanced exercise tracker that manages step counting, arm exercises, leg exercises, and pushups"""
    
    def __init__(self, face_recognition_manager):
        self.face_recognition_manager = face_recognition_manager
        
        # Initialize all counters
        self.step_counter = CCTVStepCounter(
            leg_thresh=Config.LEG_THRESH,
            x_movement_thresh=Config.X_MOVEMENT_THRESH,
            min_step_interval=Config.MIN_STEP_INTERVAL,
            confidence_thresh=0.5
        )
        
        if Config.USE_ML_ARM_TRACKING:
            from ml_exercise_tracker import MLExerciseManager
            self.ml_arm_tracker = MLExerciseManager(face_recognition_manager)
            print("[EXERCISE-TRACKER] Using ML-based arm exercise tracking")
        else:
            self.arm_tracker = ArmExerciseTracker()
            print("[EXERCISE-TRACKER] Using rule-based arm exercise tracking")

        # Enhanced leg and pushup tracker with proper initialization
        self.leg_pushup_tracker = EnhancedLegPushupTracker(
            angle_thresh=Config.LEG_ANGLE_THRESH,                    # Angle threshold for rep detection
            movement_thresh=Config.LEG_MOVEMENT_THRESH,                 # Movement threshold
            min_rep_interval=5,                  # Minimum frames between reps
            confidence_thresh=0.5,                # Keypoint confidence threshold
            smoothing_window=5,                   # Smoothing window size
            min_continuous_reps=3,                # Minimum reps to count as exercise
            casual_movement_timeout=Config.LEG_CASUAL_MOVEMENT_TIMEOUT,           # Timeout for casual movements
            horizontal_body_thresh=25.0,          # Strict horizontal detection for pushups
            standing_body_thresh=60.0,            # Standing position threshold
            workout_intensity_thresh=0.6,         # Workout status sensitivity
            idle_timeout_frames=250,              # Frames before going to idle
            warmup_duration_frames=50             # Frames for warmup phase
        )
        
        # Storage for metrics
        self.step_metrics = defaultdict(lambda: defaultdict(lambda: {"steps": 0, "reps": 0}))
        self.arm_metrics = defaultdict(lambda: defaultdict(lambda: {
            "total_exercise_reps": 0,
            "casual_movements": 0,
            "current_set_reps": 0,
            "total_sets": 0,
            "current_exercise": "unknown", 
            "muscle_group": "unknown",
            "exercise_confidence": 0.0,
            "active_arm": "none",
            "is_in_exercise_set": False,
            "last_rep_frame": 0,
            "set_start_frame": 0,
            "frames_since_last_rep": 0,
            "previous_tracker_total": 0,
            "calories_burned": 0.0
        }))
        
        # Enhanced leg and pushup metrics with proper structure
        self.leg_pushup_metrics = defaultdict(lambda: defaultdict(lambda: {
            # Basic tracking metrics
            "total_leg_reps": 0,
            "total_pushup_reps": 0,
            "casual_leg_movements": 0,
            "casual_pushup_movements": 0,
            "continuous_leg_rep_count": 0,
            "continuous_pushup_rep_count": 0,
            "current_leg_exercise": "unknown",
            "current_pushup_exercise": "unknown",
            "leg_muscle_group": "unknown",
            "pushup_muscle_group": "unknown",
            "leg_exercise_confidence": 0.0,
            "pushup_exercise_confidence": 0.0,
            "is_doing_leg_exercise": False,
            "is_doing_pushup_exercise": False,
            "current_exercise_type": "none",
            "total_leg_calories": 0.0,
            "total_pushup_calories": 0.0,
            
            # Enhanced tracking metrics
            "body_position": "unknown",
            "workout_status": "idle",
            "workout_intensity": 0.0,
            "workout_efficiency": 0.0,
            "active_leg": "none",
            "left_leg_visibility": 0.0,
            "right_leg_visibility": 0.0,
            "active_workout_time": 0,
            "total_workout_time": 0,
            "rest_time": 0,
            "frames_since_last_rep": 0
        }))
        
        # Exercise set tracking (existing)
        self.exercise_sets = defaultdict(lambda: defaultdict(list))
        
        # Enhanced leg and pushup set tracking
        self.leg_pushup_sets = defaultdict(lambda: defaultdict(lambda: {
            "leg_sets": [],
            "pushup_sets": [],
            "workout_sessions": []
        }))

    def update_step_counter(self, person_key, keypoints):
        """Update step counter for a person"""
        return self.step_counter.update(person_key, keypoints)

    def update_arm_tracker(self, person_key, keypoints):
        """Update arm exercise tracker for a person"""
        return self.arm_tracker.update(person_key, keypoints)
    
    def update_arm_tracking(self, global_id, cam_id, keypoints, bbox, current_frame,frame=None):
        """Update arm exercise tracking - ML or rule-based"""
        if Config.USE_ML_ARM_TRACKING:

            if frame is None:
                print(f"[EXERCISE-TRACKER] ERROR: Frame is None for ML tracking!")
                return self._get_default_arm_result()
        
            frame_height, frame_width = frame.shape[:2]
            # Use ML tracker
            ml_result = self.ml_arm_tracker.update_arm_exercise(
                global_id, cam_id, keypoints, current_frame, frame_width, frame_height
            )
            
            # Convert ML result to legacy format for compatibility
            return {
                'exercise': ml_result['exercise'],
                'confidence': ml_result['confidence'],
                'reps': ml_result['rep_count'],
                'phase': ml_result['phase'],
                'state': ml_result['state'].value,
                'is_locked': ml_result['is_locked'],
                'rep_completed': ml_result['rep_completed']
            }
        else:
            # Use rule-based tracker (existing code)
            return self.arm_tracker.update(global_id, cam_id, keypoints, bbox, current_frame)
        
    def update_leg_pushup_tracker(self, person_key, keypoints):
        """Update leg and pushup exercise tracker for a person"""
        return self.leg_pushup_tracker.update(person_key, keypoints)

    def update_exercise_metrics(self, global_id, cam_id, arm_result, current_frame):
        """Enhanced exercise metrics update with separate exercise tracking and set-based counting"""
        metrics = self.arm_metrics[global_id][cam_id]
        
        # Initialize exercise-specific tracking if not exists
        if "all_exercise_reps" not in metrics:
            metrics["all_exercise_reps"] = {
                "bicep_curls": 0,
                "overhead_press": 0,
                "lateral_raises": 0,
                "tricep_extensions": 0,
                "front_raises": 0,
                "chest_press": 0,
                "rowing": 0
            }
        
        if "muscle_group_totals" not in metrics:
            metrics["muscle_group_totals"] = {
                "biceps": 0,
                "shoulders": 0,
                "triceps": 0,
                "chest": 0,
                "back": 0
            }
        
        # Detect if a new rep occurred
        new_rep_detected = False
        if hasattr(arm_result, 'get'):
            new_rep_detected = arm_result.get('rep_detected', False) or arm_result.get('new_rep', False)
        elif hasattr(arm_result, '__contains__'):
            new_rep_detected = 'rep' in str(arm_result).lower()
        
        # Track current total from tracker
        current_total_from_tracker = 0
        if hasattr(arm_result, 'get'):
            current_total_from_tracker = arm_result.get('total_reps', 0) or arm_result.get('reps', 0)
        
        # Check if tracker's total increased (indicates new rep)
        if current_total_from_tracker > metrics['previous_tracker_total']:
            new_rep_detected = True
            metrics['previous_tracker_total'] = current_total_from_tracker
        
        # Update frames since last rep
        metrics["frames_since_last_rep"] = current_frame - metrics["last_rep_frame"]
        
        # Process new rep detection
        if new_rep_detected:
            if metrics["current_set_reps"] == 0:
                metrics["set_start_frame"] = current_frame
            
            metrics["last_rep_frame"] = current_frame
            previous_frames_gap = metrics["frames_since_last_rep"]
            metrics["frames_since_last_rep"] = 0
            metrics["current_set_reps"] += 1
            
            # Check if this is a continuous set or a new set
            if metrics["current_set_reps"] == 1 or previous_frames_gap <= Config.CONTINUOUS_REP_MAX_FRAMES:
                # Continuous set
                if metrics["current_set_reps"] >= 5:
                    if not metrics["is_in_exercise_set"]:
                        metrics["is_in_exercise_set"] = True
                        metrics["total_exercise_reps"] += metrics["current_set_reps"]
                        
                        display_name = self.face_recognition_manager.get_display_name(global_id)
                        print(f"[ARM EXERCISE SET START] {cam_id} {display_name}: Started exercise set with {metrics['current_set_reps']} reps")
                    else:
                        metrics["total_exercise_reps"] += 1
            else:
                # Gap too long, finish previous set and start new one
                if metrics["current_set_reps"] > 1:
                    prev_set_reps = metrics["current_set_reps"] - 1
                    display_name = self.face_recognition_manager.get_display_name(global_id)
                    if prev_set_reps < 5:
                        metrics["casual_movements"] += prev_set_reps
                        print(f"[ARM CASUAL SET] {cam_id} {display_name}: Added {prev_set_reps} casual movements")
                    else:
                        if metrics["is_in_exercise_set"]:
                            self.exercise_sets[global_id][cam_id].append(prev_set_reps)
                            metrics["total_sets"] += 1
                            print(f"[ARM EXERCISE SET COMPLETE] {cam_id} {display_name}: Completed set with {prev_set_reps} reps")
                
                metrics["current_set_reps"] = 1
                metrics["set_start_frame"] = current_frame
                metrics["is_in_exercise_set"] = False
        
        # Check for set timeout
        elif metrics["frames_since_last_rep"] > Config.SET_BREAK_FRAMES and metrics["current_set_reps"] > 0:
            display_name = self.face_recognition_manager.get_display_name(global_id)
            if metrics["current_set_reps"] >= 5:
                if metrics["is_in_exercise_set"]:
                    self.exercise_sets[global_id][cam_id].append(metrics["current_set_reps"])
                    metrics["total_sets"] += 1
                    print(f"[ARM EXERCISE SET TIMEOUT] {cam_id} {display_name}: Completed set with {metrics['current_set_reps']} reps")
            else:
                metrics["casual_movements"] += metrics["current_set_reps"]
                print(f"[ARM CASUAL TIMEOUT] {cam_id} {display_name}: Added {metrics['current_set_reps']} casual movements")
            
            metrics["current_set_reps"] = 0
            metrics["is_in_exercise_set"] = False
        
        # UPDATE EXERCISE-SPECIFIC INFORMATION
        if hasattr(arm_result, 'get'):
            # Update current exercise info
            metrics["current_exercise"] = arm_result.get("current_exercise", "unknown")
            metrics["muscle_group"] = arm_result.get("muscle_group", "unknown")
            metrics["exercise_confidence"] = arm_result.get("exercise_confidence", 0.0)
            metrics["active_arm"] = arm_result.get("active_arm", "none")
            metrics["calories_burned"] = arm_result.get("calories_burned", 0.0)
            
            # UPDATE INDIVIDUAL EXERCISE COUNTS
            exercise_reps = arm_result.get('exercise_reps', {})
            if exercise_reps:
                # Update each exercise's count from the tracker
                for exercise, count in exercise_reps.items():
                    metrics["all_exercise_reps"][exercise] = count
                
                # Calculate muscle group totals
                metrics["muscle_group_totals"]["biceps"] = metrics["all_exercise_reps"]["bicep_curls"]
                metrics["muscle_group_totals"]["shoulders"] = (
                    metrics["all_exercise_reps"]["overhead_press"] + 
                    metrics["all_exercise_reps"]["lateral_raises"] + 
                    metrics["all_exercise_reps"]["front_raises"]
                )
                metrics["muscle_group_totals"]["triceps"] = metrics["all_exercise_reps"]["tricep_extensions"]
                metrics["muscle_group_totals"]["chest"] = metrics["all_exercise_reps"]["chest_press"]
                metrics["muscle_group_totals"]["back"] = metrics["all_exercise_reps"]["rowing"]
                
                # Calculate total across all exercises
                metrics["total_all_exercises"] = sum(metrics["all_exercise_reps"].values())
            
            # Update the current exercise's total (for backward compatibility)
            metrics["total_exercise_reps"] = arm_result.get("total_reps", metrics["total_exercise_reps"])
            metrics["casual_movements"] = arm_result.get("casual_movements", metrics["casual_movements"])
        else:
            # Default values if no result
            metrics["current_exercise"] = "unknown"
            metrics["muscle_group"] = "unknown"
            metrics["exercise_confidence"] = 0.0
            metrics["active_arm"] = "none"
            metrics["calories_burned"] = 0.0
        
        return metrics

    def update_leg_pushup_metrics(self, global_id, cam_id, leg_pushup_result):
        """Update leg and pushup metrics for a person with enhanced data handling"""
        metrics = self.leg_pushup_metrics[global_id][cam_id]
        
        if hasattr(leg_pushup_result, 'get'):
            # Update all basic metrics from the tracker result
            metrics["total_leg_reps"] = leg_pushup_result.get("total_leg_reps", 0)
            metrics["total_pushup_reps"] = leg_pushup_result.get("total_pushup_reps", 0)
            metrics["casual_leg_movements"] = leg_pushup_result.get("casual_leg_movements", 0)
            metrics["casual_pushup_movements"] = leg_pushup_result.get("casual_pushup_movements", 0)
            metrics["continuous_leg_rep_count"] = leg_pushup_result.get("continuous_leg_rep_count", 0)
            metrics["continuous_pushup_rep_count"] = leg_pushup_result.get("continuous_pushup_rep_count", 0)
            metrics["current_leg_exercise"] = leg_pushup_result.get("current_leg_exercise", "unknown")
            metrics["current_pushup_exercise"] = leg_pushup_result.get("current_pushup_exercise", "unknown")
            metrics["leg_muscle_group"] = leg_pushup_result.get("leg_muscle_group", "unknown")
            metrics["pushup_muscle_group"] = leg_pushup_result.get("pushup_muscle_group", "unknown")
            metrics["leg_exercise_confidence"] = leg_pushup_result.get("leg_exercise_confidence", 0.0)
            metrics["pushup_exercise_confidence"] = leg_pushup_result.get("pushup_exercise_confidence", 0.0)
            metrics["is_doing_leg_exercise"] = leg_pushup_result.get("is_doing_leg_exercise", False)
            metrics["is_doing_pushup_exercise"] = leg_pushup_result.get("is_doing_pushup_exercise", False)
            metrics["current_exercise_type"] = leg_pushup_result.get("current_exercise_type", "none")
            metrics["total_leg_calories"] = leg_pushup_result.get("total_leg_calories", 0.0)
            metrics["total_pushup_calories"] = leg_pushup_result.get("total_pushup_calories", 0.0)
            
            # Update enhanced metrics if available
            metrics["body_position"] = leg_pushup_result.get("body_position", "unknown")
            metrics["workout_status"] = leg_pushup_result.get("workout_status", "idle")
            metrics["workout_intensity"] = leg_pushup_result.get("workout_intensity", 0.0)
            metrics["workout_efficiency"] = leg_pushup_result.get("workout_efficiency", 0.0)
            metrics["active_leg"] = leg_pushup_result.get("active_leg", "none")
            metrics["left_leg_visibility"] = leg_pushup_result.get("left_leg_visibility", 0.0)
            metrics["right_leg_visibility"] = leg_pushup_result.get("right_leg_visibility", 0.0)
            metrics["active_workout_time"] = leg_pushup_result.get("active_workout_time", 0)
            metrics["total_workout_time"] = leg_pushup_result.get("total_workout_time", 0)
            metrics["rest_time"] = leg_pushup_result.get("rest_time", 0)
            metrics["frames_since_last_rep"] = leg_pushup_result.get("frames_since_last_rep", 0)
            
            # Detect new exercise sets for leg and pushup exercises
            self._detect_leg_pushup_sets(global_id, cam_id, leg_pushup_result)
        
        return metrics
    
    def _detect_leg_pushup_sets(self, global_id, cam_id, leg_pushup_result):
        """Detect and track exercise sets for leg and pushup exercises"""
        display_name = self.face_recognition_manager.get_display_name(global_id)
        
        # Track leg exercise sets
        if leg_pushup_result.get("is_doing_leg_exercise", False):
            continuous_leg_reps = leg_pushup_result.get("continuous_leg_rep_count", 0)
            if continuous_leg_reps >= 5:  # Minimum set size
                current_sets = self.leg_pushup_sets[global_id][cam_id]["leg_sets"]
                
                # Check if this is a new set (avoid duplicates)
                if not current_sets or continuous_leg_reps > max(current_sets):
                    leg_exercise = leg_pushup_result.get("current_leg_exercise", "unknown")
                    active_leg = leg_pushup_result.get("active_leg", "none")
                    print(f"[LEG EXERCISE SET] {cam_id} {display_name}: {leg_exercise} set with {continuous_leg_reps} reps using {active_leg} leg")
        
        # Track pushup exercise sets
        if leg_pushup_result.get("is_doing_pushup_exercise", False):
            continuous_pushup_reps = leg_pushup_result.get("continuous_pushup_rep_count", 0)
            if continuous_pushup_reps >= 5:  # Minimum set size
                current_sets = self.leg_pushup_sets[global_id][cam_id]["pushup_sets"]
                
                # Check if this is a new set (avoid duplicates)
                if not current_sets or continuous_pushup_reps > max(current_sets):
                    pushup_exercise = leg_pushup_result.get("current_pushup_exercise", "unknown")
                    body_position = leg_pushup_result.get("body_position", "unknown")
                    print(f"[PUSHUP EXERCISE SET] {cam_id} {display_name}: {pushup_exercise} set with {continuous_pushup_reps} reps in {body_position} position")
        
        # Track workout sessions
        workout_status = leg_pushup_result.get("workout_status", "idle")
        if workout_status == "working_out":
            session_data = {
                "workout_intensity": leg_pushup_result.get("workout_intensity", 0.0),
                "active_workout_time": leg_pushup_result.get("active_workout_time", 0),
                "workout_efficiency": leg_pushup_result.get("workout_efficiency", 0.0)
            }
            
            # Update or add current session
            sessions = self.leg_pushup_sets[global_id][cam_id]["workout_sessions"]
            if sessions:
                sessions[-1] = session_data  # Update current session
            else:
                sessions.append(session_data)  # Start new session

    def update_step_metrics(self, global_id, cam_id, step_result):
        """Update step metrics for a person"""
        self.step_metrics[global_id][cam_id]["steps"] = step_result["steps"]
        self.step_metrics[global_id][cam_id]["reps"] = step_result["reps"]

    def finalize_incomplete_sets(self):
        """Process incomplete sets at the end of tracking"""
        # Finalize arm exercise sets (existing logic)
        if Config.USE_ML_ARM_TRACKING:
            self.ml_arm_tracker.finalize_incomplete_sets()
        else:
            for global_id, cam_data in self.arm_metrics.items():
                for cam_id, metrics in cam_data.items():
                    if metrics["current_set_reps"] > 0:
                        display_name = self.face_recognition_manager.get_display_name(global_id)
                        if metrics["current_set_reps"] >= 5:
                            if metrics["is_in_exercise_set"]:
                                self.exercise_sets[global_id][cam_id].append(metrics["current_set_reps"])
                                metrics["total_sets"] += 1
                                print(f"[ARM FINAL SET] {cam_id} {display_name}: Completed final set with {metrics['current_set_reps']} reps")
                        else:
                            metrics["casual_movements"] += metrics["current_set_reps"]
                            print(f"[ARM FINAL CASUAL] {cam_id} {display_name}: Added {metrics['current_set_reps']} final casual movements")
            pass
        # Finalize leg and pushup sets
        for global_id, cam_data in self.leg_pushup_metrics.items():
            for cam_id, metrics in cam_data.items():
                display_name = self.face_recognition_manager.get_display_name(global_id)
                
                # Finalize incomplete leg reps
                if metrics["continuous_leg_rep_count"] > 0 and not metrics["is_doing_leg_exercise"]:
                    if metrics["continuous_leg_rep_count"] >= 5:
                        self.leg_pushup_sets[global_id][cam_id]["leg_sets"].append(metrics["continuous_leg_rep_count"])
                        print(f"[LEG FINAL SET] {cam_id} {display_name}: Completed final leg set with {metrics['continuous_leg_rep_count']} reps")
                    else:
                        metrics["casual_leg_movements"] += metrics["continuous_leg_rep_count"]
                        print(f"[LEG FINAL CASUAL] {cam_id} {display_name}: Added {metrics['continuous_leg_rep_count']} final leg casual movements")
                
                # Finalize incomplete pushup reps
                if metrics["continuous_pushup_rep_count"] > 0 and not metrics["is_doing_pushup_exercise"]:
                    if metrics["continuous_pushup_rep_count"] >= 5:
                        self.leg_pushup_sets[global_id][cam_id]["pushup_sets"].append(metrics["continuous_pushup_rep_count"])
                        print(f"[PUSHUP FINAL SET] {cam_id} {display_name}: Completed final pushup set with {metrics['continuous_pushup_rep_count']} reps")
                    else:
                        metrics["casual_pushup_movements"] += metrics["continuous_pushup_rep_count"]
                        print(f"[PUSHUP FINAL CASUAL] {cam_id} {display_name}: Added {metrics['continuous_pushup_rep_count']} final pushup casual movements")
   

    def get_step_metrics(self):
        """Get all step metrics"""
        return self.step_metrics

    def get_arm_metrics(self):
        """Get arm exercise metrics"""
        if Config.USE_ML_ARM_TRACKING:
            return self.ml_arm_tracker.get_arm_metrics()
        else:
            return self.arm_tracker.get_metrics()
    
    def print_final_results(self):
        """Print comprehensive final results"""
        # Steps summary
        self.print_step_summary()
        
        # ML Arm exercises summary
        if Config.USE_ML_ARM_TRACKING:
            self.ml_arm_tracker.print_ml_exercise_summary()
        else:
            self.print_arm_exercise_summary()
        
        # Leg/pushup summary (keep as-is)
        self.print_leg_pushup_summary()
        
    def get_leg_pushup_metrics(self):
        """Get all leg and pushup exercise metrics"""
        return self.leg_pushup_metrics

    def get_exercise_sets(self):
        """Get all exercise sets"""
        return self.exercise_sets
    
    def get_leg_pushup_sets(self):
        """Get all leg and pushup exercise sets"""
        return self.leg_pushup_sets

    def get_combined_exercise_metrics(self, global_id, cam_id):
        """Get combined metrics for all exercise types for a specific person and camera"""
        step_data = self.step_metrics.get(global_id, {}).get(cam_id, {"steps": 0, "reps": 0})
        arm_data = self.arm_metrics.get(global_id, {}).get(cam_id, {})
        leg_pushup_data = self.leg_pushup_metrics.get(global_id, {}).get(cam_id, {})
        
        # Calculate total exercise reps across all categories
        total_exercise_reps = (
            arm_data.get("total_exercise_reps", 0) +
            leg_pushup_data.get("total_leg_reps", 0) +
            leg_pushup_data.get("total_pushup_reps", 0)
        )
        
        # Calculate total calories burned
        total_calories = (
            arm_data.get("calories_burned", 0.0) +
            leg_pushup_data.get("total_leg_calories", 0.0) +
            leg_pushup_data.get("total_pushup_calories", 0.0)
        )
        
        # Determine primary exercise type and muscle group
        primary_exercise_type = "cardio"  # Default for steps
        primary_muscle_group = "cardio"
        
        # Check which exercise type has the most reps
        max_reps = 0
        
        if arm_data.get("total_exercise_reps", 0) > max_reps:
            max_reps = arm_data.get("total_exercise_reps", 0)
            primary_exercise_type = arm_data.get("current_exercise", "unknown")
            primary_muscle_group = arm_data.get("muscle_group", "unknown")
        
        if leg_pushup_data.get("total_leg_reps", 0) > max_reps:
            max_reps = leg_pushup_data.get("total_leg_reps", 0)
            primary_exercise_type = leg_pushup_data.get("current_leg_exercise", "unknown")
            primary_muscle_group = leg_pushup_data.get("leg_muscle_group", "unknown")
        
        if leg_pushup_data.get("total_pushup_reps", 0) > max_reps:
            max_reps = leg_pushup_data.get("total_pushup_reps", 0)
            primary_exercise_type = leg_pushup_data.get("current_pushup_exercise", "unknown")
            primary_muscle_group = leg_pushup_data.get("pushup_muscle_group", "unknown")
        
        return {
            "steps": step_data.get("steps", 0),
            "step_reps": step_data.get("reps", 0),
            "arm_exercise_reps": arm_data.get("total_exercise_reps", 0),
            "leg_exercise_reps": leg_pushup_data.get("total_leg_reps", 0),
            "pushup_exercise_reps": leg_pushup_data.get("total_pushup_reps", 0),
            "total_exercise_reps": total_exercise_reps,
            "total_calories_burned": total_calories,
            "primary_exercise_type": primary_exercise_type,
            "primary_muscle_group": primary_muscle_group,
            "arm_muscle_group": arm_data.get("muscle_group", "unknown"),
            "leg_muscle_group": leg_pushup_data.get("leg_muscle_group", "unknown"),
            "pushup_muscle_group": leg_pushup_data.get("pushup_muscle_group", "unknown"),
            "is_exercising": (
                arm_data.get("is_in_exercise_set", False) or
                leg_pushup_data.get("is_doing_leg_exercise", False) or
                leg_pushup_data.get("is_doing_pushup_exercise", False)
            ),
            "current_exercise_activities": {
                "arm": arm_data.get("current_exercise", "none") if arm_data.get("is_in_exercise_set", False) else "none",
                "leg": leg_pushup_data.get("current_leg_exercise", "none") if leg_pushup_data.get("is_doing_leg_exercise", False) else "none",
                "pushup": leg_pushup_data.get("current_pushup_exercise", "none") if leg_pushup_data.get("is_doing_pushup_exercise", False) else "none"
            },
            # Enhanced metrics
            "body_position": leg_pushup_data.get("body_position", "unknown"),
            "workout_status": leg_pushup_data.get("workout_status", "idle"),
            "workout_intensity": leg_pushup_data.get("workout_intensity", 0.0),
            "workout_efficiency": leg_pushup_data.get("workout_efficiency", 0.0),
            "active_leg": leg_pushup_data.get("active_leg", "none")
        }

    def get_all_supported_exercises(self):
        """Get all supported exercises across all trackers"""
        return {
            "arm_exercises": self.arm_tracker.get_supported_exercises() if hasattr(self.arm_tracker, 'get_supported_exercises') else {},
            "leg_exercises": self.leg_pushup_tracker.get_supported_leg_exercises(),
            "pushup_exercises": self.leg_pushup_tracker.get_supported_pushup_exercises()
        }

    def print_final_results(self):
        """Print final exercise results for all exercise types"""
        print("\n[FINAL STEP COUNTS WITH FACE RECOGNITION]")
        for global_id, cam_data in self.step_metrics.items():
            total_steps = 0
            display_name = self.face_recognition_manager.get_display_name(global_id)
            print(f"{display_name}:")
            for cam_id, metrics in cam_data.items():
                steps = metrics["steps"]
                total_steps += steps
                print(f"  {cam_id}: {steps} steps")
            print(f"  Total: {total_steps} steps")
        for global_id, cam_data in self.arm_metrics.items():
            display_name = self.face_recognition_manager.get_display_name(global_id)
            print(f"{display_name}:")
            
            for cam_id, metrics in cam_data.items():
                # Show exercise-specific reps
                if "all_exercise_reps" in metrics:
                    print(f"  {cam_id} Exercise Breakdown:")
                    for exercise, count in metrics["all_exercise_reps"].items():
                        if count > 0:
                            exercise_name = exercise.replace('_', ' ').title()
                            print(f"    {exercise_name}: {count} reps")
                
                # Show muscle group totals
                if "muscle_group_totals" in metrics:
                    print(f"  {cam_id} Muscle Group Totals:")
                    for muscle, count in metrics["muscle_group_totals"].items():
                        if count > 0:
                            print(f"    {muscle.title()}: {count} reps")
                            
        print("\n[FINAL ARM EXERCISE COUNTS WITH FACE RECOGNITION]")
        for global_id, cam_data in self.arm_metrics.items():
            total_exercise_reps = 0
            total_casual_movements = 0
            total_sets = 0
            exercises_detected = set()
            muscles_targeted = set()
            total_calories = 0.0
            
            display_name = self.face_recognition_manager.get_display_name(global_id)
            print(f"{display_name}:")
            for cam_id, metrics in cam_data.items():
                exercise_reps = metrics["total_exercise_reps"]
                casual_reps = metrics["casual_movements"]
                sets_count = metrics["total_sets"]
                calories = metrics.get("calories_burned", 0.0)
                
                total_exercise_reps += exercise_reps
                total_casual_movements += casual_reps
                total_sets += sets_count
                total_calories += calories
                
                exercise = metrics["current_exercise"].replace('_', ' ').title()
                muscle = metrics["muscle_group"].title()
                
                if metrics["current_exercise"] != "unknown":
                    exercises_detected.add(exercise)
                if metrics["muscle_group"] != "unknown":
                    muscles_targeted.add(muscle)
                
                status = "In Exercise Set" if metrics["is_in_exercise_set"] else "Not Exercising"
                active_arm = metrics["active_arm"].title() if metrics["active_arm"] != "none" else "None"
                
                print(f"  {cam_id}: {exercise_reps} exercise reps ({sets_count} sets), {casual_reps} casual movements")
                print(f"    Exercise: {exercise} ({muscle}) - {status} ({active_arm} arm)")
                print(f"    Calories: {calories:.1f}")
                
                # Show individual sets
                if global_id in self.exercise_sets and cam_id in self.exercise_sets[global_id]:
                    sets_list = self.exercise_sets[global_id][cam_id]
                    if sets_list:
                        print(f"    Sets: {sets_list}")
            
            print(f"  Total ARM Exercise Reps: {total_exercise_reps}")
            print(f"  Total ARM Sets: {total_sets}")
            print(f"  Total ARM Casual Movements: {total_casual_movements}")
            print(f"  Total ARM Calories: {total_calories:.1f}")
            if exercises_detected:
                print(f"  ARM Exercises Detected: {', '.join(exercises_detected)}")
            if muscles_targeted:
                print(f"  ARM Muscles Targeted: {', '.join(muscles_targeted)}")

        print("\n[FINAL LEG & PUSHUP EXERCISE COUNTS WITH FACE RECOGNITION]")
        for global_id, cam_data in self.leg_pushup_metrics.items():
            total_leg_reps = 0
            total_pushup_reps = 0
            total_leg_casual = 0
            total_pushup_casual = 0
            leg_exercises_detected = set()
            pushup_exercises_detected = set()
            leg_muscles_targeted = set()
            pushup_muscles_targeted = set()
            total_leg_calories = 0.0
            total_pushup_calories = 0.0
            
            display_name = self.face_recognition_manager.get_display_name(global_id)
            print(f"{display_name}:")
            for cam_id, metrics in cam_data.items():
                leg_reps = metrics["total_leg_reps"]
                pushup_reps = metrics["total_pushup_reps"]
                leg_casual = metrics["casual_leg_movements"]
                pushup_casual = metrics["casual_pushup_movements"]
                leg_calories = metrics["total_leg_calories"]
                pushup_calories = metrics["total_pushup_calories"]
                
                total_leg_reps += leg_reps
                total_pushup_reps += pushup_reps
                total_leg_casual += leg_casual
                total_pushup_casual += pushup_casual
                total_leg_calories += leg_calories
                total_pushup_calories += pushup_calories
                
                leg_exercise = metrics["current_leg_exercise"].replace('_', ' ').title()
                pushup_exercise = metrics["current_pushup_exercise"].replace('_', ' ').title()
                leg_muscle = metrics["leg_muscle_group"].title()
                pushup_muscle = metrics["pushup_muscle_group"].title()
                
                if metrics["current_leg_exercise"] != "unknown":
                    leg_exercises_detected.add(leg_exercise)
                if metrics["leg_muscle_group"] != "unknown":
                    leg_muscles_targeted.add(leg_muscle)
                if metrics["current_pushup_exercise"] != "unknown":
                    pushup_exercises_detected.add(pushup_exercise)
                if metrics["pushup_muscle_group"] != "unknown":
                    pushup_muscles_targeted.add(pushup_muscle)
                
                leg_status = "Doing Leg Exercise" if metrics["is_doing_leg_exercise"] else "Not Doing Leg Exercise"
                pushup_status = "Doing Pushup Exercise" if metrics["is_doing_pushup_exercise"] else "Not Doing Pushup Exercise"
                
                # Enhanced status information
                body_position = metrics.get("body_position", "unknown").title()
                workout_status = metrics.get("workout_status", "idle").title()
                active_leg = metrics.get("active_leg", "none").title()
                workout_intensity = metrics.get("workout_intensity", 0.0)
                
                print(f"  {cam_id}: {leg_reps} leg reps, {pushup_reps} pushup reps")
                print(f"    Leg: {leg_exercise} ({leg_muscle}) - {leg_status} using {active_leg} leg")
                print(f"    Pushup: {pushup_exercise} ({pushup_muscle}) - {pushup_status}")
                print(f"    Body Position: {body_position}, Workout Status: {workout_status}")
                print(f"    Workout Intensity: {workout_intensity:.2f}")
                print(f"    Leg Casual: {leg_casual}, Pushup Casual: {pushup_casual}")
                print(f"    Leg Calories: {leg_calories:.1f}, Pushup Calories: {pushup_calories:.1f}")
                
                # Show leg and pushup sets
                if global_id in self.leg_pushup_sets and cam_id in self.leg_pushup_sets[global_id]:
                    sets_data = self.leg_pushup_sets[global_id][cam_id]
                    if sets_data["leg_sets"]:
                        print(f"    Leg Sets: {sets_data['leg_sets']}")
                    if sets_data["pushup_sets"]:
                        print(f"    Pushup Sets: {sets_data['pushup_sets']}")
            
            print(f"  Total LEG Exercise Reps: {total_leg_reps}")
            print(f"  Total PUSHUP Exercise Reps: {total_pushup_reps}")
            print(f"  Total LEG Casual Movements: {total_leg_casual}")
            print(f"  Total PUSHUP Casual Movements: {total_pushup_casual}")
            print(f"  Total LEG Calories: {total_leg_calories:.1f}")
            print(f"  Total PUSHUP Calories: {total_pushup_calories:.1f}")
            if leg_exercises_detected:
                print(f"  LEG Exercises Detected: {', '.join(leg_exercises_detected)}")
            if pushup_exercises_detected:
                print(f"  PUSHUP Exercises Detected: {', '.join(pushup_exercises_detected)}")
            if leg_muscles_targeted:
                print(f"  LEG Muscles Targeted: {', '.join(leg_muscles_targeted)}")
            if pushup_muscles_targeted:
                print(f"  PUSHUP Muscles Targeted: {', '.join(pushup_muscles_targeted)}")

        # Print combined summary with enhanced metrics
        print("\n[COMBINED EXERCISE SUMMARY WITH FACE RECOGNITION]")
        all_global_ids = set()
        all_global_ids.update(self.step_metrics.keys())
        all_global_ids.update(self.arm_metrics.keys())
        all_global_ids.update(self.leg_pushup_metrics.keys())
        
        for global_id in sorted(all_global_ids):
            display_name = self.face_recognition_manager.get_display_name(global_id)
            print(f"\n{display_name} - TOTAL WORKOUT SUMMARY:")
            
            # Get all cameras for this person
            all_cameras = set()
            all_cameras.update(self.step_metrics.get(global_id, {}).keys())
            all_cameras.update(self.arm_metrics.get(global_id, {}).keys())
            all_cameras.update(self.leg_pushup_metrics.get(global_id, {}).keys())
            
            total_steps = 0
            total_arm_reps = 0
            total_leg_reps = 0
            total_pushup_reps = 0
            total_calories = 0.0
            all_muscle_groups = set()
            best_workout_intensity = 0.0
            best_workout_efficiency = 0.0
            primary_body_position = "unknown"
            primary_workout_status = "idle"
            
            for cam_id in all_cameras:
                combined = self.get_combined_exercise_metrics(global_id, cam_id)
                total_steps += combined["steps"]
                total_arm_reps += combined["arm_exercise_reps"]
                total_leg_reps += combined["leg_exercise_reps"]
                total_pushup_reps += combined["pushup_exercise_reps"]
                total_calories += combined["total_calories_burned"]
                
                if combined["arm_muscle_group"] != "unknown":
                    all_muscle_groups.add(combined["arm_muscle_group"])
                if combined["leg_muscle_group"] != "unknown":
                    all_muscle_groups.add(combined["leg_muscle_group"])
                if combined["pushup_muscle_group"] != "unknown":
                    all_muscle_groups.add(combined["pushup_muscle_group"])
                
                # Track best workout metrics
                if combined["workout_intensity"] > best_workout_intensity:
                    best_workout_intensity = combined["workout_intensity"]
                if combined["workout_efficiency"] > best_workout_efficiency:
                    best_workout_efficiency = combined["workout_efficiency"]
                
                # Use most active camera's status
                if combined["workout_status"] != "idle":
                    primary_workout_status = combined["workout_status"]
                if combined["body_position"] != "unknown":
                    primary_body_position = combined["body_position"]
            
            print(f"  ðŸš¶ Total Steps: {total_steps}")
            print(f"  ðŸ’ª Total Arm Exercise Reps: {total_arm_reps}")
            print(f"  ðŸ¦µ Total Leg Exercise Reps: {total_leg_reps}")
            print(f"  ðŸ‘ Total Pushup Reps: {total_pushup_reps}")
            print(f"  ðŸ”¥ Total Calories Burned: {total_calories:.1f}")
            print(f"  ðŸ“Š Workout Intensity: {best_workout_intensity:.2f}")
            print(f"  âš¡ Workout Efficiency: {best_workout_efficiency:.2f}")
            print(f"  ðŸƒ Workout Status: {primary_workout_status.title()}")
            print(f"  ðŸ§ Body Position: {primary_body_position.title()}")
            if all_muscle_groups:
                print(f"  ðŸŽ¯ Muscle Groups Worked: {', '.join(sorted(all_muscle_groups)).title()}")

    def get_enhanced_person_summary(self, global_id):
        """Get enhanced summary for a specific person across all cameras"""
        if global_id not in self.leg_pushup_metrics:
            return None
        
        summary = {
            "person_id": global_id,
            "display_name": self.face_recognition_manager.get_display_name(global_id),
            "total_cameras": 0,
            "total_steps": 0,
            "total_arm_reps": 0,
            "total_leg_reps": 0,
            "total_pushup_reps": 0,
            "total_calories": 0.0,
            "muscle_groups_worked": set(),
            "exercises_detected": set(),
            "workout_stats": {
                "max_intensity": 0.0,
                "best_efficiency": 0.0,
                "total_workout_time": 0,
                "total_active_time": 0,
                "total_rest_time": 0
            },
            "camera_details": {}
        }
        
        # Collect data from all cameras
        all_cameras = set()
        all_cameras.update(self.step_metrics.get(global_id, {}).keys())
        all_cameras.update(self.arm_metrics.get(global_id, {}).keys())
        all_cameras.update(self.leg_pushup_metrics.get(global_id, {}).keys())
        
        summary["total_cameras"] = len(all_cameras)
        
        for cam_id in all_cameras:
            combined = self.get_combined_exercise_metrics(global_id, cam_id)
            
            # Aggregate totals
            summary["total_steps"] += combined["steps"]
            summary["total_arm_reps"] += combined["arm_exercise_reps"]
            summary["total_leg_reps"] += combined["leg_exercise_reps"]
            summary["total_pushup_reps"] += combined["pushup_exercise_reps"]
            summary["total_calories"] += combined["total_calories_burned"]
            
            # Track muscle groups and exercises
            for activity in combined["current_exercise_activities"].values():
                if activity != "none":
                    summary["exercises_detected"].add(activity)
            
            if combined["arm_muscle_group"] != "unknown":
                summary["muscle_groups_worked"].add(combined["arm_muscle_group"])
            if combined["leg_muscle_group"] != "unknown":
                summary["muscle_groups_worked"].add(combined["leg_muscle_group"])
            if combined["pushup_muscle_group"] != "unknown":
                summary["muscle_groups_worked"].add(combined["pushup_muscle_group"])
            
            # Track workout stats
            workout_stats = summary["workout_stats"]
            workout_stats["max_intensity"] = max(workout_stats["max_intensity"], combined["workout_intensity"])
            workout_stats["best_efficiency"] = max(workout_stats["best_efficiency"], combined["workout_efficiency"])
            
            # Get detailed camera data
            leg_pushup_data = self.leg_pushup_metrics.get(global_id, {}).get(cam_id, {})
            workout_stats["total_workout_time"] += leg_pushup_data.get("total_workout_time", 0)
            workout_stats["total_active_time"] += leg_pushup_data.get("active_workout_time", 0)
            workout_stats["total_rest_time"] += leg_pushup_data.get("rest_time", 0)
            
            # Store camera-specific details
            summary["camera_details"][cam_id] = combined
        
        # Convert sets to lists for JSON serialization
        summary["muscle_groups_worked"] = list(summary["muscle_groups_worked"])
        summary["exercises_detected"] = list(summary["exercises_detected"])
        
        return summary

    def reset_person_tracking(self, global_id):
        """Reset all tracking data for a specific person"""
        # Reset in all trackers
        if hasattr(self.leg_pushup_tracker, 'reset_person'):
            self.leg_pushup_tracker.reset_person(global_id)
        
        # Clear metrics
        if global_id in self.step_metrics:
            del self.step_metrics[global_id]
        if global_id in self.arm_metrics:
            del self.arm_metrics[global_id]
        if global_id in self.leg_pushup_metrics:
            del self.leg_pushup_metrics[global_id]
        if global_id in self.exercise_sets:
            del self.exercise_sets[global_id]
        if global_id in self.leg_pushup_sets:
            del self.leg_pushup_sets[global_id]
        
        print(f"[RESET] Cleared all tracking data for person {global_id}")

    def get_workout_status_summary(self):
        """Get summary of workout status across all people"""
        status_summary = {
            "total_people": 0,
            "active_workouts": 0,
            "idle_people": 0,
            "people_by_status": {
                "idle": [],
                "warming_up": [],
                "working_out": [],
                "resting": [],
                "cooling_down": []
            },
            "total_active_time": 0,
            "average_intensity": 0.0
        }
        
        total_intensity = 0.0
        people_count = 0
        
        for global_id, cam_data in self.leg_pushup_metrics.items():
            display_name = self.face_recognition_manager.get_display_name(global_id)
            people_count += 1
            
            # Get best status across cameras
            best_status = "idle"
            max_intensity = 0.0
            total_active_time = 0
            
            for cam_id, metrics in cam_data.items():
                workout_status = metrics.get("workout_status", "idle")
                workout_intensity = metrics.get("workout_intensity", 0.0)
                active_time = metrics.get("active_workout_time", 0)
                
                if workout_status in ["working_out", "warming_up", "resting"]:
                    best_status = workout_status
                
                max_intensity = max(max_intensity, workout_intensity)
                total_active_time += active_time
            
            # Add to appropriate status category
            status_summary["people_by_status"][best_status].append({
                "global_id": global_id,
                "display_name": display_name,
                "intensity": max_intensity,
                "active_time": total_active_time
            })
            
            if best_status in ["working_out", "warming_up", "resting"]:
                status_summary["active_workouts"] += 1
            else:
                status_summary["idle_people"] += 1
            
            total_intensity += max_intensity
            status_summary["total_active_time"] += total_active_time
        
        status_summary["total_people"] = people_count
        if people_count > 0:
            status_summary["average_intensity"] = total_intensity / people_count
        
        return status_summary


# Integration helper functions
def integrate_with_existing_pipeline(exercise_tracker, frame_data, current_frame):
    """
    Integration function for existing CCTV pipeline
    
    Args:
        exercise_tracker: EnhancedExerciseTracker instance
        frame_data: dict with person tracking data
        current_frame: current frame number
    
    Returns:
        dict: Updated tracking results
    """
    results = {
        "step_results": {},
        "arm_results": {},
        "leg_pushup_results": {},
        "combined_metrics": {}
    }
    
    # Process each detected person
    for person_key, person_data in frame_data.items():
        if "keypoints" not in person_data:
            continue
        
        keypoints = person_data["keypoints"]
        global_id = person_data.get("global_id", person_key)
        cam_id = person_data.get("cam_id", "default")
        
        try:
            # Update all trackers
            step_result = exercise_tracker.update_step_counter(person_key, keypoints)
            arm_result = exercise_tracker.update_arm_tracker(person_key, keypoints)
            leg_pushup_result = exercise_tracker.update_leg_pushup_tracker(person_key, keypoints)
            
            # Update metrics
            exercise_tracker.update_step_metrics(global_id, cam_id, step_result)
            exercise_tracker.update_exercise_metrics(global_id, cam_id, arm_result, current_frame)
            exercise_tracker.update_leg_pushup_metrics(global_id, cam_id, leg_pushup_result)
            
            # Store results
            results["step_results"][person_key] = step_result
            results["arm_results"][person_key] = arm_result
            results["leg_pushup_results"][person_key] = leg_pushup_result
            results["combined_metrics"][person_key] = exercise_tracker.get_combined_exercise_metrics(global_id, cam_id)
            
        except Exception as e:
            print(f"[ERROR] Integration failed for person {person_key}: {e}")
    
    return results
