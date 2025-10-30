"""
Enhanced Exercise tracking and metrics management with leg and pushup support
"""
from collections import defaultdict
from pose_counter import CCTVStepCounter
from dual_model_classifier import DualModelExerciseClassifierManager
from config import Config

class EnhancedExerciseTracker:
    """Enhanced exercise tracker that manages step counting, arm exercises, leg exercises, and pushups"""
    
    def __init__(self, face_recognition_manager):
        self.face_recognition_manager = face_recognition_manager
        
        # Initialize step counter (KEPT)
        self.step_counter = CCTVStepCounter(
            leg_thresh=Config.LEG_THRESH,
            x_movement_thresh=Config.X_MOVEMENT_THRESH,
            min_step_interval=Config.MIN_STEP_INTERVAL,
            confidence_thresh=0.5
        )
        print("[EXERCISE-TRACKER] ✅ Step counter initialized")
        
        # Initialize dual-model exercise classifier (NEW)
        self.dual_model_classifier = DualModelExerciseClassifierManager(
            lock_frames=20,
            confidence_threshold=0.7,
            cooldown_frames=12,
            validation_threshold=0.6,
            excluded_exercises=['idle', 'rowing']
        )
        print("[EXERCISE-TRACKER] ✅ Dual-model classifier initialized")
        
        # Storage for metrics
        self.step_metrics = defaultdict(lambda: defaultdict(lambda: {"steps": 0, "reps": 0}))
        self.dual_model_metrics = defaultdict(lambda: defaultdict(lambda: {
            "current_exercise": "unknown",
            "current_stance": None,
            "total_reps": 0,
            "current_set_reps": 0,
            "muscle_group": "unknown",
            "calories_burned": 0.0,
            "state": "idle",
            "confidence": 0.0,
            "pattern_validated": False,
            "is_exercising": False
        }))

    def update_step_counter(self, person_key, keypoints):
        """Update step counter for a person"""
        return self.step_counter.update(person_key, keypoints)

    def update_arm_tracker(self, person_key, keypoints):
        """Update arm exercise tracker for a person"""
        return self.arm_tracker.update(person_key, keypoints)
    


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
    def update_dual_model_exercise(self, global_id, camera_id, keypoints):
        '''
        Update dual-model exercise classification for a person
        
        Args:
            global_id: Person's global ID
            camera_id: Camera ID
            keypoints: numpy array of pose keypoints (17, 3)
        
        Returns:
            dict: Exercise classification result
        '''
        try:
            # Create person key for dual-model classifier
            person_key = f"{global_id}_{camera_id}"
            
            # Update classifier
            result = self.dual_model_classifier.update_person(person_key, keypoints)
            
            # Store metrics
            metrics = self.dual_model_metrics[global_id][camera_id]
            metrics['current_exercise'] = result['current_exercise']
            metrics['current_stance'] = result['current_stance']
            metrics['total_reps'] = result['total_reps']
            metrics['current_set_reps'] = result['current_set_reps']
            metrics['muscle_group'] = result['muscle_group']
            metrics['calories_burned'] = result['calories_burned']
            metrics['state'] = result['state'].value
            metrics['confidence'] = result['stance_confidence']
            metrics['pattern_validated'] = result['pattern_validated']
            metrics['is_exercising'] = result['is_exercising']
            
            return result
            
        except Exception as e:
            print(f"[EXERCISE-TRACKER] Error in dual-model update: {e}")
            return {
                'current_exercise': 'unknown',
                'total_reps': 0,
                'state': 'idle',
                'error': str(e)
            }
    def get_dual_model_metrics(self):
        '''Get dual-model exercise metrics for all people'''
        return dict(self.dual_model_metrics)
    
    def finalize_incomplete_sets(self):
        '''Finalize any incomplete exercise sets before shutdown'''
        print("[EXERCISE-TRACKER] Finalizing incomplete sets...")
        
        # No finalization needed for dual-model classifier
        # State is maintained per-person and will be properly handled
        
        print("[EXERCISE-TRACKER] ✅ Finalization complete")
    def get_step_metrics(self):
        """Get all step metrics"""
        return self.step_metrics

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
        


    def get_exercise_sets(self):
        """Get all exercise sets"""
        return self.exercise_sets
    
    def get_leg_pushup_sets(self):
        """Get all leg and pushup exercise sets"""
        return self.leg_pushup_sets

    def get_combined_exercise_metrics(self, global_id, camera_id):
        '''Get combined metrics from step counter and dual-model classifier'''
        
        step_data = self.step_metrics.get(global_id, {}).get(camera_id, {"steps": 0, "reps": 0})
        exercise_data = self.dual_model_metrics.get(global_id, {}).get(camera_id, {})
        
        combined = {
            # Steps
            'steps': step_data.get('steps', 0),
            'step_reps': step_data.get('reps', 0),
            
            # Exercise
            'current_exercise': exercise_data.get('current_exercise', 'unknown'),
            'current_stance': exercise_data.get('current_stance', None),
            'total_exercise_reps': exercise_data.get('total_reps', 0),
            'current_set_reps': exercise_data.get('current_set_reps', 0),
            'muscle_group': exercise_data.get('muscle_group', 'unknown'),
            'calories_burned': exercise_data.get('calories_burned', 0.0),
            'exercise_state': exercise_data.get('state', 'idle'),
            'exercise_confidence': exercise_data.get('confidence', 0.0),
            'pattern_validated': exercise_data.get('pattern_validated', False),
            'is_exercising': exercise_data.get('is_exercising', False)
        }
        
        return combined
    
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
