"""
Enhanced Results management and export functionality with leg and pushup support
"""
import csv
from collections import defaultdict

class EnhancedResultsManager:
    """Enhanced results manager with support for arm, leg, and pushup exercises"""
    
    def __init__(self, enhanced_exercise_tracker, face_recognition_manager):
        self.enhanced_exercise_tracker = enhanced_exercise_tracker
        self.face_recognition_manager = face_recognition_manager

    def print_face_recognition_statistics(self):
        """Print face recognition statistics"""
        step_metrics = self.enhanced_exercise_tracker.get_step_metrics()
        arm_metrics = self.enhanced_exercise_tracker.get_arm_metrics()
        leg_pushup_metrics = self.enhanced_exercise_tracker.get_leg_pushup_metrics()
        global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
        face_results = self.face_recognition_manager.get_face_recognition_results()
        
        # Count unique persons across all exercise types
        all_global_ids = set()
        all_global_ids.update(step_metrics.keys())
        all_global_ids.update(arm_metrics.keys())
        all_global_ids.update(leg_pushup_metrics.keys())
        
        total_global_ids = len(all_global_ids)
        recognized_persons = len(global_id_to_username)
        
        print("\n[ENHANCED FACE RECOGNITION STATISTICS]")
        print(f"Total unique persons tracked: {total_global_ids}")
        print(f"Persons with face recognition: {recognized_persons}")
        print(f"Recognition rate: {(recognized_persons/total_global_ids*100):.1f}%" if total_global_ids > 0 else "No persons tracked")

        print(f"\nFace Recognition Mappings:")
        for global_id, username in global_id_to_username.items():
            confidence = face_results.get(global_id, {}).get("confidence", 0.0)
            last_updated = face_results.get(global_id, {}).get("last_updated", "Never")
            print(f"  Global ID {global_id} -> '{username}' (confidence: {confidence:.3f}, last updated: {last_updated})")

    def save_results_to_csv(self):
        """Save all results to CSV files - UPDATED FOR NEW SCHEMA"""
        step_metrics = self.enhanced_exercise_tracker.get_step_metrics()
        arm_metrics = self.enhanced_exercise_tracker.get_arm_metrics()
        leg_pushup_metrics = self.enhanced_exercise_tracker.get_leg_pushup_metrics()
        global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # ============ COMBINED EXERCISE SUMMARY CSV ============
        filename_combined = f"exercise_summary_{timestamp}.csv"
        
        with open(filename_combined, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Updated headers for new schema
            writer.writerow([
                'Global ID', 'Username', 'Total Steps',
                # Arm exercises
                'Biceps Reps', 'Triceps Reps', 'Shoulders Reps', 'Chest Reps', 'Back Reps', 'Arm Calories',
                # Leg exercises
                'Quadriceps Reps', 'Hip Flexors Reps', 'Calves Reps', 'Adductors Reps', 'Leg Calories',
                # Pushup exercises
                'Pushup Reps', 'Pushup Calories',
                # Totals
                'Total Exercise Reps', 'Total Calories',
                'Cameras Used', 'Primary Exercise Type'
            ])
            
            # Collect all unique users
            all_global_ids = set(list(step_metrics.keys()) + 
                               list(arm_metrics.keys()) + 
                               list(leg_pushup_metrics.keys()))
            
            for global_id in sorted(all_global_ids):
                username = global_id_to_username.get(global_id, f"Unknown_{global_id}")
                
                # Aggregate across all cameras
                total_steps = 0
                arm_muscle_totals = defaultdict(int)  # biceps, triceps, shoulders, chest, back
                leg_muscle_totals = defaultdict(int)  # quadriceps, hip_flexors, calves, adductors
                total_pushup_reps = 0
                total_arm_calories = 0.0
                total_leg_calories = 0.0
                total_pushup_calories = 0.0
                cameras_used = set()
                
                # Collect step data
                for cam_id, step_data in step_metrics.get(global_id, {}).items():
                    total_steps += step_data.get('steps', 0)
                    cameras_used.add(cam_id)
                
                # Collect arm exercise data
                for cam_id, arm_data in arm_metrics.get(global_id, {}).items():
                    cameras_used.add(cam_id)
                    
                    # Use muscle_group_totals if available
                    if 'muscle_group_totals' in arm_data:
                        for muscle, reps in arm_data['muscle_group_totals'].items():
                            arm_muscle_totals[muscle] += reps
                    else:
                        # Fallback: use current muscle group
                        muscle = arm_data.get('muscle_group', 'unknown')
                        reps = arm_data.get('total_exercise_reps', 0)
                        if muscle in ['biceps', 'triceps', 'shoulders', 'chest', 'back']:
                            arm_muscle_totals[muscle] += reps
                    
                    total_arm_calories += arm_data.get('calories_burned', 0)
                
                # Collect leg and pushup data
                for cam_id, leg_pushup_data in leg_pushup_metrics.get(global_id, {}).items():
                    cameras_used.add(cam_id)
                    
                    # Leg exercises
                    leg_muscle = leg_pushup_data.get('leg_muscle_group', 'quadriceps')
                    leg_reps = leg_pushup_data.get('total_leg_reps', 0)
                    if leg_muscle in ['quadriceps', 'hip_flexors', 'calves', 'adductors']:
                        leg_muscle_totals[leg_muscle] += leg_reps
                    total_leg_calories += leg_pushup_data.get('total_leg_calories', 0)
                    
                    # Pushup exercises
                    total_pushup_reps += leg_pushup_data.get('total_pushup_reps', 0)
                    total_pushup_calories += leg_pushup_data.get('total_pushup_calories', 0)
                
                # Calculate totals
                total_arm_reps = sum(arm_muscle_totals.values())
                total_leg_reps = sum(leg_muscle_totals.values())
                total_exercise_reps = total_arm_reps + total_leg_reps + total_pushup_reps
                total_calories = total_arm_calories + total_leg_calories + total_pushup_calories
                
                # Determine primary exercise type
                primary_exercise = "cardio"
                if total_arm_reps > max(total_leg_reps, total_pushup_reps):
                    primary_exercise = "arm_exercises"
                elif total_leg_reps > max(total_arm_reps, total_pushup_reps):
                    primary_exercise = "leg_exercises"
                elif total_pushup_reps > 0:
                    primary_exercise = "pushup_exercises"
                
                # Write row
                writer.writerow([
                    global_id, username, total_steps,
                    # Arm exercises
                    arm_muscle_totals.get('biceps', 0),
                    arm_muscle_totals.get('triceps', 0),
                    arm_muscle_totals.get('shoulders', 0),
                    arm_muscle_totals.get('chest', 0),
                    arm_muscle_totals.get('back', 0),
                    f"{total_arm_calories:.2f}",
                    # Leg exercises
                    leg_muscle_totals.get('quadriceps', 0),
                    leg_muscle_totals.get('hip_flexors', 0),
                    leg_muscle_totals.get('calves', 0),
                    leg_muscle_totals.get('adductors', 0),
                    f"{total_leg_calories:.2f}",
                    # Pushup exercises
                    total_pushup_reps,
                    f"{total_pushup_calories:.2f}",
                    # Totals
                    total_exercise_reps,
                    f"{total_calories:.2f}",
                    len(cameras_used),
                    primary_exercise
                ])
        
        print(f"✅ Combined exercise summary saved to: {filename_combined}")
        
        # ============ DETAILED BREAKDOWN CSV (Optional) ============
        filename_detailed = f"exercise_detailed_{timestamp}.csv"
        
        with open(filename_detailed, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Global ID', 'Username', 'Camera ID', 'Exercise Category', 
                'Muscle Group', 'Reps', 'Calories'
            ])
            
            for global_id in sorted(all_global_ids):
                username = global_id_to_username.get(global_id, f"Unknown_{global_id}")
                
                # Write arm exercises
                for cam_id, arm_data in arm_metrics.get(global_id, {}).items():
                    if 'muscle_group_totals' in arm_data:
                        for muscle, reps in arm_data['muscle_group_totals'].items():
                            if reps > 0:
                                writer.writerow([
                                    global_id, username, cam_id, 'Arm', 
                                    muscle.title(), reps, arm_data.get('calories_burned', 0)
                                ])
                    elif arm_data.get('total_exercise_reps', 0) > 0:
                        writer.writerow([
                            global_id, username, cam_id, 'Arm',
                            arm_data.get('muscle_group', 'unknown').title(),
                            arm_data.get('total_exercise_reps', 0),
                            arm_data.get('calories_burned', 0)
                        ])
                
                # Write leg exercises
                for cam_id, leg_pushup_data in leg_pushup_metrics.get(global_id, {}).items():
                    leg_reps = leg_pushup_data.get('total_leg_reps', 0)
                    if leg_reps > 0:
                        writer.writerow([
                            global_id, username, cam_id, 'Leg',
                            leg_pushup_data.get('leg_muscle_group', 'quadriceps').title(),
                            leg_reps,
                            leg_pushup_data.get('total_leg_calories', 0)
                        ])
                    
                    # Write pushup exercises
                    pushup_reps = leg_pushup_data.get('total_pushup_reps', 0)
                    if pushup_reps > 0:
                        writer.writerow([
                            global_id, username, cam_id, 'Pushup',
                            'Chest', pushup_reps,
                            leg_pushup_data.get('total_pushup_calories', 0)
                        ])
        
        print(f"✅ Detailed breakdown saved to: {filename_detailed}")
        
        # ============ STEP TRACKING CSV (Keep existing) ============
        filename_steps = f"step_tracking_{timestamp}.csv"
        
        with open(filename_steps, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Global ID', 'Username', 'Camera ID', 'Total Steps', 'Total Reps'])
            
            for global_id, cam_data in step_metrics.items():
                username = global_id_to_username.get(global_id, f"Unknown_{global_id}")
                for cam_id, step_data in cam_data.items():
                    writer.writerow([
                        global_id, username, cam_id,
                        step_data.get('steps', 0),
                        step_data.get('reps', 0)
                    ])
        
        print(f"✅ Step tracking saved to: {filename_steps}")
        
        return [filename_combined, filename_detailed, filename_steps]
    
    def print_processing_summary(self):
        """Print enhanced processing summary"""
        step_metrics = self.enhanced_exercise_tracker.get_step_metrics()
        arm_metrics = self.enhanced_exercise_tracker.get_arm_metrics()
        leg_pushup_metrics = self.enhanced_exercise_tracker.get_leg_pushup_metrics()
        global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
        
        all_global_ids = set()
        all_global_ids.update(step_metrics.keys())
        all_global_ids.update(arm_metrics.keys())
        all_global_ids.update(leg_pushup_metrics.keys())
        
        total_unique_persons = len(all_global_ids)
        recognized_persons = len(global_id_to_username)

        print(f"\n[ENHANCED RESULTS] Results saved to:")
        print(f"  - enhanced_step_counts_with_face_recognition.csv")
        print(f"  - enhanced_arm_exercise_with_face_recognition.csv") 
        print(f"  - leg_pushup_exercise_with_face_recognition.csv")
        print(f"  - enhanced_combined_exercise_metrics_with_faces.csv")
        print(f"  - muscle_group_breakdown_with_face_recognition.csv")
        print(f"  - enhanced_face_recognition_mappings.csv")
        print(f"  - person_exercise_summary.csv")

        print(f"\n[ENHANCED PROCESSING SUMMARY]")
        print(f"  - Total unique persons tracked: {total_unique_persons}")
        print(f"  - Persons with face recognition: {recognized_persons}")
        
        # Count exercise participation
        persons_with_steps = len([gid for gid in all_global_ids if any(
            cam_data.get("steps", 0) > 0 for cam_data in step_metrics.get(gid, {}).values()
        )])
        
        persons_with_arm_exercises = len([gid for gid in all_global_ids if any(
            cam_data.get("total_exercise_reps", 0) > 0 for cam_data in arm_metrics.get(gid, {}).values()
        )])
        
        persons_with_leg_exercises = len([gid for gid in all_global_ids if any(
            cam_data.get("total_leg_reps", 0) > 0 for cam_data in leg_pushup_metrics.get(gid, {}).values()
        )])
        
        persons_with_pushup_exercises = len([gid for gid in all_global_ids if any(
            cam_data.get("total_pushup_reps", 0) > 0 for cam_data in leg_pushup_metrics.get(gid, {}).values()
        )])
        
        print(f"  - Persons with step activity: {persons_with_steps}")
        print(f"  - Persons with arm exercises: {persons_with_arm_exercises}")
        print(f"  - Persons with leg exercises: {persons_with_leg_exercises}")
        print(f"  - Persons with pushup exercises: {persons_with_pushup_exercises}")
        
        # Import Config here to avoid circular imports
        try:
            from config import Config
            print(f"  - Face recognition database: {Config.DATABASE_PATH}")
        except ImportError:
            print(f"  - Face recognition database: Unable to load config")
            
        print(f"  - Recognition accuracy: {(recognized_persons/max(1, total_unique_persons)*100):.1f}%")

        # Print supported exercises
        supported_exercises = self.enhanced_exercise_tracker.get_all_supported_exercises()
        print(f"\n[SUPPORTED EXERCISES]")
        print(f"  Arm Exercises: {len(supported_exercises['arm_exercises'])}")
        print(f"  Leg Exercises: {len(supported_exercises['leg_exercises'])}")
        print(f"  Pushup Exercises: {len(supported_exercises['pushup_exercises'])}")

        print("\n[INFO] Enhanced multi-camera processing with comprehensive exercise tracking completed successfully!")
        print("[INFO] The system now tracks: Steps, Arm Exercises, Leg Exercises, and Pushups")
        print("[INFO] Muscle groups are identified and calories are calculated for all exercise types")