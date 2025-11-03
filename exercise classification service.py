"""
Exercise Classification Service - Updated with Dual-Model Classifier
====================================================================
Features:
- Step counting (maintained)
- Dual-model exercise classification (Stance + LSTM)
- Multi-person tracking
- Redis integration for real-time processing
- Database updates
"""

import json
import time
import numpy as np
from datetime import datetime
from collections import defaultdict
import threading
from enum import Enum

# Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    print("[EXERCISE-SERVICE] Redis not available")
    REDIS_AVAILABLE = False
    redis = None

from exercise_tracker import EnhancedExerciseTracker
from database_manager import DatabaseManager
from database_update import DatabaseUpdateManager
from config import Config


class EnhancedJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Enums and numpy types"""
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value  # Convert Enum to its value
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super(EnhancedJSONEncoder, self).default(obj)


class ExerciseClassificationService:
    """Exercise classification service with dual-model classifier and step tracking"""
    
    def __init__(self, redis_host='localhost', redis_port=6379):
        print("=" * 80)
        print("EXERCISE CLASSIFICATION SERVICE - DUAL-MODEL ENABLED")
        print("=" * 80)
        
        if not REDIS_AVAILABLE:
            raise RuntimeError("Redis not available")
        
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        
        try:
            self.redis_client.ping()
            print(f"[REDIS] Connected to Redis at {redis_host}:{redis_port}")
        except redis.ConnectionError:
            raise RuntimeError(f"Failed to connect to Redis")
        
        print("[DB] Initializing database...")
        self.db_core = DatabaseManager()
        self.database_manager = DatabaseUpdateManager(self.db_core)
        self.database_manager.start()
        
        print("[TRACKERS] Initializing trackers...")
        self.face_recognition_manager = self._create_face_adapter()
        
        # Initialize exercise tracker with dual-model classifier
        self.exercise_tracker = EnhancedExerciseTracker(self.face_recognition_manager)
        
        print("[EXERCISE-SERVICE] ✅ Dual-model exercise tracking enabled")
        print("[EXERCISE-SERVICE] ✅ Step tracking enabled")
        print("[EXERCISE-SERVICE] ❌ Leg/pushup tracking disabled")
        
        self.running = False
        self.shutdown_flag = False
        self.frames_processed = 0
        self.exercises_detected = 0
        self.last_metrics_time = time.time()
        self.metrics_interval = 60
        self.person_stats = defaultdict(lambda: {
            'frames_processed': 0, 
            'exercises_detected': 0, 
            'last_seen': time.time()
        })
        
        print("=" * 80)
        print("✅ Service initialized successfully")
        print("=" * 80)
    
    def _create_face_adapter(self):
        """Create simple face recognition adapter"""
        class SimpleFaceAdapter:
            def __init__(self):
                self.global_id_to_username = {}
                self.username_to_global_id = {}
            
            def get_display_name(self, global_id):
                return self.global_id_to_username.get(global_id, f"ID_{global_id}")
            
            def get_username_mappings(self):
                return self.global_id_to_username, self.username_to_global_id
            
            def update_mapping(self, global_id, username):
                self.global_id_to_username[global_id] = username
                self.username_to_global_id[username] = global_id
        
        return SimpleFaceAdapter()
    
    def _sanitize_for_json(self, data):
        """Recursively sanitize data for JSON - handles Enums"""
        if isinstance(data, dict):
            return {k: self._sanitize_for_json(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._sanitize_for_json(item) for item in data]
        elif isinstance(data, Enum):
            return data.value  # Convert Enum to string
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, (np.integer, np.floating)):
            return float(data)
        elif isinstance(data, datetime):
            return data.isoformat()
        else:
            return data
    
    def process_tracking_result(self, tracking_data):
        """Process tracking results from Redis"""
        try:
            camera_id = tracking_data['camera_id']
            timestamp = tracking_data['timestamp']
            frame_counter = tracking_data.get('frame_counter', 0)
            tracks = tracking_data['tracks']
            
            if not tracks:
                return
            
            exercise_results = []
            
            for track in tracks:
                global_id = track['global_id']
                keypoints = np.array(track['keypoints'])
                person_key = f"{global_id}_{camera_id}"
                
                self.person_stats[global_id]['frames_processed'] += 1
                self.person_stats[global_id]['last_seen'] = time.time()
                
                try:
                    # Step counting (KEPT)
                    step_result = self.exercise_tracker.update_step_counter(person_key, keypoints)
                    self.exercise_tracker.update_step_metrics(global_id, camera_id, step_result)
                    
                    # Dual-model exercise classification (NEW)
                    exercise_result = self.exercise_tracker.update_dual_model_exercise(
                        global_id, camera_id, keypoints
                    )
                    
                    # ====== DETAILED LOGGING FOR EXERCISE TRACKING ======
                    if exercise_result:
                        state = exercise_result.get('state', 'unknown')
                        
                        # Log state transitions
                        person_prev_state = getattr(self, '_person_states', {}).get(person_key, 'idle')
                        if state != person_prev_state:
                            print(f"[STATE] Person {global_id} ({camera_id}): {person_prev_state} → {state}")
                            if not hasattr(self, '_person_states'):
                                self._person_states = {}
                            self._person_states[person_key] = state
                        
                        # Log when stance is detected
                        if state == 'detecting' and exercise_result.get('current_stance'):
                            stance = exercise_result['current_stance']
                            confidence = exercise_result.get('stance_confidence', 0)
                            print(f"[STANCE] Person {global_id}: Detected '{stance}' (conf: {confidence:.2f})")
                        
                        # Log when exercise is locked
                        if state == 'locked' and exercise_result.get('current_exercise'):
                            exercise = exercise_result['current_exercise']
                            print(f"[LOCKED] Person {global_id}: Exercise locked to '{exercise}'")
                        
                        # Log when pattern is validated
                        if exercise_result.get('pattern_validated') and state == 'validating':
                            if not hasattr(self, '_person_validated'):
                                self._person_validated = {}
                            if not self._person_validated.get(person_key):
                                exercise = exercise_result['current_exercise']
                                print(f"[VALIDATED] Person {global_id}: Pattern validated for '{exercise}'")
                                self._person_validated[person_key] = True
                        
                        # Log rep counts (IMPORTANT!)
                        if exercise_result.get('total_reps', 0) > 0:
                            prev_reps = getattr(self, '_person_reps', {}).get(person_key, 0)
                            current_reps = exercise_result['total_reps']
                            
                            if current_reps > prev_reps:
                                exercise = exercise_result['current_exercise']
                                set_reps = exercise_result.get('current_set_reps', 0)
                                calories = exercise_result.get('calories_burned', 0)
                                print(f"[REP] Person {global_id}: {exercise} - "
                                      f"Rep #{current_reps} (Set: {set_reps}, Cal: {calories:.1f})")
                    

                                if not hasattr(self, '_person_reps'):
                                    self._person_reps = {}
                                self._person_reps[person_key] = current_reps
                        
                        # Log when entering cooldown
                        if state == 'cooldown':
                            if not hasattr(self, '_person_cooldown_logged'):
                                self._person_cooldown_logged = {}
                            if not self._person_cooldown_logged.get(person_key):
                                exercise = exercise_result.get('current_exercise', 'unknown')
                                total_reps = exercise_result.get('total_reps', 0)
                                print(f"[COOLDOWN] Person {global_id}: Finished '{exercise}' "
                                      f"with {total_reps} total reps")
                                self._person_cooldown_logged[person_key] = True
                        else:
                            if hasattr(self, '_person_cooldown_logged'):
                                self._person_cooldown_logged[person_key] = False
                            if hasattr(self, '_person_validated'):
                                if state == 'idle':
                                    self._person_validated[person_key] = False
                    
                    # Combined metrics
                    combined_metrics = self.exercise_tracker.get_combined_exercise_metrics(
                        global_id, camera_id
                    )
                    
                    if combined_metrics.get('total_exercise_reps', 0) > 0 or step_result.get('steps', 0) > 0:
                        self.exercises_detected += 1
                        self.person_stats[global_id]['exercises_detected'] += 1
                    
                    # Sanitize all results for JSON
                    result = {
                        'global_id': global_id,
                        'camera_id': camera_id,
                        'timestamp': timestamp,
                        'step_result': self._sanitize_for_json(step_result),
                        'exercise_result': self._sanitize_for_json(exercise_result),
                        'combined_metrics': self._sanitize_for_json(combined_metrics)
                    }
                    
                    exercise_results.append(result)
                    
                except Exception as e:
                    print(f"[EXERCISE-SERVICE] Error for {person_key}: {e}")
                    import traceback
                    traceback.print_exc()
            
            self.frames_processed += 1
            
            if exercise_results:
                self._publish_exercise_results(exercise_results)
            
            current_time = time.time()
            if current_time - self.last_metrics_time >= self.metrics_interval:
                self._print_metrics()
                self.last_metrics_time = current_time
                
        except Exception as e:
            print(f"[EXERCISE-SERVICE] Error processing: {e}")
            import traceback
            traceback.print_exc()
    
    def _publish_exercise_results(self, exercise_results):
        """Publish exercise results to Redis"""
        try:
            message = json.dumps({
                'timestamp': datetime.now().isoformat(),
                'results': exercise_results
            }, cls=EnhancedJSONEncoder)
            
            self.redis_client.publish('exercise:results', message)
            
        except Exception as e:
            print(f"[EXERCISE-SERVICE] Publish error: {e}")
    
    def _update_database(self):
        """Database update worker thread"""
        print("[DB-WORKER] Database worker started")
        update_interval = getattr(Config, 'DB_UPDATE_INTERVAL', 30)
        
        while not self.shutdown_flag:
            try:
                step_metrics = self.exercise_tracker.get_step_metrics()
                exercise_metrics = self.exercise_tracker.get_dual_model_metrics()
                global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
                
                all_global_ids = set(
                    list(step_metrics.keys()) + 
                    list(exercise_metrics.keys())
                )
                
                for global_id in all_global_ids:
                    # Update username
                    username = global_id_to_username.get(global_id)
                    if username:
                        self.database_manager.queue_user_update(global_id, username=username)
                    
                    # Get all cameras for this person
                    cameras = (
                        set(step_metrics.get(global_id, {}).keys()) | 
                        set(exercise_metrics.get(global_id, {}).keys())
                    )
                    
                    for camera_id in cameras:
                        # Update step data
                        step_data = step_metrics.get(global_id, {}).get(
                            camera_id, {"steps": 0, "reps": 0}
                        )
                        self.database_manager.queue_step_update(global_id, camera_id, step_data)
                        
                        # Update exercise data
                        ex_data = exercise_metrics.get(global_id, {}).get(camera_id, {})
                        if ex_data and ex_data.get('total_reps', 0) > 0:
                            # Queue exercise update with proper format
                            self.database_manager.queue_exercise_update(
                                global_id, 
                                camera_id, 
                                {
                                    'muscle_group': ex_data.get('muscle_group', 'unknown'),
                                    'total_exercise_reps': ex_data.get('total_reps', 0),
                                    'calories_burned': ex_data.get('calories_burned', 0.0),
                                    'current_exercise': ex_data.get('current_exercise', 'unknown')
                                }
                            )
                
                time.sleep(update_interval)
                
            except Exception as e:
                print(f"[DB-WORKER] Error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(10)
    
    def _print_metrics(self):
        """Print performance metrics with detailed exercise information"""
        print("\n" + "=" * 80)
        print(f"[METRICS] Last {self.metrics_interval}s")
        print("=" * 80)
        
        elapsed = time.time() - self.last_metrics_time
        fps = self.frames_processed / elapsed if elapsed > 0 else 0
        
        print(f"  Frames: {self.frames_processed} | FPS: {fps:.2f}")
        print(f"  Exercises: {self.exercises_detected} | Persons: {len(self.person_stats)}")
        
        # Get exercise metrics for detailed display
        exercise_metrics = self.exercise_tracker.get_dual_model_metrics()
        
        for global_id, stats in sorted(self.person_stats.items()):
            time_since = time.time() - stats['last_seen']
            if time_since < 60:
                display_name = self.face_recognition_manager.get_display_name(global_id)
                base_info = f"    {display_name}: {stats['frames_processed']}f, {stats['exercises_detected']}ex, {time_since:.1f}s"
                
                # Add exercise details if available
                person_exercises = []
                for camera_id, metrics in exercise_metrics.get(global_id, {}).items():
                    if metrics.get('total_reps', 0) > 0:
                        exercise = metrics.get('current_exercise', 'unknown')
                        reps = metrics.get('total_reps', 0)
                        state = metrics.get('state', 'idle')
                        person_exercises.append(f"{exercise}:{reps}r[{state}]")
                
                if person_exercises:
                    print(f"{base_info} | {', '.join(person_exercises)}")
                else:
                    print(base_info)
        
        print("=" * 80 + "\n")
        self.frames_processed = 0
        self.exercises_detected = 0
    
    # def run(self):
    #     """Start the service with robust error handling"""
    #     print("[EXERCISE-SERVICE] Starting...")
    #     self.running = True
        
    #     db_thread = threading.Thread(target=self._update_database, daemon=True)
    #     db_thread.start()
        
    #     print("[EXERCISE-SERVICE] ✅ Ready - Press Ctrl+C to stop")
        
    #     max_reconnect_attempts = 5
    #     reconnect_delay = 2
        
    #     try:
    #         while self.running:
    #             attempt = 0
    #             connected = False
    #             pubsub = None
                
    #             # Try to connect/reconnect to Redis
    #             while attempt < max_reconnect_attempts and self.running:
    #                 try:
    #                     if pubsub is not None:
    #                         try:
    #                             pubsub.close()
    #                         except:
    #                             pass
                        
    #                     print(f"[REDIS] Connecting to Redis (attempt {attempt + 1}/{max_reconnect_attempts})...")
    #                     pubsub = self.redis_client.pubsub()
    #                     pubsub.subscribe('tracking:results')
    #                     self.redis_client.ping()  # Test connection
    #                     connected = True
    #                     print("[REDIS] ✅ Connected and subscribed to tracking:results")
    #                     break
                        
    #                 except (redis.ConnectionError, ConnectionResetError, OSError) as e:
    #                     attempt += 1
    #                     if attempt < max_reconnect_attempts:
    #                         print(f"[REDIS] ❌ Connection failed: {e}")
    #                         print(f"[REDIS] Retrying in {reconnect_delay}s...")
    #                         time.sleep(reconnect_delay)
    #                     else:
    #                         print(f"[REDIS] ❌ Max reconnection attempts reached")
    #                         raise
                
    #             if not connected or pubsub is None:
    #                 print("[REDIS] ❌ Failed to connect to Redis")
    #                 break
                
    #             # Main message processing loop
    #             try:
    #                 for message in pubsub.listen():
    #                     if not self.running:
    #                         break
                        
    #                     if message['type'] == 'message':
    #                         try:
    #                             tracking_data = json.loads(message['data'])
    #                             self.process_tracking_result(tracking_data)
    #                         except json.JSONDecodeError as e:
    #                             print(f"[EXERCISE-SERVICE] JSON decode error: {e}")
    #                         except Exception as e:
    #                             print(f"[EXERCISE-SERVICE] Message processing error: {e}")
    #                             import traceback
    #                             traceback.print_exc()
                
    #             except (redis.ConnectionError, ConnectionResetError, OSError) as e:
    #                 print(f"\n[REDIS] ⚠️  Connection lost: {e}")
    #                 print("[REDIS] Will attempt to reconnect...")
    #                 time.sleep(reconnect_delay)
    #                 # Loop will retry connection
                    
    #     except KeyboardInterrupt:
    #         print("\n[EXERCISE-SERVICE] Stopping (Ctrl+C detected)...")
    #     except Exception as e:
    #         print(f"\n[EXERCISE-SERVICE] ❌ Fatal error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #     finally:
    #         # Cleanup
    #         if 'pubsub' in locals() and pubsub is not None:
    #             try:
    #                 pubsub.close()
    #             except:
    #                 pass
    #         self.shutdown()
    
    def run(self):
        """Start the service using list-based queue consumption (reliable delivery)."""
        print("[EXERCISE-SERVICE] Starting...")
        self.running = True

        db_thread = threading.Thread(target=self._update_database, daemon=True)
        db_thread.start()

        print("[EXERCISE-SERVICE] ✅ Ready - Listening to Redis list: tracking:results")

        try:
            while self.running and not self.shutdown_flag:
                result = self.redis_client.brpop('tracking:results', timeout=5)
                if not result:
                    continue  # Timeout, no message

                _, message_data = result
                try:
                    tracking_data = json.loads(message_data)
                    self.process_tracking_result(tracking_data)
                except json.JSONDecodeError as e:
                    print(f"[EXERCISE-SERVICE] JSON decode error: {e}")
                except Exception as e:
                    print(f"[EXERCISE-SERVICE] Error processing: {e}")
                    import traceback
                    traceback.print_exc()

        except KeyboardInterrupt:
            print("\n[EXERCISE-SERVICE] Stopping (Ctrl+C detected)...")
        except Exception as e:
            print(f"\n[EXERCISE-SERVICE] ❌ Fatal error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.shutdown()

    def shutdown(self):
        """Shutdown the service gracefully"""
        self.running = False
        self.shutdown_flag = True
        
        # Finalize any incomplete exercise sets
        self.exercise_tracker.finalize_incomplete_sets()
        
        if self.database_manager:
            self.database_manager.force_update_all_metrics()
            self.database_manager.stop()
        
        if self.db_core:
            self.db_core.close_all_connections()
        
        print("[EXERCISE-SERVICE] ✅ Stopped")


def main():
    """Main entry point"""
    import argparse
    parser = argparse.ArgumentParser(description='Exercise Classification Service')
    parser.add_argument('--redis-host', default='localhost')
    parser.add_argument('--redis-port', type=int, default=6379)
    args = parser.parse_args()
    
    service = ExerciseClassificationService(args.redis_host, args.redis_port)
    service.run()


if __name__ == "__main__":
    main()