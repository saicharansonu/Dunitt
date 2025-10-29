"""
Exercise Classification Service - FINAL VERSION
ML tracking enabled with proper JSON serialization for Enums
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
    """Standalone exercise classification service with ML tracking"""
    
    def __init__(self, redis_host='localhost', redis_port=6379):
        print("=" * 80)
        print("EXERCISE CLASSIFICATION SERVICE - ML ENABLED")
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
        self.exercise_tracker = EnhancedExerciseTracker(self.face_recognition_manager)
        
        if Config.USE_ML_ARM_TRACKING:
            print("[EXERCISE-SERVICE] ✅ ML arm tracking enabled")
        else:
            print("[EXERCISE-SERVICE] Rule-based arm tracking")
        
        self.running = False
        self.shutdown_flag = False
        self.frames_processed = 0
        self.exercises_detected = 0
        self.last_metrics_time = time.time()
        self.metrics_interval = 60
        self.person_stats = defaultdict(lambda: {'frames_processed': 0, 'exercises_detected': 0, 'last_seen': time.time()})
        
        print("=" * 80)
        print("✅ Service initialized successfully")
        print("=" * 80)
    
    def _create_face_adapter(self):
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
        try:
            camera_id = tracking_data['camera_id']
            timestamp = tracking_data['timestamp']
            frame_counter = tracking_data.get('frame_counter', 0)
            frame_width = tracking_data.get('frame_width', 1920)
            frame_height = tracking_data.get('frame_height', 1080)
            tracks = tracking_data['tracks']
            
            if not tracks:
                return
            
            exercise_results = []
            
            for track in tracks:
                global_id = track['global_id']
                keypoints = np.array(track['keypoints'])
                bbox = track['bbox']
                person_key = f"{global_id}_{camera_id}"
                
                self.person_stats[global_id]['frames_processed'] += 1
                self.person_stats[global_id]['last_seen'] = time.time()
                
                try:
                    # Step counting
                    step_result = self.exercise_tracker.update_step_counter(person_key, keypoints)
                    self.exercise_tracker.update_step_metrics(global_id, camera_id, step_result)
                    
                    # Arm exercise tracking
                    if Config.USE_ML_ARM_TRACKING:
                        arm_result = self.exercise_tracker.ml_arm_tracker.update_arm_exercise(
                            global_id, camera_id, keypoints, frame_counter, frame_width, frame_height
                        )
                    else:
                        arm_result = self.exercise_tracker.update_arm_tracking(
                            global_id, camera_id, keypoints, bbox, frame_counter
                        )
                    
                    # Leg/pushup tracking
                    leg_pushup_result = self.exercise_tracker.update_leg_pushup_tracker(person_key, keypoints)
                    leg_pushup_metrics = self.exercise_tracker.update_leg_pushup_metrics(global_id, camera_id, leg_pushup_result)
                    
                    # Combined metrics
                    combined_metrics = self.exercise_tracker.get_combined_exercise_metrics(global_id, camera_id)
                    
                    if combined_metrics.get('total_exercise_reps', 0) > 0 or step_result.get('steps', 0) > 0:
                        self.exercises_detected += 1
                        self.person_stats[global_id]['exercises_detected'] += 1
                    
                    # Sanitize all results for JSON
                    exercise_result = {
                        'global_id': global_id,
                        'camera_id': camera_id,
                        'timestamp': timestamp,
                        'step_result': self._sanitize_for_json(step_result),
                        'arm_metrics': self._sanitize_for_json(self._get_arm_metrics(global_id, camera_id)),
                        'leg_pushup_metrics': self._sanitize_for_json(leg_pushup_metrics),
                        'combined_metrics': self._sanitize_for_json(combined_metrics)
                    }
                    
                    exercise_results.append(exercise_result)
                    
                except Exception as e:
                    print(f"[EXERCISE-SERVICE] Error for {person_key}: {e}")
            
            self.frames_processed += 1
            
            if exercise_results:
                self._publish_exercise_results(exercise_results)
            
            current_time = time.time()
            if current_time - self.last_metrics_time >= self.metrics_interval:
                self._print_metrics()
                self.last_metrics_time = current_time
                
        except Exception as e:
            print(f"[EXERCISE-SERVICE] Error processing: {e}")
    
    def _get_arm_metrics(self, global_id, camera_id):
        if Config.USE_ML_ARM_TRACKING:
            return self.exercise_tracker.ml_arm_tracker.arm_metrics.get(global_id, {}).get(camera_id, {})
        else:
            return self.exercise_tracker.arm_metrics.get(global_id, {}).get(camera_id, {})
    
    def _publish_exercise_results(self, exercise_results):
        try:
            message = json.dumps({
                'timestamp': datetime.now().isoformat(),
                'results': exercise_results
            }, cls=EnhancedJSONEncoder)
            
            self.redis_client.publish('exercise:results', message)
            
        except Exception as e:
            print(f"[EXERCISE-SERVICE] Publish error: {e}")
    
    def _update_database(self):
        print("[DB-WORKER] Database worker started")
        update_interval = getattr(Config, 'DB_UPDATE_INTERVAL', 30)
        
        while not self.shutdown_flag:
            try:
                step_metrics = self.exercise_tracker.get_step_metrics()
                leg_pushup_metrics = self.exercise_tracker.get_leg_pushup_metrics()
                global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
                
                arm_metrics = (self.exercise_tracker.ml_arm_tracker.get_arm_metrics() 
                              if Config.USE_ML_ARM_TRACKING 
                              else self.exercise_tracker.get_arm_metrics())
                
                all_global_ids = set(list(step_metrics.keys()) + list(arm_metrics.keys()) + list(leg_pushup_metrics.keys()))
                
                for global_id in all_global_ids:
                    username = global_id_to_username.get(global_id)
                    if username:
                        self.database_manager.queue_user_update(global_id, username=username)
                    
                    cameras = (set(step_metrics.get(global_id, {}).keys()) | 
                              set(arm_metrics.get(global_id, {}).keys()) | 
                              set(leg_pushup_metrics.get(global_id, {}).keys()))
                    
                    for camera_id in cameras:
                        step_data = step_metrics.get(global_id, {}).get(camera_id, {"steps": 0, "reps": 0})
                        self.database_manager.queue_step_update(global_id, camera_id, step_data)
                        
                        arm_data = arm_metrics.get(global_id, {}).get(camera_id, {})
                        if arm_data:
                            if Config.USE_ML_ARM_TRACKING:
                                self.database_manager.queue_ml_arm_exercise_update(global_id, camera_id, arm_data)
                            elif arm_data.get('total_exercise_reps', 0) > 0:
                                self.database_manager.queue_exercise_update(global_id, camera_id, arm_data)
                        
                        leg_pushup_data = leg_pushup_metrics.get(global_id, {}).get(camera_id, {})
                        if leg_pushup_data:
                            if leg_pushup_data.get('total_leg_reps', 0) > 0:
                                self.database_manager.queue_exercise_update(global_id, camera_id, {
                                    'muscle_group': leg_pushup_data.get('leg_muscle_group', 'quadriceps'),
                                    'total_exercise_reps': leg_pushup_data.get('total_leg_reps', 0),
                                    'calories_burned': leg_pushup_data.get('total_leg_calories', 0)
                                })
                            
                            if leg_pushup_data.get('total_pushup_reps', 0) > 0:
                                self.database_manager.queue_exercise_update(global_id, camera_id, {
                                    'muscle_group': leg_pushup_data.get('pushup_muscle_group', 'chest'),
                                    'total_exercise_reps': leg_pushup_data.get('total_pushup_reps', 0),
                                    'calories_burned': leg_pushup_data.get('total_pushup_calories', 0)
                                })
                
                time.sleep(update_interval)
                
            except Exception as e:
                print(f"[DB-WORKER] Error: {e}")
                time.sleep(10)
    
    def _print_metrics(self):
        print("\n" + "=" * 80)
        print(f"[METRICS] Last {self.metrics_interval}s")
        print("=" * 80)
        
        elapsed = time.time() - self.last_metrics_time
        fps = self.frames_processed / elapsed if elapsed > 0 else 0
        
        print(f"  Frames: {self.frames_processed} | FPS: {fps:.2f}")
        print(f"  Exercises: {self.exercises_detected} | Persons: {len(self.person_stats)}")
        
        for global_id, stats in sorted(self.person_stats.items()):
            time_since = time.time() - stats['last_seen']
            if time_since < 60:
                print(f"    {self.face_recognition_manager.get_display_name(global_id)}: "
                      f"{stats['frames_processed']}f, {stats['exercises_detected']}ex, {time_since:.1f}s")
        
        print("=" * 80 + "\n")
        self.frames_processed = 0
        self.exercises_detected = 0
    
    def run(self):
        print("[EXERCISE-SERVICE] Starting...")
        self.running = True
        
        db_thread = threading.Thread(target=self._update_database, daemon=True)
        db_thread.start()
        
        pubsub = self.redis_client.pubsub()
        pubsub.subscribe('tracking:results')
        
        print("[EXERCISE-SERVICE] ✅ Ready - Press Ctrl+C to stop")
        
        try:
            for message in pubsub.listen():
                if not self.running:
                    break
                
                if message['type'] == 'message':
                    try:
                        tracking_data = json.loads(message['data'])
                        self.process_tracking_result(tracking_data)
                    except Exception as e:
                        print(f"[EXERCISE-SERVICE] Message error: {e}")
                        
        except KeyboardInterrupt:
            print("\n[EXERCISE-SERVICE] Stopping...")
        finally:
            self.shutdown()
    
    def shutdown(self):
        self.running = False
        self.shutdown_flag = True
        self.exercise_tracker.finalize_incomplete_sets()
        
        if self.database_manager:
            self.database_manager.force_update_all_metrics()
            self.database_manager.stop()
        
        if self.db_core:
            self.db_core.close_all_connections()
        
        print("[EXERCISE-SERVICE] ✅ Stopped")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Exercise Classification Service')
    parser.add_argument('--redis-host', default='localhost')
    parser.add_argument('--redis-port', type=int, default=6379)
    args = parser.parse_args()
    
    service = ExerciseClassificationService(args.redis_host, args.redis_port)
    service.run()


if __name__ == "__main__":
    main()