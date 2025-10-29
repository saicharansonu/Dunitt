"""
Database Update Manager - 2-Table Schema
Matches the new dunitt gym database structure
"""
import threading
import time
import queue
from datetime import datetime, date
from collections import defaultdict
from database_manager import DatabaseManager
from config import Config

class DatabaseUpdateManager:
    """Manages database updates for 2-table schema"""
    
    def __init__(self, db_manager, update_interval=30):
        self.db_manager = db_manager
        self.update_interval = update_interval
        self.update_queue = queue.Queue()
        self.is_running = False
        self.update_thread = None
        
        print("[DB-MANAGER] Database Update Manager initialized (2-table schema)")
    
    def start(self):
        """Start the database update service"""
        if not self.db_manager.test_connection():
            print("[DB-MANAGER] ❌ Cannot start - connection failed")
            return False
        
        self.is_running = True
        self.update_thread = threading.Thread(target=self._update_worker, daemon=True)
        self.update_thread.start()
        
        print("[DB-MANAGER] 🚀 Started")
        return True
    
    def stop(self):
        """Stop the database update service"""
        print("[DB-MANAGER] Stopping...")
        self.is_running = False
        
        if self.update_thread and self.update_thread.is_alive():
            self.update_thread.join(timeout=5)
        
        # Process remaining items
        remaining = self.update_queue.qsize()
        if remaining > 0:
            print(f"[DB-MANAGER] Processing {remaining} remaining updates...")
            while not self.update_queue.empty():
                try:
                    update_data = self.update_queue.get_nowait()
                    self._process_update(update_data)
                except queue.Empty:
                    break
        
        print("[DB-MANAGER] Stopped")
    
    # ========================================================================
    # QUEUE METHODS
    # ========================================================================
    
    def queue_user_update(self, global_id, **kwargs):
        """Queue user information update"""
        if not self.is_running:
            return
        
        self.update_queue.put({
            'type': 'user',
            'global_id': global_id,
            'data': kwargs,
            'timestamp': datetime.now()
        })
    
    def queue_ml_arm_exercise_update(self, global_id, camera_id, ml_metrics):
        """Queue ML arm exercise update"""
        if not self.is_running:
            return
        
        self.update_queue.put({
            'type': 'ml_arm_exercise',
            'global_id': global_id,
            'camera_id': camera_id,
            'metrics': ml_metrics,
            'timestamp': datetime.now()
        })
    
    def queue_step_update(self, global_id, camera_id, step_data):
        """Queue step update"""
        if not self.is_running:
            return
        
        self.update_queue.put({
            'type': 'step',
            'global_id': global_id,
            'camera_id': camera_id,
            'steps': step_data.get('steps', 0),
            'calories': step_data.get('calories', 0),
            'timestamp': datetime.now()
        })
    
    # ========================================================================
    # WORKER
    # ========================================================================
    
    def _update_worker(self):
        """Background worker"""
        print("[DB-WORKER] Started")
        
        while self.is_running:
            try:
                try:
                    update_data = self.update_queue.get(timeout=1)
                except queue.Empty:
                    continue
                
                self._process_update(update_data)
                self.update_queue.task_done()
                
            except Exception as e:
                print(f"[DB-WORKER] Error: {e}")
                time.sleep(1)
        
        print("[DB-WORKER] Stopped")
    
    def _process_update(self, data):
        """Process update"""
        try:
            update_type = data.get('type')
            
            if update_type == 'user':
                self._process_user_update(data)
            elif update_type == 'ml_arm_exercise':
                self._process_ml_arm_exercise_update(data)
            elif update_type == 'step':
                self._process_step_update(data)
            else:
                print(f"[DB-WORKER] Unknown type: {update_type}")
                
        except Exception as e:
            print(f"[DB-WORKER] Process error: {e}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # PROCESSORS
    # ========================================================================
    
    def _process_user_update(self, data):
        """Process user update"""
        try:
            global_id = data['global_id']
            user_data = data['data']
            
            query = """
                INSERT INTO users (global_id, first_name, last_name, email, phone, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (global_id) DO UPDATE SET
                    first_name = COALESCE(EXCLUDED.first_name, users.first_name),
                    last_name = COALESCE(EXCLUDED.last_name, users.last_name),
                    email = COALESCE(EXCLUDED.email, users.email),
                    phone = COALESCE(EXCLUDED.phone, users.phone),
                    updated_at = EXCLUDED.updated_at
            """
            
            with self.db_manager.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (
                        global_id,
                        user_data.get('first_name'),
                        user_data.get('last_name'),
                        user_data.get('email'),
                        user_data.get('phone'),
                        datetime.now()
                    ))
                    conn.commit()
            
        except Exception as e:
            print(f"[DB-USER] Error: {e}")
    
    def _process_step_update(self, data):
        """Process step update - updates total_steps in daily_exercise_tracking"""
        try:
            global_id = data['global_id']
            camera_id = data['camera_id']
            steps = data['steps']
            calories = data['calories']
            today = date.today()
            
            query = """
                INSERT INTO daily_exercise_tracking 
                    (global_id, camera_id, exercise_date, total_steps, step_calories, 
                     total_calories, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (global_id, camera_id, exercise_date) DO UPDATE SET
                    total_steps = EXCLUDED.total_steps,
                    step_calories = EXCLUDED.step_calories,
                    total_calories = daily_exercise_tracking.total_calories 
                                   - COALESCE(daily_exercise_tracking.step_calories, 0) 
                                   + EXCLUDED.step_calories,
                    updated_at = EXCLUDED.updated_at
            """
            
            with self.db_manager.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (
                        global_id, camera_id, today, steps, calories, calories, datetime.now()
                    ))
                    conn.commit()
            
        except Exception as e:
            print(f"[DB-STEP] Error: {e}")
    
    def _process_ml_arm_exercise_update(self, data):
        """
        Process ML arm exercise update
        Updates specific muscle group columns in daily_exercise_tracking
        """
        try:
            global_id = data['global_id']
            camera_id = data['camera_id']
            metrics = data['metrics']
            today = date.today()
            
            # Get rep counts per muscle group from ML metrics
            biceps_reps = metrics.get('bicep_curls_reps', 0)
            triceps_reps = metrics.get('triceps_pushdown_reps', 0)
            shoulders_reps = metrics.get('shoulder_press_reps', 0) + metrics.get('face_pulls_reps', 0)
            chest_reps = metrics.get('chest_press_reps', 0)
            back_reps = metrics.get('lat_pulldown_reps', 0) + metrics.get('rowing_reps', 0)
            
            # Calculate arm calories
            arm_calories = metrics.get('calories_burned', 0)
            
            # Calculate total exercise reps for this person
            total_exercise_reps = (biceps_reps + triceps_reps + shoulders_reps + 
                                 chest_reps + back_reps)
            
            query = """
                INSERT INTO daily_exercise_tracking 
                    (global_id, camera_id, exercise_date,
                     biceps_reps, triceps_reps, shoulders_reps, chest_reps, back_reps,
                     arm_calories, total_exercise_reps, total_calories, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (global_id, camera_id, exercise_date) DO UPDATE SET
                    biceps_reps = EXCLUDED.biceps_reps,
                    triceps_reps = EXCLUDED.triceps_reps,
                    shoulders_reps = EXCLUDED.shoulders_reps,
                    chest_reps = EXCLUDED.chest_reps,
                    back_reps = EXCLUDED.back_reps,
                    arm_calories = EXCLUDED.arm_calories,
                    total_exercise_reps = COALESCE(daily_exercise_tracking.quadriceps_reps, 0)
                                        + COALESCE(daily_exercise_tracking.hip_flexors_reps, 0)
                                        + COALESCE(daily_exercise_tracking.calves_reps, 0)
                                        + COALESCE(daily_exercise_tracking.adductors_reps, 0)
                                        + COALESCE(daily_exercise_tracking.pushup_chest_reps, 0)
                                        + EXCLUDED.biceps_reps
                                        + EXCLUDED.triceps_reps
                                        + EXCLUDED.shoulders_reps
                                        + EXCLUDED.chest_reps
                                        + EXCLUDED.back_reps,
                    total_calories = COALESCE(daily_exercise_tracking.step_calories, 0)
                                   + COALESCE(daily_exercise_tracking.leg_calories, 0)
                                   + COALESCE(daily_exercise_tracking.pushup_calories, 0)
                                   + EXCLUDED.arm_calories,
                    updated_at = EXCLUDED.updated_at
            """
            
            with self.db_manager.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (
                        global_id, camera_id, today,
                        biceps_reps, triceps_reps, shoulders_reps, chest_reps, back_reps,
                        arm_calories, total_exercise_reps, arm_calories, datetime.now()
                    ))
                    conn.commit()
            
            # print(f"[DB-ML-ARM] ✅ {camera_id} ID {global_id}: "
            #       f"Biceps:{biceps_reps} Triceps:{triceps_reps} Shoulders:{shoulders_reps} "
            #       f"Chest:{chest_reps} Back:{back_reps} ({arm_calories:.1f}cal)")
            
        except Exception as e:
            print(f"[DB-ML-ARM] Error: {e}")
            import traceback
            traceback.print_exc()
    
    def force_update_all_metrics(self):
        """Force immediate update"""
        print("[DB-FORCE] Processing pending updates...")
        
        remaining = self.update_queue.qsize()
        processed = 0
        
        while not self.update_queue.empty():
            try:
                update_data = self.update_queue.get_nowait()
                self._process_update(update_data)
                processed += 1
            except queue.Empty:
                break
        
        print(f"[DB-FORCE] ✅ Processed {processed} updates")