"""
Enhanced Main system with face encoding persistence fixes
Ensures new face onboarding encodings are properly saved to encrypted cache
"""

import os
import json
import threading
import time
import cv2

from collections import defaultdict
from datetime import datetime, date
from pathlib import Path
from performance_monitor import init_performance_monitor
# Import all modules
from config import Config
from frame_buffer_manager import RTSPContinuousCaptureManager
from model_manager import ModelManager
from reid_tracker import EnhancedReIDTracker
from face_recognition_compatibility_adapter import FaceRecognitionCompatibilityAdapter
from exercise_tracker import EnhancedExerciseTracker
from utils import Utils
from concurrent.futures import ThreadPoolExecutor
from camera_processor import EnhancedCameraProcessor
from results_manager import EnhancedResultsManager
from video_manager import VideoManager

from database_manager import DatabaseManager  
from database_update import DatabaseUpdateManager

# Import Redis and Celery (safe imports)
try:
    from redis_manager import RedisManager
    REDIS_AVAILABLE = True
except ImportError:
    print("[IMPORT] Redis manager not available")
    REDIS_AVAILABLE = False
    RedisManager = None

try:
    from celery_tasks import send_welcome_message, send_face_onboarding_message, send_daily_metrics_summary, send_shutdown_summary_batch
    CELERY_AVAILABLE = True
    print("[IMPORT] Celery workers available")
    # Test Celery connection
    try:
        from celery_tasks import celery_app
        inspect = celery_app.control.inspect()
        stats = inspect.stats()
        if stats:
            print(f"[CELERY] Active workers: {len(stats)}")
        else:
            print("[CELERY] No active workers found - tasks will be queued")
    except Exception as e:
        print(f"[CELERY] Connection check failed: {e}")

except ImportError as e:
    print(f"[IMPORT] Celery workers not available: {e}")
    CELERY_AVAILABLE = False
    def send_welcome_message(*args, **kwargs): pass
    def send_face_onboarding_message(*args, **kwargs): pass
    def send_daily_metrics_summary(*args, **kwargs): pass
    def send_shutdown_summary_batch(*args, **kwargs): pass

# Import Prometheus metrics
try:
    from prometheus_metrics import create_metrics_collector, ExerciseTrackingMetrics
    PROMETHEUS_AVAILABLE = True
    print("[IMPORT] Prometheus metrics available")
except ImportError:
    print("[IMPORT] Prometheus metrics not available")
    PROMETHEUS_AVAILABLE = False
    ExerciseTrackingMetrics = None

class MultiCameraExerciseTrackerWithMetrics:
    """Enhanced system with face encoding persistence fixes"""
    
    def __init__(self):
        print("=" * 80)
        print("ENHANCED EXERCISE TRACKER WITH FACE PERSISTENCE FIXES")
        print("=" * 80)
        
        print(f"[DEBUG-INIT] CELERY_AVAILABLE: {CELERY_AVAILABLE}")
        print(f"[DEBUG-INIT] REDIS_AVAILABLE: {REDIS_AVAILABLE}")
        print(f"[DEBUG-INIT] PROMETHEUS_AVAILABLE: {PROMETHEUS_AVAILABLE}")

        # Create directories and print config
        Config.create_directories()
        Config.print_config()

        self.db_core = DatabaseManager()
        self.database_manager = DatabaseUpdateManager(self.db_core)
        self.database_manager.start()
        
        self.perf_monitor = init_performance_monitor()
        print("Performance monitoring enabled (press 'p' for report)")              
        
        # Initialize Redis Manager
        self.redis_manager = None
        if REDIS_AVAILABLE and getattr(Config, 'REDIS_ENABLE_CACHING', False):
            try:
                print("[SYSTEM] Initializing Redis Manager...")
                self.redis_manager = RedisManager()
                if self.redis_manager.test_connection():
                    print("Redis connection established")
                else:
                    print("Redis connection failed - continuing without Redis caching")
                    self.redis_manager = None
            except Exception as e:
                print(f"Redis initialization failed: {e} - continuing without Redis")
                self.redis_manager = None
        
        # Initialize Prometheus metrics
        self.metrics = None
        if PROMETHEUS_AVAILABLE:
            try:
                print("[SYSTEM] Initializing Prometheus metrics...")
                self.metrics = create_metrics_collector(
                    redis_manager=self.redis_manager, 
                    port=getattr(Config, 'PROMETHEUS_PORT', 8000)
                )
                if self.metrics:
                    print("Prometheus metrics server started")
                    print(f"Metrics available at: http://localhost:{getattr(Config, 'PROMETHEUS_PORT', 8000)}/metrics")
                else:
                    print("Prometheus metrics initialization failed")
            except Exception as e:
                print(f"Prometheus initialization failed: {e}")
                self.metrics = None
                self.rtsp_cameras = {}
        
        self.file_cameras = {}
        self.rtsp_cameras = {}

        # for cam_id, path in Config.VIDEO_PATHS.items():
        #     if path.startswith('rtsp://'):
        #         self.rtsp_cameras[cam_id] = path
        #     else:
        #         self.file_cameras[cam_id] = path
        
        # # Initialize RTSP continuous capture
        # if self.rtsp_cameras:
        #     print(f"[SYSTEM] Initializing RTSP capture for {len(self.rtsp_cameras)} cameras...")
            
        #     self.rtsp_manager = RTSPContinuousCaptureManager(
        #         rtsp_configs=self.rtsp_cameras,
        #         buffer_size=30,  # 1 second buffer at 30 FPS
        #         enable_disk_backup=Config.ENABLE_FRAME_BACKUP,  # Optional
        #         disk_path="./rtsp_frame_buffer"
        #     )
            
        #     self.rtsp_manager.start()
        #     print(f"[SYSTEM] RTSP capture started with 30-second warmup period")
        # else:
        #     self.rtsp_manager = None

        # Validate database configuration
        if Config.DB_ENABLE_UPDATES and not Config.validate_database_config():
            print("Database configuration invalid. Disabling database updates.")
            Config.DB_ENABLE_UPDATES = False
        
        # Initialize core components
        print("[SYSTEM] Initializing core system components...")
        self.utils = Utils()
        
        # Initialize models with metrics
        start_time = time.time()
        self.model_manager = ModelManager()
        if self.metrics:
            self.metrics.record_database_operation("model_init", True, time.time() - start_time)
        
        # Modified for disk-based frame reading (RTSP service writes to disk)
        self.video_manager = VideoManager(frames_base_dir="frames")
        print("[SYSTEM] Video manager initialized with disk-based frame reading")
                
        # Initialize ENHANCED tracking with integrated face recognition
        print("[DEBUG-INIT] Creating EnhancedReIDTracker...")
        self.reid_tracker = EnhancedReIDTracker(self.model_manager, self.utils)
        print(f"[DEBUG-INIT] ReID tracker created, has known_face_names: {hasattr(self.reid_tracker, 'known_face_names')}")
        
        # Create compatibility adapter for existing system components
        self.face_recognition_manager = FaceRecognitionCompatibilityAdapter(self.reid_tracker)
        
        self.exercise_tracker = EnhancedExerciseTracker(self.face_recognition_manager)
        # Modified for Redis publishing - NO exercise_tracker parameter
        self.camera_processor = EnhancedCameraProcessor(
            model_manager=self.model_manager,
            reid_tracker=self.reid_tracker,
            utils=self.utils,
            face_recognition_manager=self.face_recognition_manager,
            redis_host='localhost',
            redis_port=6379
        )
        print("[SYSTEM] Camera processor initialized with Redis publishing")
        self.results_manager = EnhancedResultsManager(self.exercise_tracker, self.face_recognition_manager)        
        
        # # Initialize database manager
        # self.database_manager = None
        # if Config.DB_ENABLE_UPDATES:
        #     print("[SYSTEM] Initializing database manager...")
        #     self.database_manager = DatabaseUpdateManager(
        #         Config.DATABASE_CONFIG, 
        #         Config.DB_UPDATE_INTERVAL
        #     )
        #     self.database_manager.set_components(self.face_recognition_manager, self.exercise_tracker)
            
        #     if self.database_manager.start():
        #         print("Database integration enabled")
        #         if self.metrics:
        #             self.metrics.update_database_status(True)
                
        #         if Config.DB_CLEANUP_OLD_DATA:
        #             self.database_manager.cleanup_old_data(Config.DB_CLEANUP_DAYS)
        #     else:
        #         print("Database integration failed - continuing without database")
        #         self.database_manager = None
        #         Config.DB_ENABLE_UPDATES = False
        #         if self.metrics:
        #             self.metrics.update_database_status(False)
        # else:
        #     print("Database integration disabled")
        #     if self.metrics:
        #         self.metrics.update_database_status(False)
        
        # Load entry lines
        with open(Config.ENTRY_LINES_FILE) as f:
            self.entry_lines = json.load(f)
        
        # System state
        self.global_frame_counter = 0
        self.system_active = True
        self.shutdown_flag = False
        self.processed_face_onboardings = set()
        
        # Face encoding processing state - ENHANCED WITH PERSISTENCE
        self.individual_face_encodings = {}  # person_name -> encodings
        self.face_processing_queue = []  # Queue of new faces to process
        self.face_processing_lock = threading.Lock()
        
        # Performance tracking for metrics
        self.last_fps_update = time.time()
        self.frame_times = defaultdict(list)
        
        print("[SYSTEM] All components initialized successfully!")
        
        # APPLY FACE ENCODING PERSISTENCE FIXES
        print("[PERSISTENCE-FIX] Applying face encoding persistence fixes...")
        self.integrate_persistence_fixes()
        
        # Update initial metrics
        if self.metrics:
            # Face recognition metrics
            face_count = len(getattr(self.reid_tracker, 'known_face_names', []))
            self.metrics.update_face_recognition_stats(face_count, 0)
            
            # System status
            self.metrics.update_active_sessions(0)
        
        # Face database check with detailed debugging
        print(f"[DEBUG-FACE] Checking face database...")
        if hasattr(self.reid_tracker, 'known_face_names'):
            face_names = getattr(self.reid_tracker, 'known_face_names', [])
            print(f"[DEBUG-FACE] known_face_names type: {type(face_names)}")
            print(f"[DEBUG-FACE] known_face_names count: {len(face_names)}")
            print(f"[DEBUG-FACE] known_face_names content: {list(set(face_names))}")
            
            if len(face_names) == 0:
                print("[DEBUG-FACE] WARNING: No faces found in face database!")
            else:
                unique_faces = list(set(face_names))
                print(f"[DEBUG-FACE] Face recognition enabled with {len(face_names)} encodings for {len(unique_faces)} people")
                
                # Initialize individual encodings from existing cache
                self._initialize_individual_encodings()
        else:
            print("[DEBUG-FACE] ERROR: reid_tracker has no known_face_names attribute")
        
        print(f"[DEBUG-INIT] reid_tracker has known_face_names: {hasattr(self.reid_tracker, 'known_face_names')}")
        print(f"[DEBUG-INIT] shutdown_flag initial state: {self.shutdown_flag}")
        
        # Status summary
        print(f"[SYSTEM] Person detection: ENABLED")
        print(f"[SYSTEM] Face recognition: ENABLED") 
        print(f"[SYSTEM] Face persistence: {'ENABLED' if self._verify_persistent_storage_available() else 'FALLBACK MODE'}")
        print(f"[SYSTEM] Redis caching: {'ENABLED' if self.redis_manager else 'DISABLED'}")
        print(f"[SYSTEM] Celery workers: {'ENABLED' if CELERY_AVAILABLE else 'DISABLED'}")
        print(f"[SYSTEM] Prometheus metrics: {'ENABLED' if self.metrics else 'DISABLED'}")

    # ============================================================================
    # FACE ENCODING PERSISTENCE FIXES
    # ============================================================================

    def integrate_persistence_fixes(self):
        """Apply face encoding persistence fixes to the system"""
        print("[PERSISTENCE-INTEGRATION] Applying face encoding persistence fixes...")
        
        # Verify persistent storage is ready
        if hasattr(self.reid_tracker, 'persistent_face_manager'):
            if self.reid_tracker.persistent_face_manager:
                print("[PERSISTENCE-INTEGRATION] Persistent face manager detected - applying fixes")
                
                # Ensure working memory is synchronized with persistent cache
                self._update_main_face_cache_from_persistent_storage()
                
                # Verify system is ready
                storage_ready = self._verify_persistent_storage_available()
                print(f"[PERSISTENCE-INTEGRATION] Persistent storage ready: {storage_ready}")
                
            else:
                print("[PERSISTENCE-INTEGRATION] Persistent face manager is None - fixes will use fallback mode")
        else:
            print("[PERSISTENCE-INTEGRATION] No persistent face manager attribute - fixes will use fallback mode")
        
        print("[PERSISTENCE-INTEGRATION] Face encoding persistence fixes integrated")

    def _verify_persistent_storage_available(self):
        """Verify that persistent storage is available and working"""
        try:
            if not (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                    self.reid_tracker.persistent_face_manager):
                return False
            
            # Test cache info retrieval
            cache_info = self.reid_tracker.persistent_face_manager.get_cache_info()
            status = cache_info.get('status', 'unknown')
            cache_dir = cache_info.get('cache_dir')
            
            # Test encoding retrieval
            encodings, names = self.reid_tracker.persistent_face_manager.get_encodings()
            
            # Check if cache directory exists and is writable
            if cache_dir and Path(cache_dir).exists():
                test_file = Path(cache_dir) / "write_test.tmp"
                try:
                    test_file.write_text("test")
                    test_file.unlink()
                    return True
                except Exception:
                    return False
            return False
                
        except Exception:
            return False

    def _process_and_save_new_face_encodings(self, person_name):
        """Process face encodings for a new person and save them to encrypted persistent cache"""
        try:
            print(f"[FACE-PERSIST] Processing and saving encodings for new person: {person_name}")
            
            # Check if person directory exists
            person_dir = Path(Config.DATABASE_PATH) / person_name
            if not person_dir.exists():
                print(f"[FACE-PERSIST] Directory not found: {person_dir}")
                return False
            
            # Find image files
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            image_files = [f for f in person_dir.iterdir() if f.suffix.lower() in image_extensions]
            
            if not image_files:
                print(f"[FACE-PERSIST] No image files found for {person_name}")
                return False
            
            print(f"[FACE-PERSIST] Processing {len(image_files)} images for {person_name}")
            
            # Generate encodings using face_recognition
            import face_recognition
            new_encodings = []
            successful_images = 0
            
            for image_path in image_files:
                try:
                    print(f"[FACE-PERSIST] Processing image: {image_path.name}")
                    image = face_recognition.load_image_file(str(image_path))
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if len(face_encodings) > 0:
                        if len(face_encodings) > 1:
                            print(f"[FACE-PERSIST] Multiple faces in {image_path.name}, using first one")
                        
                        encoding = face_encodings[0]
                        new_encodings.append(encoding)
                        successful_images += 1
                        print(f"[FACE-PERSIST] Successfully encoded {image_path.name}")
                    else:
                        print(f"[FACE-PERSIST] No face found in {image_path.name}")
                        
                except Exception as e:
                    print(f"[FACE-PERSIST] Error processing {image_path}: {e}")
                    continue
            
            if not new_encodings:
                print(f"[FACE-PERSIST] No valid encodings generated for {person_name}")
                return False
            
            print(f"[FACE-PERSIST] Generated {len(new_encodings)} encodings from {successful_images} images for {person_name}")
            
            # CRITICAL: Save to encrypted persistent cache using the existing manager
            success = self._save_to_persistent_encrypted_cache(person_name, new_encodings)
            
            if success:
                print(f"[FACE-PERSIST] Successfully saved {person_name} to encrypted persistent cache")
                
                # Update individual tracking for compatibility
                self.individual_face_encodings[person_name] = new_encodings
                
                # Update the main face cache in working memory
                self._update_main_face_cache_from_persistent_storage()
                
                return True
            else:
                print(f"[FACE-PERSIST] Failed to save {person_name} to persistent cache")
                return False
                
        except Exception as e:
            print(f"[FACE-PERSIST] Critical error processing {person_name}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _save_to_persistent_encrypted_cache(self, person_name, encodings):
        """Save encodings to the encrypted persistent cache using SecurePersistentFaceEncodingManager"""
        try:
            print(f"[PERSIST-SAVE] Saving {person_name} to encrypted persistent cache...")
            
            # Check if persistent face manager is available
            if not (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                    self.reid_tracker.persistent_face_manager):
                print(f"[PERSIST-SAVE] No persistent face manager available")
                return self._fallback_save_to_working_memory(person_name, encodings)
            
            persistent_manager = self.reid_tracker.persistent_face_manager
            
            # FIXED: Use incremental update instead of full refresh
            print(f"[PERSIST-SAVE] Attempting incremental update for {person_name}...")
            
            # Method 1: Try to add the person directly using add_new_person
            try:
                if hasattr(persistent_manager, 'add_new_person'):
                    # Get image paths for the new person
                    person_dir = Path(Config.DATABASE_PATH) / person_name
                    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
                    image_files = [str(f) for f in person_dir.iterdir() if f.suffix.lower() in image_extensions]
                    
                    if image_files:
                        print(f"[PERSIST-SAVE] Adding {person_name} with {len(image_files)} images...")
                        success = persistent_manager.add_new_person(person_name, image_files)
                        
                        if success:
                            print(f"[PERSIST-SAVE] SUCCESS: Added {person_name} incrementally")
                            # Update working memory from persistent cache
                            self._update_main_face_cache_from_persistent_storage()
                            return True
                        else:
                            print(f"[PERSIST-SAVE] add_new_person failed for {person_name}")
                    else:
                        print(f"[PERSIST-SAVE] No image files found for {person_name}")
                
            except Exception as e:
                print(f"[PERSIST-SAVE] Error in add_new_person: {e}")
            
            # Method 2: Manual incremental update
            try:
                print(f"[PERSIST-SAVE] Trying manual incremental update...")
                
                # Get current encodings from cache
                current_encodings, current_names = persistent_manager.get_encodings()
                
                # Check if person already exists
                if person_name in current_names:
                    print(f"[PERSIST-SAVE] Person {person_name} already exists in cache")
                    return True
                
                # Add new encodings to existing ones
                updated_encodings = list(current_encodings) if current_encodings else []
                updated_names = list(current_names) if current_names else []
                
                for encoding in encodings:
                    updated_encodings.append(encoding)
                    updated_names.append(person_name)
                
                # Update the persistent manager's in-memory data
                persistent_manager.known_face_encodings = updated_encodings
                persistent_manager.known_face_names = updated_names
                
                # Save to cache
                if hasattr(persistent_manager, '_save_encodings_to_cache'):
                    persistent_manager._save_encodings_to_cache()
                    print(f"[PERSIST-SAVE] SUCCESS: Saved {person_name} incrementally")
                    
                    # Update working memory
                    self._update_main_face_cache_from_persistent_storage()
                    return True
                
            except Exception as e:
                print(f"[PERSIST-SAVE] Error in manual incremental update: {e}")
            
            # Method 3: Fallback to working memory only
            print(f"[PERSIST-SAVE] Falling back to working memory save...")
            return self._fallback_save_to_working_memory(person_name, encodings)
            
        except Exception as e:
            print(f"[PERSIST-SAVE] Error saving to persistent cache: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_save_to_working_memory(person_name, encodings)


    # Replace the _refresh_persistent_cache_if_needed method in main_system.py


    def _direct_cache_file_save(self, person_name, encodings):
        """Direct approach to save to cache file if persistent manager methods don't work"""
        try:
            print(f"[DIRECT-SAVE] Attempting direct cache file save for {person_name}...")
            
            # Get the cache directory from the persistent manager
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                cache_info = self.reid_tracker.persistent_face_manager.get_cache_info()
                cache_dir = cache_info.get('cache_dir')
                
                if cache_dir and Path(cache_dir).exists():
                    print(f"[DIRECT-SAVE] Using cache directory: {cache_dir}")
                    
                    # Save individual person cache file
                    import pickle
                    person_cache_file = Path(cache_dir) / f"{person_name}_individual.pkl"
                    
                    cache_data = {
                        'person_name': person_name,
                        'encodings': encodings,
                        'created_at': datetime.now().isoformat(),
                        'encoding_count': len(encodings),
                        'source': 'direct_onboarding_save'
                    }
                    
                    with open(person_cache_file, 'wb') as f:
                        pickle.dump(cache_data, f)
                    
                    print(f"[DIRECT-SAVE] Saved individual cache file: {person_cache_file}")
                    
                    # Try to trigger a cache refresh
                    try:
                        self.reid_tracker.persistent_face_manager.refresh_encodings()
                        print(f"[DIRECT-SAVE] Triggered cache refresh after direct save")
                    except Exception as e:
                        print(f"[DIRECT-SAVE] Cache refresh after direct save failed: {e}")
                    
                    return True
                else:
                    print(f"[DIRECT-SAVE] Cache directory not available")
            
            return False
            
        except Exception as e:
            print(f"[DIRECT-SAVE] Error in direct cache file save: {e}")
            return False

    def _fallback_save_to_working_memory(self, person_name, encodings):
        """Fallback method if persistent cache is not available - save to working memory only"""
        try:
            print(f"[FALLBACK-SAVE] Using fallback save to working memory for {person_name}")
            
            # Update reid_tracker's working memory directly
            if not hasattr(self.reid_tracker, 'known_face_encodings'):
                self.reid_tracker.known_face_encodings = []
            if not hasattr(self.reid_tracker, 'known_face_names'):
                self.reid_tracker.known_face_names = []
            
            # Add new encodings
            for encoding in encodings:
                self.reid_tracker.known_face_encodings.append(encoding)
                self.reid_tracker.known_face_names.append(person_name)
            
            print(f"[FALLBACK-SAVE] Added {len(encodings)} encodings for {person_name} to working memory")
            
            # Update individual tracking
            self.individual_face_encodings[person_name] = encodings
            
            # Save to individual cache file as backup
            self._save_individual_encodings(person_name, encodings)
            
            return True
            
        except Exception as e:
            print(f"[FALLBACK-SAVE] Error in fallback save: {e}")
            return False

    def _update_main_face_cache_from_persistent_storage(self):
        """Update the main face recognition cache from persistent storage"""
        try:
            print("[CACHE-UPDATE] Updating main cache from persistent storage...")
            
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                # Get encodings from persistent cache
                encodings, names = self.reid_tracker.persistent_face_manager.get_encodings()
                
                if encodings and names:
                    # Update reid_tracker's working memory
                    self.reid_tracker.known_face_encodings = encodings
                    self.reid_tracker.known_face_names = names
                    
                    unique_people = list(set(names))
                    print(f"[CACHE-UPDATE] Updated main cache from persistent storage:")
                    print(f"[CACHE-UPDATE]   Total encodings: {len(encodings)}")
                    print(f"[CACHE-UPDATE]   Unique people: {len(unique_people)}")
                    print(f"[CACHE-UPDATE]   People: {unique_people}")
                    
                    # Update individual encodings tracking for compatibility
                    self.individual_face_encodings = {}
                    for encoding, name in zip(encodings, names):
                        if name not in self.individual_face_encodings:
                            self.individual_face_encodings[name] = []
                        self.individual_face_encodings[name].append(encoding)
                    
                    return True
                else:
                    print("[CACHE-UPDATE] No encodings retrieved from persistent storage")
                    return False
            else:
                print("[CACHE-UPDATE] No persistent face manager available")
                return False
                
        except Exception as e:
            print(f"[CACHE-UPDATE] Error updating cache from persistent storage: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _verify_encoding_persistence(self, person_name):
        """Verify that encodings have been properly saved and will persist across restarts"""
        try:
            print(f"[VERIFY-PERSIST] Verifying persistence for {person_name}...")
            
            # Check 1: Verify in reid_tracker working memory
            working_memory_ok = False
            if hasattr(self.reid_tracker, 'known_face_names'):
                current_names = getattr(self.reid_tracker, 'known_face_names', [])
                if person_name in current_names:
                    person_count = sum(1 for name in current_names if name == person_name)
                    print(f"[VERIFY-PERSIST] Found in working memory: {person_count} encodings")
                    working_memory_ok = True
                else:
                    print(f"[VERIFY-PERSIST] NOT found in working memory")
            
            # Check 2: Verify in persistent cache
            persistent_cache_ok = False
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                try:
                    # Get fresh data from cache
                    encodings, names = self.reid_tracker.persistent_face_manager.get_encodings()
                    if person_name in names:
                        cache_person_count = sum(1 for name in names if name == person_name)
                        print(f"[VERIFY-PERSIST] Found in persistent cache: {cache_person_count} encodings")
                        persistent_cache_ok = True
                    else:
                        print(f"[VERIFY-PERSIST] NOT found in persistent cache")
                        
                except Exception as e:
                    print(f"[VERIFY-PERSIST] Error checking persistent cache: {e}")
            
            # Check 3: Verify individual cache file exists
            individual_cache_ok = False
            try:
                cache_dir = Path(Config.ENCRYPTED_CACHE_PATH) / "individual"
                cache_file = cache_dir / f"{person_name}.pkl"
                if cache_file.exists():
                    print(f"[VERIFY-PERSIST] Individual cache file exists: {cache_file}")
                    individual_cache_ok = True
                else:
                    print(f"[VERIFY-PERSIST] Individual cache file missing: {cache_file}")
            except Exception as e:
                print(f"[VERIFY-PERSIST] Error checking individual cache: {e}")
            
            # Overall result
            overall_success = working_memory_ok and (persistent_cache_ok or individual_cache_ok)
            
            if overall_success:
                print(f"[VERIFY-PERSIST] OVERALL SUCCESS for {person_name}")
            else:
                print(f"[VERIFY-PERSIST] OVERALL FAILURE for {person_name}")
            
            return overall_success
                
        except Exception as e:
            print(f"[VERIFY-PERSIST] Error verifying persistence for {person_name}: {e}")
            return False

    def _refresh_persistent_cache_if_needed(self):
        """Periodically refresh the persistent cache to pick up any external changes"""
        try:
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                # Get current count
                current_encodings, current_names = self.reid_tracker.persistent_face_manager.get_encodings()
                current_people = set(current_names) if current_names else set()
                
                # Check for new directories
                faces_dir = Path(Config.DATABASE_PATH)
                if faces_dir.exists():
                    directory_people = set()
                    for person_dir in faces_dir.iterdir():
                        if person_dir.is_dir() and not person_dir.name.startswith('.'):
                            image_files = [f for f in person_dir.iterdir() 
                                         if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]
                            if image_files:
                                directory_people.add(person_dir.name)
                    
                    # If there are more people in directories than in cache, refresh
                    if len(directory_people) > len(current_people):
                        missing_people = directory_people - current_people
                        print(f"[CACHE-REFRESH] Found {len(missing_people)} new people, refreshing cache...")
                        self.reid_tracker.persistent_face_manager.refresh_encodings()
                        
                        # Update working memory
                        self._update_main_face_cache_from_persistent_storage()
                        
        except Exception as e:
            print(f"[CACHE-REFRESH] Error in cache refresh: {e}")

    def _delayed_persistence_verification(self, person_name):
        """Verify persistence after a delay to ensure the save operation completed"""
        time.sleep(3)  # Wait 3 seconds
        try:
            print(f"[DELAYED-VERIFY] Verifying persistence for {person_name} after delay...")
            
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                # Refresh cache and check
                self.reid_tracker.persistent_face_manager.refresh_encodings()
                encodings, names = self.reid_tracker.persistent_face_manager.get_encodings()
                
                if person_name in names:
                    person_count = sum(1 for name in names if name == person_name)
                    print(f"[DELAYED-VERIFY] SUCCESS: {person_name} still in cache with {person_count} encodings")
                else:
                    print(f"[DELAYED-VERIFY] WARNING: {person_name} not found in cache after delay")
                    
        except Exception as e:
            print(f"[DELAYED-VERIFY] Error in delayed verification: {e}")

    # ============================================================================
    # ENHANCED FACE ONBOARDING MONITOR WITH PERSISTENCE
    # ============================================================================

    def _face_onboarding_monitor_with_persistent_storage(self):
        """Enhanced face onboarding monitor that properly saves to encrypted persistent cache"""
        print("[FACE-MONITOR-PERSIST] === STARTING PERSISTENT STORAGE ONBOARDING MONITOR ===")
        
        try:
            if not CELERY_AVAILABLE:
                print("[FACE-MONITOR-PERSIST] CELERY not available - exiting")
                return
            
            # Verify persistent storage is available
            storage_available = self._verify_persistent_storage_available()
            if not storage_available:
                print("[FACE-MONITOR-PERSIST] WARNING: Persistent storage not fully available, using fallback")
            
            reid_tracker = self.reid_tracker
            
            # Get initial state from persistent storage
            initial_faces = getattr(reid_tracker, 'known_face_names', [])
            last_known_faces = set(initial_faces) if initial_faces else set()
            
            print(f"[FACE-MONITOR-PERSIST] Initial faces in persistent cache: {last_known_faces}")
            print(f"[FACE-MONITOR-PERSIST] Storage available: {storage_available}")
            
            loop_counter = 0
            last_directory_check = 0
            last_cache_refresh = 0
            
            while not self.shutdown_flag:
                try:
                    loop_counter += 1
                    current_time = time.time()
                    
                    should_log = loop_counter <= 3 or loop_counter % 20 == 0
                    
                    if should_log:
                        print(f"[FACE-MONITOR-PERSIST] Loop {loop_counter}: Monitoring for new faces...")
                    
                    # Periodic cache refresh to ensure we have latest data
                    if current_time - last_cache_refresh > 60:  # Every minute
                        self._refresh_persistent_cache_if_needed()
                        last_cache_refresh = current_time
                    
                    # Check for new directories every 15 seconds
                    if current_time - last_directory_check > 15:
                        new_directories = self._check_for_new_face_directories_debug()
                        
                        if new_directories:
                            print(f"[FACE-MONITOR-PERSIST] Found new directories: {new_directories}")
                            
                            for new_dir in new_directories:
                                if new_dir not in self.processed_face_onboardings:
                                    print(f"[FACE-MONITOR-PERSIST] === PROCESSING NEW PERSON: {new_dir} ===")
                                    
                                    # CRITICAL: Process and save with persistent storage
                                    encoding_success = self._process_and_save_new_face_encodings(new_dir)
                                    
                                    if encoding_success:
                                        print(f"[FACE-MONITOR-PERSIST] Encodings saved to persistent storage for {new_dir}")
                                        
                                        # Verify persistence immediately
                                        verification_result = self._verify_encoding_persistence(new_dir)
                                        if verification_result:
                                            print(f"[FACE-MONITOR-PERSIST] Persistence verified for {new_dir}")
                                            
                                            # Send onboarding message
                                            candidate_display_name = self._get_candidate_name_from_metadata(new_dir)
                                            self._handle_face_onboarding_debug(new_dir)
                                            
                                            # Mark as processed
                                            self.processed_face_onboardings.add(new_dir)
                                            print(f"[FACE-MONITOR-PERSIST] Completed onboarding for {new_dir}")
                                            
                                            # Double-check persistence after a short delay
                                            threading.Thread(
                                                target=self._delayed_persistence_verification,
                                                args=(new_dir,),
                                                daemon=True
                                            ).start()
                                            
                                        else:
                                            print(f"[FACE-MONITOR-PERSIST] Persistence verification failed for {new_dir}")
                                            # Don't mark as processed so it will be retried
                                    else:
                                        print(f"[FACE-MONITOR-PERSIST] Failed to save encodings for {new_dir}")
                                        # Don't mark as processed so it will be retried
                        
                        last_directory_check = current_time
                    
                    # Update face tracking
                    current_known_faces_raw = getattr(reid_tracker, 'known_face_names', [])
                    current_known_faces = set(current_known_faces_raw) if current_known_faces_raw else set()
                    
                    if should_log:
                        print(f"[FACE-MONITOR-PERSIST] Current faces: {len(current_known_faces)} people")
                        if len(current_known_faces) != len(last_known_faces):
                            print(f"[FACE-MONITOR-PERSIST] Face count changed: {len(last_known_faces)} -> {len(current_known_faces)}")
                    
                    # Update metrics
                    if self.metrics:
                        self.metrics.update_face_recognition_stats(
                            len(current_known_faces), 
                            len(self.face_recognition_manager.get_username_mappings()[0])
                        )
                    
                    last_known_faces = current_known_faces
                    
                    time.sleep(5)  # Check every 5 seconds
                    
                except Exception as e:
                    print(f"[FACE-MONITOR-PERSIST] Error in loop {loop_counter}: {e}")
                    import traceback
                    traceback.print_exc()
                    time.sleep(10)
            
            print(f"[FACE-MONITOR-PERSIST] Monitor stopped")
            
        except Exception as e:
            print(f"[FACE-MONITOR-PERSIST] Critical error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("[FACE-MONITOR-PERSIST] === PERSISTENT STORAGE MONITOR STOPPED ===")

    def debug_face_encoding_persistence_status(self):
        """Debug method to check the complete status of face encoding persistence"""
        try:
            print("\n" + "="*80)
            print("    FACE ENCODING PERSISTENCE DEBUG STATUS")
            print("="*80)
            
            # Check working memory
            print("1. WORKING MEMORY STATUS:")
            if hasattr(self.reid_tracker, 'known_face_names'):
                current_names = getattr(self.reid_tracker, 'known_face_names', [])
                current_encodings = getattr(self.reid_tracker, 'known_face_encodings', [])
                unique_people = list(set(current_names))
                
                print(f"   Total encodings: {len(current_encodings)}")
                print(f"   Total name entries: {len(current_names)}")
                print(f"   Unique people: {len(unique_people)}")
                print(f"   People: {unique_people}")
                
                for person in unique_people:
                    person_count = sum(1 for name in current_names if name == person)
                    print(f"     {person}: {person_count} encodings")
            else:
                print("   NO FACE DATA IN WORKING MEMORY")
            
            # Check persistent cache
            print("\n2. PERSISTENT CACHE STATUS:")
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                
                try:
                    cache_info = self.reid_tracker.persistent_face_manager.get_cache_info()
                    print(f"   Cache status: {cache_info.get('status')}")
                    print(f"   Cache directory: {cache_info.get('cache_dir')}")
                    print(f"   Encryption enabled: {cache_info.get('encryption_enabled')}")
                    print(f"   Total encodings: {cache_info.get('total_encodings', 0)}")
                    print(f"   Unique people: {cache_info.get('unique_people', 0)}")
                    print(f"   Cache size: {cache_info.get('cache_size_mb', 0):.2f} MB")
                    print(f"   Last updated: {cache_info.get('last_updated')}")
                    
                    # Get actual encodings from cache
                    cache_encodings, cache_names = self.reid_tracker.persistent_face_manager.get_encodings()
                    cache_unique = list(set(cache_names)) if cache_names else []
                    print(f"   Actual people in cache: {cache_unique}")
                    
                    for person in cache_unique:
                        person_count = sum(1 for name in cache_names if name == person)
                        print(f"     {person}: {person_count} encodings")
                        
                except Exception as e:
                    print(f"   CACHE ERROR: {e}")
            else:
                print("   PERSISTENT CACHE: NOT AVAILABLE")
            
            # Check individual cache files
            print("\n3. INDIVIDUAL CACHE FILES STATUS:")
            try:
                cache_dir = Path(Config.ENCRYPTED_CACHE_PATH) / "individual"
                print(f"   Individual cache directory: {cache_dir}")
                print(f"   Directory exists: {cache_dir.exists()}")
                
                if cache_dir.exists():
                    cache_files = list(cache_dir.glob("*.pkl"))
                    print(f"   Cache files found: {len(cache_files)}")
                    
                    for cache_file in cache_files:
                        try:
                            import pickle
                            with open(cache_file, 'rb') as f:
                                data = pickle.load(f)
                            
                            person_name = data.get('person_name', 'unknown')
                            encoding_count = data.get('encoding_count', 0)
                            created_at = data.get('created_at', 'unknown')
                            
                            print(f"     {cache_file.name}: {person_name} ({encoding_count} encodings, {created_at})")
                            
                        except Exception as e:
                            print(f"     {cache_file.name}: ERROR reading file - {e}")
                else:
                    print("   Individual cache directory does not exist")
                    
            except Exception as e:
                print(f"   ERROR checking individual cache: {e}")
            
            # Check face database directory
            print("\n4. FACE DATABASE DIRECTORY STATUS:")
            try:
                database_path = Path(Config.DATABASE_PATH)
                print(f"   Database path: {database_path}")
                print(f"   Directory exists: {database_path.exists()}")
                
                if database_path.exists():
                    person_dirs = [d for d in database_path.iterdir() 
                                  if d.is_dir() and not d.name.startswith('.')]
                    print(f"   Person directories: {len(person_dirs)}")
                    
                    for person_dir in person_dirs:
                        image_files = [f for f in person_dir.iterdir() 
                                     if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]
                        metadata_file = person_dir / "metadata.json"
                        
                        status_indicators = []
                        if len(image_files) > 0:
                            status_indicators.append(f"{len(image_files)} images")
                        if metadata_file.exists():
                            status_indicators.append("metadata")
                        
                        status_str = ", ".join(status_indicators) if status_indicators else "empty"
                        print(f"     {person_dir.name}: {status_str}")
                else:
                    print("   Face database directory does not exist")
                    
            except Exception as e:
                print(f"   ERROR checking database directory: {e}")
            
            # Check processed onboardings
            print("\n5. ONBOARDING PROCESSING STATUS:")
            print(f"   Processed onboardings: {len(self.processed_face_onboardings)}")
            if self.processed_face_onboardings:
                for person in sorted(self.processed_face_onboardings):
                    print(f"     {person}: processed")
            
            # Check individual encodings tracking
            print("\n6. INDIVIDUAL ENCODINGS TRACKING:")
            print(f"   People in individual tracking: {len(self.individual_face_encodings)}")
            for person, encodings in self.individual_face_encodings.items():
                print(f"     {person}: {len(encodings)} encodings")
            
            # Summary and recommendations
            print("\n7. SUMMARY & RECOMMENDATIONS:")
            
            # Count people in each system
            working_people = set(getattr(self.reid_tracker, 'known_face_names', []))
            
            persistent_people = set()
            if (hasattr(self.reid_tracker, 'persistent_face_manager') and 
                self.reid_tracker.persistent_face_manager):
                try:
                    _, cache_names = self.reid_tracker.persistent_face_manager.get_encodings()
                    persistent_people = set(cache_names) if cache_names else set()
                except:
                    pass
            
            directory_people = set()
            try:
                database_path = Path(Config.DATABASE_PATH)
                if database_path.exists():
                    for person_dir in database_path.iterdir():
                        if person_dir.is_dir() and not person_dir.name.startswith('.'):
                            image_files = [f for f in person_dir.iterdir() 
                                         if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]
                            if image_files:
                                directory_people.add(person_dir.name)
            except:
                pass
            
            print(f"   People in working memory: {len(working_people)}")
            print(f"   People in persistent cache: {len(persistent_people)}")
            print(f"   People in directories: {len(directory_people)}")
            
            # Find discrepancies
            missing_from_persistent = directory_people - persistent_people
            missing_from_working = persistent_people - working_people
            
            if missing_from_persistent:
                print(f"   WARNING: {len(missing_from_persistent)} people in directories but not in persistent cache:")
                for person in sorted(missing_from_persistent):
                    print(f"     - {person}")
                print("   RECOMMENDATION: These people need to be processed and saved to persistent cache")
            
            if missing_from_working:
                print(f"   WARNING: {len(missing_from_working)} people in persistent cache but not in working memory:")
                for person in sorted(missing_from_working):
                    print(f"     - {person}")
                print("   RECOMMENDATION: Reload working memory from persistent cache")
            
            if not missing_from_persistent and not missing_from_working:
                print("   STATUS: All systems are synchronized ✓")
            
            print("="*80)
            
        except Exception as e:
            print(f"Error in persistence debug: {e}")
            import traceback
            traceback.print_exc()

    # ============================================================================
    # EXISTING METHODS - PRESERVED FROM ORIGINAL
    # ============================================================================

    def _initialize_individual_encodings(self):
        """Initialize individual face encodings from existing cache"""
        try:
            print("[DEBUG-FACE] Initializing individual face encodings...")
            
            if not hasattr(self.reid_tracker, 'known_face_encodings') or not hasattr(self.reid_tracker, 'known_face_names'):
                print("[DEBUG-FACE] No existing encodings found")
                return
            
            encodings = getattr(self.reid_tracker, 'known_face_encodings', [])
            names = getattr(self.reid_tracker, 'known_face_names', [])
            
            print(f"[DEBUG-FACE] Processing {len(encodings)} existing encodings")
            
            for encoding, name in zip(encodings, names):
                if name not in self.individual_face_encodings:
                    self.individual_face_encodings[name] = []
                self.individual_face_encodings[name].append(encoding)
            
            unique_people = list(self.individual_face_encodings.keys())
            print(f"[DEBUG-FACE] Initialized individual encodings for {len(unique_people)} people: {unique_people}")
            
        except Exception as e:
            print(f"[DEBUG-FACE] Error initializing individual encodings: {e}")
            import traceback
            traceback.print_exc()
    
    def start_background_workers(self):
        """Start background worker threads"""
        print("[SYSTEM] Starting background workers...")
        
        additional_threads = []
        
        # Redis caching worker
        if self.redis_manager:
            redis_thread = threading.Thread(target=self._redis_caching_worker, daemon=True)
            redis_thread.start()
            additional_threads.append(redis_thread)
            print("Redis Caching Worker Started")
        
        # Face onboarding monitor with PERSISTENCE FIXES
        if CELERY_AVAILABLE:
            print("[SYSTEM] Creating face onboarding monitor thread with persistence fixes...")
            try:
                face_thread = threading.Thread(target=self._face_onboarding_monitor_with_persistent_storage, daemon=True)
                print("[SYSTEM] Starting face onboarding thread...")
                face_thread.start()
                additional_threads.append(face_thread)
                
                # Give it a moment to start
                time.sleep(0.5)
                if face_thread.is_alive():
                    print("Face Onboarding Monitor Started (WITH PERSISTENCE FIXES)")
                else:
                    print("Face Onboarding Monitor thread died immediately")
                    
            except Exception as e:
                print(f"Failed to create face onboarding thread: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("[SYSTEM] Face onboarding monitor disabled - CELERY not available")
        
        # Metrics update worker
        if self.metrics:
            metrics_thread = threading.Thread(target=self._metrics_update_worker, daemon=True)
            metrics_thread.start()
            additional_threads.append(metrics_thread)
            print("Metrics Update Worker Started")
        
        return  additional_threads

    def _save_individual_encodings(self, person_name, encodings):
        """Save individual person's encodings to separate cache file"""
        try:
            import pickle
            
            cache_dir = Path(Config.ENCRYPTED_CACHE_PATH) / "individual"
            cache_dir.mkdir(exist_ok=True)
            
            cache_file = cache_dir / f"{person_name}.pkl"
            
            encoding_data = {
                'person_name': person_name,
                'encodings': encodings,
                'created_at': datetime.now().isoformat(),
                'encoding_count': len(encodings)
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(encoding_data, f)
            
            print(f"[FACE-CACHE] Saved individual encodings for {person_name}: {cache_file}")
            
        except Exception as e:
            print(f"[FACE-CACHE] Error saving individual encodings for {person_name}: {e}")

    def _check_for_new_face_directories_debug(self):
        """Check for new directories and return list of new directories found"""
        try:
            print("[FACE-DIR-CHECK] Starting directory check...")
            
            faces_dir = Path(Config.DATABASE_PATH)
            print(f"[FACE-DIR-CHECK] Checking directory: {faces_dir}")
            print(f"[FACE-DIR-CHECK] Directory exists: {faces_dir.exists()}")
            
            if not faces_dir.exists():
                print("[FACE-DIR-CHECK] Faces directory does not exist!")
                return []
            
            # Get all subdirectories
            all_dirs = [d for d in faces_dir.iterdir() if d.is_dir()]
            print(f"[FACE-DIR-CHECK] All directories found: {[d.name for d in all_dirs]}")
            
            # Filter for directories with images
            person_dirs = []
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
            
            for dir_path in all_dirs:
                if not dir_path.name.startswith('.'):
                    image_files = [f for f in dir_path.iterdir() if f.suffix.lower() in image_extensions]
                    print(f"[FACE-DIR-CHECK] Directory {dir_path.name}: {len(image_files)} image files")
                    if image_files:
                        person_dirs.append(dir_path.name)
            
            print(f"[FACE-DIR-CHECK] Directories with images: {person_dirs}")
            
            # Compare with current known faces
            current_known_faces = set(getattr(self.reid_tracker, 'known_face_names', []))
            directory_faces = set(person_dirs)
            
            print(f"[FACE-DIR-CHECK] Known faces in cache: {current_known_faces}")
            print(f"[FACE-DIR-CHECK] Faces in directories: {directory_faces}")
            
            # Find new directories
            new_dirs = directory_faces - current_known_faces
            if new_dirs:
                print(f"[FACE-DIR-CHECK] NEW DIRECTORIES DETECTED: {new_dirs}")
                return list(new_dirs)
            else:
                print("[FACE-DIR-CHECK] No new directories found")
                return []
                    
        except Exception as e:
            print(f"[FACE-DIR-CHECK] Error checking directories: {e}")
            import traceback
            traceback.print_exc()
            return []
                
    def _get_candidate_name_from_metadata(self, face_folder_name):
        """Extract candidate name from metadata.json with debugging"""
        try:
            metadata_path = os.path.join(Config.DATABASE_PATH, face_folder_name, "metadata.json")
            print(f"[METADATA] Looking for metadata at: {metadata_path}")
            print(f"[METADATA] Metadata file exists: {os.path.exists(metadata_path)}")
            
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    print(f"[METADATA] Loaded metadata keys: {list(metadata.keys())}")
                    
                    candidate_name = metadata.get('candidateName')
                    print(f"[METADATA] Candidate name from metadata: {candidate_name}")
                    
                    if candidate_name:
                        return candidate_name
        except Exception as e:
            print(f"[METADATA] Error reading metadata for {face_folder_name}: {e}")
        
        # Fallback to folder name
        print(f"[METADATA] Using folder name as fallback: {face_folder_name}")
        return face_folder_name

    def _handle_face_onboarding_debug(self, face_name):
        """Handle face onboarding with detailed debugging"""
        try:
            candidate_display_name = self._get_candidate_name_from_metadata(face_name)
            print(f"[FACE-ONBOARD] === STARTING ONBOARDING ===")
            print(f"[FACE-ONBOARD] Face folder name: {face_name}")
            print(f"[FACE-ONBOARD] Display name: {candidate_display_name}")
            print(f"[FACE-ONBOARD] CELERY_AVAILABLE: {CELERY_AVAILABLE}")
            
            if not CELERY_AVAILABLE:
                print("[FACE-ONBOARD] Celery not available - skipping message sending")
                return
            
            face_folder_path = os.path.join(Config.DATABASE_PATH, face_name)
            print(f"[FACE-ONBOARD] Face folder path: {face_folder_path}")
            print(f"[FACE-ONBOARD] Folder exists: {os.path.exists(face_folder_path)}")
            
            os.makedirs(face_folder_path, exist_ok=True)
            print(f"[FACE-ONBOARD] Ensured folder exists")
            
            # Send Celery task
            print(f"[FACE-ONBOARD] Attempting to send Celery task...")
            try:
                from celery_tasks import send_face_onboarding_message
                print(f"[FACE-ONBOARD] Imported task function successfully")
                
                task = send_face_onboarding_message.delay(user_name=face_name)
                
                print(f"[FACE-ONBOARD] Celery task sent successfully, task ID: {getattr(task, 'id', 'unknown')}")
            except Exception as e:
                print(f"[FACE-ONBOARD] Error sending Celery task: {e}")
                import traceback
                traceback.print_exc()
            
            # Record metrics
            if self.metrics:
                try:
                    self.metrics.record_face_recognition(face_name, "cam1", 1.0, 0.1, True)
                    print(f"[FACE-ONBOARD] Metrics recorded successfully")
                except Exception as e:
                    print(f"[FACE-ONBOARD] Error recording metrics: {e}")
            
            print(f"[FACE-ONBOARD] === ONBOARDING COMPLETED ===")
            print(f"[FACE-ONBOARD] Final status: SUCCESS for {candidate_display_name}")
            
        except Exception as e:
            print(f"[FACE-ONBOARD] ERROR in face onboarding: {e}")
            import traceback
            traceback.print_exc()

    # Find this method in main_system.py (around line 1287)
    # def _cam1_tracking_wrapper(self):
    #     """CAM1 tracking wrapper with metrics - DISK-BASED"""
    #     try:
    #         print("[CAM1] Starting CAM1 tracking worker (DISK-BASED)...")
            
    #         # Import the new disk-based worker
    #         from cam1_worker_disk_based import cam1_tracking_worker_disk_based
            
    #         # Use disk-based worker instead of old VideoCapture-based worker
    #         cam1_tracking_worker_disk_based(
    #             reid_tracker=self.reid_tracker,
    #             video_manager=self.video_manager,
    #             entry_lines=self.entry_lines,
    #             shutdown_check=lambda: self.shutdown_flag
    #         )
            
    #     except Exception as e:
    #         print(f"CAM1 tracking wrapper error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         if self.metrics:
    #             self.metrics.record_detection_failure("cam1", "tracking_error")


                
    def _redis_caching_worker(self):
        """Redis caching worker with metrics"""
        if not self.redis_manager:
            return
            
        print("[REDIS] Caching worker started")
        while not self.shutdown_flag:
            try:
                if self.redis_manager.is_connected():
                    start_time = time.time()
                    self._cache_exercise_metrics_to_redis()
                    
                    if self.metrics:
                        self.metrics.record_redis_operation("cache_metrics", True)
                        
                time.sleep(30)
            except Exception as e:
                print(f"Redis caching error: {e}")
                if self.metrics:
                    self.metrics.record_redis_operation("cache_metrics", False)
                time.sleep(60)
        
        print("[REDIS] Caching worker stopped")

    def _metrics_update_worker(self):
        """Background worker to update metrics"""
        if not self.metrics:
            return
            
        print("[METRICS] Update worker started")
        
        while not self.shutdown_flag:
            try:
                # Update exercise metrics
                self._update_exercise_metrics()
                
                # Update face recognition metrics
                self._update_face_recognition_metrics()
                
                # Update camera FPS
                self._update_camera_fps_metrics()
                
                time.sleep(5)  # Update every 5 seconds
                
            except Exception as e:
                print(f"Metrics update error: {e}")
                time.sleep(30)
        
        print("[METRICS] Update worker stopped")

    def _update_exercise_metrics(self):
        """Update exercise metrics for Prometheus"""
        if not self.metrics:
            return
            
        try:
            step_metrics = self.exercise_tracker.get_step_metrics()
            arm_metrics = self.exercise_tracker.get_arm_metrics()
            global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
            
            all_global_ids = set(list(step_metrics.keys()) + list(arm_metrics.keys()))
            active_sessions = len(all_global_ids)
            
            self.metrics.update_active_sessions(active_sessions)
            
            # Update per-user metrics
            for global_id in all_global_ids:
                username = global_id_to_username.get(global_id, f"user_{global_id}")
                
                # Steps metrics
                for camera_id, step_data in step_metrics.get(global_id, {}).items():
                    steps = step_data.get('steps', 0)
                    if steps > 0:
                        self.metrics.record_exercise_activity(
                            str(global_id), username, camera_id, steps=steps
                        )
                
                # Exercise metrics
                for camera_id, exercise_data in arm_metrics.get(global_id, {}).items():
                    reps = exercise_data.get('total_exercise_reps', 0)
                    exercise_type = exercise_data.get('exercise_type', 'unknown')
                    muscle_group = exercise_data.get('muscle_group', 'unknown')
                    calories = exercise_data.get('calories_burned', 0)
                    
                    if reps > 0:
                        self.metrics.record_exercise_activity(
                            str(global_id), username, camera_id, 
                            reps=reps, exercise_type=exercise_type,
                            muscle_group=muscle_group, calories=calories
                        )
                        
        except Exception as e:
            print(f"Error updating exercise metrics: {e}")

    def _update_face_recognition_metrics(self):
        """Update face recognition metrics"""
        if not self.metrics:
            return
            
        try:
            known_faces = len(getattr(self.reid_tracker, 'known_face_names', []))
            mappings = len(self.face_recognition_manager.get_username_mappings()[0])
            
            self.metrics.update_face_recognition_stats(known_faces, mappings)
            
        except Exception as e:
            print(f"Error updating face recognition metrics: {e}")

    def _update_camera_fps_metrics(self):
        """Update camera FPS metrics"""
        if not self.metrics:
            return
            
        try:
            current_time = time.time()
            
            # Calculate FPS for each camera based on frame processing times
            for cam_id in Config.get_cam_ids():
                if cam_id in self.frame_times:
                    frame_times = self.frame_times[cam_id]
                    if len(frame_times) >= 2:
                        recent_times = frame_times[-30:]  # Last 30 frames
                        if len(recent_times) >= 2:
                            time_diff = recent_times[-1] - recent_times[0]
                            if time_diff > 0:
                                fps = (len(recent_times) - 1) / time_diff
                                self.metrics.update_camera_fps(cam_id, fps)
                        
        except Exception as e:
            print(f"Error updating camera FPS metrics: {e}")

    def _cache_exercise_metrics_to_redis(self):
        """Cache exercise metrics to Redis"""
        if not self.redis_manager:
            return
            
        try:
            today = date.today().isoformat()
            step_metrics = self.exercise_tracker.get_step_metrics()
            arm_metrics = self.exercise_tracker.get_arm_metrics()
            global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
            
            all_global_ids = set(list(step_metrics.keys()) + list(arm_metrics.keys()))
            
            for global_id in all_global_ids:
                username = global_id_to_username.get(global_id, f"user_{global_id}")
                
                total_steps = sum(data.get('steps', 0) for data in step_metrics.get(global_id, {}).values())
                total_reps = sum(data.get('total_exercise_reps', 0) for data in arm_metrics.get(global_id, {}).values())
                
                daily_metrics = {
                    'global_id': global_id,
                    'username': username,
                    'date': today,
                    'timestamp': datetime.now().isoformat(),
                    'total_steps': total_steps,
                    'total_exercise_reps': total_reps,
                    'total_activity': total_steps + total_reps
                }
                
                success = self.redis_manager.cache_daily_user_metrics(global_id, daily_metrics)
                if success:
                    #print(f"[REDIS-CACHE] Cached: {username} - {total_steps} steps, {total_reps} reps")
                    if self.metrics:
                        self.metrics.record_redis_operation("cache_user_metrics", True)
                else:
                    if self.metrics:
                        self.metrics.record_redis_operation("cache_user_metrics", False)
                    
        except Exception as e:
            print(f"Redis caching error: {e}")
            if self.metrics:
                self.metrics.record_redis_operation("cache_user_metrics", False)

    # def process_main_cameras(self):
    #     """Process main cameras with batch processing"""
    #     self.global_frame_counter += 1
    #     current_time = time.time()
    #     cameras_to_process = Config.get_non_cam1_ids()
    #     frameread_start = time.time()
    #     # Step 1: Read all frames (oldest from each camera folder)
    #     batch_data = []
    #     for cam_id in cameras_to_process:
    #         ret, frame = self.video_manager.read_frame(cam_id)
    #         if not ret:
    #             if self.metrics:
    #                 self.metrics.record_detection_failure(cam_id, "frame_read_failure")
    #             continue
            
    #         batch_data.append({
    #             'cam_id': cam_id,
    #             'frame': frame
    #         })
    #     frameread_time = time.time() - frameread_start

    #     print(f"Time to read batch frames from the disk : {frameread_time}")
        
    #     # Step 2: Process all frames in batch
    #     frames_this_iter = {}
    #     if batch_data:
    #         batch_start = time.time()
    #         processed_frames = self.camera_processor.process_camera_batch(
    #             batch_data,
    #             self.global_frame_counter,
    #             self.entry_lines
    #         )
    #         batch_time = time.time() - batch_start
            
    #         print(batch_time)
                    
    #     return frames_this_iter
        


    def process_main_cameras(self):
        """Process main cameras with batch processing and parallel frame reading"""
        main_start = time.time()
        
        self.global_frame_counter += 1
        current_time = time.time()
        cameras_to_process = Config.get_cam_ids()
        
        # Step 1: Read all frames IN PARALLEL
        read_start = time.time()
        
        def read_single_camera(cam_id):
            """Read frame for one camera"""
            ret, frame = self.video_manager.read_frame(cam_id)
            if ret:
                return {'cam_id': cam_id, 'frame': frame}
            else:
                if self.metrics:
                    self.metrics.record_detection_failure(cam_id, "frame_read_failure")
                return None
        
        # Parallel reading with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(cameras_to_process)) as executor:
            results = list(executor.map(read_single_camera, cameras_to_process))
        
        # Collect successful reads
        batch_data = [result for result in results if result is not None]
        
        read_time = time.time() - read_start
        print(f"  [READ] Frame reading: {read_time*1000:.1f}ms for {len(batch_data)} cameras (PARALLEL)")
        
        # Step 2: Process batch
        frames_this_iter = {}
        if batch_data:
            batch_start = time.time()
            processed_frames = self.camera_processor.process_camera_batch(
                batch_data,
                self.global_frame_counter,
                self.entry_lines
            )
            batch_time = time.time() - batch_start
            print(f"  [BATCH] Batch processing: {batch_time*1000:.1f}ms")
        
        main_total = time.time() - main_start
        print(f"  [MAIN] Total process_main_cameras: {main_total*1000:.1f}ms\n")
        
        return frames_this_iter

    def print_rtsp_statistics(self):
        """Print RTSP capture statistics"""
        if not self.rtsp_manager:
            return
        
        stats = self.rtsp_manager.get_statistics()
        
        print("\n" + "=" * 70)
        print("📡 RTSP CAPTURE STATISTICS")
        print("=" * 70)
        
        for cam_id, cam_stats in stats.items():
            print(f"\n{cam_id}:")
            print(f"  Frames Captured: {cam_stats.get('frames_captured', 0)}")
            print(f"  Capture FPS: {cam_stats.get('capture_fps', 0):.2f}")
            print(f"  Buffer Fill: {cam_stats.get('frames_available', 0)}/{cam_stats.get('buffer_size', 0)}")
            
            if 'frames_written' in cam_stats:
                print(f"  Frames Written to Disk: {cam_stats['frames_written']}")
        
        print("=" * 70)

    def display_and_record(self, frames_dict):
        """Display frames and record to video"""
        if frames_dict:
            # grid = self.utils.make_large_grid(frames_dict, screen_width=1920, screen_height=1080,margin=40)
            # height, width = grid.shape[:2]
            # video_writer = self.video_manager.initialize_video_writer(width, height)
            # self.video_manager.write_frame(grid)
            #cv2.namedWindow("Multi-Camera Exercise Tracker (All Cameras)", cv2.WINDOW_NORMAL)
            #cv2.resizeWindow("Multi-Camera Exercise Tracker (All Cameras)", 300, 300)
            # cv2.imshow("Multi-Camera Exercise Tracker (All Cameras)", grid)
            pass
    def collect_user_metrics_from_exercise_tracker(self, global_id):
        """Collect actual metrics from exercise tracker for a specific user"""
        try:
            print(f"[METRICS-COLLECTION] Collecting metrics for Global ID {global_id}")
            
            # Get current exercise metrics
            step_metrics = self.exercise_tracker.get_step_metrics()
            arm_metrics = self.exercise_tracker.get_arm_metrics()
            
            # Initialize metrics for this user
            user_metrics = {
                "date": date.today().isoformat(),
                "global_id": global_id,
                "total_steps": 0,
                "total_exercise_reps": 0,
                "total_duration_minutes": 0,
                "total_workouts": 0,
                "calories_burned": 0,
                "consistency_score": 0.0,
                "workout_types": [],
                "achievements": []
            }
            
            # Collect steps metrics for this user
            if global_id in step_metrics:
                for camera_id, step_data in step_metrics[global_id].items():
                    user_metrics["total_steps"] += step_data.get('steps', 0)
            
            # Collect exercise metrics for this user
            if global_id in arm_metrics:
                cameras_with_exercises = []
                for camera_id, exercise_data in arm_metrics[global_id].items():
                    user_metrics["total_exercise_reps"] += exercise_data.get('total_exercise_reps', 0)
                    user_metrics["calories_burned"] += exercise_data.get('calories_burned', 0)
                    
                    # Track workout duration
                    duration = exercise_data.get('total_duration_minutes', 0)
                    if duration > 0:
                        user_metrics["total_duration_minutes"] += duration
                        cameras_with_exercises.append(camera_id)
                    
                    # Track exercise types
                    exercise_type = exercise_data.get('exercise_type')
                    if exercise_type and exercise_type not in user_metrics["workout_types"]:
                        user_metrics["workout_types"].append(exercise_type)
            
            # Calculate workout sessions (cameras with activity)
            user_metrics["total_workouts"] = len(set(
                list(step_metrics.get(global_id, {}).keys()) + 
                list(arm_metrics.get(global_id, {}).keys())
            ))
            
            # Calculate consistency score (did they work out today?)
            has_activity = (user_metrics["total_steps"] > 0 or 
                        user_metrics["total_exercise_reps"] > 0 or 
                        user_metrics["total_workouts"] > 0)
            user_metrics["consistency_score"] = 1.0 if has_activity else 0.0
            
            # Add achievements based on performance
            if user_metrics["total_steps"] > 100:
                user_metrics["achievements"].append("active_day")
            if user_metrics["total_exercise_reps"] > 20:
                user_metrics["achievements"].append("strength_session")
            if user_metrics["total_duration_minutes"] > 30:
                user_metrics["achievements"].append("sustained_workout")
            
            print(f"[METRICS-COLLECTION] Collected for Global ID {global_id}: {user_metrics['total_steps']} steps, {user_metrics['total_exercise_reps']} reps")
            return user_metrics
            
        except Exception as e:
            print(f"[METRICS-COLLECTION] Error collecting metrics for Global ID {global_id}: {e}")
            return {
                "date": date.today().isoformat(),
                "global_id": global_id,
                "total_steps": 0,
                "total_exercise_reps": 0,
                "error": str(e)
            }

    def trigger_daily_metrics_for_recognized_users(self):
        """Trigger daily metrics for all recognized users"""
        if not CELERY_AVAILABLE:
            print("[DAILY-METRICS] Celery not available - cannot trigger daily metrics")
            return
        
        try:
            print("[DAILY-METRICS] Triggering daily metrics for all recognized users...")
            
            # Get recognized users from ReID tracker
            global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
            
            if not global_id_to_username:
                print("[DAILY-METRICS] No recognized users found")
                return
            
            metrics_triggered = 0
            for global_id, username in global_id_to_username.items():
                try:
                    # Collect metrics for this user
                    metrics_data = self.collect_user_metrics_from_exercise_tracker(global_id)
                    
                    # Trigger daily metrics task
                    task_id = self.reid_tracker.trigger_daily_metrics_for_user(global_id, metrics_data)
                    
                    if task_id:
                        metrics_triggered += 1
                        print(f"[DAILY-METRICS] Triggered for {username} (Global ID: {global_id})")
                    
                except Exception as e:
                    print(f"[DAILY-METRICS] Error processing {username}: {e}")
            
            print(f"[DAILY-METRICS] Triggered daily metrics for {metrics_triggered} users")
            
        except Exception as e:
            print(f"[DAILY-METRICS] Error in trigger process: {e}")

    def trigger_shutdown_metrics_summary(self):
        """Trigger daily metrics summary for all recognized users during shutdown"""
        if not CELERY_AVAILABLE:
            print("[SHUTDOWN-METRICS] Celery not available - cannot trigger shutdown metrics")
            return
        
        try:
            print("[SHUTDOWN-METRICS] Triggering daily metrics summary for all recognized users...")
            
            # Get recognized users
            global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
            
            if not global_id_to_username:
                print("[SHUTDOWN-METRICS] No recognized users for shutdown summary")
                return

            # Trigger individual daily metrics for each user
            task_ids = []
            metrics_triggered = 0
            
            for global_id, username in global_id_to_username.items():
                try:
                    # Collect metrics for this user
                    metrics_data = self.collect_user_metrics_from_exercise_tracker(global_id)
                    
                    # Check if user has any activity worth reporting
                    has_activity = (metrics_data.get('total_steps', 0) > 0 or 
                                metrics_data.get('total_exercise_reps', 0) > 0 or 
                                metrics_data.get('total_workouts', 0) > 0)
                    
                    if has_activity:
                        # Trigger daily metrics summary task (this will generate workout card if applicable)
                        from celery_tasks import send_daily_metrics_summary
                        task_result = send_daily_metrics_summary.delay(username, global_id, metrics_data)
                        
                        task_ids.append(task_result.id)
                        metrics_triggered += 1
                        
                        print(f"[SHUTDOWN-METRICS] Daily metrics triggered for {username} (Global ID: {global_id})")
                        print(f"[SHUTDOWN-METRICS]   Task ID: {task_result.id}")
                        print(f"[SHUTDOWN-METRICS]   Activity: {metrics_data.get('total_steps', 0)} steps, {metrics_data.get('total_exercise_reps', 0)} reps")
                    else:
                        print(f"[SHUTDOWN-METRICS] Skipping {username} - no activity detected")
                        
                except Exception as e:
                    print(f"[SHUTDOWN-METRICS] Error processing {username}: {e}")
            
            if task_ids:
                print(f"[SHUTDOWN-METRICS] Successfully triggered daily metrics for {metrics_triggered} users")
                print(f"[SHUTDOWN-METRICS] Task IDs: {task_ids}")
                
                # Give tasks a moment to be queued
                time.sleep(3)
                
                return task_ids
            else:
                print("[SHUTDOWN-METRICS] No users with activity to process")
                return None
                    
        except Exception as e:
            print(f"[SHUTDOWN-METRICS] Error triggering shutdown daily metrics: {e}")
            import traceback
            traceback.print_exc()
            return None

    def handle_user_input(self):
        """Handle user keyboard input with metrics triggering commands"""
        time.sleep(0.001)
        return True
        # if key == ord('p'):
        #     # Print performance report
        #     self.perf_monitor.print_performance_report()
        #     return True
        
        # elif key == ord('b'):  # NEW: Show RTSP buffer statistics
        #     self.print_rtsp_statistics()
            
        # if key == ord('q'):
        #     print("[SYSTEM] Exit key pressed, triggering shutdown metrics...")
        #     # Trigger shutdown metrics before shutting down
        #     if CELERY_AVAILABLE:
        #         self.trigger_shutdown_metrics_summary()
        #     print("[SYSTEM] Shutting down...")
        #     return False
        # elif key == ord('r'):
        #     # Show current face recognition mappings
        #     global_id_to_username, username_to_global_id = self.face_recognition_manager.get_username_mappings()
        #     print(f"[INFO] Current face recognition mappings:")
        #     if global_id_to_username:
        #         for gid, username in sorted(global_id_to_username.items()):
        #             print(f"  Global ID {gid} -> '{username}'")
        #     else:
        #         print("  No face recognition mappings yet")
        # elif key == ord('f'):
        #     # Force face recognition
        #     print("[MANUAL] Forcing face recognition on all existing Global IDs...")
        #     if hasattr(self.reid_tracker, 'force_face_recognition_on_existing_ids'):
        #         processed, recognized = self.reid_tracker.force_face_recognition_on_existing_ids()
        #         print(f"[MANUAL] Processed {processed} IDs, recognized {recognized} faces")
        # elif key == ord('t'):
        #     # TEST: Trigger daily metrics manually
        #     print("[TEST] Manually triggering daily metrics for all recognized users...")
        #     self.trigger_daily_metrics_for_recognized_users()
        # elif key == ord('i'):
        #     # TEST: Send inactivity reminder for testing
        #     print("[TEST] Testing inactivity reminder...")
        #     if CELERY_AVAILABLE:
        #         global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
        #         if global_id_to_username:
        #             test_global_id = list(global_id_to_username.keys())[0]
        #             test_username = global_id_to_username[test_global_id]
                    
        #             from celery_tasks import send_inactivity_reminder
        #             task = send_inactivity_reminder.delay(test_username, test_global_id, 20)
        #             print(f"[TEST] Inactivity reminder queued for {test_username} (Task: {task.id})")
        #         else:
        #             print("[TEST] No recognized users to test inactivity reminder")
        # elif key == ord('c'):
        #     # Force directory check
        #     print("[MANUAL] Forcing directory check...")
        #     self._check_for_new_face_directories_debug()
        # elif key == ord('e'):
        #     # Show individual encodings status
        #     print("[DEBUG] Individual face encodings status:")
        #     print(f"  People in individual cache: {list(self.individual_face_encodings.keys())}")
        #     for person, encodings in self.individual_face_encodings.items():
        #         print(f"  {person}: {len(encodings)} encodings")
        # elif key == ord('d'):
        #     # Debug face encoding persistence status
        #     self.debug_face_encoding_persistence_status()
        # elif key == ord('p'):
        #     # Print face recognition statistics
        #     self.face_recognition_manager.print_face_recognition_statistics()
        # elif key == ord('m') and self.metrics:
        #     # Show Prometheus metrics info
        #     print(f"[PROMETHEUS] Metrics server running on port {getattr(Config, 'PROMETHEUS_PORT', 8000)}")
        #     print(f"[PROMETHEUS] Metrics URL: http://localhost:{getattr(Config, 'PROMETHEUS_PORT', 8000)}/metrics")
        #     print(f"[PROMETHEUS] Grafana dashboard: http://localhost:3000")
        # elif key == ord('g') and self.metrics:
        #     # Show current metrics summary with daily metrics info
        #     print("[METRICS] Current system metrics:")
        #     try:
        #         step_metrics = self.exercise_tracker.get_step_metrics()
        #         arm_metrics = self.exercise_tracker.get_arm_metrics()
        #         active_users = len(set(list(step_metrics.keys()) + list(arm_metrics.keys())))
        #         total_steps = sum(sum(data.get('steps', 0) for data in user_data.values()) for user_data in step_metrics.values())
        #         total_reps = sum(sum(data.get('total_exercise_reps', 0) for data in user_data.values()) for user_data in arm_metrics.values())
                
        #         print(f"  Active users: {active_users}")
        #         print(f"  Total steps: {total_steps}")
        #         print(f"  Total reps: {total_reps}")
        #         print(f"  Redis: {'Connected' if self.redis_manager and self.redis_manager.is_connected() else 'Disconnected'}")
        #         print(f"  Database: {'Connected' if self.database_manager else 'Disconnected'}")
        #         print(f"  Daily metrics: {'ENABLED' if CELERY_AVAILABLE else 'DISABLED'}")
                
        #         # Show recognized users eligible for daily metrics
        #         global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
        #         print(f"  Users eligible for daily metrics: {len(global_id_to_username)}")
                
        #     except Exception as e:
        #         print(f"  Error getting metrics: {e}")
        # elif key == ord('s'):
        #     # Sync persistent storage
        #     print("[MANUAL] Manually syncing persistent storage...")
        #     self._refresh_persistent_cache_if_needed()
        #     self._update_main_face_cache_from_persistent_storage()
        #     print("[MANUAL] Sync completed")
        
        #return True
    
    def update_database_metrics(self):
        """Update database with current metrics - Enhanced for ML"""
        if not self.database_manager:
            return
        
        start_time = time.time()
        
        try:
            # Get current metrics
            step_metrics = self.exercise_tracker.get_step_metrics()
            leg_pushup_metrics = self.exercise_tracker.get_leg_pushup_metrics()
            global_id_to_username, _ = self.face_recognition_manager.get_username_mappings()
            
            # Get arm metrics (ML or rule-based)
            if Config.USE_ML_ARM_TRACKING:
                arm_metrics = self.exercise_tracker.ml_arm_tracker.get_arm_metrics()
            else:
                arm_metrics = self.exercise_tracker.get_arm_metrics()
            
            # Collect all unique users
            all_global_ids = set(list(step_metrics.keys()) + 
                            list(arm_metrics.keys()) + 
                            list(leg_pushup_metrics.keys()))
            
            for global_id in all_global_ids:
                # Update user info
                username = global_id_to_username.get(global_id)
                if username:
                    self.database_manager.queue_user_update(global_id, username=username)
                
                # Get all cameras for this user
                cameras_step = set(step_metrics.get(global_id, {}).keys())
                cameras_arm = set(arm_metrics.get(global_id, {}).keys())
                cameras_leg_pushup = set(leg_pushup_metrics.get(global_id, {}).keys())
                all_cameras = cameras_step.union(cameras_arm).union(cameras_leg_pushup)
                
                for camera_id in all_cameras:
                    # Update steps
                    step_data = step_metrics.get(global_id, {}).get(camera_id, {"steps": 0, "reps": 0})
                    self.database_manager.queue_step_update(global_id, camera_id, step_data)
                    
                    # Update arm exercises (ML or rule-based)
                    arm_data = arm_metrics.get(global_id, {}).get(camera_id, {})
                    if arm_data:
                        if Config.USE_ML_ARM_TRACKING:
                            # Queue ML arm exercise update
                            self.database_manager.queue_ml_arm_exercise_update(
                                global_id, camera_id, arm_data
                            )
                        else:
                            # Use existing rule-based update
                            if arm_data.get('total_exercise_reps', 0) > 0:
                                self.database_manager.queue_exercise_update(
                                    global_id, camera_id, arm_data
                                )
                    
                    # Update leg/pushup exercises (keep as-is)
                    leg_pushup_data = leg_pushup_metrics.get(global_id, {}).get(camera_id, {})
                    if leg_pushup_data:
                        # Leg exercises
                        if leg_pushup_data.get('total_leg_reps', 0) > 0:
                            muscle_group = leg_pushup_data.get('leg_muscle_group', 'quadriceps')
                            leg_data = {
                                'muscle_group': muscle_group,
                                'total_exercise_reps': leg_pushup_data.get('total_leg_reps', 0),
                                'calories_burned': leg_pushup_data.get('total_leg_calories', 0)
                            }
                            self.database_manager.queue_exercise_update(global_id, camera_id, leg_data)
                        
                        # Pushup exercises
                        if leg_pushup_data.get('total_pushup_reps', 0) > 0:
                            pushup_data = {
                                'total_pushup_reps': leg_pushup_data.get('total_pushup_reps', 0),
                                'pushup_calories': leg_pushup_data.get('total_pushup_calories', 0)
                            }
                            self.database_manager.queue_pushup_exercise(global_id, camera_id, pushup_data)
            
            # Record metrics
            if self.metrics:
                operation_time = time.time() - start_time
                self.metrics.record_database_operation("batch_update", True, operation_time)
            
            # Cache to Redis if available
            if self.redis_manager:
                self._cache_exercise_metrics_to_redis()
                
        except Exception as e:
            print(f"❌ Error updating database metrics: {e}")
            import traceback
            traceback.print_exc()

    def run(self):
        """Main system execution loop with debugging and metrics"""
        print(f"[SYSTEM] Starting enhanced multi-camera processing with FACE PERSISTENCE FIXES:")
        print(f"[INFO] Person detection: ENABLED")
        print(f"[INFO] Face recognition: {Config.DATABASE_PATH}")
        print(f"[INFO] Face persistence: {'ENCRYPTED CACHE' if self._verify_persistent_storage_available() else 'FALLBACK MODE'}")
        print(f"[INFO] Database: {'Enabled' if Config.DB_ENABLE_UPDATES else 'Disabled'}")
        print(f"[INFO] Redis: {'Enabled' if self.redis_manager else 'Disabled'}")
        print(f"[INFO] Celery: {'Enabled' if CELERY_AVAILABLE else 'Disabled'}")
        print(f"[INFO] Daily Metrics: {'ENABLED' if CELERY_AVAILABLE else 'DISABLED'}")
        print(f"[INFO] Prometheus: {'Enabled' if self.metrics else 'Disabled'}")
        
        if self.metrics:
            print(f"[INFO] Metrics server: http://localhost:{getattr(Config, 'PROMETHEUS_PORT', 8000)}/metrics")
            print(f"[INFO] Start Grafana: docker-compose up -d")
            print(f"[INFO] Grafana dashboard: http://localhost:3000 (admin/admin123)")
        
        print(f"[INFO] DEBUG Controls:")
        print(f"[INFO]   'q'=quit+metrics, 'r'=face mappings, 'f'=force face recognition")
        print(f"[INFO]   'c'=check directories, 'e'=encodings status, 'p'=face stats")
        print(f"[INFO]   'd'=PERSISTENCE DEBUG, 's'=sync storage")
        print(f"[INFO]   't'=TEST daily metrics, 'i'=TEST inactivity reminder")
        if self.metrics:
            print(f"[INFO]   'm'=metrics info, 'g'=current stats")
        
        # Start background workers
        additional_threads = self.start_background_workers()
        
        # Start database session
        if self.database_manager:
            time.sleep(5)
            step_metrics = self.exercise_tracker.get_step_metrics()
            #arm_metrics = self.exercise_tracker.get_arm_metrics()
            all_global_ids = set()
            #all_global_ids.update(step_metrics.keys())
            #all_global_ids.update(arm_metrics.keys())
            
            if all_global_ids:
                session_id = self.database_manager.start_session(list(all_global_ids))
                print(f"Started database session: {session_id}")
        
        frame_counter = 0
        db_update_interval = Config.TARGET_FPS * 10
        
        try:
            # Main processing loop
            while self.system_active:
                frame_start = self.perf_monitor.start_frame()
                
                read_start = time.time()
                frames_dict = self.process_main_cameras()
                read_time = time.time() - read_start
                print(f"[TIMING] process_main_cameras: {read_time*1000:.1f}ms")
                
               #self.display_and_record(frames_dict)
                
                # if self.database_manager and frame_counter % db_update_interval == 0:
                #     self.update_database_metrics()

                #self.perf_monitor.end_frame(frame_start)
                frame_counter += 1

                #input_start = time.time()
                if not self.handle_user_input():
                    break
                #input_time = time.time() - input_start
                #print(f"[TIMING] handle_user_input: {input_time*1000:.1f}ms")

                total_time = time.time() - frame_start
                print(f"[TIMING] TOTAL: {total_time*1000:.1f}ms\n")

                # if frame_counter % 1 == 0:
                #     stats = self.perf_monitor.get_live_stats()
                #     print(f"[PERF] FPS: {stats['fps']:.1f} | Frame: {stats['frame_time_ms']:.0f}ms | Speed: {stats['realtime_ratio']:.2f}x | {stats['status']}")         
        except KeyboardInterrupt:
            print("\n[SYSTEM] Interrupted by user")
        
        finally:
            self.shutdown(additional_threads)

    def shutdown(self, additional_threads):
        """Graceful system shutdown with metrics summary"""
        print("[SYSTEM] Shutting down gracefully...")
        
        # CRITICAL: Trigger shutdown metrics before stopping other systems
        if CELERY_AVAILABLE:
            print("[SYSTEM] Triggering final daily summaries for all recognized users...")
            shutdown_task_id = self.trigger_shutdown_metrics_summary()
            if shutdown_task_id:
                print(f"[SYSTEM] Shutdown metrics queued (Task ID: {shutdown_task_id})")
                # Give Celery a few seconds to process the task queue
                print("[SYSTEM] Waiting for metrics tasks to be queued...")
                time.sleep(5)
        
        self.shutdown_flag = True
        self.face_recognition_manager.stop_face_recognition()
        self.system_active = False
        
        print("[SYSTEM] Waiting for background workers...")
        
        # Wait for additional threads
        for thread in additional_threads:
            if thread.is_alive():
                thread.join(timeout=3)
        
        # Finalize exercise tracking
        print("[SYSTEM] Finalizing exercise tracking...")
        self.exercise_tracker.finalize_incomplete_sets()
        
        # Final database update
        if self.database_manager:
            print("[SYSTEM] Final database update...")
            self.database_manager.force_update_all_metrics()
            self.database_manager.stop()
            
        if hasattr(self, 'db_core') and self.db_core:
            self.db_core.close_all_connections()
        # Final Redis cache update
        if self.redis_manager:
            print("[SYSTEM] Final Redis cache update...")
            self._cache_exercise_metrics_to_redis()
        
        # Stop metrics collection
        if self.metrics:
            print("[SYSTEM] Stopping metrics collection...")
            self.metrics.stop_monitoring()
        
        print("[SYSTEM] Cleaning up video resources...")
        self.video_manager.cleanup()
        
        time.sleep(0.5)
        
        print("[SYSTEM] Generating final results...")
        try:
            self.exercise_tracker.print_final_results()
            self.reid_tracker.print_face_recognition_stats()
            self.results_manager.save_results_to_csv()
            self.results_manager.print_processing_summary()
            
            if self.metrics:
                print(f"\n[PROMETHEUS FINAL INFO]")
                print(f"  Metrics were collected and sent to Prometheus")
                print(f"  Check Grafana dashboard for complete analysis")
                print(f"  Metrics server: http://localhost:{getattr(Config, 'PROMETHEUS_PORT', 8000)}/metrics")
            
            print(f"\n[DAILY METRICS FINAL INFO]")
            if CELERY_AVAILABLE:
                print(f"  Daily metrics system: ACTIVE")
                print(f"  Shutdown summaries: QUEUED for all recognized users")
                print(f"  Inactivity monitoring: WAS ACTIVE during session")
            else:
                print(f"  Daily metrics system: INACTIVE (Celery not available)")
            
            print(f"\n[FACE PERSISTENCE FINAL INFO]")
            print(f"  Face encodings persistence: {'ACTIVE' if self._verify_persistent_storage_available() else 'FALLBACK'}")
            print(f"  New face onboardings will persist across system restarts")
            print(f"  Use 'd' key during runtime to debug persistence issues")
                
        except Exception as e:
            print(f"Error generating results: {e}")

def main():
    """Main entry point"""
    print("=" * 80)
    print("ENHANCED EXERCISE TRACKER WITH FACE PERSISTENCE FIXES")
    print("=" * 80)
    
    system = MultiCameraExerciseTrackerWithMetrics()
    system.run()

if __name__ == "__main__":
    main()

    