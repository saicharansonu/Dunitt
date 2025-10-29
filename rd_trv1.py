"""
Enhanced Person re-identification and tracking system with integrated face recognition for CAM1
BEST WORKING VERSION + QUEUE MECHANISM - Maintains all existing logic, adds async queuing
"""
import os
import shutil
import cv2
import datetime
import threading
import time
import queue
from collections import defaultdict
import numpy as np
import datetime
from trackers import SORTTracker
from config import Config
from mmdet.apis import inference_detector
from mmengine.registry import init_default_scope  
from supervision import Detections 
import face_recognition
from pathlib import Path
from gallaeryreid_manager import GalleryReIDManager
# Celery integration for task queuing
try:
    from celery_tasks import send_welcome_message, process_onboarding, generate_metrics_summary
    CELERY_AVAILABLE = True
    print("[REID-CELERY] Celery tasks available - Task queuing ENABLED")
except ImportError:
    CELERY_AVAILABLE = False
    print("[REID-CELERY] Celery tasks not available - Task queuing DISABLED")

# Redis integration for fallback queuing (optional)
try:
    import redis
    import json
    REDIS_AVAILABLE = True
    print("[REID-REDIS] Redis available for fallback queuing")
except ImportError:
    REDIS_AVAILABLE = False
    print("[REID-REDIS] Redis not available")

class EnhancedReIDTracker:
    """Enhanced ReID tracker with integrated face recognition for CAM1 + QUEUE MECHANISM"""

    # Shared global ID counter across all instances
    _shared_global_id_counter = 1
    _global_id_lock = threading.Lock()
    
    def __init__(self, model_manager, utils):
        self.model_manager = model_manager
        self.utils = utils
        
        # Initialize trackers for each camera
        self.trackers = {
            cam_id: SORTTracker(minimum_iou_threshold=0.3, minimum_consecutive_frames=1) 
            for cam_id in Config.get_camera_ids()
        }
        
        # ReID and tracking state - SHARED across all cameras including CAM1
        self.local_to_global = defaultdict(dict)
        self.global_gallery_embeddings = defaultdict(lambda: defaultdict(list))
        self.global_crop_count = defaultdict(lambda: defaultdict(int))
        self.last_global_ids_seen = defaultdict(dict)
        self.current_ids = defaultdict(dict)
        self.last_person_count = defaultdict(int)
        
        # CRITICAL: Add tracking for ongoing merge operations to prevent infinite loops
        self.merging_in_progress = set()  # Track Global IDs currently being merged
        self.merge_lock = threading.Lock()  # Separate lock for merge operations
        
        # Add recent merge history to prevent immediate re-merging
        self.recent_merges = {}  # {(gid1, gid2): timestamp}
        self.merge_cooldown_seconds = 5.0  # Prevent re-merging same IDs for 5 seconds
        
        # Face recognition integration for CAM1 - FIXED VERSION
        self.face_recognition_enabled = True
        self.known_face_encodings = []  # Changed to list format for secure cache
        self.known_face_names = []
        self.global_id_to_username = {}  # Map Global ID to recognized username
        self.username_to_global_id = {}  # Reverse mapping
        self.face_recognition_lock = threading.Lock()
        #self.cam1_face_processing_queue = []  # Queue for face recognition processing
        
        self.face_cascade = None
        self._initialize_haar_cascade()

        # === QUEUE MECHANISM ADDITION ===
        # High-performance async queues (NON-BLOCKING)
        self.messaging_queue = queue.Queue(maxsize=2000)
        self.activity_queue = queue.Queue(maxsize=1000)
        self.face_processing_queue = queue.Queue(maxsize=500)
        
        # Worker control flags
        self.messaging_worker_active = True
        self.activity_worker_active = True
        self.face_worker_active = True
        
        # Tracking state for messaging (lightweight, no locks in main path)
        self.welcome_messages_sent = set()
        self.welcome_task_ids = {}
        self.inactivity_reminders_sent = set()
        self.daily_metrics_sent = set()
        self.user_last_activity = {}
        self.activity_tracking_lock = threading.Lock()
        
        self.cleanup_interval = 60  # 1 minute for testing
        self.cleanup_worker_active = True
        self.last_cleanup_time = time.time()
        self.face_recognition_attempts = {}  # {global_id: attempt_count}
        self.last_seen_time = {}  # {global_id: timestamp}
        
        # Start cleanup worker
        #self.start_gallery_cleanup_worker()
        # Initialize secure persistent face manager
        self.persistent_face_manager = None
        self._initialize_secure_face_manager()
        
        # Load known faces database using secure persistent cache
        self.load_face_database_from_cache()

        # Initialize GalleryReIDManager for persistent folder operations
        self.gallery_manager = GalleryReIDManager(
            gallery_base_dir=Config.GALLERY_DIR,
            similarity_threshold=0.6
        )

        print("[REID-GALLERY] GalleryReIDManager initialized for physical folder merging")

        # Cleanup configuration for removing IDs with insufficient images
        self.cleanup_enabled = True
        self.cleanup_min_age_seconds = 120  
        self.cleanup_min_images = 5 
        self.cleanup_interval = 60 
        self.last_cleanup_time = time.time()
        # Merge queue configuration (prevents memory overload)
        self.merge_queue = queue.Queue(maxsize=100)  # Limit to 100 pending merges
        self.merge_worker_active = True
        self.merge_stats = {
            'total_queued': 0,
            'total_processed': 0,
            'total_dropped': 0,
            'queue_full_count': 0
        }
        print(f"[MERGE-QUEUE] Merge queue initialized (max: 100 pending)")
        # Initialize Redis pubsub for face recognition updates from face_recognition_service
        self.redis_pubsub_client = None
        self.face_recognition_updates_enabled = True
        self._initialize_redis_pubsub()
        # Start face recognition worker for CAM1
        #self.start_face_recognition_worker()
        
        # === START QUEUE WORKERS ===
        self._start_queue_workers()
        
        # Initialize Redis fallback if needed
        self.redis_client = None
        if REDIS_AVAILABLE and not CELERY_AVAILABLE:
            self._initialize_redis_fallback()
        
        print("[ENHANCED-REID] Initialized with SHARED gallery and integrated CAM1 face recognition + QUEUE MECHANISM")

    def _start_queue_workers(self):
        """Start all queue worker threads"""
        # 1. Messaging worker (handles Celery tasks)
        self.messaging_thread = threading.Thread(
            target=self._messaging_worker,
            daemon=True,
            name="MessagingWorker"
        )
        self.messaging_thread.start()
        
        # 2. Activity worker (handles activity tracking)
        self.activity_thread = threading.Thread(
            target=self._activity_worker,
            daemon=True,
            name="ActivityWorker"
        )
        self.activity_thread.start()
        
        # 3. Face recognition subscriber worker (listens to Redis)
        if self.redis_pubsub_client:
            self.face_recognition_subscriber_thread = threading.Thread(
                target=self._face_recognition_subscriber_worker,
                daemon=True,
                name="FaceRecognitionSubscriber"
            )
            self.face_recognition_subscriber_thread.start()
            print("[QUEUE-WORKERS] Face recognition subscriber started")

        # 4. Cleanup worker (removes IDs with insufficient images after min_age)
        self.cleanup_thread = threading.Thread(
            target=self._cleanup_worker,
            daemon=True,
            name="CleanupWorker"
        )
        self.cleanup_thread.start()
        print("[QUEUE-WORKERS] Cleanup worker started")

        # 5. Merge worker (processes merge operations sequentially)
        self.merge_worker_thread = threading.Thread(
            target=self._merge_worker,
            daemon=True,
            name="MergeWorker"
        )
        self.merge_worker_thread.start()
        print("[QUEUE-WORKERS] Merge worker started (single-threaded, memory-safe)")

        print("[QUEUE-WORKERS] All queue workers started")

    def _merge_worker(self):
        """
        Single-threaded merge worker that processes merge operations sequentially
        This prevents memory overload from spawning too many merge threads
        """
        print(f"[MERGE-WORKER] Merge worker started (single-threaded)")
        
        while self.merge_worker_active:
            try:
                # Wait for merge request (blocks until available, timeout 1 second)
                try:
                    merge_request = self.merge_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # Unpack merge request
                source_id = merge_request['source_id']
                target_id = merge_request['target_id']
                source_score = merge_request['source_score']
                target_score = merge_request['target_score']
                
                print(f"[MERGE-WORKER] Processing merge: {source_id} -> {target_id} (queue: {self.merge_queue.qsize()})")
                
                # Perform the merge
                self._execute_merge(source_id, target_id, source_score, target_score)
                
                # Update stats
                self.merge_stats['total_processed'] += 1
                
                # Mark task as done
                self.merge_queue.task_done()
                
            except Exception as e:
                print(f"[MERGE-WORKER] Error processing merge: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)
        
        print("[MERGE-WORKER] Merge worker stopped")

    def _execute_merge(self, source_id, target_id, source_score, target_score):
        """
        Execute the actual merge operation
        This is called by the merge worker (single-threaded)
        """
        try:
            # Get face recognition status
            with self.face_recognition_lock:
                source_has_face = source_id in self.global_id_to_username
                target_has_face = target_id in self.global_id_to_username
                
                source_username = self.global_id_to_username.get(source_id)
                target_username = self.global_id_to_username.get(target_id)
            
            notify_face_service = False
            
            # CASE 1: Both have face recognition
            if source_has_face and target_has_face:
                if source_username != target_username:
                    # DIFFERENT USERS - BLOCK MERGE
                    print(f"[MERGE-BLOCK] ❌ Blocking merge: {source_id}='{source_username}' vs {target_id}='{target_username}'")
                    print(f"[MERGE-BLOCK] These are different people, merge would be incorrect")
                    return  # DON'T MERGE
                else:
                    # SAME USER - Proceed but notify face recognition service
                    print(f"[MERGE-SAME-USER] Both IDs belong to '{source_username}'")
                    notify_face_service = True
            
            # CASE 2: Source has face, target doesn't - REVERSE merge direction
            elif source_has_face and not target_has_face:
                print(f"[MERGE-REVERSE] Source {source_id} has face ('{source_username}'), reversing merge direction")
                source_id, target_id = target_id, source_id  # SWAP
                source_score, target_score = target_score, source_score
                notify_face_service = False
            
            # CASE 3: Target has face, source doesn't - Normal merge
            elif target_has_face and not source_has_face:
                print(f"[MERGE-INTO-FACE] Merging non-recognized ID {source_id} into recognized ID {target_id} ('{target_username}')")
                notify_face_service = False
            
            # Check if merge is safe
            with self.merge_lock:
                if not self.can_merge_ids(source_id, target_id):
                    print(f"[MERGE] Blocked merge (cooldown or already merging): {source_id} -> {target_id}")
                    return
                
                # Mark as merging
                self.merging_in_progress.add(source_id)
                self.merging_in_progress.add(target_id)
                
                # Record merge in history
                merge_key = tuple(sorted([source_id, target_id]))
                self.recent_merges[merge_key] = time.time()
            
            try:
                print(f"[MERGE] Starting physical merge: {source_id} -> {target_id}")
                
                # PHYSICAL FOLDER MERGE using GalleryReIDManager
                success = self.gallery_manager.merge_global_ids(
                    source_id=source_id,
                    target_id=target_id,
                    reason=f"reid_similarity_{source_score:.3f}"
                )
                
                if success:
                    print(f"[MERGE] ✓ Physical folders merged: {source_id} -> {target_id}")
                    
                    # Update runtime state
                    with self.face_recognition_lock:
                        # Handle face recognition mappings
                        if source_id in self.global_id_to_username:
                            username = self.global_id_to_username[source_id]
                            
                            if target_id in self.global_id_to_username:
                                existing_username = self.global_id_to_username[target_id]
                                if existing_username != username:
                                    print(f"[MERGE] Face conflict: keeping '{existing_username}'")
                            else:
                                # Transfer face mapping
                                self.global_id_to_username[target_id] = username
                                self.username_to_global_id[username] = target_id
                                print(f"[MERGE] Transferred face: '{username}' -> {target_id}")
                            
                            # Remove obsolete mapping
                            del self.global_id_to_username[source_id]
                    
                    # Update runtime tracking state
                    self._update_runtime_after_merge(source_id, target_id)
                    
                    # Notify face recognition service if needed
                    if notify_face_service and source_username:
                        self._notify_face_recognition_service_about_merge(
                            obsolete_id=source_id,
                            canonical_id=target_id,
                            username=source_username
                        )
                else:
                    print(f"[MERGE] ✗ Physical merge failed: {source_id} -> {target_id}")
                
            finally:
                # Always remove from merging_in_progress
                with self.merge_lock:
                    self.merging_in_progress.discard(source_id)
                    self.merging_in_progress.discard(target_id)
        
        except Exception as e:
            print(f"[MERGE] Error during merge {source_id} -> {target_id}: {e}")
            import traceback
            traceback.print_exc()
    def _cleanup_worker(self):
        """
        Background worker that removes IDs with insufficient images
        Only removes IDs that are:
        1. Older than min_age (5 minutes)
        2. Have < min_images (5 images total)
        3. NOT face-recognized
        4. NOT currently being merged
        """
        print(f"[CLEANUP] Cleanup worker started")
        print(f"[CLEANUP] Config: min_age={self.cleanup_min_age_seconds}s, min_images={self.cleanup_min_images}")
        
        while self.cleanup_enabled:
            try:
                current_time = time.time()
                elapsed = current_time - self.last_cleanup_time
                
                if elapsed >= self.cleanup_interval:
                    print(f"[CLEANUP] Starting cleanup check...")
                    cleaned_count = self._perform_cleanup()
                    
                    self.cleanup_stats['last_cleanup_count'] = cleaned_count
                    self.cleanup_stats['last_cleanup_time'] = datetime.datetime.now().isoformat()
                    self.cleanup_stats['total_cleaned'] += cleaned_count
                    
                    self.last_cleanup_time = current_time
                    print(f"[CLEANUP] Cleanup complete: removed {cleaned_count} IDs")
                
                time.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                print(f"[CLEANUP] Worker error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(30)
        
        print("[CLEANUP] Cleanup worker stopped")

    def _perform_cleanup(self):
        """
        Execute cleanup: remove IDs with insufficient images after min_age
        Returns: Number of IDs cleaned up
        """
        cleaned_ids = []
        current_time = time.time()
        
        # Get all global IDs from gallery
        gallery_ids = list(self.gallery_manager.global_embeddings.keys())
        
        print(f"[CLEANUP] Checking {len(gallery_ids)} global IDs for cleanup...")
        
        for global_id in gallery_ids:
            try:
                # Skip if ID is being merged
                if global_id in self.merging_in_progress:
                    continue
                
                # Skip if ID is face-recognized (NEVER delete recognized users)
                with self.face_recognition_lock:
                    if global_id in self.global_id_to_username:
                        continue
                
                # Load metadata to check age
                metadata = self.gallery_manager._load_metadata(global_id)
                created_at_str = metadata.get('created_at')
                
                if not created_at_str:
                    # No creation time - skip for safety
                    continue
                
                # Parse creation time
                try:
                    created_at = datetime.datetime.fromisoformat(created_at_str)
                    age_seconds = (datetime.datetime.now() - created_at).total_seconds()
                except Exception as e:
                    print(f"[CLEANUP] Failed to parse timestamp for ID {global_id}: {e}")
                    continue
                
                # Check if ID is old enough
                if age_seconds < self.cleanup_min_age_seconds:
                    continue  # Too young, give it more time
                
                # Count total images across all cameras
                total_images = self._count_total_images_for_id(global_id)
                
                # Check if below threshold
                if total_images < self.cleanup_min_images:
                    print(f"[CLEANUP] ID {global_id}: age={age_seconds:.0f}s, images={total_images} → DELETING")
                    
                    # Delete the ID
                    success = self._delete_global_id_safe(global_id)
                    
                    if success:
                        cleaned_ids.append(global_id)
                        print(f"[CLEANUP] ✓ Deleted ID {global_id}")
                    else:
                        print(f"[CLEANUP] ✗ Failed to delete ID {global_id}")
            
            except Exception as e:
                print(f"[CLEANUP] Error processing ID {global_id}: {e}")
                continue
        
        return len(cleaned_ids)

    def _count_total_images_for_id(self, global_id):
        """
        Count total images for a global ID across all cameras
        Only counts actual image files, not .npy embeddings
        """
        IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
        total = 0
        
        id_dir = self.gallery_manager._get_global_id_dir(global_id)
        
        if not id_dir.exists():
            return 0
        
        # Iterate through camera folders
        for cam_dir in id_dir.iterdir():
            if not cam_dir.is_dir():
                continue
            
            # Count image files in this camera folder
            for file_path in cam_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    total += 1
        
        return total

    def _delete_global_id_safe(self, global_id):
        """
        Safely delete a global ID from both gallery and runtime state
        Returns: True if successful, False otherwise
        """
        try:
            # Delete from gallery (physical folders)
            self.gallery_manager._delete_global_id(global_id)
            
            # Delete from runtime state
            with self.face_recognition_lock:
                # Remove from embeddings
                if global_id in self.global_gallery_embeddings:
                    del self.global_gallery_embeddings[global_id]
                
                # Remove from crop counts
                if global_id in self.global_crop_count:
                    del self.global_crop_count[global_id]
                
                # Remove from tracking state
                for cam_id in list(self.local_to_global.keys()):
                    locals_to_remove = [
                        local_id for local_id, gid in self.local_to_global[cam_id].items()
                        if gid == global_id
                    ]
                    for local_id in locals_to_remove:
                        del self.local_to_global[cam_id][local_id]
                
                for cam_id in list(self.last_global_ids_seen.keys()):
                    locals_to_remove = [
                        local_id for local_id, gid in self.last_global_ids_seen[cam_id].items()
                        if gid == global_id
                    ]
                    for local_id in locals_to_remove:
                        del self.last_global_ids_seen[cam_id][local_id]
                
                for cam_id in list(self.current_ids.keys()):
                    locals_to_remove = [
                        local_id for local_id, gid in self.current_ids[cam_id].items()
                        if gid == global_id
                    ]
                    for local_id in locals_to_remove:
                        del self.current_ids[cam_id][local_id]
            
            return True
            
        except Exception as e:
            print(f"[CLEANUP] Error deleting ID {global_id}: {e}")
            import traceback
            traceback.print_exc()
            return False
    def _initialize_redis_fallback(self):
        """Initialize Redis client for fallback queuing if Celery unavailable"""
        try:
            self.redis_client = redis.Redis(
                host=getattr(Config, 'REDIS_HOST', 'localhost'),
                port=getattr(Config, 'REDIS_PORT', 6379),
                db=getattr(Config, 'REDIS_DB', 0),
                password=getattr(Config, 'REDIS_PASSWORD', None),
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            self.redis_client.ping()
            print("[REDIS-FALLBACK] Connection established for fallback queuing")
        except Exception as e:
            print(f"[REDIS-FALLBACK] Failed to connect: {e}")
            self.redis_client = None

    def _initialize_haar_cascade(self):
        """Initialize Haar cascade for fast face detection"""
        try:
            # Load the frontal face cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self.face_cascade.empty():
                print("[HAAR-INIT] Failed to load frontal face cascade")
                self.face_cascade = None
            else:
                print("[HAAR-INIT] Haar cascade loaded successfully")
                
        except Exception as e:
            print(f"[HAAR-INIT] Error loading Haar cascade: {e}")
            self.face_cascade = None

    def _initialize_secure_face_manager(self):
        """Initialize the secure persistent face manager"""
        try:
            print("[REID-FACE] Initializing secure persistent face encoding cache...")
            
            from persistent_face_manager import SecurePersistentFaceEncodingManager
            
            self.persistent_face_manager = SecurePersistentFaceEncodingManager(
                known_faces_dir=str(Config.DATABASE_PATH),
                encodings_cache_dir=str(Config.ENCRYPTED_CACHE_PATH),
                encryption_password=None,
                auto_update=False,
                cache_expiry_days=30
            )
            
            # Get cache info to verify
            cache_info = self.persistent_face_manager.get_cache_info()
            print(f"[REID-FACE] Secure cache status: {cache_info.get('status')}")
            print(f"[REID-FACE] Total encodings: {cache_info.get('total_encodings', 0)}")
            print(f"[REID-FACE] Unique people: {cache_info.get('unique_people', 0)}")
            
        except Exception as e:
            print(f"[REID-FACE] Failed to initialize secure face manager: {e}")
            import traceback
            traceback.print_exc()
            self.persistent_face_manager = None
            
    def start_gallery_cleanup_worker(self):
        """Start the gallery cleanup worker thread"""
        cleanup_thread = threading.Thread(
            target=self.gallery_cleanup_worker,
            daemon=True,
            name="GalleryCleanupWorker"
        )
        cleanup_thread.start()
        print(f"[CLEANUP] Gallery cleanup worker started (every {self.cleanup_interval}s)")
        return cleanup_thread

    def gallery_cleanup_worker(self):
        """Background worker for gallery cleanup - runs every minute"""
        print("[CLEANUP-WORKER] Started - Running every 1 minute for testing")
        
        while self.cleanup_worker_active:
            try:
                time.sleep(self.cleanup_interval)
                
                print(f"\n[CLEANUP] Running at {datetime.datetime.now().strftime('%H:%M:%S')}")
                
                # 1. Try face recognition for unrecognized CAM1 IDs
                #self.retry_face_recognition_for_cam1()
                
                # 2. Remove inactive IDs
                self.remove_inactive_ids()
                
                print(f"[CLEANUP] Gallery size: {len(self.global_gallery_embeddings)}\n")
                
            except Exception as e:
                print(f"[CLEANUP-WORKER] Error: {e}")
                time.sleep(5)
        
        print("[CLEANUP-WORKER] Stopped")

    # def retry_face_recognition_for_cam1(self):
    #     """Retry face recognition for IDs with CAM1 but no username"""
    #     for global_id in list(self.global_gallery_embeddings.keys()):
    #         # Skip if being merged or already recognized
    #         if global_id in self.merging_in_progress or global_id in self.global_id_to_username:
    #             continue
            
    #         # Check if has CAM1 data
    #         if "cam1" not in self.global_gallery_embeddings[global_id]:
    #             continue
                
    #         # Check retry attempts (max 3)
    #         attempts = self.face_recognition_attempts.get(global_id, 0)
    #         if attempts >= 3:
    #             continue
            
    #         print(f"[CLEANUP] Retrying face recognition for ID {global_id} (attempt {attempts + 1})")
            
    #         # Get CAM1 crops and try recognition
    #         cam1_crops = self.get_cam1_crops_for_global_id(global_id)
    #         if cam1_crops:
    #             recognized_name, confidence = self.process_cam1_face_recognition(global_id, cam1_crops)
                
    #             if recognized_name and confidence > 0.6:
    #                 self.assign_username_to_global_id(global_id, recognized_name, confidence)
    #                 print(f"[CLEANUP] ✓ Recognized ID {global_id} as '{recognized_name}'")
    #             else:
    #                 self.face_recognition_attempts[global_id] = attempts + 1

    def remove_inactive_ids(self):
        """Remove IDs based on inactivity"""
        current_time = time.time()
        removed_count = 0
        
        # Update last seen times from current tracking
        for cam_id, local_to_global in self.current_ids.items():
            for local_id, global_id in local_to_global.items():
                self.last_seen_time[global_id] = current_time
        
        # Check each ID for removal
        for global_id in list(self.global_gallery_embeddings.keys()):
            if global_id in self.merging_in_progress:
                continue
            
            # Get minutes since last seen
            last_seen = self.last_seen_time.get(global_id, current_time)
            minutes_inactive = (current_time - last_seen) / 60
            
            # Determine retention time
            if global_id in self.global_id_to_username:
                max_inactive_minutes = 1440  # 24 hours for recognized
            elif "cam1" in self.global_gallery_embeddings[global_id]:
                max_inactive_minutes = 120   # 2 hours for unrecognized with cam1
            else:
                max_inactive_minutes = 30    # 30 minutes for no cam1
            
            # Remove if inactive too long
            if minutes_inactive > max_inactive_minutes:
                print(f"[CLEANUP] Removing ID {global_id} (inactive {minutes_inactive:.0f}m)")
                self.remove_global_id(global_id)
                removed_count += 1
        
        if removed_count > 0:
            print(f"[CLEANUP] Removed {removed_count} inactive IDs")

    def remove_global_id(self, global_id):
        """Remove a global ID completely from the system"""
        # Remove from main structures
        if global_id in self.global_gallery_embeddings:
            del self.global_gallery_embeddings[global_id]
        
        if global_id in self.global_crop_count:
            del self.global_crop_count[global_id]
        
        # Remove from face recognition
        with self.face_recognition_lock:
            if global_id in self.global_id_to_username:
                username = self.global_id_to_username[global_id]
                del self.global_id_to_username[global_id]
                if username in self.username_to_global_id:
                    del self.username_to_global_id[username]
        
        # Clean up tracking dictionaries
        for d in [self.last_seen_time, self.face_recognition_attempts, self.user_last_activity]:
            if global_id in d:
                del d[global_id]
        
        # Remove gallery folder
        gallery_path = os.path.join(Config.GALLERY_DIR, f"id_{global_id}")
        if os.path.exists(gallery_path):
            try:
                shutil.rmtree(gallery_path)
            except:
                pass
    def load_face_database_from_cache(self):
        """Load known faces from secure persistent cache - FIXED VERSION"""
        if not self.persistent_face_manager:
            print("[REID-FACE] No secure face manager - face recognition disabled")
            return
        
        print("[REID-FACE] Loading face encodings from secure persistent cache...")
        
        try:
            # Get encodings from secure cache
            encodings, names = self.persistent_face_manager.get_encodings()
            
            if not encodings or not names:
                print("[REID-FACE] No face encodings found in secure cache")
                return
            
            # Store in the format expected by face recognition
            self.known_face_encodings = encodings
            self.known_face_names = names
            
            # Get unique people for reporting
            unique_people = list(set(names))
            
            print(f"[REID-FACE] Loaded {len(encodings)} encodings from secure cache")
            print(f"[REID-FACE] {len(unique_people)} people in database: {unique_people}")
            print("[REID-FACE] Face recognition ready with secure persistent cache!")
            
        except Exception as e:
            print(f"[REID-FACE] Error loading from secure cache: {e}")
            import traceback
            traceback.print_exc()
            self.known_face_encodings = []
            self.known_face_names = []

    # ============= QUEUE HELPER METHODS (NON-BLOCKING) =============
    
    def _queue_welcome_message(self, global_id, username, confidence):
        """Queue welcome message without blocking"""
        try:
            event = {
                'type': 'welcome',
                'global_id': global_id,
                'username': username,
                'confidence': confidence,
                'timestamp': time.time()
            }
            self.messaging_queue.put_nowait(event)
        except queue.Full:
            print(f"[MESSAGING] Queue full, dropping welcome for {username}")

    def _queue_activity_update(self, global_id):
        """Queue activity update without blocking"""
        try:
            event = {
                'global_id': global_id,
                'timestamp': time.time()
            }
            self.activity_queue.put_nowait(event)
        except queue.Full:
            pass  # Drop activity events if queue is full (not critical)

    def update_user_activity(self, global_id):
        """Update last activity timestamp for a user"""
        with self.activity_tracking_lock:
            self.user_last_activity[global_id] = time.time()
            # Remove from inactivity reminders if they become active again
            self.inactivity_reminders_sent.discard(global_id)

    # ============= QUEUE WORKERS =============
    
    def _messaging_worker(self):
        """Background worker for processing messaging events"""
        print("[MESSAGING-WORKER] Started")
        
        while self.messaging_worker_active:
            try:
                # Wait for messaging events
                event = self.messaging_queue.get(timeout=1.0)
                
                if event['type'] == 'welcome':
                    self._process_welcome_event(event)
                elif event['type'] == 'onboarding':
                    self._process_onboarding_event(event)
                elif event['type'] == 'metrics':
                    self._process_metrics_event(event)
                elif event['type'] == 'inactivity':
                    self._process_inactivity_event(event)
                
                self.messaging_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[MESSAGING-WORKER] Error: {e}")
                time.sleep(1)
        
        print("[MESSAGING-WORKER] Stopped")

    def _activity_worker(self):
        """Background worker for activity tracking"""
        print("[ACTIVITY-WORKER] Started")
        
        while self.activity_worker_active:
            try:
                # Batch process activity events
                events_processed = 0
                while events_processed < 50:  # Process in batches
                    try:
                        event = self.activity_queue.get_nowait()
                        with self.activity_tracking_lock:
                            self.user_last_activity[event['global_id']] = event['timestamp']
                            # Remove from inactivity reminders if they become active again
                            self.inactivity_reminders_sent.discard(event['global_id'])
                        events_processed += 1
                        self.activity_queue.task_done()
                    except queue.Empty:
                        break
                
                # Check for inactivity every 30 seconds
                current_time = time.time()
                if int(current_time) % 30 == 0:
                    self._check_inactivity(current_time)
                
                time.sleep(2)  # Check every 2 seconds
                
            except Exception as e:
                print(f"[ACTIVITY-WORKER] Error: {e}")
                time.sleep(5)
        
        print("[ACTIVITY-WORKER] Stopped")

    def _check_inactivity(self, current_time):
        """Check for user inactivity and queue reminders"""
        inactivity_threshold = 15 * 60  # 15 minutes
        
        with self.activity_tracking_lock:
            for global_id, last_activity in list(self.user_last_activity.items()):
                # Skip if we don't have face recognition for this user
                if global_id not in self.global_id_to_username:
                    continue
                
                # Check if user has been inactive for more than 15 minutes
                inactive_seconds = current_time - last_activity
                
                if (inactive_seconds > inactivity_threshold and 
                    global_id not in self.inactivity_reminders_sent):
                    
                    username = self.global_id_to_username[global_id]
                    inactive_minutes = int(inactive_seconds // 60)
                    
                    # Queue inactivity reminder
                    try:
                        event = {
                            'type': 'inactivity',
                            'global_id': global_id,
                            'username': username,
                            'inactive_minutes': inactive_minutes
                        }
                        self.messaging_queue.put_nowait(event)
                        self.inactivity_reminders_sent.add(global_id)
                        print(f"[INACTIVITY-TRIGGER] {username} inactive for {inactive_minutes} minutes")
                    except queue.Full:
                        print(f"[INACTIVITY] Queue full, dropping reminder for {username}")

    # ============= MESSAGE PROCESSING METHODS =============
    
    def _process_welcome_event(self, event):
        """Process welcome message event"""
        global_id = event['global_id']
        username = event['username']
        confidence = event['confidence']
        
        # Check if already sent
        if global_id in self.welcome_messages_sent:
            return
        
        self.welcome_messages_sent.add(global_id)
        
        if CELERY_AVAILABLE:
            try:
                task_result = send_welcome_message.delay(
                    user_name=username,
                    global_id=global_id,
                    confidence=confidence,
                    recognition_time=datetime.datetime.now().isoformat(),
                    recognition_method='ENHANCED-REID-QUEUE'
                )
                
                self.welcome_task_ids[global_id] = {
                    'task_id': task_result.id,
                    'username': username,
                    'queued_at': datetime.datetime.now().isoformat(),
                    'status': 'queued'
                }
                
                print(f"[MESSAGING] Welcome queued for '{username}' (Task ID: {task_result.id})")
                
            except Exception as e:
                print(f"[MESSAGING] Welcome failed for '{username}': {e}")
                self.welcome_messages_sent.discard(global_id)
                if self.redis_client:
                    self._fallback_to_redis_welcome(global_id, username, confidence)
        else:
            if self.redis_client:
                self._fallback_to_redis_welcome(global_id, username, confidence)
            else:
                print(f"[MESSAGING] Would send welcome to '{username}' (no messaging system)")

    def _process_inactivity_event(self, event):
        """Process inactivity reminder event"""
        global_id = event['global_id']
        username = event['username']
        inactive_minutes = event['inactive_minutes']
        
        if CELERY_AVAILABLE:
            try:
                from celery_tasks import send_inactivity_reminder
                task_result = send_inactivity_reminder.delay(
                    user_name=username,
                    global_id=global_id,
                    inactive_minutes=inactive_minutes
                )
                print(f"[MESSAGING] Inactivity reminder queued for {username} (Task: {task_result.id})")
            except Exception as e:
                print(f"[MESSAGING] Inactivity reminder failed for {username}: {e}")

    def _process_onboarding_event(self, event):
        """Process onboarding event"""
        username = event['username']
        global_id = event['global_id']
        onboarding_data = event['onboarding_data']
        
        if CELERY_AVAILABLE:
            try:
                task_result = process_onboarding.delay(
                    user_name=username,
                    global_id=global_id,
                    onboarding_data=onboarding_data
                )
                print(f"[MESSAGING] Onboarding queued for '{username}' (Task ID: {task_result.id})")
            except Exception as e:
                print(f"[MESSAGING] Onboarding failed for '{username}': {e}")

    def _process_metrics_event(self, event):
        """Process metrics event"""
        username = event['username']
        global_id = event['global_id']
        period_days = event['period_days']
        
        if CELERY_AVAILABLE:
            try:
                task_result = generate_metrics_summary.delay(
                    user_name=username,
                    global_id=global_id,
                    period_days=period_days
                )
                print(f"[MESSAGING] Metrics queued for '{username}' (Task ID: {task_result.id})")
            except Exception as e:
                print(f"[MESSAGING] Metrics failed for '{username}': {e}")

    def _fallback_to_redis_welcome(self, global_id, username, confidence):
        """Fallback to Redis list operations if Celery unavailable"""
        try:
            welcome_data = {
                'message_type': 'welcome',
                'user_name': username,
                'global_id': global_id,
                'confidence': confidence,
                'recognition_time': datetime.datetime.now().isoformat(),
                'recognition_method': 'ENHANCED-REID-QUEUE'
            }
            
            queue_item = {
                'id': f"reid_whatsapp_queue_{int(time.time()*1000)}",
                'timestamp': datetime.datetime.now().isoformat(),
                'data': welcome_data
            }
            
            self.redis_client.lpush('reid_whatsapp_queue', json.dumps(queue_item))
            print(f"[REDIS-FALLBACK] Welcome queued for '{username}' via Redis fallback")
            return True
            
        except Exception as e:
            print(f"[REDIS-FALLBACK] Failed to queue welcome via Redis: {e}")
            return False

    # ============= ORIGINAL REID METHODS (UNCHANGED CORE LOGIC) =============

    def can_merge_ids(self, id1, id2):
        """
        Check if two IDs can be safely merged
        Prevents infinite loops and respects merge cooldown
        """
        # Check if either ID is already being merged
        if id1 in self.merging_in_progress or id2 in self.merging_in_progress:
            return False
        
        # Check merge cooldown (prevent re-merging same pair within 5 seconds)
        merge_key = tuple(sorted([id1, id2]))
        if merge_key in self.recent_merges:
            last_merge_time = self.recent_merges[merge_key]
            elapsed = time.time() - last_merge_time
            if elapsed < self.merge_cooldown_seconds:
                return False
        
        # Check if either ID has been deleted (not in gallery)
        if (id1 not in self.global_gallery_embeddings or 
            id2 not in self.global_gallery_embeddings):
            return False
        
        return True


    def match_reid_global(self, emb):
        """Match embedding against global gallery with physical folder merging"""
        best_score, best_global_id = -1, None
        candidate_matches = []  # Store all matches above threshold
        
        # CRITICAL FIX: Iterate over keys list (snapshot) to avoid "dictionary changed during iteration"
        global_ids_snapshot = list(self.global_gallery_embeddings.keys())
        
        for gid in global_ids_snapshot:
            # Skip if ID was deleted during iteration
            if gid not in self.global_gallery_embeddings:
                continue
                
            # Skip IDs that are currently being merged
            if gid in self.merging_in_progress:
                continue
            
            cam_dict = self.global_gallery_embeddings[gid]
            max_score_for_gid = -1
            
            for cam_embs in cam_dict.values():
                for stored_emb in cam_embs:
                    try:
                        sim = np.dot(emb, stored_emb) / (np.linalg.norm(emb) * np.linalg.norm(stored_emb))
                        if sim > Config.REID_SIM_THRESHOLD:
                            max_score_for_gid = max(max_score_for_gid, sim)
                    except Exception as e:
                        # Handle any numerical errors gracefully
                        continue
            
            if max_score_for_gid > Config.REID_SIM_THRESHOLD:
                candidate_matches.append((gid, max_score_for_gid))
        
        if not candidate_matches:
            return None
        
        # Sort by score and return the best match
        candidate_matches.sort(key=lambda x: x[1], reverse=True)
        best_global_id, best_score = candidate_matches[0]
        
        # If there are multiple strong matches, trigger physical merge
        if len(candidate_matches) > 1:
            second_best_gid, second_best_score = candidate_matches[1]
            score_diff = best_score - second_best_score
            
            # If scores are very close (< 0.05 difference), merge them
            if score_diff < 0.05:  # Very close scores = same person
                final_gid = min(best_global_id, second_best_gid)
                other_gid = max(best_global_id, second_best_gid)
                
                print(f"[REID-MATCH] Close match scores: {best_global_id}={best_score:.3f}, {second_best_gid}={second_best_score:.3f}")
                print(f"[REID-MATCH] Selecting lower ID: {final_gid}, merging with {other_gid}")
                
                # TRIGGER PHYSICAL FOLDER MERGE (non-blocking)
                self._trigger_physical_merge_async(other_gid, final_gid, best_score, second_best_score)
                
                return final_gid
            else:
                return best_global_id
        
        return best_global_id
    
    def _delayed_merge_if_appropriate(self, obsolete_gid, canonical_gid):
        """Perform delayed merge with additional safety checks"""
        time.sleep(1.0)  # Small delay to let current processing complete
        
        with self.merge_lock:
            # Double-check that merge is still appropriate
            if not self.can_merge_ids(obsolete_gid, canonical_gid):
                return
            
            # Check if both IDs still exist and have embeddings
            if (obsolete_gid not in self.global_gallery_embeddings or 
                canonical_gid not in self.global_gallery_embeddings):
                return
            
            # Check if IDs are different
            if obsolete_gid == canonical_gid:
                return
            
            print(f"[DELAYED-MERGE] Performing delayed merge: {obsolete_gid} -> {canonical_gid}")
            self.merge_global_ids_with_face_cleanup(obsolete_gid, canonical_gid)

    def recognize_face_in_image(self, image, min_confidence=0.6):
        """Recognize face in a single image using secure persistent cache"""
        try:
            # Check if we have loaded encodings
            if not self.known_face_encodings or not self.known_face_names:
                return None, 0.0
            
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            
            # Find face encodings in the image
            face_encodings = face_recognition.face_encodings(rgb_image)
            
            if not face_encodings:
                return None, 0.0
            
            # Use the first face encoding
            unknown_encoding = face_encodings[0]
            
            # Compare with known faces from secure cache
            matches = face_recognition.compare_faces(self.known_face_encodings, unknown_encoding, tolerance=0.6)
            face_distances = face_recognition.face_distance(self.known_face_encodings, unknown_encoding)
            
            if True in matches:
                # Find the best match
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    user_name = self.known_face_names[best_match_index]
                    confidence = 1.0 - face_distances[best_match_index]  # Convert distance to confidence
                    
                    if confidence > min_confidence:
                        return user_name, confidence
            
            return None, 0.0
            
        except Exception as e:
            print(f"[REID-FACE] Error recognizing face: {e}")
            return None, 0.0

    # def process_cam1_face_recognition(self, global_id, cam1_crops):
    #     """Process face recognition for a Global ID using its CAM1 crops"""
    #     if not self.face_recognition_enabled or not self.persistent_face_manager:
    #         return None, 0.0
        
    #     print(f"[REID-FACE] Processing face recognition for Global ID {global_id} with {len(cam1_crops)} CAM1 crops")
        
    #     recognition_results = []
        
    #     # Process each crop
    #     for i, crop in enumerate(cam1_crops):
    #         if crop is None or crop.size == 0:
    #             continue
            
    #         # Try to recognize face in this crop
    #         recognized_name, confidence = self.recognize_face_in_image(crop)
            
    #         if recognized_name and confidence > 0.6:  # Minimum confidence threshold
    #             recognition_results.append({
    #                 'name': recognized_name,
    #                 'confidence': confidence,
    #                 'crop_index': i
    #             })
    #             print(f"[REID-FACE] Crop {i}: Recognized '{recognized_name}' with confidence {confidence:.3f}")
        
    #     if not recognition_results:
    #         print(f"[REID-FACE] No faces recognized for Global ID {global_id}")
    #         return None, 0.0
        
    #     # Find the best recognition result
    #     best_result = max(recognition_results, key=lambda x: x['confidence'])
    #     best_name = best_result['name']
    #     best_confidence = best_result['confidence']
        
    #     # Check if we have multiple strong matches for the same person
    #     same_person_results = [r for r in recognition_results if r['name'] == best_name]
    #     avg_confidence = np.mean([r['confidence'] for r in same_person_results])
        
    #     print(f"[REID-FACE] Best match for Global ID {global_id}: '{best_name}' with confidence {best_confidence:.3f} (avg: {avg_confidence:.3f}, {len(same_person_results)} matches)")
        
    #     return best_name, avg_confidence

    def assign_username_to_global_id(self, global_id, username, confidence):
        """Assign a username to a Global ID with thread safety + QUEUE welcome message"""
        with self.face_recognition_lock:
            is_new_assignment = global_id not in self.global_id_to_username
            
            # Check if this username is already assigned to another Global ID
            if username in self.username_to_global_id:
                existing_global_id = self.username_to_global_id[username]
                if existing_global_id != global_id:
                    print(f"[REID-FACE] WARNING: '{username}' already assigned to Global ID {existing_global_id}")
                    
                    # CRITICAL FIX: Check if merge is safe before attempting
                    if self.can_merge_ids(global_id, existing_global_id):
                        print(f"[REID-FACE] Merging Global ID {global_id} -> Global ID {existing_global_id}")
                        self.merge_global_ids_with_face_cleanup(global_id, existing_global_id)
                        return existing_global_id
                    else:
                        print(f"[REID-FACE] Cannot merge {global_id} -> {existing_global_id} (prevention active)")
                        # Keep the existing assignment
                        return existing_global_id
            
            # Check if this Global ID already has a different username
            if global_id in self.global_id_to_username:
                existing_username = self.global_id_to_username[global_id]
                if existing_username != username:
                    print(f"[REID-FACE] WARNING: Global ID {global_id} already assigned to '{existing_username}'")
                    print(f"[REID-FACE] Keeping existing assignment: '{existing_username}'")
                    return global_id
            
            # Assign the username
            self.global_id_to_username[global_id] = username
            self.username_to_global_id[username] = global_id
            
            print(f"[REID-FACE] Assigned Global ID {global_id} -> '{username}' (confidence: {confidence:.3f})")
            
            # QUEUE ADDITION: Queue welcome message (non-blocking)
            if is_new_assignment:
                self._queue_welcome_message(global_id, username, confidence)
            
            return global_id

    # def get_cam1_crops_for_global_id(self, global_id):
    #     """Get saved crop images for a Global ID from CAM1"""
    #     cam1_crops = []
    #     person_dir = os.path.join(Config.GALLERY_DIR, f"id_{global_id}", "cam1")
        
    #     if os.path.exists(person_dir):
    #         for crop_file in sorted(os.listdir(person_dir)):
    #             if crop_file.endswith('.jpg'):
    #                 crop_path = os.path.join(person_dir, crop_file)
    #                 crop = cv2.imread(crop_path)
    #                 if crop is not None:
    #                     cam1_crops.append(crop)
        
    #     return cam1_crops

    # def face_recognition_worker(self):
    #     """Background worker for processing face recognition on CAM1 crops"""
    #     print("[REID-FACE] Face recognition worker started for CAM1 (using secure cache)")
        
    #     processed_global_ids = set()  # Track which Global IDs we've already processed
        
    #     while self.face_recognition_enabled:
    #         try:
    #             # Check for new Global IDs that have CAM1 data
    #             current_global_ids = set(self.global_gallery_embeddings.keys())
    #             new_global_ids = []
                
    #             for global_id in current_global_ids:
    #                 # Skip IDs that are being merged
    #                 if global_id in self.merging_in_progress:
    #                     continue
                        
    #                 # Check if this Global ID has CAM1 data and hasn't been processed
    #                 if (global_id not in processed_global_ids and 
    #                     "cam1" in self.global_gallery_embeddings[global_id] and
    #                     len(self.global_gallery_embeddings[global_id]["cam1"]) > 0):
                        
    #                     # Check if it already has a face recognition assignment
    #                     with self.face_recognition_lock:
    #                         if global_id not in self.global_id_to_username:
    #                             new_global_ids.append(global_id)
                
    #             # Process new Global IDs
    #             for global_id in new_global_ids:
    #                 # Double-check it still exists and isn't being merged
    #                 if global_id in self.merging_in_progress or global_id not in self.global_gallery_embeddings:
    #                     continue
                        
    #                 print(f"[REID-FACE] Processing new Global ID {global_id} for face recognition")
                    
    #                 # Get CAM1 crops for this Global ID
    #                 cam1_crops = self.get_cam1_crops_for_global_id(global_id)
                    
    #                 if cam1_crops:
    #                     # Process face recognition
    #                     recognized_name, confidence = self.process_cam1_face_recognition(global_id, cam1_crops)
                        
    #                     if recognized_name and confidence > 0.6:
    #                         # Assign username to Global ID (this will queue welcome message)
    #                         final_global_id = self.assign_username_to_global_id(global_id, recognized_name, confidence)
    #                         processed_global_ids.add(final_global_id)
                            
    #                         # If IDs were merged, also mark the merged ID as processed
    #                         if final_global_id != global_id:
    #                             processed_global_ids.add(global_id)
    #                     else:
    #                         print(f"[REID-FACE] No confident face recognition for Global ID {global_id}")
    #                         processed_global_ids.add(global_id)  # Mark as processed to avoid repeated attempts
    #                 else:
    #                     print(f"[REID-FACE] No CAM1 crops found for Global ID {global_id}")
    #                     processed_global_ids.add(global_id)
                
    #             # Sleep before checking again
    #             time.sleep(2)  # Check every 2 seconds for new Global IDs
                
    #         except Exception as e:
    #             print(f"[REID-FACE] Worker error: {e}")
    #             import traceback
    #             traceback.print_exc()
    #             time.sleep(5)  # Wait longer on error
        
    #     print("[REID-FACE] Face recognition worker stopped")

    # def start_face_recognition_worker(self):
    #     """Start the face recognition worker thread"""
    #     if not self.persistent_face_manager:
    #         print("[REID-FACE] Secure face manager not available - face recognition worker not started")
    #         return None
            
    #     face_worker_thread = threading.Thread(
    #         target=self.face_recognition_worker,
    #         daemon=True
    #     )
    #     face_worker_thread.start()
    #     print("[REID-FACE] Face recognition worker thread started (using secure cache)")
    #     return face_worker_thread

    def stop_face_recognition(self):
        """Stop face recognition processing"""
        self.face_recognition_enabled = False
        self.face_recognition_updates_enabled = False
        self.cleanup_enabled = False  # Stop cleanup worker
        self.merge_worker_active = False  # Stop merge worker
        
        print("[REID-FACE] Face recognition subscriber stopping...")
        print("[CLEANUP] Cleanup worker stopping...")
        print("[MERGE-WORKER] Merge worker stopping...")
        
        # Wait for merge queue to finish
        if hasattr(self, 'merge_queue'):
            pending = self.merge_queue.qsize()
            if pending > 0:
                print(f"[MERGE-QUEUE] Waiting for {pending} pending merges...")
                try:
                    self.merge_queue.join()  # Wait for all tasks to complete
                    print(f"[MERGE-QUEUE] All merges completed")
                except:
                    pass
        
        # Print final merge stats
        if hasattr(self, 'merge_stats'):
            print(f"[MERGE-STATS] Final: queued={self.merge_stats['total_queued']}, "
                f"processed={self.merge_stats['total_processed']}, "
                f"dropped={self.merge_stats['total_dropped']}")
            
    def _initialize_redis_pubsub(self):
            """Initialize Redis pubsub client for face recognition updates"""
            if not REDIS_AVAILABLE:
                print("[REID-PUBSUB] Redis not available - face recognition updates disabled")
                return
            
            try:
                self.redis_pubsub_client = redis.Redis(
                    host=getattr(Config, 'REDIS_HOST', 'localhost'),
                    port=getattr(Config, 'REDIS_PORT', 6379),
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5
                )
                self.redis_pubsub_client.ping()
                print("[REID-PUBSUB] ✓ Redis pubsub connected for face recognition updates")
            except Exception as e:
                print(f"[REID-PUBSUB] Failed to connect: {e}")
                self.redis_pubsub_client = None

    def _face_recognition_subscriber_worker(self):
        """Subscribe to face recognition updates from face_recognition_service"""
        if not self.redis_pubsub_client:
            print("[REID-PUBSUB] Redis pubsub not available - subscriber not started")
            return
        
        print("[REID-PUBSUB] Starting face recognition subscriber worker...")
        print("[REID-PUBSUB] Subscribing to channel: 'face:updates'")
        
        try:
            pubsub = self.redis_pubsub_client.pubsub()
            pubsub.subscribe('face:updates')
            
            print("[REID-PUBSUB] ✓ Subscribed to face:updates channel")
            
            for message in pubsub.listen():
                if not self.face_recognition_updates_enabled:
                    break
                
                if message['type'] == 'message':
                    try:
                        data = json.loads(message['data'])
                        self._handle_face_recognition_update(data)
                    except json.JSONDecodeError as e:
                        print(f"[REID-PUBSUB] Failed to parse message: {e}")
                    except Exception as e:
                        print(f"[REID-PUBSUB] Error handling update: {e}")
                        import traceback
                        traceback.print_exc()
        
        except Exception as e:
            print(f"[REID-PUBSUB] Subscriber worker error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            print("[REID-PUBSUB] Subscriber worker stopped")

    def _handle_face_recognition_update(self, message_data):
        """
        Handle incoming face recognition update from face_recognition_service
        
        Message format:
        {
            'global_id': 123,
            'username': 'John_Doe',
            'confidence': 0.85,
            'face_recognized': True,
            'confirmation_type': '5_match_confirmed',
            'timestamp': '...'
        }
        """
        try:
            global_id = message_data.get('global_id')
            username = message_data.get('username')
            confidence = message_data.get('confidence', 0.0)
            
            if not global_id or not username:
                print("[REID-PUBSUB] Invalid message - missing global_id or username")
                return
            
            print(f"[REID-PUBSUB] Received face recognition: Global ID {global_id} -> {username} (confidence: {confidence:.2f})")
            
            # Update runtime mappings
            with self.face_recognition_lock:
                # Check if this username is already assigned to a different global_id
                existing_global_id = self.username_to_global_id.get(username)
                
                if existing_global_id and existing_global_id != global_id:
                    print(f"[REID-MERGE] Username '{username}' already assigned to Global ID {existing_global_id}")
                    print(f"[REID-MERGE] Merging Global ID {global_id} -> {existing_global_id}")
                    
                    # PHYSICAL FOLDER MERGE using GalleryReIDManager
                    success = self.gallery_manager.merge_global_ids(
                        source_id=global_id,
                        target_id=existing_global_id,
                        reason=f"face_recognition_{username}"
                    )
                    
                    if success:
                        print(f"[REID-MERGE] ✓ Physical folders merged: {global_id} -> {existing_global_id}")
                        
                        # Update runtime state to reflect merge
                        self._update_runtime_after_merge(global_id, existing_global_id)
                        
                        # Update face recognition mapping to point to canonical ID
                        self.global_id_to_username[existing_global_id] = username
                        self.username_to_global_id[username] = existing_global_id
                        
                        # Remove obsolete mapping if it exists
                        if global_id in self.global_id_to_username:
                            del self.global_id_to_username[global_id]
                        
                        print(f"[REID-MERGE] Final mapping: {username} -> Global ID {existing_global_id}")
                    else:
                        print(f"[REID-MERGE] Failed to merge folders: {global_id} -> {existing_global_id}")
                else:
                    # New assignment - no merge needed
                    self.global_id_to_username[global_id] = username
                    self.username_to_global_id[username] = global_id
                    print(f"[REID-PUBSUB] ✓ Assigned: Global ID {global_id} -> {username}")
                    
                    # Update gallery metadata with face recognition info
                    self._update_gallery_metadata_with_face(global_id, username, confidence)
                    
                    # Queue welcome message (via existing messaging queue)
                    if CELERY_AVAILABLE:
                        self._queue_welcome_message(global_id, username)
        
        except Exception as e:
            print(f"[REID-PUBSUB] Error handling face recognition update: {e}")
            import traceback
            traceback.print_exc()

    def _update_runtime_after_merge(self, obsolete_id, canonical_id):
        """Update runtime state after physical folder merge"""
        # Update local_to_global mappings
        for cam_id in self.local_to_global:
            for local_id, gid in list(self.local_to_global[cam_id].items()):
                if gid == obsolete_id:
                    self.local_to_global[cam_id][local_id] = canonical_id
        
        # Update last_global_ids_seen
        for cam_id in self.last_global_ids_seen:
            for local_id, gid in list(self.last_global_ids_seen[cam_id].items()):
                if gid == obsolete_id:
                    self.last_global_ids_seen[cam_id][local_id] = canonical_id
        
        # Update current_ids
        for cam_id in self.current_ids:
            for local_id, gid in list(self.current_ids[cam_id].items()):
                if gid == obsolete_id:
                    self.current_ids[cam_id][local_id] = canonical_id
        
        # Merge gallery embeddings
        if obsolete_id in self.global_gallery_embeddings:
            for cam_id, embs in self.global_gallery_embeddings[obsolete_id].items():
                if cam_id not in self.global_gallery_embeddings[canonical_id]:
                    self.global_gallery_embeddings[canonical_id][cam_id] = []
                self.global_gallery_embeddings[canonical_id][cam_id].extend(embs)
            
            del self.global_gallery_embeddings[obsolete_id]
        
        # Merge crop counts
        if obsolete_id in self.global_crop_count:
            for cam_id, count in self.global_crop_count[obsolete_id].items():
                self.global_crop_count[canonical_id][cam_id] += count
            
            del self.global_crop_count[obsolete_id]
        
        print(f"[REID-MERGE] Runtime state updated after merge: {obsolete_id} -> {canonical_id}")

    def _update_gallery_metadata_with_face(self, global_id, username, confidence):
        """Update gallery metadata.json with face recognition info"""
        try:
            metadata = self.gallery_manager._load_metadata(global_id)
            metadata['face_recognition'] = {
                'username': username,
                'confidence': confidence,
                'timestamp': datetime.datetime.now().isoformat(),
                'source': 'face_recognition_service'
            }
            self.gallery_manager._save_metadata(global_id, metadata)
            print(f"[REID-GALLERY] Updated metadata for Global ID {global_id} with face recognition: {username}")
        except Exception as e:
            print(f"[REID-GALLERY] Failed to update metadata: {e}")

    def _queue_welcome_message(self, global_id, username):
        """Queue welcome message for newly recognized user"""
        try:
            if global_id not in self.welcome_messages_sent:
                message_data = {
                    'type': 'welcome',
                    'global_id': global_id,
                    'username': username,
                    'timestamp': time.time()
                }
                
                # Use existing messaging queue mechanism
                try:
                    self.messaging_queue.put_nowait(message_data)
                    print(f"[REID-WELCOME] Queued welcome message for {username} (Global ID {global_id})")
                except queue.Full:
                    print(f"[REID-WELCOME] Messaging queue full - skipping welcome for {username}")
        except Exception as e:
            print(f"[REID-WELCOME] Error queueing welcome message: {e}")
    def get_display_name(self, global_id):
        """Get display name for a Global ID (username if recognized, else Global ID)"""
        with self.face_recognition_lock:
            if global_id in self.global_id_to_username:
                return self.global_id_to_username[global_id]
            else:
                return f"ID_{global_id}"

    def get_username_mappings(self):
        """Get current username mappings"""
        with self.face_recognition_lock:
            return dict(self.global_id_to_username), dict(self.username_to_global_id)

    def get_face_recognition_results(self):
        """Get face recognition results in the format expected by other system components"""
        with self.face_recognition_lock:
            # Convert our internal format to the expected format
            face_results = {}
            for global_id, username in self.global_id_to_username.items():
                face_results[global_id] = {
                    'username': username,
                    'confidence': 1.0,  # Since we only store high-confidence recognitions
                    'last_seen': 'cam1',  # Face recognition only happens on cam1
                    'recognition_count': 1,
                    'celery_task_queued': global_id in self.welcome_task_ids
                }
            return face_results

    def get_face_recognition_statistics(self):
        """Get face recognition statistics for compatibility"""
        with self.face_recognition_lock:
            stats = {
                'total_recognitions': len(self.global_id_to_username),
                'unique_users': len(set(self.global_id_to_username.values())),
                'known_faces_in_db': len(set(self.known_face_names)) if self.known_face_names else 0,
                'recognition_accuracy': 1.0 if self.global_id_to_username else 0.0,
                'celery_integration': CELERY_AVAILABLE,
                'welcome_tasks_queued': len(self.welcome_task_ids),
                'redis_fallback_available': REDIS_AVAILABLE and self.redis_client is not None
            }
            return stats

    def stop_face_recognition_worker(self):
        """Compatibility method name"""
        self.stop_face_recognition()

    # ============= ORIGINAL REID METHODS (UNCHANGED CORE LOGIC) =============
    
    def extract_embedding(self, crop):
        """Extract ReID embedding from person crop"""
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            return None
        crop = cv2.resize(crop, (128, 256))[:, :, ::-1]  # BGR to RGB
        emb = self.model_manager.get_reid_model()(crop)
        return emb[0].cpu().numpy()

    def save_reference_crop(self, global_id, cam_id, crop):
        """Enhanced save with face validation for CAM1"""
        if cam_id == "cam1":
            # Validate face before saving for face recognition
            has_valid_face = self._quick_face_check(crop)
            if not has_valid_face:
                print(f"[CAM1-SKIP] No valid face in crop for Global ID {global_id} - skipping face recognition")
                return True

        # Original save logic for validated faces or other cameras
        person_dir = os.path.join(Config.GALLERY_DIR, f"id_{global_id}", cam_id)
        os.makedirs(person_dir, exist_ok=True)
        count = self.global_crop_count[global_id][cam_id]
        if count < Config.MAX_GALLERY_EMB_PER_CAMERA:
            path = os.path.join(person_dir, f"{count+1:02d}.jpg")
            cv2.imwrite(path, crop)
            self.global_crop_count[global_id][cam_id] += 1
            return True
        return False

    def _quick_face_check(self, crop):
        """Quick face detection check using Haar cascade"""
        if self.face_cascade is None:
            return True  # Fallback if Haar cascade not loaded
        
        try:
            # Convert to grayscale for Haar cascade (much faster)
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            
            # Detect faces using Haar cascade - MUCH FASTER than face_recognition
            faces = self.face_cascade.detectMultiScale(
                gray_crop,
                scaleFactor=1.1,        # How much image size is reduced at each scale
                minNeighbors=2,         # How many neighbors each face rectangle should retain
                minSize=(30,30),       # Minimum possible face size
                maxSize=(300, 300),     # Maximum possible face size
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            if len(faces) == 0:
                return False
            else:
                print("[Haar] Valid face is detected. Saving..")
                return True

        except Exception as e:
            print(f"[HAAR-QUICK] Error in quick face check: {e}")
            return True  # Fallback to accepting crop on error
            
    def update_tracker(self, cam_id, detections, frame, entry_lines):
        """Update tracker for a specific camera with integrated face recognition for CAM1 + QUEUE activity"""
        person_count = len(detections.xyxy)
        reid_needed = person_count > self.last_person_count[cam_id]
        self.last_person_count[cam_id] = person_count

        if person_count > 0:
            tracked = self.trackers[cam_id].update(detections)
            self.current_ids[cam_id] = {}

            for det, local_id in zip(tracked.xyxy, tracked.tracker_id):
                x1, y1, x2, y2 = map(int, det)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                # Check entry line
                mid_top = ((x1 + x2) // 2, (y1 + y2) // 2)
                mid_bottom = ((x1 + x2) // 2, y2)
                line_start, line_end = map(tuple, entry_lines[cam_id])

                if not (self.utils.is_beyond_entry_line(mid_top, line_start, line_end) and 
                        self.utils.is_beyond_entry_line(mid_bottom, line_start, line_end)):
                    continue

                global_id = None
                use_reid = False

                if local_id not in self.local_to_global[cam_id] or reid_needed:
                    use_reid = True

                if use_reid:
                    emb = self.extract_embedding(crop)
                    if emb is None:
                        continue
                    
                    # CRITICAL FIX: Use the fixed match_reid_global that prevents circular matches
                    matched_global_id = self.match_reid_global(emb)
                    prev_gid = self.last_global_ids_seen[cam_id].get(local_id)
                    
                    if prev_gid and matched_global_id != prev_gid:
                        print(f"[DRIFT] {cam_id} Local {local_id}: {prev_gid} -> {matched_global_id}")

                    if matched_global_id:
                        global_id = matched_global_id
                    else:
                        global_id = self.get_next_global_id()
                        display_name = self.get_display_name(global_id)
                        print(f"[NEW PERSON] {cam_id}: Assigned Global ID {global_id} ({display_name})")

                    self.local_to_global[cam_id][local_id] = global_id
                    self.last_global_ids_seen[cam_id][local_id] = global_id

                    if self.global_crop_count[global_id][cam_id] < Config.MAX_GALLERY_EMB_PER_CAMERA:
                        self.global_gallery_embeddings[global_id][cam_id].append(emb)
                        self.save_reference_crop(global_id, cam_id, crop)
                        
                        # Special handling for CAM1 - trigger face recognition
                        if cam_id == "cam1":
                            print(f"[CAM1-FACE] New crop saved for Global ID {global_id}, face recognition will process it")
                else:
                    global_id = self.local_to_global[cam_id][local_id]

                self.current_ids[cam_id][local_id] = global_id

                # QUEUE ADDITION: Queue activity update (non-blocking)
                self._queue_activity_update(global_id)

                # Save additional crops if needed
                if self.global_crop_count[global_id][cam_id] < Config.MAX_GALLERY_EMB_PER_CAMERA:
                    emb = self.extract_embedding(crop)
                    if emb is not None:
                        self.global_gallery_embeddings[global_id][cam_id].append(emb)
                        self.save_reference_crop(global_id, cam_id, crop)

            return tracked
        return None

    def get_current_ids(self, cam_id):
        """Get current IDs for a camera"""
        return self.current_ids.get(cam_id, {})

    def get_global_id_counter(self):
        """Get current global ID counter"""
        with EnhancedReIDTracker._global_id_lock:
            return EnhancedReIDTracker._shared_global_id_counter

    def get_next_global_id(self):
        """Get next global ID in a thread-safe manner"""
        with EnhancedReIDTracker._global_id_lock:
            current_id = EnhancedReIDTracker._shared_global_id_counter
            EnhancedReIDTracker._shared_global_id_counter += 1
            print(f"[SHARED ID] Assigned Global ID {current_id}")
            return current_id

    def merge_global_ids_with_face_cleanup(self, obsolete_gid, canonical_gid):
        """Enhanced merge that handles face recognition mappings - INFINITE LOOP FIXED"""
        # CRITICAL: Prevent infinite loops by tracking merge operations
        with self.merge_lock:
            # Check if merge is safe
            if not self.can_merge_ids(obsolete_gid, canonical_gid):
                print(f"[MERGE-PREVENTION] Blocked merge: {obsolete_gid} -> {canonical_gid}")
                return
            
            # Mark IDs as being merged
            self.merging_in_progress.add(obsolete_gid)
            self.merging_in_progress.add(canonical_gid)
            
            # Record merge in history
            merge_key = tuple(sorted([obsolete_gid, canonical_gid]))
            self.recent_merges[merge_key] = time.time()
            
            try:
                print(f"[ENHANCED-MERGE] Merging Global ID {obsolete_gid} -> {canonical_gid}")
                
                # Handle face recognition mappings first
                with self.face_recognition_lock:
                    # Check if obsolete ID has face recognition mapping
                    if obsolete_gid in self.global_id_to_username:
                        username = self.global_id_to_username[obsolete_gid]
                        
                        # Check if canonical ID already has a mapping
                        if canonical_gid in self.global_id_to_username:
                            existing_username = self.global_id_to_username[canonical_gid]
                            if existing_username != username:
                                print(f"[FACE-MERGE] Conflict: Global ID {canonical_gid} has '{existing_username}', obsolete had '{username}'")
                                print(f"[FACE-MERGE] Keeping existing mapping: '{existing_username}'")
                        else:
                            # Transfer face mapping to canonical ID
                            self.global_id_to_username[canonical_gid] = username
                            self.username_to_global_id[username] = canonical_gid
                            print(f"[FACE-MERGE] Transferred face mapping: '{username}' -> Global ID {canonical_gid}")
                        
                        # Remove obsolete mapping
                        del self.global_id_to_username[obsolete_gid]
                
                # Standard ReID merge
                self.merge_global_ids(obsolete_gid, canonical_gid)
                
                print(f"[ENHANCED-MERGE] Completed merge: {obsolete_gid} -> {canonical_gid}")
                
            finally:
                # Always remove from merging_in_progress, even if merge fails
                self.merging_in_progress.discard(obsolete_gid)
                self.merging_in_progress.discard(canonical_gid)

    def merge_global_ids(self, obsolete_gid, canonical_gid):
        """Merge obsolete global ID into canonical global ID - INFINITE LOOP FIXED"""
        print(f"[REID MERGE] Merging Global ID {obsolete_gid} -> {canonical_gid}")
        
        # Prevent self-merge
        if obsolete_gid == canonical_gid:
            print(f"[REID MERGE] WARNING: Attempted self-merge of Global ID {obsolete_gid}")
            return
        
        # Merge embeddings from all cameras
        if obsolete_gid in self.global_gallery_embeddings:
            for cam_id, embs in self.global_gallery_embeddings[obsolete_gid].items():
                if embs:  # Only merge if there are embeddings
                    self.global_gallery_embeddings[canonical_gid][cam_id].extend(embs)
                    print(f"[REID MERGE] Merged {len(embs)} embeddings from {cam_id}")
            del self.global_gallery_embeddings[obsolete_gid]
        
        # Merge crop counts
        if obsolete_gid in self.global_crop_count:
            for cam_id, count in self.global_crop_count[obsolete_gid].items():
                self.global_crop_count[canonical_gid][cam_id] += count
            del self.global_crop_count[obsolete_gid]
        
        # Update local to global mappings across all cameras
        for cam_id, local_to_global in self.local_to_global.items():
            for local_id, gid in list(local_to_global.items()):
                if gid == obsolete_gid:
                    local_to_global[local_id] = canonical_gid
                    print(f"[REID MERGE] Updated {cam_id} local_id {local_id}: {obsolete_gid} -> {canonical_gid}")
        
        # Update current IDs - FIXED to ensure they're updated immediately
        for cam_id, current_ids in self.current_ids.items():
            for local_id, gid in list(current_ids.items()):
                if gid == obsolete_gid:
                    current_ids[local_id] = canonical_gid
                    print(f"[REID MERGE] Updated current {cam_id} local_id {local_id}: {obsolete_gid} -> {canonical_gid}")
        
        # Update last seen IDs
        for cam_id, last_seen in self.last_global_ids_seen.items():
            for local_id, gid in list(last_seen.items()):
                if gid == obsolete_gid:
                    last_seen[local_id] = canonical_gid

    def cleanup_old_merges(self):
        """Clean up old merge history to prevent memory bloat"""
        current_time = time.time()
        expired_merges = []
        
        for merge_key, timestamp in self.recent_merges.items():
            if current_time - timestamp > self.merge_cooldown_seconds * 2:  # Keep history for 2x cooldown
                expired_merges.append(merge_key)
        
        for merge_key in expired_merges:
            del self.recent_merges[merge_key]
        
        if expired_merges:
            print(f"[CLEANUP] Cleaned up {len(expired_merges)} old merge records")

    # ============= CAM1 TRACKING METHODS =============
    
    def cam1_tracking_worker_controlled(self, video_paths, entry_lines, shutdown_check, is_live_camera=False):
        """Background worker for tracking on cam1 with shutdown control and integrated face recognition + QUEUES"""
        print("[CAM1] Tracking Worker Started with Face Recognition Integration + QUEUE MECHANISM")
        
        # Check if cam1 is configured
        from config import Config
        if hasattr(Config, 'is_cam1_configured') and not Config.is_cam1_configured():
            print("[CAM1] No cam1 configured, skipping cam1 worker")
            return
        
        if "cam1" not in video_paths:
            print("[CAM1] No cam1 in video_paths, skipping")
            return
        
        # Open cam1 for tracking
        cam1_cap = cv2.VideoCapture(video_paths["cam1"])
        if not cam1_cap.isOpened():
            print("[CAM1] Failed to open cam1 for tracking")
            return
        
        # Get video properties
        total_frames = int(cam1_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_info = {cam_id: int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)) 
                for cam_id, path in video_paths.items()}
        cam1_frame_interval = max(1, fps_info["cam1"] // Config.TARGET_FPS)
        
        print(f"[CAM1] Video: {total_frames} frames, FPS: {fps_info['cam1']}, Interval: {cam1_frame_interval}")
        
        if is_live_camera:
            print(f"[CAM1] Processing mode: Live camera feed (continuous)")
        else:
            print(f"[CAM1] Processing mode: Video clips (will stop at end)")
            
        cam1_frame_count = 0
        retry_count = 0
        max_retries = 10 if is_live_camera else 5  # More retries for live cameras
        cleanup_counter = 0  # For periodic cleanup

        while not shutdown_check():
            ret, frame = cam1_cap.read()
            if not ret:
                # Handle end of video differently for clips vs live cameras
                current_frame_pos = cam1_cap.get(cv2.CAP_PROP_POS_FRAMES)
                
                if not is_live_camera and current_frame_pos >= total_frames - 1:
                    # Video clip mode: Stop processing at end
                    print(f"[CAM1] Reached end of video clip ({current_frame_pos}/{total_frames} frames)")
                    print(f"[CAM1] Video processing completed - stopping CAM1 tracking")
                    break
                elif is_live_camera and current_frame_pos >= total_frames - 1:
                    # Live camera mode: Loop the video (for testing with video files)
                    print(f"[CAM1] End of test video reached, looping for live camera simulation...")
                    cam1_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    retry_count = 0
                    continue
                
                retry_count += 1
                if shutdown_check():
                    break
                    
                if retry_count > max_retries:
                    if is_live_camera:
                        print(f"[CAM1] Connection lost, attempting to reconnect to live camera...")
                        cam1_cap.release()
                        time.sleep(1)
                        cam1_cap = cv2.VideoCapture(video_paths["cam1"])
                        if not cam1_cap.isOpened():
                            print("[CAM1] Failed to reconnect to live camera")
                            break
                        retry_count = 0
                        continue
                    else:
                        print(f"[CAM1] Failed to read frames ({retry_count} retries) - video may have ended")
                        print(f"[CAM1] Stopping CAM1 processing")
                        break
                    
                if retry_count % 2 == 0:  # Print every 2nd retry
                    print(f"[CAM1] Retrying frame read... ({retry_count}/{max_retries})")
                time.sleep(0.1)
                continue
            
            retry_count = 0  # Reset on successful read
            cam1_frame_count += 1
            
            # Periodic cleanup of old merge records
            cleanup_counter += 1
            if cleanup_counter % 300 == 0:  # Every 300 frames
                self.cleanup_old_merges()
            
            # Skip frames based on target FPS
            if cam1_frame_count % cam1_frame_interval != 0:
                continue
            
            # Rotate the frame for cam1 (if needed)
            if hasattr(self, 'utils') and self.utils:
                frame = self.utils.rotate_if_needed("cam1", frame)
            else:
                # Fallback rotation
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            
            try:
                # Run detection and tracking for cam1
                init_default_scope('mmdet')
                result = inference_detector(self.model_manager.get_detection_model(), frame)
                pred = result.pred_instances
                bboxes_all = pred.bboxes.cpu().numpy()
                scores = pred.scores.cpu().numpy()
                labels = pred.labels.cpu().numpy()

                person_mask = (labels == 0) & (scores >= Config.CONFIDENCE_THRESHOLD)
                bboxes = bboxes_all[person_mask].astype(np.float32)
                scores_filt = scores[person_mask]

                if len(bboxes) > 0:
                    detections = Detections(
                        xyxy=bboxes, 
                        confidence=scores_filt, 
                        class_id=np.zeros(len(bboxes), dtype=int)
                    )
                    
                    # Update tracker for cam1 (now includes face recognition integration and queue activity tracking)
                    tracked = self.update_tracker("cam1", detections, frame, entry_lines)
                    
                    # Show tracking info with proper names
                    id_info = []
                    for local_id, global_id in self.current_ids.get('cam1', {}).items():
                        display_name = self.get_display_name(global_id)
                        merge_status = "*" if global_id in self.merging_in_progress else ""
                        welcome_status = "✓" if global_id in self.welcome_messages_sent else ""
                        id_info.append(f"{local_id}->{display_name}{merge_status}{welcome_status}")
                    
                    if is_live_camera:
                        print(f"[CAM1] Live frame {cam1_frame_count}: Detected {len(bboxes)} persons, Current: {id_info}")
                    else:
                        print(f"[CAM1] Frame {cam1_frame_count}/{total_frames}: Detected {len(bboxes)} persons, Current: {id_info}")
                else:
                    # Show progress
                    if cam1_frame_count % 30 == 0:  # Print every 30 frames
                        if is_live_camera:
                            print(f"[CAM1] Live frame {cam1_frame_count}: No persons detected")
                        else:
                            progress_pct = (cam1_frame_count / total_frames) * 100 if total_frames > 0 else 0
                            print(f"[CAM1] Frame {cam1_frame_count}/{total_frames} ({progress_pct:.1f}%): No persons detected")

            except Exception as e:
                print(f"[CAM1] CAM1 tracking worker error: {e}")
                import traceback
                traceback.print_exc()
                
            time.sleep(0.033)  # ~30 FPS for tracking
            
            # Check for shutdown more frequently
            if cam1_frame_count % 10 == 0 and shutdown_check():
                print("[CAM1] Shutdown requested")
                break
        
        cam1_cap.release()
        print("[CAM1] CAM1 Tracking Worker Stopped")

    # ============= STATISTICS AND API METHODS =============
    
    def get_welcome_message_status(self):
        """Get status of welcome messages sent"""
        celery_tasks = []
        if CELERY_AVAILABLE:
            for global_id, task_info in self.welcome_task_ids.items():
                try:
                    from celery.result import AsyncResult
                    task_result = AsyncResult(task_info['task_id'])
                    task_info['current_status'] = task_result.status
                    celery_tasks.append(task_info)
                except:
                    task_info['current_status'] = 'unknown'
                    celery_tasks.append(task_info)
        
        return {
            'total_welcomes_sent': len(self.welcome_messages_sent),
            'global_ids_welcomed': list(self.welcome_messages_sent),
            'celery_available': CELERY_AVAILABLE,
            'redis_fallback_available': REDIS_AVAILABLE and self.redis_client is not None,
            'celery_tasks': celery_tasks
        }

    def get_performance_stats(self):
        """Get performance statistics"""
        return {
            'messaging_queue_size': self.messaging_queue.qsize(),
            'activity_queue_size': self.activity_queue.qsize(),
            'total_global_ids': len(self.global_gallery_embeddings),
            'recognized_users': len(self.global_id_to_username),
            'welcome_messages_sent': len(self.welcome_messages_sent),
            'merging_in_progress': len(self.merging_in_progress),
            'celery_available': CELERY_AVAILABLE,
            'redis_available': REDIS_AVAILABLE and self.redis_client is not None
        }
    

    def _trigger_physical_merge_async(self, source_id, target_id, source_score, target_score):
        """
        Queue a merge operation (non-blocking, memory-safe)
        Uses bounded queue + single worker instead of spawning threads
        """
        merge_request = {
            'source_id': source_id,
            'target_id': target_id,
            'source_score': source_score,
            'target_score': target_score
        }
        
        try:
            # Try to add to queue (non-blocking)
            self.merge_queue.put_nowait(merge_request)
            self.merge_stats['total_queued'] += 1
            print(f"[MERGE-QUEUE] Queued merge: {source_id} -> {target_id} (queue: {self.merge_queue.qsize()}/100)")
        except queue.Full:
            # Queue is full - drop this merge request
            self.merge_stats['total_dropped'] += 1
            self.merge_stats['queue_full_count'] += 1
            
            if self.merge_stats['queue_full_count'] % 10 == 1:  # Log every 10th drop
                print(f"[MERGE-QUEUE] ⚠️ Queue full! Dropped merge: {source_id} -> {target_id}")
                print(f"[MERGE-QUEUE] Stats: queued={self.merge_stats['total_queued']}, "
                    f"processed={self.merge_stats['total_processed']}, "
                    f"dropped={self.merge_stats['total_dropped']}")
    def _notify_face_recognition_service_about_merge(self, obsolete_id, canonical_id, username):
        """
        Notify face recognition service that an ID has been merged
        This allows the service to update its internal tracking
        
        Published to Redis channel: 'face:merge_notification'
        """
        if not self.redis_pubsub_client:
            print(f"[FACE-MERGE-NOTIFY] Redis not available, skipping notification")
            return
        
        try:
            message = {
                'obsolete_id': obsolete_id,
                'canonical_id': canonical_id,
                'username': username,
                'timestamp': datetime.datetime.now().isoformat(),
                'reason': 'duplicate_recognition',
                'source': 'reid_tracker'
            }
            
            import json
            self.redis_pubsub_client.publish(
                'face:merge_notification',
                json.dumps(message)
            )
            
            print(f"[FACE-MERGE-NOTIFY] ✓ Notified face recognition service:")
            print(f"[FACE-MERGE-NOTIFY]   User: '{username}'")
            print(f"[FACE-MERGE-NOTIFY]   Merged: ID {obsolete_id} → ID {canonical_id}")
            
        except Exception as e:
            print(f"[FACE-MERGE-NOTIFY] Failed to notify face recognition service: {e}")
            import traceback
            traceback.print_exc()        
    def manually_trigger_welcome_for_user(self, username):
        """Manually trigger welcome message for an existing user (for testing)"""
        with self.face_recognition_lock:
            # Find the Global ID for this username
            if username not in self.username_to_global_id:
                print(f"[REID-CELERY] ERROR: Username '{username}' not found")
                return False
            
            global_id = self.username_to_global_id[username]
            
            # Temporarily remove from welcome_messages_sent to allow re-sending
            self.welcome_messages_sent.discard(global_id)
            
            # Queue welcome message
            self._queue_welcome_message(global_id, username, 0.9)
            return True

    def test_celery_integration(self):
        """Test Celery integration with all task types"""
        if not CELERY_AVAILABLE:
            print("[CELERY-TEST] Celery not available - cannot run tests")
            return False
        
        try:
            # Test welcome message
            welcome_task = send_welcome_message.delay(
                user_name="QueueTestUser",
                global_id=9999,
                confidence=0.95,
                recognition_method="QUEUE-TEST"
            )
            print(f"[CELERY-TEST] Welcome test queued (Task ID: {welcome_task.id})")
            
            # Test onboarding
            onboarding_task = process_onboarding.delay(
                user_name="QueueTestUser",
                global_id=9999,
                onboarding_data={"fitness_level": "intermediate", "goals": ["strength"]}
            )
            print(f"[CELERY-TEST] Onboarding test queued (Task ID: {onboarding_task.id})")
            
            # Test metrics
            metrics_task = generate_metrics_summary.delay(
                user_name="QueueTestUser",
                global_id=9999,
                period_days=7
            )
            print(f"[CELERY-TEST] Metrics test queued (Task ID: {metrics_task.id})")
            
            print("[CELERY-TEST] All test tasks queued successfully")
            return True
            
        except Exception as e:
            print(f"[CELERY-TEST] Test failed: {e}")
            return False

    def trigger_onboarding_process(self, username, global_id, onboarding_data=None):
        """Trigger onboarding process for a user using queue mechanism"""
        if not CELERY_AVAILABLE:
            print(f"[ONBOARDING] Celery not available - cannot process onboarding for '{username}'")
            return None
        
        # Default onboarding data if not provided
        if onboarding_data is None:
            onboarding_data = {
                "fitness_level": "beginner",
                "goals": ["general_fitness"],
                "available_time": 30,
                "preferences": {}
            }
        
        try:
            # Queue onboarding event
            event = {
                'type': 'onboarding',
                'username': username,
                'global_id': global_id,
                'onboarding_data': onboarding_data
            }
            self.messaging_queue.put_nowait(event)
            print(f"[ONBOARDING] Onboarding queued for '{username}'")
            return True
            
        except queue.Full:
            print(f"[ONBOARDING] Queue full, cannot process onboarding for '{username}'")
            return None

    def trigger_metrics_for_user(self, username, period_days=7):
        """Manually trigger metrics for a user"""
        global_id = self.username_to_global_id.get(username)
        if global_id:
            try:
                event = {
                    'type': 'metrics',
                    'global_id': global_id,
                    'username': username,
                    'period_days': period_days
                }
                self.messaging_queue.put_nowait(event)
                print(f"[METRICS] Metrics queued for '{username}'")
                return True
            except queue.Full:
                print(f"[METRICS] Queue full, cannot trigger metrics for {username}")
                return False
        return False

    def trigger_daily_metrics_for_user(self, global_id, metrics_data):
        """Trigger daily metrics summary for a specific user"""
        if global_id not in self.global_id_to_username:
            print(f"[DAILY-METRICS] No face recognition for Global ID {global_id}")
            return None
        
        username = self.global_id_to_username[global_id]
        
        # Check if we already sent daily metrics today
        today = datetime.datetime.now().date().isoformat()
        daily_key = f"{global_id}_{today}"
        
        if daily_key in self.daily_metrics_sent:
            print(f"[DAILY-METRICS] Already sent daily summary for {username} today")
            return None
        
        try:
            event = {
                'type': 'metrics',
                'global_id': global_id,
                'username': username,
                'period_days': metrics_data.get('period_days', 1)
            }
            self.messaging_queue.put_nowait(event)
            
            # Mark as sent
            self.daily_metrics_sent.add(daily_key)
            print(f"[DAILY-METRICS] Daily summary queued for {username}")
            return True
            
        except queue.Full:
            print(f"[DAILY-METRICS] Queue full, cannot send daily summary for {username}")
            return None

    def collect_user_daily_metrics(self, global_id):
        """Collect daily metrics for a specific user - integrate with your exercise tracker"""
        try:
            today = datetime.datetime.now().date()
            
            # Default metrics structure
            metrics = {
                "date": today.isoformat(),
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
            
            # TODO: Replace this with actual integration to your exercise_tracker
            # Example integration:
            # if hasattr(self, 'exercise_tracker'):
            #     step_metrics = self.exercise_tracker.get_step_metrics_for_user(global_id)
            #     arm_metrics = self.exercise_tracker.get_arm_metrics_for_user(global_id)
            #     metrics['total_steps'] = sum(data.get('steps', 0) for data in step_metrics.values())
            #     metrics['total_exercise_reps'] = sum(data.get('total_exercise_reps', 0) for data in arm_metrics.values())
            
            return metrics
            
        except Exception as e:
            print(f"[METRICS-COLLECTION] Error collecting metrics for Global ID {global_id}: {e}")
            return {
                "date": datetime.datetime.now().date().isoformat(),
                "global_id": global_id,
                "total_steps": 0,
                "total_exercise_reps": 0,
                "total_duration_minutes": 0,
                "total_workouts": 0,
                "calories_burned": 0,
                "consistency_score": 0.0,
                "workout_types": [],
                "achievements": [],
                "error": str(e)
            }

    def get_recognized_users_for_shutdown_summary(self):
        """Get list of recognized users for shutdown summary"""
        recognized_users = []
        
        with self.face_recognition_lock:
            for global_id, username in self.global_id_to_username.items():
                user_data = {
                    'global_id': global_id,
                    'username': username,
                    'last_activity': self.user_last_activity.get(global_id),
                    'welcome_sent': global_id in self.welcome_messages_sent,
                    'has_activity': global_id in self.user_last_activity
                }
                recognized_users.append(user_data)
        
        print(f"[SHUTDOWN-SUMMARY] Found {len(recognized_users)} recognized users")
        return recognized_users

    def reset_daily_tracking(self):
        """Reset daily tracking (call this at midnight or system restart)"""
        with self.activity_tracking_lock:
            # Clear daily metrics tracking but keep user activity timestamps
            today = datetime.datetime.now().date().isoformat()
            # Remove old daily metrics entries
            self.daily_metrics_sent = {
                key for key in self.daily_metrics_sent 
                if key.endswith(today)
            }
            print(f"[DAILY-RESET] Reset daily metrics tracking for {today}")

    def refresh_face_encodings_cache(self):
        """Force refresh the face encodings cache when new faces are added"""
        if self.persistent_face_manager:
            print("[REID-FACE] Refreshing face encodings cache for new faces...")
            self.persistent_face_manager.refresh_encodings()
            
            # Reload the encodings
            encodings, names = self.persistent_face_manager.get_encodings()
            self.known_face_encodings = encodings
            self.known_face_names = names
            
            unique_people = list(set(names))
            print(f"[REID-FACE] Cache refreshed: {len(encodings)} encodings, {len(unique_people)} people")
            print(f"[REID-FACE] Updated people list: {unique_people}")
            
            return True
        return False

    def print_face_recognition_stats(self):
        """Print face recognition statistics"""
        print("\n" + "="*60)
        print("    FACE RECOGNITION STATISTICS (QUEUE MECHANISM)")
        print("="*60)
        
        with self.face_recognition_lock:
            unique_people = list(set(self.known_face_names)) if self.known_face_names else []
            print(f"Known faces in database: {len(unique_people)}")
            for name in unique_people:
                encoding_count = sum(1 for n in self.known_face_names if n == name)
                print(f"  {name}: {encoding_count} encodings")
            
            print(f"\nRecognized Global IDs: {len(self.global_id_to_username)}")
            for gid, username in sorted(self.global_id_to_username.items()):
                welcome_status = "SENT" if gid in self.welcome_messages_sent else "PENDING"
                task_info = self.welcome_task_ids.get(gid, {})
                task_status = task_info.get('current_status', 'N/A') if task_info else 'N/A'
                print(f"  Global ID {gid} -> '{username}' [Welcome: {welcome_status}, Task: {task_status}]")
            
            if self.persistent_face_manager:
                cache_info = self.persistent_face_manager.get_cache_info()
                print(f"\nSecure Cache Status: {cache_info.get('status')}")
                print(f"Cache Size: {cache_info.get('cache_size_mb', 0):.1f} MB")
                print(f"Encryption: {'Enabled' if cache_info.get('encryption_enabled') else 'Disabled'}")
            
            # Print Queue system statistics
            stats = self.get_performance_stats()
            print(f"\nQueue System:")
            print(f"  Messaging queue: {stats['messaging_queue_size']} events")
            print(f"  Activity queue: {stats['activity_queue_size']} events")
            print(f"  Celery available: {'YES' if stats['celery_available'] else 'NO'}")
            print(f"  Redis fallback: {'YES' if stats['redis_available'] else 'NO'}")
            
            # Print merge prevention stats
            print(f"\nMerge Prevention Stats:")
            print(f"  Currently merging: {len(self.merging_in_progress)} IDs")
            print(f"  Recent merges: {len(self.recent_merges)} in history")
            
            print("="*60)

    def print_gallery_statistics(self):
        """Print detailed gallery statistics"""
        print("\n" + "="*60)
        print("           GALLERY STATISTICS (QUEUE VERSION)")
        print("="*60)
        
        if not self.global_gallery_embeddings:
            print("No global IDs in gallery")
            return
        
        # Summary statistics
        all_embeddings = []
        all_cameras = []
        
        for global_id, cam_dict in sorted(self.global_gallery_embeddings.items()):
            # Skip IDs currently being merged
            if global_id in self.merging_in_progress:
                continue
                
            total_embs = sum(len(embs) for embs in cam_dict.values())
            cameras = [cam for cam, embs in cam_dict.items() if len(embs) > 0]
            
            all_embeddings.append(total_embs)
            all_cameras.append(len(cameras))
            
            # Show display name (username if recognized)
            display_name = self.get_display_name(global_id)
            merge_status = " [MERGING]" if global_id in self.merging_in_progress else ""
            welcome_status = " [WELCOMED]" if global_id in self.welcome_messages_sent else ""
            print(f"Global ID {global_id:2d} ({display_name}){merge_status}{welcome_status}: {total_embs:2d} embeddings across {len(cameras)} cameras")
            for cam in sorted(cameras):
                emb_count = len(cam_dict[cam])
                print(f"    {cam}: {emb_count:2d} embeddings")
        
        # Overall statistics
        print("-" * 60)
        print(f"Total Global IDs: {len(self.global_gallery_embeddings)}")
        print(f"Total Embeddings: {sum(all_embeddings)}")
        if all_embeddings:
            print(f"Average Embeddings per ID: {sum(all_embeddings)/len(all_embeddings):.1f}")
            print(f"Average Cameras per ID: {sum(all_cameras)/len(all_cameras):.1f}")
        print(f"IDs currently merging: {len(self.merging_in_progress)}")
        
        # Queue system status
        stats = self.get_performance_stats()
        print(f"\nQueue System Status:")
        print(f"  Messaging queue: {stats['messaging_queue_size']} events pending")
        print(f"  Activity queue: {stats['activity_queue_size']} events pending")
        print(f"  Task integration: {'ACTIVE' if CELERY_AVAILABLE else 'INACTIVE'}")
        print("="*60)

    # ============= FORCE PROCESSING METHODS =============
    
    def force_face_recognition_on_existing_ids(self):
        """Force face recognition processing on all existing Global IDs with CAM1 data"""
        print("[FORCE-FACE] Starting face recognition on all existing Global IDs...")
        
        processed_count = 0
        recognized_count = 0
        
        # Get a snapshot of current Global IDs to avoid processing during merges
        current_global_ids = list(self.global_gallery_embeddings.keys())
        
        for global_id in current_global_ids:
            # Skip IDs that are currently being merged
            if global_id in self.merging_in_progress:
                print(f"[FORCE-FACE] Skipping Global ID {global_id} (currently merging)")
                continue
                
            # Check if this Global ID has CAM1 data
            if "cam1" in self.global_gallery_embeddings.get(global_id, {}) and len(self.global_gallery_embeddings[global_id]["cam1"]) > 0:
                # Check if it already has face recognition
                with self.face_recognition_lock:
                    if global_id not in self.global_id_to_username:
                        print(f"[FORCE-FACE] Processing Global ID {global_id}...")
                        processed_count += 1
                        
                # Get CAM1 crops for this Global ID (outside the lock)
                cam1_crops = self.get_cam1_crops_for_global_id(global_id)
                
                if cam1_crops:
                    # Process face recognition
                    recognized_name, confidence = self.process_cam1_face_recognition(global_id, cam1_crops)
                    
                    if recognized_name and confidence > 0.6:
                        # Assign username to Global ID (this will queue welcome message)
                        final_global_id = self.assign_username_to_global_id(global_id, recognized_name, confidence)
                        recognized_count += 1
                        print(f"[FORCE-FACE] Global ID {global_id} -> '{recognized_name}' (confidence: {confidence:.3f})")
                    else:
                        print(f"[FORCE-FACE] No confident face recognition for Global ID {global_id}")
                else:
                    print(f"[FORCE-FACE] No CAM1 crops found for Global ID {global_id}")
        
        print(f"[FORCE-FACE] Completed: Processed {processed_count} IDs, Recognized {recognized_count} faces")
        return processed_count, recognized_count

    # ============= SHUTDOWN METHODS =============
    
    def shutdown(self):
        """Clean shutdown of all workers and queues"""
        print("[ENHANCED-REID] Shutting down all systems...")
        
        # Stop all workers
        self.messaging_worker_active = False
        self.activity_worker_active = False
        self.face_recognition_enabled = False
        
        # Wait for queues to process remaining items (with timeout)
        try:
            print("[SHUTDOWN] Waiting for messaging queue to empty...")
            self.messaging_queue.join()
            print("[SHUTDOWN] Waiting for activity queue to empty...")
            self.activity_queue.join()
        except:
            print("[SHUTDOWN] Queue join timeout, forcing shutdown...")
        
        # Get final statistics
        final_stats = self.get_performance_stats()
        print(f"[SHUTDOWN] Final stats - Global IDs: {final_stats['total_global_ids']}, Recognized: {final_stats['recognized_users']}")
        
        # Get recognized users for potential shutdown summary
        recognized_users = self.get_recognized_users_for_shutdown_summary()
        
        print("[ENHANCED-REID] Shutdown complete")
        return recognized_users

    # ============= COMPATIBILITY METHODS =============
    
    def get_celery_task_status(self):
        """Get status of Celery tasks (compatibility method)"""
        return self.get_welcome_message_status()

    def start_inactivity_monitor(self):
        """Start the inactivity monitoring (already integrated in activity worker)"""
        print("[INACTIVITY-MONITOR] Inactivity monitoring integrated in activity worker")
        return self.activity_thread