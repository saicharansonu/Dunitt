"""
Gallery-Based Face Recognition Service
Monitors gallery/{global_id}/cam1/ directories and performs face recognition
Uses FaceRecognitionManager for recognition with 5-match confirmation logic
"""

import os
import sys
import json
import time
import cv2
import numpy as np
import threading
import signal
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, Set, Optional, Tuple, List

# Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    print("[FACE-SERVICE] Redis not available")
    REDIS_AVAILABLE = False
    redis = None

# Import required modules
from config import Config
from model_manager import ModelManager
from utils import Utils
from face_recognition_manager import FaceRecognitionManager

# Celery for notifications (optional)
try:
    from celery_tasks import send_welcome_message, send_face_onboarding_message
    CELERY_AVAILABLE = True
except ImportError:
    print("[FACE-SERVICE] Celery not available")
    CELERY_AVAILABLE = False
    def send_welcome_message(*args, **kwargs): pass
    def send_face_onboarding_message(*args, **kwargs): pass


class GalleryBasedFaceRecognitionService:
    """
    Gallery-based face recognition service
    Monitors gallery/{global_id}/cam1/ directories and performs asynchronous face recognition
    """
    
    def __init__(self, redis_host='localhost', redis_port=6379, gallery_base_dir='gallery'):
        print("=" * 80)
        print("GALLERY-BASED FACE RECOGNITION SERVICE")
        print("=" * 80)
        
        if not REDIS_AVAILABLE:
            raise RuntimeError("Redis is required for this service")
        
        # Redis setup
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        self.redis_pubsub_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        
        try:
            self.redis_client.ping()
            print(f"[REDIS] ✓ Connected to Redis at {redis_host}:{redis_port}")
        except redis.ConnectionError:
            raise RuntimeError("Failed to connect to Redis")
        
        # Initialize core components
        print("[INIT] Loading models and utilities...")
        self.model_manager = ModelManager()
        self.utils = Utils()
        
        # Initialize Face Recognition Manager
        print("[INIT] Initializing Face Recognition Manager...")
        self.face_recognition_manager = FaceRecognitionManager(
            model_manager=self.model_manager,
            utils=self.utils,
            reid_tracker=None,  # Standalone mode
            use_persistent_cache=True,
            encryption_password=None
        )
        
        # Gallery configuration
        self.gallery_base_dir = Path(gallery_base_dir)
        self.target_camera = 'cam1'  # Only process cam1
        
        # Recognition tracking per global_id
        self.recognition_tracker = {}  # {global_id: {recognition_counts, confirmed, etc.}}
        self.confirmed_ids = set()  # Quick lookup for confirmed IDs
        self.global_id_to_username = {}  # Final mappings
        self.username_to_global_id = {}
        
        # Confirmation configuration
        self.confirmation_threshold = 5  # Need 5 matches to confirm
        
        # Service state
        self.running = False
        self.shutdown_flag = False
        self.scan_interval = 3.0  # Scan gallery every 3 seconds
        
        # Statistics
        self.stats = {
            'total_scans': 0,
            'total_crops_processed': 0,
            'total_recognitions': 0,
            'total_confirmations': 0,
            'active_global_ids': 0,
            'confirmed_global_ids': 0
        }
        
        # Threading
        self.recognition_lock = threading.Lock()
        
        # Metrics
        self.last_metrics_time = time.time()
        self.metrics_interval = 60
        
        # CSV paths
        self.mappings_csv = Path('face_recognition_mappings.csv')
        self.enhanced_mappings_csv = Path('enhanced_face_recognition_mappings.csv')
        
        print("=" * 80)
        print("✅ Gallery-Based Face Recognition Service initialized")
        print(f"   Gallery: {self.gallery_base_dir.absolute()}")
        print(f"   Camera: {self.target_camera}")
        print(f"   Confirmation: {self.confirmation_threshold} matches")
        print(f"   Scan interval: {self.scan_interval}s")
        print(f"   Celery: {'Enabled' if CELERY_AVAILABLE else 'Disabled'}")
        print("=" * 80)
    
    def _initialize_tracking_for_id(self, global_id: int):
        """Initialize tracking structure for a new global_id"""
        if global_id not in self.recognition_tracker:
            self.recognition_tracker[global_id] = {
                'recognition_counts': Counter(),  # {username: count}
                'confirmed': False,
                'confirmed_name': None,
                'confirmation_time': None,
                'processed_crops': set(),  # Set of processed crop filenames
                'total_attempts': 0,
                'first_seen': datetime.now().isoformat(),
                'last_processed': None
            }
            print(f"[TRACKER] Initialized tracking for Global ID {global_id}")
    
    def _get_gallery_dir(self, global_id: int) -> Optional[Path]:
        """Get gallery directory path for a global_id and cam1"""
        gallery_dir = self.gallery_base_dir / f"id_{global_id}" / self.target_camera
        if gallery_dir.exists():
            return gallery_dir
        return None
    
    def _get_all_active_global_ids(self) -> List[int]:
        """Scan gallery base directory and return all global_ids with cam1 directories"""
        active_ids = []
        
        if not self.gallery_base_dir.exists():
            return active_ids
        
        try:
            # Iterate through gallery subdirectories
            for global_id_dir in self.gallery_base_dir.iterdir():
                if not global_id_dir.is_dir():
                    continue
                
                # Check if directory name follows id_X format
                try:
                    if global_id_dir.name.startswith('id_'):
                        global_id = int(global_id_dir.name.replace('id_', ''))
                    else:
                        # Fallback: try to parse as plain number
                        global_id = int(global_id_dir.name)
                except ValueError:
                    continue
                
                # Check if cam1 directory exists
                cam1_dir = global_id_dir / self.target_camera
                if cam1_dir.exists() and cam1_dir.is_dir():
                    active_ids.append(global_id)
        
        except Exception as e:
            print(f"[ERROR] Failed to scan gallery directory: {e}")
        
        return sorted(active_ids)
    
    def _get_unprocessed_crops(self, global_id: int) -> List[Path]:
        """Get list of unprocessed crop images for a global_id"""
        gallery_dir = self._get_gallery_dir(global_id)
        if not gallery_dir:
            return []
        
        # Initialize tracking if needed
        self._initialize_tracking_for_id(global_id)
        
        processed_crops = self.recognition_tracker[global_id]['processed_crops']
        
        # Get all image files in gallery
        try:
            all_crops = sorted([
                f for f in gallery_dir.iterdir()
                if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
            
            # Filter out already processed crops
            unprocessed = [c for c in all_crops if c.name not in processed_crops]
            
            return unprocessed
        
        except Exception as e:
            print(f"[ERROR] Failed to get crops for Global ID {global_id}: {e}")
            return []
    
    def _process_crop(self, global_id: int, crop_path: Path) -> Optional[str]:
        """
        Process a single crop using FaceRecognitionManager
        
        Returns:
            username if recognized, None otherwise
        """
        try:
            # Load crop image
            crop_image = cv2.imread(str(crop_path))
            if crop_image is None:
                print(f"[WARN] Failed to load crop: {crop_path}")
                return None
            
            # Use FaceRecognitionManager to recognize face
            recognition_result = self.face_recognition_manager.recognize_face_in_crop(
                crop=crop_image,
                global_id=global_id
            )
            
            if recognition_result:
                username = recognition_result.get('username') or recognition_result.get('user_name')
                confidence = recognition_result.get('confidence', 0.0)
                
                if username and username != 'Unknown':
                    print(f"[RECOG] Global ID {global_id} -> {username} (conf: {confidence:.3f}) from {crop_path.name}")
                    return username
                else:
                    print(f"[RECOG] Global ID {global_id} -> No match from {crop_path.name}")
                    return None
            else:
                print(f"[RECOG] Global ID {global_id} -> No face detected in {crop_path.name}")
                return None
        
        except Exception as e:
            print(f"[ERROR] Failed to process crop {crop_path}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _check_confirmation(self, global_id: int) -> bool:
        """
        Check if a global_id has reached confirmation threshold
        
        Returns:
            True if confirmed, False otherwise
        """
        tracker = self.recognition_tracker[global_id]
        
        if tracker['confirmed']:
            return True
        
        # Check if any username has reached threshold
        recognition_counts = tracker['recognition_counts']
        
        if not recognition_counts:
            return False
        
        # Get username with most matches
        most_common = recognition_counts.most_common(1)
        if most_common:
            username, count = most_common[0]
            
            if count >= self.confirmation_threshold:
                # CONFIRMED!
                self._mark_as_confirmed(global_id, username)
                return True
        
        return False
    
    def _mark_as_confirmed(self, global_id: int, username: str):
        """Mark a global_id as confirmed with username"""
        with self.recognition_lock:
            tracker = self.recognition_tracker[global_id]
            tracker['confirmed'] = True
            tracker['confirmed_name'] = username
            tracker['confirmation_time'] = datetime.now().isoformat()
            
            # Add to confirmed set and mappings
            self.confirmed_ids.add(global_id)
            self.global_id_to_username[global_id] = username
            self.username_to_global_id[username] = global_id
            
            self.stats['total_confirmations'] += 1
            
            print("\n" + "🎉" * 40)
            print(f"✅ CONFIRMED: Global ID {global_id} -> {username}")
            print(f"   Total matches: {tracker['recognition_counts'][username]}")
            print(f"   Total attempts: {tracker['total_attempts']}")
            print(f"   Crops processed: {len(tracker['processed_crops'])}")
            print("🎉" * 40 + "\n")
            
            # Publish to Redis
            self._publish_face_confirmation(global_id, username, tracker)
            
            # Update CSV
            self._update_csv_mappings(global_id, username)
            
            # Send welcome message (if Celery available)
            if CELERY_AVAILABLE:
                try:
                    send_welcome_message.delay(global_id, username)
                except Exception as e:
                    print(f"[CELERY] Failed to send welcome message: {e}")
    
    def _publish_face_confirmation(self, global_id: int, username: str, tracker: dict):
        """Publish face confirmation to Redis for exercise tracker"""
        try:
            # Prepare message
            message = {
                'camera_id': self.target_camera,
                'timestamp': datetime.now().isoformat(),
                'global_id': global_id,
                'username': username,
                'face_recognized': True,
                'confidence': tracker['recognition_counts'][username] / tracker['total_attempts'],
                'confirmation_type': '5_match_confirmed',
                'total_crops_processed': len(tracker['processed_crops']),
                'total_matches': tracker['recognition_counts'][username],
                'confirmation_time': tracker['confirmation_time']
            }
            
            # Publish to face:updates channel
            self.redis_pubsub_client.publish('face:updates', json.dumps(message))
            print(f"[REDIS] Published face confirmation for Global ID {global_id} -> {username}")
            
            # Also publish to face:recognition:results channel
            result_message = {
                'timestamp': datetime.now().isoformat(),
                'camera_id': self.target_camera,
                'face': {
                    'global_id': global_id,
                    'username': username,
                    'confidence': tracker['recognition_counts'][username] / tracker['total_attempts'],
                    'face_recognized': True,
                    'confirmation_type': 'gallery_5_match'
                }
            }
            
            self.redis_pubsub_client.publish('face:recognition:results', json.dumps(result_message))
            
        except Exception as e:
            print(f"[ERROR] Failed to publish face confirmation: {e}")
    
    def _update_csv_mappings(self, global_id: int, username: str):
        """Update CSV files with face recognition mapping"""
        try:
            # Update basic mappings CSV
            self._update_basic_csv(global_id, username)
            
            # Update enhanced mappings CSV (if needed)
            self._update_enhanced_csv(global_id, username)
            
        except Exception as e:
            print(f"[ERROR] Failed to update CSV: {e}")
    
    def _update_basic_csv(self, global_id: int, username: str):
        """Update face_recognition_mappings.csv"""
        import csv
        
        # Read existing mappings
        mappings = {}
        if self.mappings_csv.exists():
            with open(self.mappings_csv, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    mappings[int(row['Global_ID'])] = row
        
        # Update or add mapping
        mappings[global_id] = {
            'Global_ID': global_id,
            'User_Name': username,
            'Confidence': 0.95,  # High confidence after 5 matches
            'Last_Updated': datetime.now().isoformat(),
            'Total_Cameras_Seen': 1  # Only cam1 for now
        }
        
        # Write back
        with open(self.mappings_csv, 'w', newline='') as f:
            fieldnames = ['Global_ID', 'User_Name', 'Confidence', 'Last_Updated', 'Total_Cameras_Seen']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for gid in sorted(mappings.keys()):
                writer.writerow(mappings[gid])
        
        print(f"[CSV] Updated {self.mappings_csv}")
    
    def _update_enhanced_csv(self, global_id: int, username: str):
        """Update enhanced_face_recognition_mappings.csv (if exists)"""
        import csv
        
        if not self.enhanced_mappings_csv.exists():
            return
        
        # Read existing mappings
        mappings = {}
        with open(self.enhanced_mappings_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mappings[int(row['Global_ID'])] = row
        
        # Update or add mapping
        if global_id in mappings:
            mappings[global_id]['User_Name'] = username
            mappings[global_id]['Confidence'] = 0.95
            mappings[global_id]['Last_Updated'] = datetime.now().isoformat()
        else:
            mappings[global_id] = {
                'Global_ID': global_id,
                'User_Name': username,
                'Confidence': 0.95,
                'Last_Updated': datetime.now().isoformat(),
                'Total_Cameras_Seen': 1,
                'Exercise_Types_Performed': '',
                'Total_Exercise_Reps': 0,
                'Total_Calories_Burned': 0.0
            }
        
        # Write back
        with open(self.enhanced_mappings_csv, 'w', newline='') as f:
            fieldnames = ['Global_ID', 'User_Name', 'Confidence', 'Last_Updated', 
                         'Total_Cameras_Seen', 'Exercise_Types_Performed', 
                         'Total_Exercise_Reps', 'Total_Calories_Burned']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for gid in sorted(mappings.keys()):
                writer.writerow(mappings[gid])
        
        print(f"[CSV] Updated {self.enhanced_mappings_csv}")
    
    def _scan_and_process_galleries(self):
        """Main processing loop - scan galleries and process unconfirmed IDs"""
        self.stats['total_scans'] += 1
        
        # Get all active global_ids
        active_ids = self._get_all_active_global_ids()
        self.stats['active_global_ids'] = len(active_ids)
        self.stats['confirmed_global_ids'] = len(self.confirmed_ids)
        
        if not active_ids:
            return
        
        # Process each global_id
        for global_id in active_ids:
            # Skip if already confirmed
            if global_id in self.confirmed_ids:
                continue
            
            # Initialize tracking if needed
            self._initialize_tracking_for_id(global_id)
            
            # Get unprocessed crops
            unprocessed_crops = self._get_unprocessed_crops(global_id)
            
            if not unprocessed_crops:
                continue
            
            print(f"[SCAN] Global ID {global_id}: Found {len(unprocessed_crops)} new crops")
            
            # Process each crop
            for crop_path in unprocessed_crops:
                # Process crop with FaceRecognitionManager
                username = self._process_crop(global_id, crop_path)
                
                # Update tracking
                tracker = self.recognition_tracker[global_id]
                tracker['total_attempts'] += 1
                tracker['processed_crops'].add(crop_path.name)
                tracker['last_processed'] = datetime.now().isoformat()
                
                if username:
                    tracker['recognition_counts'][username] += 1
                    self.stats['total_recognitions'] += 1
                
                self.stats['total_crops_processed'] += 1
                
                # Check for confirmation after each crop
                if self._check_confirmation(global_id):
                    # Confirmed! Stop processing this ID
                    print(f"[SCAN] Global ID {global_id} confirmed, stopping processing")
                    break
    
    def _print_metrics(self):
        """Print service metrics"""
        current_time = time.time()
        elapsed = current_time - self.last_metrics_time
        
        if elapsed < self.metrics_interval:
            return
        
        print("\n" + "=" * 80)
        print(f"[METRICS] Face Recognition Service - Last {int(elapsed)}s")
        print("=" * 80)
        
        print(f"  Total Scans: {self.stats['total_scans']}")
        print(f"  Active Global IDs: {self.stats['active_global_ids']}")
        print(f"  Confirmed IDs: {self.stats['confirmed_global_ids']}")
        print(f"  Crops Processed: {self.stats['total_crops_processed']}")
        print(f"  Recognitions: {self.stats['total_recognitions']}")
        print(f"  Confirmations: {self.stats['total_confirmations']}")
        
        # Show confirmed mappings
        if self.global_id_to_username:
            print("\n  Confirmed Mappings:")
            for gid, username in sorted(self.global_id_to_username.items()):
                tracker = self.recognition_tracker.get(gid, {})
                matches = tracker.get('recognition_counts', {}).get(username, 0)
                attempts = tracker.get('total_attempts', 0)
                print(f"    ID {gid} -> {username} ({matches}/{attempts} matches)")
        
        # Show in-progress recognitions
        in_progress = []
        for gid, tracker in self.recognition_tracker.items():
            if not tracker['confirmed'] and tracker['total_attempts'] > 0:
                counts = tracker['recognition_counts']
                if counts:
                    top_name, top_count = counts.most_common(1)[0]
                    in_progress.append(
                        f"ID {gid}: {top_name} ({top_count}/{self.confirmation_threshold})"
                    )
        
        if in_progress:
            print("\n  In Progress:")
            for line in in_progress[:5]:
                print(f"    {line}")
            if len(in_progress) > 5:
                print(f"    ... and {len(in_progress) - 5} more")
        
        print("=" * 80 + "\n")
        
        # Reset some counters
        self.last_metrics_time = current_time
    
    def run(self):
        """Main service loop"""
        print("[FACE-SERVICE] Starting gallery monitoring...")
        self.running = True
        
        print(f"[FACE-SERVICE] ✅ Monitoring: {self.gallery_base_dir.absolute()}")
        print(f"[FACE-SERVICE] ✅ Target camera: {self.target_camera}")
        print(f"[FACE-SERVICE] ✅ Scan interval: {self.scan_interval}s")
        print("[FACE-SERVICE] Press Ctrl+C to stop\n")
        
        try:
            while self.running and not self.shutdown_flag:
                # Scan and process galleries
                self._scan_and_process_galleries()
                
                # Print metrics
                self._print_metrics()
                
                # Sleep until next scan
                time.sleep(self.scan_interval)
                
        except KeyboardInterrupt:
            print("\n[FACE-SERVICE] Stopping...")
        except Exception as e:
            print(f"[FACE-SERVICE] Fatal error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Graceful shutdown"""
        print("\n[FACE-SERVICE] Shutting down...")
        self.running = False
        self.shutdown_flag = True
        
        # Final metrics
        print("\n" + "=" * 80)
        print("[FACE-SERVICE] FINAL STATISTICS")
        print("=" * 80)
        print(f"  Total Scans: {self.stats['total_scans']}")
        print(f"  Total Crops Processed: {self.stats['total_crops_processed']}")
        print(f"  Total Recognitions: {self.stats['total_recognitions']}")
        print(f"  Total Confirmations: {self.stats['total_confirmations']}")
        
        # Show all confirmed persons
        if self.global_id_to_username:
            print("\n  Final Face Recognition Mappings:")
            for global_id, username in sorted(self.global_id_to_username.items()):
                tracker = self.recognition_tracker.get(global_id, {})
                matches = tracker.get('recognition_counts', {}).get(username, 0)
                attempts = tracker.get('total_attempts', 0)
                crops = len(tracker.get('processed_crops', set()))
                print(f"    ID {global_id} -> {username} ({matches}/{attempts} matches, {crops} crops)")
        
        print("=" * 80)
        print("[FACE-SERVICE] ✅ Stopped successfully")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Gallery-Based Face Recognition Service')
    parser.add_argument('--redis-host', default='localhost', help='Redis host')
    parser.add_argument('--redis-port', type=int, default=6379, help='Redis port')
    parser.add_argument('--gallery-dir', default='gallery', help='Base gallery directory')
    parser.add_argument('--scan-interval', type=float, default=3.0, help='Gallery scan interval (seconds)')
    args = parser.parse_args()
    
    # Setup signal handler
    def signal_handler(sig, frame):
        print("\n[SIGNAL] Received interrupt signal")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Create and run service
    service = GalleryBasedFaceRecognitionService(
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        gallery_base_dir=args.gallery_dir
    )
    
    # Update scan interval if provided
    if args.scan_interval:
        service.scan_interval = args.scan_interval
    
    service.run()


if __name__ == "__main__":
    main()