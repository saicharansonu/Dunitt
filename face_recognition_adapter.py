"""
Face Recognition Adapter for Exercise Services
Subscribes to face recognition updates and maintains mappings
"""

import json
import threading
import time
from datetime import datetime

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None


class DynamicFaceRecognitionAdapter:
    """
    Face recognition adapter that subscribes to face updates from Face Recognition Service
    Maintains global_id to username mappings dynamically
    """
    
    def __init__(self, redis_host='localhost', redis_port=6379):
        """Initialize adapter with Redis subscription"""
        self.global_id_to_username = {}
        self.username_to_global_id = {}
        self.last_update_times = {}
        self.total_updates_received = 0
        
        # Redis setup for receiving updates
        self.redis_client = None
        self.pubsub = None
        self.subscriber_thread = None
        self.running = False
        
        if REDIS_AVAILABLE:
            try:
                self.redis_client = redis.Redis(
                    host=redis_host, 
                    port=redis_port, 
                    decode_responses=True
                )
                self.redis_client.ping()
                
                # Setup subscription
                self.pubsub = self.redis_client.pubsub()
                self.pubsub.subscribe('face:updates', 'face:recognition:results')
                
                # Start subscriber thread
                self.running = True
                self.subscriber_thread = threading.Thread(
                    target=self._subscriber_worker, 
                    daemon=True
                )
                self.subscriber_thread.start()
                
                print(f"[FACE-ADAPTER] ✅ Connected to Redis at {redis_host}:{redis_port}")
                print("[FACE-ADAPTER] Subscribing to face recognition updates")
                
            except Exception as e:
                print(f"[FACE-ADAPTER] ⚠ Redis connection failed: {e}")
                print("[FACE-ADAPTER] Running in standalone mode without live updates")
    
    def _subscriber_worker(self):
        """Background worker to receive face recognition updates"""
        print("[FACE-ADAPTER] Subscriber thread started")
        
        try:
            for message in self.pubsub.listen():
                if not self.running:
                    break
                
                if message['type'] == 'message':
                    try:
                        data = json.loads(message['data'])
                        
                        # Handle face updates
                        if message['channel'] == 'face:updates':
                            self._process_face_update(data)
                        
                        # Handle full face recognition results
                        elif message['channel'] == 'face:recognition:results':
                            self._process_recognition_results(data)
                            
                    except Exception as e:
                        print(f"[FACE-ADAPTER] Error processing message: {e}")
                        
        except Exception as e:
            print(f"[FACE-ADAPTER] Subscriber error: {e}")
        
        print("[FACE-ADAPTER] Subscriber thread stopped")
    
    def _process_face_update(self, data):
        """Process face update message"""
        if not data.get('face_update'):
            return
        
        tracks = data.get('tracks', [])
        for track in tracks:
            global_id = track.get('global_id')
            username = track.get('username')
            
            if global_id and username:
                self._update_mapping(global_id, username)
    
    def _process_recognition_results(self, data):
        """Process full face recognition results"""
        faces = data.get('faces', [])
        
        for face in faces:
            global_id = face.get('global_id')
            username = face.get('username')
            
            if global_id and username:
                self._update_mapping(global_id, username)
    
    def _update_mapping(self, global_id, username):
        """Update internal mappings"""
        # Skip if it's just an ID placeholder
        if username == f"ID_{global_id}":
            return
        
        # Check if this is a new or changed mapping
        old_username = self.global_id_to_username.get(global_id)
        
        if old_username != username:
            # Update mappings
            self.global_id_to_username[global_id] = username
            self.username_to_global_id[username] = global_id
            
            # Remove old username mapping if exists
            if old_username and old_username in self.username_to_global_id:
                if self.username_to_global_id[old_username] == global_id:
                    del self.username_to_global_id[old_username]
            
            # Track update
            self.last_update_times[global_id] = time.time()
            self.total_updates_received += 1
            
            print(f"[FACE-ADAPTER] Updated: ID {global_id} -> {username} "
                  f"(Total mappings: {len(self.global_id_to_username)})")
    
    def get_display_name(self, global_id):
        """Get display name for global ID"""
        return self.global_id_to_username.get(global_id, f"ID_{global_id}")
    
    def get_username_mappings(self):
        """Get current username mappings"""
        return self.global_id_to_username.copy(), self.username_to_global_id.copy()
    
    def update_mapping(self, global_id, username):
        """Manual mapping update (for compatibility)"""
        self._update_mapping(global_id, username)
    
    def get_statistics(self):
        """Get adapter statistics"""
        return {
            'total_mappings': len(self.global_id_to_username),
            'total_updates': self.total_updates_received,
            'connected': self.redis_client is not None,
            'subscriber_active': self.subscriber_thread and self.subscriber_thread.is_alive()
        }
    
    def print_status(self):
        """Print current status"""
        stats = self.get_statistics()
        print("\n" + "=" * 60)
        print("[FACE-ADAPTER] Status Report")
        print("=" * 60)
        print(f"  Connected: {stats['connected']}")
        print(f"  Subscriber Active: {stats['subscriber_active']}")
        print(f"  Total Mappings: {stats['total_mappings']}")
        print(f"  Total Updates: {stats['total_updates']}")
        
        if self.global_id_to_username:
            print("\n  Current Mappings:")
            for global_id, username in sorted(self.global_id_to_username.items())[:10]:
                last_update = self.last_update_times.get(global_id, 0)
                age = time.time() - last_update if last_update else -1
                age_str = f"{age:.1f}s ago" if age >= 0 else "static"
                print(f"    ID {global_id} -> {username} ({age_str})")
            
            if len(self.global_id_to_username) > 10:
                print(f"    ... and {len(self.global_id_to_username) - 10} more")
        
        print("=" * 60 + "\n")
    
    def shutdown(self):
        """Shutdown the adapter"""
        print("[FACE-ADAPTER] Shutting down...")
        self.running = False
        
        if self.pubsub:
            self.pubsub.unsubscribe()
            self.pubsub.close()
        
        if self.subscriber_thread:
            self.subscriber_thread.join(timeout=2)
        
        print("[FACE-ADAPTER] ✅ Shutdown complete")


# Enhanced Exercise Classification Service that uses the dynamic adapter
class EnhancedExerciseClassificationService:
    """
    Exercise Classification Service with dynamic face recognition updates
    """
    
    def __init__(self, redis_host='localhost', redis_port=6379):
        """Initialize with dynamic face adapter"""
        print("=" * 80)
        print("ENHANCED EXERCISE CLASSIFICATION SERVICE")
        print("With Dynamic Face Recognition Updates")
        print("=" * 80)
        
        # Use the dynamic face adapter instead of simple adapter
        from exercise_classification_service import ExerciseClassificationService
        
        # Create base service
        self._base_init(redis_host, redis_port)
        
        # Replace face adapter with dynamic version
        self.face_recognition_manager = DynamicFaceRecognitionAdapter(redis_host, redis_port)
        
        # Re-initialize exercise tracker with new adapter
        from exercise_tracker import EnhancedExerciseTracker
        self.exercise_tracker = EnhancedExerciseTracker(self.face_recognition_manager)
        
        print("=" * 80)
        print("✅ Enhanced service ready with live face updates")
        print("=" * 80)
    
    def _base_init(self, redis_host, redis_port):
        """Initialize base components"""
        import redis
        from database_manager import DatabaseManager
        from database_update import DatabaseUpdateManager
        from config import Config
        
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        
        # Database setup
        self.db_core = DatabaseManager()
        self.database_manager = DatabaseUpdateManager(self.db_core)
        self.database_manager.start()
        
        # Service state
        self.running = False
        self.shutdown_flag = False
    
    def print_face_status(self):
        """Print face recognition adapter status"""
        if hasattr(self.face_recognition_manager, 'print_status'):
            self.face_recognition_manager.print_status()


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Face Recognition Adapter')
    parser.add_argument('--redis-host', default='localhost')
    parser.add_argument('--redis-port', type=int, default=6379)
    parser.add_argument('--test-duration', type=int, default=60, 
                       help='Test duration in seconds')
    args = parser.parse_args()
    
    print("Testing Dynamic Face Recognition Adapter")
    print("=" * 60)
    
    # Create adapter
    adapter = DynamicFaceRecognitionAdapter(args.redis_host, args.redis_port)
    
    # Run test
    print(f"Running for {args.test_duration} seconds...")
    print("The adapter will receive and display face recognition updates")
    
    try:
        start_time = time.time()
        while time.time() - start_time < args.test_duration:
            time.sleep(10)
            adapter.print_status()
            
    except KeyboardInterrupt:
        print("\nTest interrupted")
    
    finally:
        adapter.shutdown()
        print("Test completed")