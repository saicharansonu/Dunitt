"""
Redis Manager for caching exercise metrics and session data
"""
import redis
import json
import logging
import time
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Any
from config import Config

class RedisManager:
    """Manages Redis connections and caching operations for exercise tracking"""
    
    def __init__(self):
        # Redis configuration
        self.redis_host = getattr(Config, 'REDIS_HOST', 'localhost')
        self.redis_port = getattr(Config, 'REDIS_PORT', 6379)
        self.redis_db = getattr(Config, 'REDIS_DB', 0)
        self.redis_password = getattr(Config, 'REDIS_PASSWORD', None)
        
        # Connection settings
        self.redis_client = None
        self.connected = False
        
        # Cache settings
        self.daily_metrics_ttl = 7 * 24 * 60 * 60  # 7 days in seconds
        self.session_summary_ttl = 30 * 24 * 60 * 60  # 30 days in seconds
        self.user_cache_ttl = 24 * 60 * 60  # 24 hours for user specific caches
        
        # Key prefixes
        self.daily_metrics_prefix = "exercise:daily:"
        self.session_summary_prefix = "exercise:session:"
        self.user_metrics_prefix = "exercise:user:"
        self.face_recognition_prefix = "face:recognition:"
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize connection
        self._initialize_connection()

    def _initialize_connection(self):
        """Initialize Redis connection for Docker setup"""
        try:
            print(f"[REDIS] Connecting to Redis Docker container at {self.redis_host}:{self.redis_port}")
            
            self.redis_client = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                db=self.redis_db,
                password=self.redis_password,
                decode_responses=True,
                socket_timeout=10,
                socket_connect_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30,
                max_connections=20  # Connection pool for Docker
            )
            
            # Test connection with retry logic for Docker
            for attempt in range(3):
                try:
                    result = self.redis_client.ping()
                    if result:
                        self.connected = True
                        print(f"[REDIS] ✅ Connected to Redis Docker container successfully")
                        print(f"[REDIS] 🐳 Container info: {self.redis_host}:{self.redis_port} (DB: {self.redis_db})")
                        
                        # Test basic operations
                        self.redis_client.set('test_connection', 'ok', ex=10)
                        test_result = self.redis_client.get('test_connection')
                        if test_result == 'ok':
                            print(f"[REDIS] ✅ Read/write operations working correctly")
                        self.redis_client.delete('test_connection')
                        return
                        
                except redis.ConnectionError as e:
                    if attempt < 2:
                        print(f"[REDIS] ⚠️ Connection attempt {attempt + 1} failed, retrying...")
                        time.sleep(2)
                    else:
                        raise e
            
        except redis.ConnectionError as e:
            self.connected = False
            print(f"[REDIS] ❌ Failed to connect to Redis Docker container: {e}")
            print(f"[REDIS] 🐳 Make sure your Redis container is running:")
            print(f"[REDIS]    docker ps | grep redis")
            print(f"[REDIS]    docker run -d -p {self.redis_port}:6379 --name redis-exercise-tracker redis:alpine")
            self.redis_client = None
            
        except Exception as e:
            self.connected = False
            print(f"[REDIS] ❌ Unexpected error connecting to Redis: {e}")
            self.redis_client = None

    def test_connection(self) -> bool:
        """Test Redis Docker connection with detailed diagnostics"""
        if not self.redis_client:
            print(f"[REDIS] ❌ Redis client not initialized")
            return False
        
        try:
            # Test basic connectivity
            result = self.redis_client.ping()
            if not result:
                print(f"[REDIS] ❌ Redis ping failed")
                return False
            
            # Test read/write operations
            test_key = f"health_check_{int(time.time())}"
            self.redis_client.set(test_key, 'test_value', ex=5)
            retrieved_value = self.redis_client.get(test_key)
            self.redis_client.delete(test_key)
            
            if retrieved_value != 'test_value':
                print(f"[REDIS] ❌ Read/write test failed")
                return False
            
            # Get Redis info
            info = self.redis_client.info()
            redis_version = info.get('redis_version', 'unknown')
            used_memory = info.get('used_memory_human', 'unknown')
            
            print(f"[REDIS] ✅ Docker connection healthy")
            print(f"[REDIS] 📊 Version: {redis_version}, Memory: {used_memory}")
            
            self.connected = True
            return True
            
        except redis.ConnectionError as e:
            print(f"[REDIS] ❌ Docker connection test failed: {e}")
            print(f"[REDIS] 🔧 Check if Redis container is running:")
            print(f"[REDIS]    docker ps | grep redis")
            self.connected = False
            return False
            
        except Exception as e:
            print(f"[REDIS] ❌ Connection test error: {e}")
            self.connected = False
            return False

    def is_connected(self) -> bool:
        """Check if Redis is connected"""
        return self.connected and self.redis_client is not None

    def cache_daily_user_metrics(self, global_id: int, metrics: Dict[str, Any]) -> bool:
        """Cache daily exercise metrics for a user"""
        if not self.is_connected():
            return False
        
        try:
            today = date.today().isoformat()
            key = f"{self.daily_metrics_prefix}{today}:user:{global_id}"
            
            # Add metadata
            metrics['cached_at'] = datetime.now().isoformat()
            metrics['cache_key'] = key
            
            # Store as JSON
            self.redis_client.setex(
                key, 
                self.daily_metrics_ttl, 
                json.dumps(metrics, default=str)
            )
            
            # Also maintain a set of users for this date
            users_key = f"{self.daily_metrics_prefix}{today}:users"
            self.redis_client.sadd(users_key, str(global_id))
            self.redis_client.expire(users_key, self.daily_metrics_ttl)
            
            return True
            
        except Exception as e:
            print(f"[REDIS] ❌ Error caching daily metrics for user {global_id}: {e}")
            return False

    def get_daily_user_metrics(self, global_id: int, target_date: str = None) -> Optional[Dict[str, Any]]:
        """Get cached daily metrics for a user"""
        if not self.is_connected():
            return None
        
        try:
            if target_date is None:
                target_date = date.today().isoformat()
            
            key = f"{self.daily_metrics_prefix}{target_date}:user:{global_id}"
            data = self.redis_client.get(key)
            
            if data:
                return json.loads(data)
            
            return None
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting daily metrics for user {global_id}: {e}")
            return None

    def get_cached_users_for_date(self, target_date: str = None) -> List[str]:
        """Get all cached user keys for a specific date"""
        if not self.is_connected():
            return []
        
        try:
            if target_date is None:
                target_date = date.today().isoformat()
            
            pattern = f"{self.daily_metrics_prefix}{target_date}:user:*"
            return self.redis_client.keys(pattern)
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting cached users for date {target_date}: {e}")
            return []

    def cache_session_summary(self, session_date: str, summary: Dict[str, Any]) -> bool:
        """Cache session summary"""
        if not self.is_connected():
            return False
        
        try:
            key = f"{self.session_summary_prefix}{session_date}"
            
            # Add metadata
            summary['cached_at'] = datetime.now().isoformat()
            summary['cache_key'] = key
            
            # Store as JSON
            self.redis_client.setex(
                key,
                self.session_summary_ttl,
                json.dumps(summary, default=str)
            )
            
            return True
            
        except Exception as e:
            print(f"[REDIS] ❌ Error caching session summary for {session_date}: {e}")
            return False

    def get_session_summary(self, session_date: str) -> Optional[Dict[str, Any]]:
        """Get cached session summary"""
        if not self.is_connected():
            return None
        
        try:
            key = f"{self.session_summary_prefix}{session_date}"
            data = self.redis_client.get(key)
            
            if data:
                return json.loads(data)
            
            return None
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting session summary for {session_date}: {e}")
            return None

    def cache_user_face_recognition(self, global_id: int, username: str, confidence: float) -> bool:
        """Cache face recognition result"""
        if not self.is_connected():
            return False
        
        try:
            key = f"{self.face_recognition_prefix}user:{global_id}"
            
            face_data = {
                'global_id': global_id,
                'username': username,
                'confidence': confidence,
                'recognized_at': datetime.now().isoformat()
            }
            
            # Store with user cache TTL
            self.redis_client.setex(
                key,
                self.user_cache_ttl,
                json.dumps(face_data, default=str)
            )
            
            # Also maintain reverse mapping
            reverse_key = f"{self.face_recognition_prefix}username:{username}"
            self.redis_client.setex(
                reverse_key,
                self.user_cache_ttl,
                str(global_id)
            )
            
            return True
            
        except Exception as e:
            print(f"[REDIS] ❌ Error caching face recognition for user {global_id}: {e}")
            return False

    def get_user_face_recognition(self, global_id: int) -> Optional[Dict[str, Any]]:
        """Get cached face recognition for a user"""
        if not self.is_connected():
            return None
        
        try:
            key = f"{self.face_recognition_prefix}user:{global_id}"
            data = self.redis_client.get(key)
            
            if data:
                return json.loads(data)
            
            return None
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting face recognition for user {global_id}: {e}")
            return None

    def cache_realtime_metrics(self, global_id: int, camera_id: str, metrics: Dict[str, Any]) -> bool:
        """Cache real-time metrics for immediate access"""
        if not self.is_connected():
            return False
        
        try:
            key = f"{self.user_metrics_prefix}{global_id}:cam:{camera_id}:realtime"
            
            # Add timestamp
            metrics['timestamp'] = datetime.now().isoformat()
            metrics['global_id'] = global_id
            metrics['camera_id'] = camera_id
            
            # Store with short TTL for real-time data
            self.redis_client.setex(
                key,
                300,  # 5 minutes TTL for real-time data
                json.dumps(metrics, default=str)
            )
            
            return True
            
        except Exception as e:
            print(f"[REDIS] ❌ Error caching real-time metrics: {e}")
            return False

    def get_realtime_metrics(self, global_id: int, camera_id: str) -> Optional[Dict[str, Any]]:
        """Get real-time metrics for a user/camera combination"""
        if not self.is_connected():
            return None
        
        try:
            key = f"{self.user_metrics_prefix}{global_id}:cam:{camera_id}:realtime"
            data = self.redis_client.get(key)
            
            if data:
                return json.loads(data)
            
            return None
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting real-time metrics: {e}")
            return None

    def get_all_active_users(self) -> List[Dict[str, Any]]:
        """Get all users with real-time activity (last 5 minutes)"""
        if not self.is_connected():
            return []
        
        try:
            pattern = f"{self.user_metrics_prefix}*:realtime"
            keys = self.redis_client.keys(pattern)
            
            active_users = []
            for key in keys:
                data = self.redis_client.get(key)
                if data:
                    metrics = json.loads(data)
                    active_users.append(metrics)
            
            return active_users
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting active users: {e}")
            return []

    def cleanup_expired_data(self, days_to_keep: int = 7) -> int:
        """Clean up old cached data"""
        if not self.is_connected():
            return 0
        
        try:
            cutoff_date = date.today() - timedelta(days=days_to_keep)
            deleted_count = 0
            
            # Clean up daily metrics
            pattern = f"{self.daily_metrics_prefix}*"
            keys = self.redis_client.keys(pattern)
            
            for key in keys:
                try:
                    # Extract date from key
                    key_parts = key.split(':')
                    if len(key_parts) >= 3:
                        key_date = datetime.strptime(key_parts[2], '%Y-%m-%d').date()
                        if key_date < cutoff_date:
                            self.redis_client.delete(key)
                            deleted_count += 1
                except Exception:
                    continue  # Skip malformed keys
            
            print(f"[REDIS] 🧹 Cleaned up {deleted_count} expired cache entries")
            return deleted_count
            
        except Exception as e:
            print(f"[REDIS] ❌ Error during cleanup: {e}")
            return 0

    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get cache statistics"""
        if not self.is_connected():
            return {"status": "disconnected"}
        
        try:
            info = self.redis_client.info()
            
            # Count keys by prefix
            key_counts = {}
            for prefix in [self.daily_metrics_prefix, self.session_summary_prefix, 
                          self.user_metrics_prefix, self.face_recognition_prefix]:
                pattern = f"{prefix}*"
                keys = self.redis_client.keys(pattern)
                key_counts[prefix] = len(keys)
            
            # Get today's active users
            today = date.today().isoformat()
            today_users = len(self.get_cached_users_for_date(today))
            
            stats = {
                "status": "connected",
                "redis_version": info.get('redis_version', 'unknown'),
                "used_memory_human": info.get('used_memory_human', 'unknown'),
                "connected_clients": info.get('connected_clients', 0),
                "total_keys": info.get('db0', {}).get('keys', 0) if 'db0' in info else 0,
                "daily_metrics_keys": key_counts.get(self.daily_metrics_prefix, 0),
                "session_summary_keys": key_counts.get(self.session_summary_prefix, 0),
                "user_metrics_keys": key_counts.get(self.user_metrics_prefix, 0),
                "face_recognition_keys": key_counts.get(self.face_recognition_prefix, 0),
                "today_active_users": today_users,
                "cache_hit_ratio": self._calculate_hit_ratio()
            }
            
            return stats
            
        except Exception as e:
            print(f"[REDIS] ❌ Error getting cache statistics: {e}")
            return {"status": "error", "error": str(e)}

    def _calculate_hit_ratio(self) -> float:
        """Calculate cache hit ratio"""
        try:
            info = self.redis_client.info()
            hits = info.get('keyspace_hits', 0)
            misses = info.get('keyspace_misses', 0)
            
            if hits + misses == 0:
                return 0.0
            
            return hits / (hits + misses)
            
        except Exception:
            return 0.0

    def flush_all_cache(self) -> bool:
        """Flush all cached data (use with caution)"""
        if not self.is_connected():
            return False
        
        try:
            self.redis_client.flushdb()
            print("[REDIS] 🗑️ All cached data flushed")
            return True
            
        except Exception as e:
            print(f"[REDIS] ❌ Error flushing cache: {e}")
            return False

    def close_connection(self):
        """Close Redis connection"""
        if self.redis_client:
            try:
                self.redis_client.close()
                print("[REDIS] Connection closed")
            except Exception as e:
                print(f"[REDIS] Error closing connection: {e}")
        
        self.connected = False
        self.redis_client = None

    def __del__(self):
        """Cleanup on object destruction"""
        self.close_connection()


# Helper functions for integration with existing system
def get_redis_manager():
    """Get a Redis manager instance"""
    return RedisManager()

def cache_user_session_start(redis_manager: RedisManager, global_id: int, username: str = None):
    """Cache user session start"""
    if not redis_manager.is_connected():
        return False
    
    try:
        session_data = {
            'global_id': global_id,
            'username': username or f"user_{global_id}",
            'session_start': datetime.now().isoformat(),
            'status': 'active'
        }
        
        key = f"session:active:user:{global_id}"
        redis_manager.redis_client.setex(
            key,
            redis_manager.user_cache_ttl,
            json.dumps(session_data, default=str)
        )
        
        print(f"[REDIS] 🎯 Cached session start for user {global_id}")
        return True
        
    except Exception as e:
        print(f"[REDIS] ❌ Error caching session start: {e}")
        return False

def cache_user_session_end(redis_manager: RedisManager, global_id: int):
    """Cache user session end"""
    if not redis_manager.is_connected():
        return False
    
    try:
        # Get existing session data
        key = f"session:active:user:{global_id}"
        data = redis_manager.redis_client.get(key)
        
        if data:
            session_data = json.loads(data)
            session_data['session_end'] = datetime.now().isoformat()
            session_data['status'] = 'completed'
            
            # Move to completed sessions
            completed_key = f"session:completed:user:{global_id}:{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            redis_manager.redis_client.setex(
                completed_key,
                redis_manager.session_summary_ttl,
                json.dumps(session_data, default=str)
            )
            
            # Remove from active sessions
            redis_manager.redis_client.delete(key)
            
            print(f"[REDIS] 🏁 Cached session end for user {global_id}")
            return True
        
        return False
        
    except Exception as e:
        print(f"[REDIS] ❌ Error caching session end: {e}")
        return False