"""
Prometheus metrics collector for the exercise tracking system
"""
import time
import threading
from datetime import datetime, date
from typing import Dict, Any, Optional
from prometheus_client import Counter, Gauge, Histogram, Info, start_http_server, CollectorRegistry, REGISTRY
import psutil
import redis
from config import Config

class ExerciseTrackingMetrics:
    """Prometheus metrics collector for exercise tracking system"""
    
    def __init__(self, port: int = 8000, redis_manager=None):
        self.port = port
        self.redis_manager = redis_manager
        self.monitoring_active = True
        
        # Initialize Prometheus metrics
        self._init_person_detection_metrics()
        self._init_exercise_metrics()
        self._init_face_recognition_metrics()
        self._init_system_metrics()
        self._init_redis_metrics()
        self._init_database_metrics()
        
        # Performance tracking
        self.last_update_time = time.time()
        
        print(f"[PROMETHEUS] Metrics initialized, will serve on port {port}")
    
    def _init_person_detection_metrics(self):
        """Initialize person detection metrics"""
        # Person detection counters
        self.persons_detected_total = Counter(
            'exercise_persons_detected_total',
            'Total number of persons detected',
            ['camera_id']
        )
        
        self.detection_failures_total = Counter(
            'exercise_detection_failures_total',
            'Total number of detection failures',
            ['camera_id', 'error_type']
        )
        
        # Current active persons
        self.active_persons_current = Gauge(
            'exercise_active_persons_current',
            'Current number of active persons being tracked',
            ['camera_id']
        )
        
        # Detection performance
        self.detection_latency = Histogram(
            'exercise_detection_latency_seconds',
            'Time taken for person detection per frame',
            ['camera_id'],
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
        )
        
        # Detection confidence
        self.detection_confidence = Histogram(
            'exercise_detection_confidence',
            'Detection confidence scores',
            ['camera_id'],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )
    
    def _init_exercise_metrics(self):
        """Initialize exercise tracking metrics"""
        # Exercise counters
        self.steps_total = Counter(
            'exercise_steps_total',
            'Total number of steps performed',
            ['user_id', 'username', 'camera_id']
        )
        
        self.exercise_reps_total = Counter(
            'exercise_reps_total',
            'Total number of exercise repetitions',
            ['user_id', 'username', 'camera_id', 'exercise_type', 'muscle_group']
        )
        
        self.calories_burned_total = Counter(
            'exercise_calories_burned_total',
            'Total calories burned',
            ['user_id', 'username', 'exercise_type']
        )
        
        # Current exercise activity
        self.current_exercise_intensity = Gauge(
            'exercise_current_intensity',
            'Current exercise intensity level (0-1)',
            ['user_id', 'username', 'camera_id']
        )
        
        self.active_exercise_sessions = Gauge(
            'exercise_active_sessions_current',
            'Number of currently active exercise sessions'
        )
        
        # Exercise sets and performance
        self.exercise_sets_completed = Counter(
            'exercise_sets_completed_total',
            'Total number of exercise sets completed',
            ['user_id', 'username', 'exercise_type']
        )
        
        self.exercise_session_duration = Histogram(
            'exercise_session_duration_seconds',
            'Duration of exercise sessions',
            ['user_id', 'username'],
            buckets=[60, 300, 600, 1200, 1800, 3600, 7200]  # 1m to 2h
        )
    
    def _init_face_recognition_metrics(self):
        """Initialize face recognition metrics"""
        # Face recognition counters
        self.face_recognitions_total = Counter(
            'exercise_face_recognitions_total',
            'Total number of successful face recognitions',
            ['username', 'camera_id']
        )
        
        self.face_recognition_failures = Counter(
            'exercise_face_recognition_failures_total',
            'Total number of face recognition failures',
            ['camera_id', 'failure_reason']
        )
        
        # Face recognition performance
        self.face_recognition_confidence = Histogram(
            'exercise_face_recognition_confidence',
            'Face recognition confidence scores',
            ['username'],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )
        
        self.face_recognition_latency = Histogram(
            'exercise_face_recognition_latency_seconds',
            'Time taken for face recognition processing',
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
        )
        
        # Known faces and mappings
        self.known_faces_total = Gauge(
            'exercise_known_faces_total',
            'Total number of known faces in database'
        )
        
        self.global_id_mappings = Gauge(
            'exercise_global_id_mappings_current',
            'Current number of Global ID to username mappings'
        )
    
    def _init_system_metrics(self):
        """Initialize system performance metrics"""
        # System resources
        self.cpu_usage_percent = Gauge(
            'exercise_system_cpu_usage_percent',
            'System CPU usage percentage'
        )
        
        self.memory_usage_bytes = Gauge(
            'exercise_system_memory_usage_bytes',
            'System memory usage in bytes'
        )
        
        self.gpu_memory_usage_bytes = Gauge(
            'exercise_system_gpu_memory_usage_bytes',
            'GPU memory usage in bytes'
        )
        
        # Camera processing metrics
        self.frames_processed_total = Counter(
            'exercise_frames_processed_total',
            'Total number of frames processed',
            ['camera_id']
        )
        
        self.frame_processing_latency = Histogram(
            'exercise_frame_processing_latency_seconds',
            'Time taken to process each frame',
            ['camera_id'],
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
        )
        
        self.camera_fps = Gauge(
            'exercise_camera_fps_current',
            'Current FPS for each camera',
            ['camera_id']
        )
        
        # System info
        self.system_info = Info(
            'exercise_system_info',
            'System information'
        )
        
        # Set system info
        self.system_info.info({
            'version': '1.0.0',
            'device': str(Config.DEVICE),
            'target_fps': str(Config.TARGET_FPS),
            'confidence_threshold': str(Config.CONFIDENCE_THRESHOLD),
            'redis_enabled': str(getattr(Config, 'REDIS_ENABLE_CACHING', False)),
            'database_enabled': str(Config.DB_ENABLE_UPDATES)
        })
    
    def _init_redis_metrics(self):
        """Initialize Redis metrics"""
        self.redis_operations_total = Counter(
            'exercise_redis_operations_total',
            'Total Redis operations',
            ['operation_type', 'status']
        )
        
        self.redis_cache_hits_total = Counter(
            'exercise_redis_cache_hits_total',
            'Total Redis cache hits'
        )
        
        self.redis_cache_misses_total = Counter(
            'exercise_redis_cache_misses_total',
            'Total Redis cache misses'
        )
        
        self.redis_connection_status = Gauge(
            'exercise_redis_connection_status',
            'Redis connection status (1=connected, 0=disconnected)'
        )
        
        self.redis_memory_usage_bytes = Gauge(
            'exercise_redis_memory_usage_bytes',
            'Redis memory usage in bytes'
        )
        
        self.redis_keys_total = Gauge(
            'exercise_redis_keys_total',
            'Total number of keys in Redis',
            ['key_type']
        )
    
    def _init_database_metrics(self):
        """Initialize database metrics"""
        self.database_operations_total = Counter(
            'exercise_database_operations_total',
            'Total database operations',
            ['operation_type', 'status']
        )
        
        self.database_connection_status = Gauge(
            'exercise_database_connection_status',
            'Database connection status (1=connected, 0=disconnected)'
        )
        
        self.database_queue_size = Gauge(
            'exercise_database_queue_size_current',
            'Current database operation queue size'
        )
        
        self.database_latency = Histogram(
            'exercise_database_latency_seconds',
            'Database operation latency',
            ['operation_type'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
        )
    
    def start_metrics_server(self):
        """Start the Prometheus metrics HTTP server"""
        try:
            start_http_server(self.port)
            print(f"[PROMETHEUS] ✅ Metrics server started on port {self.port}")
            print(f"[PROMETHEUS] 📊 Metrics available at: http://localhost:{self.port}/metrics")
            return True
        except Exception as e:
            print(f"[PROMETHEUS] ❌ Failed to start metrics server: {e}")
            return False
    
    def start_background_collector(self):
        """Start background thread to collect system metrics"""
        def collect_system_metrics():
            while self.monitoring_active:
                try:
                    # Collect system metrics
                    self.cpu_usage_percent.set(psutil.cpu_percent())
                    
                    memory = psutil.virtual_memory()
                    self.memory_usage_bytes.set(memory.used)
                    
                    # GPU metrics (if available)
                    try:
                        import torch
                        if torch.cuda.is_available():
                            gpu_memory = torch.cuda.memory_allocated()
                            self.gpu_memory_usage_bytes.set(gpu_memory)
                    except:
                        pass
                    
                    # Redis metrics (if available)
                    if self.redis_manager and self.redis_manager.is_connected():
                        self._collect_redis_metrics()
                    
                    time.sleep(10)  # Collect every 10 seconds
                    
                except Exception as e:
                    print(f"[PROMETHEUS] Error collecting system metrics: {e}")
                    time.sleep(30)
        
        collector_thread = threading.Thread(target=collect_system_metrics, daemon=True)
        collector_thread.start()
        print("[PROMETHEUS] 📊 Background metrics collector started")
    
    def _collect_redis_metrics(self):
        """Collect Redis-specific metrics"""
        try:
            if not self.redis_manager:
                return
                
            # Connection status
            connected = self.redis_manager.is_connected()
            self.redis_connection_status.set(1 if connected else 0)
            
            if connected:
                # Get Redis info
                info = self.redis_manager.redis_client.info()
                
                # Memory usage
                used_memory = info.get('used_memory', 0)
                self.redis_memory_usage_bytes.set(used_memory)
                
                # Cache hits/misses
                hits = info.get('keyspace_hits', 0)
                misses = info.get('keyspace_misses', 0)
                
                # Count keys by type
                daily_keys = len(self.redis_manager.redis_client.keys(f"{self.redis_manager.daily_metrics_prefix}*"))
                session_keys = len(self.redis_manager.redis_client.keys(f"{self.redis_manager.session_summary_prefix}*"))
                user_keys = len(self.redis_manager.redis_client.keys(f"{self.redis_manager.user_metrics_prefix}*"))
                
                self.redis_keys_total.labels(key_type='daily_metrics').set(daily_keys)
                self.redis_keys_total.labels(key_type='session_summary').set(session_keys)
                self.redis_keys_total.labels(key_type='user_metrics').set(user_keys)
                
        except Exception as e:
            print(f"[PROMETHEUS] Error collecting Redis metrics: {e}")
    
    # Metric update methods for integration with main system
    def record_person_detected(self, camera_id: str, confidence: float, processing_time: float):
        """Record a person detection event"""
        self.persons_detected_total.labels(camera_id=camera_id).inc()
        self.detection_confidence.labels(camera_id=camera_id).observe(confidence)
        self.detection_latency.labels(camera_id=camera_id).observe(processing_time)
    
    def record_detection_failure(self, camera_id: str, error_type: str):
        """Record a detection failure"""
        self.detection_failures_total.labels(camera_id=camera_id, error_type=error_type).inc()
    
    def update_active_persons(self, camera_id: str, count: int):
        """Update the count of active persons for a camera"""
        self.active_persons_current.labels(camera_id=camera_id).set(count)
    
    def record_exercise_activity(self, user_id: str, username: str, camera_id: str, 
                               steps: int = 0, reps: int = 0, exercise_type: str = "unknown",
                               muscle_group: str = "unknown", calories: float = 0):
        """Record exercise activity"""
        if steps > 0:
            self.steps_total.labels(
                user_id=user_id, username=username, camera_id=camera_id
            ).inc(steps)
        
        if reps > 0:
            self.exercise_reps_total.labels(
                user_id=user_id, username=username, camera_id=camera_id,
                exercise_type=exercise_type, muscle_group=muscle_group
            ).inc(reps)
        
        if calories > 0:
            self.calories_burned_total.labels(
                user_id=user_id, username=username, exercise_type=exercise_type
            ).inc(calories)
    
    def record_face_recognition(self, username: str, camera_id: str, confidence: float, 
                              processing_time: float, success: bool = True):
        """Record face recognition event"""
        if success:
            self.face_recognitions_total.labels(username=username, camera_id=camera_id).inc()
            self.face_recognition_confidence.labels(username=username).observe(confidence)
        else:
            self.face_recognition_failures.labels(
                camera_id=camera_id, failure_reason="low_confidence"
            ).inc()
        
        self.face_recognition_latency.observe(processing_time)
    
    def update_face_recognition_stats(self, known_faces_count: int, mappings_count: int):
        """Update face recognition statistics"""
        self.known_faces_total.set(known_faces_count)
        self.global_id_mappings.set(mappings_count)
    
    def record_frame_processed(self, camera_id: str, processing_time: float):
        """Record frame processing metrics"""
        self.frames_processed_total.labels(camera_id=camera_id).inc()
        self.frame_processing_latency.labels(camera_id=camera_id).observe(processing_time)
    
    def update_camera_fps(self, camera_id: str, fps: float):
        """Update camera FPS"""
        self.camera_fps.labels(camera_id=camera_id).set(fps)
    
    def record_redis_operation(self, operation: str, success: bool):
        """Record Redis operation"""
        status = "success" if success else "failure"
        self.redis_operations_total.labels(operation_type=operation, status=status).inc()
        
        if operation in ["get", "hget"] and success:
            self.redis_cache_hits_total.inc()
        elif operation in ["get", "hget"] and not success:
            self.redis_cache_misses_total.inc()
    
    def record_database_operation(self, operation: str, success: bool, latency: float):
        """Record database operation"""
        status = "success" if success else "failure"
        self.database_operations_total.labels(operation_type=operation, status=status).inc()
        self.database_latency.labels(operation_type=operation).observe(latency)
    
    def update_database_status(self, connected: bool, queue_size: int = 0):
        """Update database status"""
        self.database_connection_status.set(1 if connected else 0)
        self.database_queue_size.set(queue_size)
    
    def record_exercise_session_end(self, user_id: str, username: str, duration_seconds: float):
        """Record exercise session completion"""
        self.exercise_session_duration.labels(user_id=user_id, username=username).observe(duration_seconds)
    
    def update_exercise_intensity(self, user_id: str, username: str, camera_id: str, intensity: float):
        """Update current exercise intensity (0.0 to 1.0)"""
        self.current_exercise_intensity.labels(
            user_id=user_id, username=username, camera_id=camera_id
        ).set(intensity)
    
    def update_active_sessions(self, count: int):
        """Update number of active exercise sessions"""
        self.active_exercise_sessions.set(count)
    
    def stop_monitoring(self):
        """Stop background monitoring"""
        self.monitoring_active = False
        print("[PROMETHEUS] 📊 Monitoring stopped")


# Integration helper for main system
def create_metrics_collector(redis_manager=None, port: int = 8000) -> Optional[ExerciseTrackingMetrics]:
    """Create and start metrics collector"""
    try:
        metrics = ExerciseTrackingMetrics(port=port, redis_manager=redis_manager)
        
        if metrics.start_metrics_server():
            metrics.start_background_collector()
            return metrics
        else:
            return None
            
    except Exception as e:
        print(f"[PROMETHEUS] ❌ Failed to create metrics collector: {e}")
        return None
