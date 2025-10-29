"""
Video input/output management - DISK-BASED FRAME READING
Modified to read frames from disk (written by RTSP capture service)
"""
import cv2
import os
import time
from pathlib import Path
from collections import defaultdict
from config import Config
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

class VideoManager:
    """Manages video input and output operations - reads from disk frame buffer"""
    
    def __init__(self, frames_base_dir="frames"):
        """
        Initialize VideoManager with disk-based frame reading
        
        Args:
            frames_base_dir: Base directory where RTSP service writes frames
        """
        self.video_paths = Config.VIDEO_PATHS
        self.frames_base_dir = Path(frames_base_dir)
        self.camera_frame_dirs = {}
        self.fps_info = {}
        self.frame_interval = {}
        self.video_writer = None
        
        # Metrics tracking
        self.frames_loaded_count = defaultdict(int)
        self.frames_failed_count = defaultdict(int)
        self.last_metrics_time = time.time()
        self.metrics_interval = 60  # Log metrics every 60 seconds
        
        self.redis_client = None
        self.redis_queue_enabled = False
        if REDIS_AVAILABLE:
            try:
                self.redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
                self.redis_client.ping()
                self.redis_queue_enabled = True
                print(f"[VIDEO-REDIS] ✓ Redis queue enabled for fast frame retrieval")
            except Exception as e:
                print(f"[VIDEO-REDIS] ⚠ Redis not available, using disk scanning: {e}")
                self.redis_client = None
        self._initialize_disk_reading()
    
    def _get_frame_path_from_queue(self, cam_id):
        """
        Get frame path from Redis queue (faster than directory scanning)
        Falls back to disk scanning if queue is empty or unavailable
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            Path object or None
        """
        if not self.redis_queue_enabled or not self.redis_client:
            return None
        
        try:
            queue_key = f"frames:queue:{cam_id}"
            frame_filename = self.redis_client.rpop(queue_key)
            
            if frame_filename:
                # Construct full path
                cam_dir = self.camera_frame_dirs.get(cam_id)
                if cam_dir:
                    frame_path = cam_dir / frame_filename
                    if frame_path.exists():
                        return frame_path
                    else:
                        # Frame was deleted or doesn't exist, continue to next
                        return self._get_frame_path_from_queue(cam_id)
            
            return None
            
        except Exception as e:
            # Fall back to disk scanning on any error
            return None
    def _initialize_disk_reading(self):
        """Initialize disk-based frame reading for all cameras"""
        print("[VIDEO-DISK] Initializing disk-based frame reading...")
        print(f"[VIDEO-DISK] Base directory: {self.frames_base_dir.absolute()}")
        
        # Ensure base directory exists
        if not self.frames_base_dir.exists():
            print(f"[VIDEO-DISK] Creating base directory: {self.frames_base_dir}")
            self.frames_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup camera frame directories
        self.camera_frame_dirs = {}
        for cam_id in self.video_paths.keys():
            cam_dir = self.frames_base_dir / cam_id
            
            # Create directory if it doesn't exist
            if not cam_dir.exists():
                print(f"[VIDEO-DISK] Creating directory for {cam_id}: {cam_dir}")
                cam_dir.mkdir(parents=True, exist_ok=True)
            
            self.camera_frame_dirs[cam_id] = cam_dir
            print(f"[VIDEO-DISK] Configured {cam_id}: {cam_dir}")
        
        # Set default FPS info (3 FPS target from RTSP service)
        self.fps_info = {cam_id: 3 for cam_id in self.video_paths.keys()}
        
        # Calculate frame intervals for target FPS
        self.frame_interval = {
            cam_id: 1  # Process every frame from disk (already at 3 FPS)
            for cam_id in self.video_paths.keys()
        }
        
        print(f"[VIDEO-DISK] Initialized {len(self.camera_frame_dirs)} camera directories")
        print(f"[VIDEO-DISK] Camera IDs: {list(self.camera_frame_dirs.keys())}")
        print(f"[VIDEO-DISK] Target FPS: {self.fps_info}")
        print(f"[VIDEO-DISK] Frame intervals: {self.frame_interval}")
        
        # Print initial backlog
        self._print_backlog_status()
    
    def _get_oldest_frame_path(self, cam_id):
        """
        Get path to oldest frame file for a camera
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            Path object or None if no frames available
        """
        if cam_id not in self.camera_frame_dirs:
            return None
        
        cam_dir = self.camera_frame_dirs[cam_id]
        
        try:
            # Get all .jpg files (exclude temp files starting with _tmp_)
            frame_files = [
                f for f in cam_dir.glob("*.jpg") 
                if not f.name.startswith("_tmp_")
            ]
            
            if not frame_files:
                return None
            
            # Use min() instead of sort() - O(n) instead of O(n log n)
            # Much faster when you only need the oldest file
            oldest_frame = min(frame_files, key=lambda f: f.name)
            return oldest_frame
            
        except Exception as e:
            print(f"[VIDEO-DISK] Error scanning {cam_id}: {e}")
            return None
    
    def _load_and_delete_frame(self, frame_path):
        """
        Load frame from disk and delete the file
        
        Args:
            frame_path: Path to frame file
            
        Returns:
            (success, frame) tuple - frame is None if loading failed
        """
        try:
            # Load frame
            frame = cv2.imread(str(frame_path))
            
            if frame is None:
                print(f"[VIDEO-DISK] ERROR: Failed to load frame: {frame_path.name}")
                # Delete corrupt frame
                try:
                    frame_path.unlink()
                    print(f"[VIDEO-DISK] Deleted corrupt frame: {frame_path.name}")
                except Exception as del_err:
                    print(f"[VIDEO-DISK] Failed to delete corrupt frame: {del_err}")
                return False, None
            
            # Successfully loaded, now delete
            try:
                frame_path.unlink()
            except Exception as del_err:
                print(f"[VIDEO-DISK] WARNING: Failed to delete frame after loading: {del_err}")
                # Continue anyway - we have the frame
            
            return True, frame
            
        except Exception as e:
            print(f"[VIDEO-DISK] ERROR: Exception loading frame {frame_path.name}: {e}")
            # Try to delete problematic frame
            try:
                if frame_path.exists():
                    frame_path.unlink()
            except:
                pass
            return False, None
    
    def read_frame(self, cam_id):
        """
        Read frame from disk for a specific camera
        Compatible API with cv2.VideoCapture.read()
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            (ret, frame) tuple - same as cv2.VideoCapture.read()
        """
        # Get oldest frame path
        frame_path = self._get_frame_path_from_queue(cam_id)
        
        if frame_path is None:
            frame_path = self._get_oldest_frame_path(cam_id)
    
        if frame_path is None:
            return False, None

        
        # Load and delete frame
        ret, frame = self._load_and_delete_frame(frame_path)
        
        # Update metrics
        if ret:
            self.frames_loaded_count[cam_id] += 1
        else:
            self.frames_failed_count[cam_id] += 1
        
        # Periodic metrics logging
        current_time = time.time()
        if current_time - self.last_metrics_time >= self.metrics_interval:
            self._print_metrics()
            self.last_metrics_time = current_time
        
        return ret, frame
    
    def get_queue_depth(self, cam_id):
        """Get number of frames in Redis queue for a camera"""
        if not self.redis_queue_enabled or not self.redis_client:
            return 0
        
        try:
            queue_key = f"frames:queue:{cam_id}"
            return self.redis_client.llen(queue_key)
        except:
            return 0
        
    def get_backlog(self, cam_id):
        """
        Get number of frames waiting to be processed for a camera
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            int: Number of frames in camera's directory
        """
        if cam_id not in self.camera_frame_dirs:
            return 0
        
        try:
            cam_dir = self.camera_frame_dirs[cam_id]
            frame_files = [
                f for f in cam_dir.glob("*.jpg") 
                if not f.name.startswith("_tmp_")
            ]
            return len(frame_files)
        except Exception as e:
            print(f"[VIDEO-DISK] Error counting frames for {cam_id}: {e}")
            return 0
    
    def get_total_backlog(self):
        """
        Get total number of frames waiting across all cameras
        
        Returns:
            int: Total frames waiting
        """
        return sum(self.get_backlog(cam_id) for cam_id in self.camera_frame_dirs.keys())
    
    def get_backlog_seconds(self, cam_id):
        """
        Get backlog in seconds for a camera (assuming 3 FPS capture rate)
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            float: Backlog in seconds
        """
        backlog_frames = self.get_backlog(cam_id)
        fps = self.fps_info.get(cam_id, 3)
        return backlog_frames / fps if fps > 0 else 0
    
    def _print_backlog_status(self):
        """Print current backlog status for all cameras"""
        print("\n" + "=" * 70)
        print("[VIDEO-DISK] BACKLOG STATUS")
        print("=" * 70)
        
        total_backlog = 0
        for cam_id in sorted(self.camera_frame_dirs.keys()):
            backlog = self.get_backlog(cam_id)
            backlog_sec = self.get_backlog_seconds(cam_id)
            total_backlog += backlog
            
            status_icon = "🟢" if backlog < 30 else "🟡" if backlog < 100 else "🔴"
            print(f"  {status_icon} {cam_id:10s}: {backlog:4d} frames ({backlog_sec:.1f}s backlog)")
        
        print(f"  {'TOTAL':11s}: {total_backlog:4d} frames")
        print("=" * 70 + "\n")
    
    def _print_metrics(self):
        """Print frame loading metrics"""
        print("\n" + "=" * 70)
        print("[VIDEO-DISK] METRICS (Last 60 seconds)")
        print("=" * 70)
        
        total_loaded = sum(self.frames_loaded_count.values())
        total_failed = sum(self.frames_failed_count.values())
        total_processed = total_loaded + total_failed
        
        for cam_id in sorted(self.camera_frame_dirs.keys()):
            loaded = self.frames_loaded_count[cam_id]
            failed = self.frames_failed_count[cam_id]
            backlog = self.get_backlog(cam_id)
            
            success_rate = (loaded / (loaded + failed) * 100) if (loaded + failed) > 0 else 0
            fps = loaded / self.metrics_interval if self.metrics_interval > 0 else 0
            
            print(f"  {cam_id:10s}: {loaded:4d} loaded | {failed:2d} failed | "
                  f"{success_rate:5.1f}% success | {fps:.2f} FPS | {backlog:4d} backlog")
        
        total_fps = total_loaded / self.metrics_interval if self.metrics_interval > 0 else 0
        print(f"  {'TOTAL':10s}: {total_loaded:4d} loaded | {total_failed:2d} failed | "
              f"{total_fps:.2f} FPS")
        print("=" * 70 + "\n")
        
        # Reset counters
        self.frames_loaded_count.clear()
        self.frames_failed_count.clear()
    
    def get_camera_capture(self, cam_id):
        """
        Legacy method for compatibility - returns None since we don't use VideoCapture
        
        Args:
            cam_id: Camera identifier
            
        Returns:
            None (disk-based reading doesn't use VideoCapture objects)
        """
        return None
    
    def get_fps_info(self, cam_id):
        """Get FPS info for a camera"""
        return self.fps_info.get(cam_id, 3)
    
    def get_frame_interval(self, cam_id):
        """Get frame interval for a camera"""
        return self.frame_interval.get(cam_id, 1)
    
    def initialize_video_writer(self, width, height):
        """Initialize video writer for output"""
        if self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                Config.OUTPUT_FILENAME, 
                fourcc, 
                Config.OUTPUT_FPS, 
                (width, height)
            )
            print(f"[VIDEO] Video writer initialized: {width}x{height} at {Config.OUTPUT_FPS} FPS")
        return self.video_writer
    
    def write_frame(self, frame):
        """Write frame to output video"""
        if self.video_writer is not None:
            self.video_writer.write(frame)
    
    def release_cameras(self):
        """
        Release camera resources - for disk-based reading, just print status
        """
        print("[VIDEO-DISK] Releasing disk frame reading...")
        self._print_backlog_status()
        self._print_metrics()
    
    def release_video_writer(self):
        """Release video writer"""
        if self.video_writer is not None:
            self.video_writer.release()
            print(f"[VIDEO] Video saved as: {Config.OUTPUT_FILENAME}")
    
    def cleanup(self):
        """Clean up all video resources"""
        self.release_cameras()
        self.release_video_writer()
        cv2.destroyAllWindows()
        print("[VIDEO-DISK] All video resources cleaned up")
    
    def get_video_paths(self):
        """Get video paths dictionary"""
        return self.video_paths
    
    def print_status(self):
        """Print comprehensive status of video manager"""
        print("\n" + "=" * 70)
        print("[VIDEO-DISK] VIDEO MANAGER STATUS")
        print("=" * 70)
        print(f"  Mode: DISK-BASED FRAME READING")
        print(f"  Base directory: {self.frames_base_dir.absolute()}")
        print(f"  Cameras configured: {len(self.camera_frame_dirs)}")
        print(f"  Camera IDs: {list(self.camera_frame_dirs.keys())}")
        print("=" * 70)
        self._print_backlog_status()