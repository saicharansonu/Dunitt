"""
RTSP Frame Capture Service
Captures frames from multiple RTSP streams at 3 FPS and saves to disk
Each camera runs as a separate process with detailed logging and error recovery
"""

import os
import time
import signal
import sys
from pathlib import Path
from multiprocessing import Process, Event
from datetime import datetime
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None
# Note: cv2 imported inside run() to avoid Windows multiprocessing spawn issues


class CameraFrameCapture:
    """Single camera frame capture handler - runs in separate process"""
    
    def __init__(self, camera_id, video_path, base_frames_dir, stop_event):
        """
        Initialize camera capture
        
        Args:
            camera_id: Camera identifier (e.g., 'cam1')
            video_path: RTSP URL or video file path
            base_frames_dir: Base directory for saving frames
            stop_event: Multiprocessing Event for graceful shutdown
        """
        self.camera_id = camera_id
        self.video_path = video_path
        self.stop_event = stop_event
        
        # Create camera-specific directory
        self.output_dir = Path(base_frames_dir) / camera_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Target FPS
        self.target_fps = 3
        self.source_fps = None  # Will be detected from stream
        self.frame_interval = None  # Will be calculated
        
        # Stats tracking
        self.total_frames_read = 0
        self.total_frames_saved = 0
        self.total_errors = 0
        self.consecutive_failures = 0
        self.last_stats_time = time.time()
        self.start_time = time.time()
        
        # Reconnection parameters
        self.reconnect_attempts = 0
        self.max_backoff = 32  # Maximum backoff in seconds

        # VideoCapture
        self.cap = None

    def _push_frame_to_queue(self,  frame_filename):
        """Push frame filename to Redis queue for fast retrieval"""
        if self.redis_client:   
            try:
                queue_key = f"frames:queue:{self.camera_id}"
                self.redis_client.lpush(queue_key, frame_filename)
            except Exception as e:
                # Silent fail - disk scanning will still work as fallback
                pass
 
    def _get_backoff_delay(self):
        """Calculate exponential backoff: 1s, 2s, 4s, 8s, 16s, 32s (capped)"""
        delay = min(2 ** self.reconnect_attempts, self.max_backoff)
        return delay
    
    def _create_capture(self):
        """Create VideoCapture with optimal settings"""
        import cv2  # Import here to avoid Windows multiprocessing issues
        
        # Configure FFMPEG for RTSP
        if self.video_path.startswith('rtsp://'):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|"
                "max_delay;500000|"
                "reorder_queue_size;0|"
                "fflags;nobuffer+flush_packets"
            )
            cap = cv2.VideoCapture(self.video_path, cv2.CAP_FFMPEG)
        else:
            # For video files
            cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            return None
        
        # Detect source FPS
        detected_fps = cap.get(cv2.CAP_PROP_FPS)
        if detected_fps > 0:
            self.source_fps = detected_fps
            # Calculate frame interval: save every Nth frame to achieve 3 FPS
            self.frame_interval = max(1, int(detected_fps / self.target_fps))
            self._log(f"Detected source FPS: {self.source_fps:.2f}, "
                     f"will save every {self.frame_interval} frame(s) for {self.target_fps} FPS")
        else:
            # Fallback if FPS detection fails
            self.source_fps = 30
            self.frame_interval = 10
            self._log(f"WARNING: Could not detect FPS, using defaults "
                     f"(source: {self.source_fps}, interval: {self.frame_interval})")
        
        return cap
    
    def _connect(self):
        """Connect to video source with exponential backoff"""
        while not self.stop_event.is_set():
            self._log(f"Connecting to {self.video_path}...")
            
            self.cap = self._create_capture()
            
            if self.cap is not None:
                self._log(f"✅ Connected successfully")
                self.reconnect_attempts = 0
                self.consecutive_failures = 0
                return True
            
            # Connection failed
            self.reconnect_attempts += 1
            backoff = self._get_backoff_delay()
            self._log(f"❌ Connection failed (attempt {self.reconnect_attempts}). "
                     f"Retrying in {backoff}s...")
            
            # Wait with early exit on stop signal
            for _ in range(backoff):
                if self.stop_event.is_set():
                    return False
                time.sleep(1)
        
        return False
    
    def _save_frame_atomic(self, frame, timestamp_ms):
        """
        Save frame atomically using temp prefix → final name rename
        
        Args:
            frame: OpenCV frame
            timestamp_ms: Epoch timestamp in milliseconds
        """
        import cv2  # Import here to avoid Windows multiprocessing issues
        
        filename = f"{timestamp_ms}.jpg"
        temp_filename = f"_tmp_{timestamp_ms}.jpg"  # Prefix with _tmp_ (keeps .jpg extension)
        temp_path = self.output_dir / temp_filename
        final_path = self.output_dir / filename
        
        try:
            # Write to temporary file with .jpg extension (so OpenCV finds JPEG codec)
            success = cv2.imwrite(str(temp_path), frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 75])
            
            if not success:
                self._log(f"ERROR: Failed to write temp file {temp_filename}")
                return False
            
            # Push to Redis queue if available
            #cam_id = self.camera_id
            if success:
                self._push_frame_to_queue(final_path.name) 

            # Atomic rename
            temp_path.rename(final_path)
            self.total_frames_saved += 1
            return True
            
        except Exception as e:
            self._log(f"ERROR: Save failed - {e}")
            # Cleanup temp file if exists
            if temp_path.exists():
                temp_path.unlink()
            return False
    
    def _log(self, message):
        """Log message with timestamp and camera ID"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{self.camera_id}] {message}")
    
    def _print_stats(self):
        """Print statistics every minute"""
        now = time.time()
        elapsed_since_stats = now - self.last_stats_time
        
        if elapsed_since_stats >= 60:  # Every 1 minute
            total_elapsed = now - self.start_time
            
            # Calculate rates
            read_fps = self.total_frames_read / total_elapsed if total_elapsed > 0 else 0
            save_fps = self.total_frames_saved / total_elapsed if total_elapsed > 0 else 0
            error_rate = (self.total_errors / self.total_frames_read * 100) if self.total_frames_read > 0 else 0
            
            self._log("=" * 70)
            self._log(f"📊 STATS - Uptime: {total_elapsed/60:.1f} minutes")
            self._log(f"   Frames Read:  {self.total_frames_read:,} ({read_fps:.2f} fps)")
            self._log(f"   Frames Saved: {self.total_frames_saved:,} ({save_fps:.2f} fps target: {self.target_fps})")
            self._log(f"   Errors:       {self.total_errors:,} ({error_rate:.2f}%)")
            self._log(f"   Disk Usage:   ~{self.total_frames_saved * 50 / 1024:.2f} MB (est.)")
            self._log("=" * 70)
            
            self.last_stats_time = now
    
    # def run(self):
    #     """Main capture loop - runs in separate process"""
    #     import cv2  # Import here to avoid Windows multiprocessing issues

    #     redis_client = None
    #     try:
    #         import redis
    #         redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
    #         redis_client.ping()
    #         self._log("✓ Redis queue enabled")
    #     except Exception as e:
    #         self._log(f"⚠ Redis not available: {e}")
    #         redis_client = None
        
    #     # Store as instance variable
    #     self.redis_client = redis_client
    #     self._log(f"🎥 Starting frame capture service")
    #     self._log(f"   Output dir: {self.output_dir}")
    #     self._log(f"   Target FPS: {self.target_fps}")
        
    #     # Initial connection
    #     if not self._connect():
    #         self._log("Shutdown requested during connection")
    #         return
        
    #     try:
    #         while not self.stop_event.is_set():
    #             # Check if capture is still valid
    #             if self.cap is None or not self.cap.isOpened():
    #                 self._log("⚠️  Stream disconnected, reconnecting...")
    #                 if not self._connect():
    #                     break
    #                 continue
                
    #             # Read frame
    #             ret, frame = self.cap.read()
                
    #             if ret and frame is not None:
    #                 self.total_frames_read += 1
    #                 self.consecutive_failures = 0
                    
    #                 # Save every Nth frame to achieve target FPS
    #                 if self.total_frames_read % self.frame_interval == 0:
    #                     timestamp_ms = int(time.time() * 1000)
                        
    #                     if self._save_frame_atomic(frame, timestamp_ms):
    #                         pass  # Success - silent operation
    #                     else:
    #                         self.total_errors += 1
                    
    #                 # Print stats every minute
    #                 self._print_stats()
                    
    #             else:
    #                 # Frame read failed
    #                 self.consecutive_failures += 1
    #                 self.total_errors += 1
                    
    #                 if self.consecutive_failures == 1:
    #                     self._log(f"⚠️  Frame read failed")
                    
    #                 # If too many consecutive failures, reconnect
    #                 if self.consecutive_failures >= 30:
    #                     self._log(f"❌ Too many consecutive failures ({self.consecutive_failures}), reconnecting...")
                        
    #                     if self.cap:
    #                         self.cap.release()
    #                         self.cap = None
                        
    #                     if not self._connect():
    #                         break
    #                 else:
    #                     # Brief pause before retry
    #                     time.sleep(0.01)
        
    #     except KeyboardInterrupt:
    #         self._log("Interrupted by user")
        
    #     except Exception as e:
    #         self._log(f"💥 FATAL ERROR: {e}")
    #         import traceback
    #         traceback.print_exc()
        
    #     finally:
    #         # Cleanup
    #         if self.cap:
    #             self.cap.release()
            
    #         # Final stats
    #         total_elapsed = time.time() - self.start_time
    #         self._log("=" * 70)
    #         self._log("📊 FINAL STATS")
    #         self._log(f"   Total Runtime:  {total_elapsed/60:.2f} minutes")
    #         self._log(f"   Frames Read:    {self.total_frames_read:,}")
    #         self._log(f"   Frames Saved:   {self.total_frames_saved:,}")
    #         self._log(f"   Total Errors:   {self.total_errors:,}")
    #         self._log(f"   Files on Disk:  {len(list(self.output_dir.glob('*.jpg')))} frames")
    #         self._log("=" * 70)
    #         self._log("🛑 Camera capture stopped")

    def run(self):
        """Main capture loop - Optimized time-based capture with minimal CPU usage"""
        import cv2  # Import here to avoid Windows multiprocessing issues

        redis_client = None
        try:
            import redis
            redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
            redis_client.ping()
            self._log("✓ Redis queue enabled")
        except Exception as e:
            self._log(f"⚠ Redis not available: {e}")
            redis_client = None

        # Store as instance variable
        self.redis_client = redis_client
        self._log(f"🎥 Starting optimized time-based capture")
        self._log(f"   Output dir: {self.output_dir}")
        self._log(f"   Target FPS: {self.target_fps}")

        # Initial connection
        if not self._connect():
            self._log("Shutdown requested during connection")
            return

        # Time-based capture control
        target_interval = 1.0 / self.target_fps  # 0.333s for 3 FPS
        last_save_time = 0
        next_stats_time = time.time() + 60  # Check stats every 60s

        try:
            while not self.stop_event.is_set():
                current_time = time.time()

                # Check connection
                if self.cap is None or not self.cap.isOpened():
                    self._log("⚠️  Stream disconnected, reconnecting...")
                    if not self._connect():
                        break
                    last_save_time = time.time()  # Reset timing after reconnect
                    continue

                # Only process frame if enough time has passed
                time_since_last_save = current_time - last_save_time

                if time_since_last_save >= target_interval:
                    # Read and decode frame
                    ret, frame = self.cap.read()

                    if ret and frame is not None:
                        self.total_frames_read += 1
                        self.consecutive_failures = 0

                        # Save frame
                        timestamp_ms = int(current_time * 1000)
                        if self._save_frame_atomic(frame, timestamp_ms):
                            last_save_time = current_time
                        else:
                            self.total_errors += 1

                        # Print stats every minute (check once per frame capture)
                        if current_time >= next_stats_time:
                            self._print_stats()
                            next_stats_time = current_time + 60

                    else:
                        # Frame read failed - could be end of video or connection issue
                        is_video_file = not self.video_path.startswith('rtsp://')

                        if is_video_file:
                            # For video files: end of video = stop processing
                            self._log(f"📹 End of video file reached")
                            self._log(f"   Total frames processed: {self.total_frames_saved:,}")
                            break
                        else:
                            # For RTSP streams: frame failure = connection issue
                            self.consecutive_failures += 1
                            self.total_errors += 1

                            if self.consecutive_failures == 1:
                                self._log(f"⚠️  Frame read failed")

                            if self.consecutive_failures >= 30:
                                self._log(f"❌ Too many failures ({self.consecutive_failures}), reconnecting...")
                                if self.cap:
                                    self.cap.release()
                                    self.cap = None
                                if not self._connect():
                                    break
                                last_save_time = time.time()
                            else:
                                time.sleep(0.1)
                else:
                    # Sleep until next capture time to avoid busy-waiting
                    sleep_time = min(target_interval - time_since_last_save, 0.05)
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            self._log("Interrupted by user")

        except Exception as e:
            self._log(f"💥 FATAL ERROR: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # Cleanup
            if self.cap:
                self.cap.release()

            # Final stats
            total_elapsed = time.time() - self.start_time
            actual_fps = self.total_frames_saved / total_elapsed if total_elapsed > 0 else 0

            self._log("=" * 70)
            self._log("📊 FINAL STATS")
            self._log(f"   Total Runtime:  {total_elapsed/60:.2f} minutes")
            self._log(f"   Frames Saved:   {self.total_frames_saved:,}")
            self._log(f"   Actual FPS:     {actual_fps:.2f} (target: {self.target_fps})")
            self._log(f"   Total Errors:   {self.total_errors:,}")
            self._log(f"   Files on Disk:  {len(list(self.output_dir.glob('*.jpg')))} frames")
            self._log("=" * 70)
            self._log("🛑 Camera capture stopped")

class MultiCameraService:
    """Manages multiple camera capture processes"""
    
    def __init__(self, base_frames_dir="frames"):
        """
        Initialize multi-camera service
        
        Args:
            base_frames_dir: Base directory for all camera frames
        """
        self.base_frames_dir = Path(base_frames_dir)
        self.base_frames_dir.mkdir(exist_ok=True)
        
        self.processes = []
        self.stop_event = Event()
        
        # Signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        print(f"\n🛑 Received signal {signum}, shutting down gracefully...")
        self.stop()
        sys.exit(0)
    
    def start(self):
        """Start capture for all cameras from config"""
        from config import Config  # Import here to avoid Windows multiprocessing issues
        
        print("\n" + "=" * 80)
        print("🎥 RTSP FRAME CAPTURE SERVICE")
        print("=" * 80)
        print(f"Base directory: {self.base_frames_dir.absolute()}")
        print(f"Target FPS: 3 FPS per camera")
        print(f"Cameras configured: {len(Config.VIDEO_PATHS)}")
        print("=" * 80 + "\n")
        
        # Start process for each camera
        for camera_id, video_path in Config.VIDEO_PATHS.items():
            print(f"🚀 Starting {camera_id}: {video_path}")
            
            capture = CameraFrameCapture(
                camera_id=camera_id,
                video_path=video_path,
                base_frames_dir=self.base_frames_dir,
                stop_event=self.stop_event
            )
            
            process = Process(target=capture.run, name=f"Capture-{camera_id}")
            process.start()
            self.processes.append((camera_id, process))
        
        print(f"\n✅ All {len(self.processes)} camera processes started")
        print("Press Ctrl+C to stop\n")
    
    def wait(self):
        """Wait for all processes to complete"""
        try:
            for camera_id, process in self.processes:
                process.join()
        except KeyboardInterrupt:
            print("\n🛑 Keyboard interrupt received")
            self.stop()
    
    def stop(self):
        """Stop all camera processes gracefully"""
        print("\n🛑 Stopping all camera captures...")
        
        # Signal all processes to stop
        self.stop_event.set()
        
        # Wait for all processes with timeout
        for camera_id, process in self.processes:
            print(f"   Waiting for {camera_id} to stop...")
            process.join(timeout=5)
            
            if process.is_alive():
                print(f"   ⚠️  Force terminating {camera_id}")
                process.terminate()
                process.join(timeout=2)
        
        print("✅ All camera captures stopped")
    
    def status(self):
        """Print status of all processes"""
        print("\n" + "=" * 80)
        print("📊 CAMERA PROCESS STATUS")
        print("=" * 80)
        
        for camera_id, process in self.processes:
            status = "🟢 RUNNING" if process.is_alive() else "🔴 STOPPED"
            frames_dir = self.base_frames_dir / camera_id
            frame_count = len(list(frames_dir.glob('*.jpg'))) if frames_dir.exists() else 0
            
            print(f"{camera_id:10} | {status:12} | Frames on disk: {frame_count:,}")
        
        print("=" * 80 + "\n")


def main():
    """Main entry point"""
    # Import Config here to avoid Windows multiprocessing spawn issues
    from config import Config
    
    # Create service
    service = MultiCameraService(base_frames_dir="frames")
    
    try:
        # Start all cameras
        service.start()
        
        # Wait for processes
        service.wait()
        
    except Exception as e:
        print(f"💥 Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        service.stop()
        print("\n👋 Service terminated")


if __name__ == "__main__":
    # Required for Windows multiprocessing
    from multiprocessing import freeze_support
    freeze_support()
    
    main()