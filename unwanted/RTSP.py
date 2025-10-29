"""
RTSP Video Recorder
Records video from RTSP stream with optimized H.264 decoding
"""

import cv2
import time
import queue
from threading import Thread, Lock
from datetime import datetime
import os

# =============================================================================
# RTSP STREAM HANDLER (Same as before)
# =============================================================================
class RTSPStreamHandler:
    """Robust RTSP stream handler with buffering and error recovery"""
    
    def __init__(self, rtsp_url, buffer_size=1, reconnect_delay=2.0):
        self.rtsp_url = rtsp_url
        self.buffer_size = buffer_size
        self.reconnect_delay = reconnect_delay
        
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.running = False
        self.thread = None
        self.lock = Lock()
        
        self.last_frame = None
        self.frame_count = 0
        self.error_count = 0
        self.last_successful_read = time.time()
        
    def _create_capture(self):
        """Create VideoCapture with optimal RTSP settings"""
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;512000|"
            "max_delay;500000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer"
        )
        
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            return None
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    
    def _reader_thread(self):
        """Background thread for continuous frame reading"""
        consecutive_failures = 0
        max_failures = 30
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[RTSP] Reconnecting...")
                self.cap = self._create_capture()
                
                if self.cap is None:
                    time.sleep(self.reconnect_delay)
                    continue
                    
                print("[RTSP] Reconnected")
                consecutive_failures = 0
            
            ret, frame = self.cap.read()
            
            if ret:
                consecutive_failures = 0
                self.last_successful_read = time.time()
                self.frame_count += 1
                
                with self.lock:
                    self.last_frame = frame.copy()
                
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass
                    
            else:
                consecutive_failures += 1
                self.error_count += 1
                
                time_since_success = time.time() - self.last_successful_read
                
                if consecutive_failures >= max_failures or time_since_success > 5.0:
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    time.sleep(0.1)
                else:
                    time.sleep(0.01)
    
    def start(self):
        """Start the stream reader thread"""
        if self.running:
            return
        
        self.cap = self._create_capture()
        if self.cap is None:
            raise RuntimeError("Failed to connect to RTSP stream")
        
        self.running = True
        self.thread = Thread(target=self._reader_thread, daemon=True)
        self.thread.start()
        
        timeout = 5.0
        start = time.time()
        while self.last_frame is None and (time.time() - start) < timeout:
            time.sleep(0.1)
        
        if self.last_frame is None:
            self.stop()
            raise RuntimeError("No frames received within timeout")
        
        return True
    
    def read(self, timeout=1.0):
        """Read the latest frame"""
        if not self.running:
            return False, None
        
        try:
            frame = self.frame_queue.get(timeout=timeout)
            return True, frame
        except queue.Empty:
            with self.lock:
                if self.last_frame is not None:
                    return True, self.last_frame.copy()
            return False, None
    
    def stop(self):
        """Stop the stream reader"""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def get_stats(self):
        """Get stream statistics"""
        return {
            'frames': self.frame_count,
            'errors': self.error_count,
            'error_rate': self.error_count / max(self.frame_count, 1),
            'is_alive': self.running and (time.time() - self.last_successful_read) < 2.0
        }

# =============================================================================
# VIDEO RECORDER
# =============================================================================
def record_rtsp_stream(rtsp_url, output_filename=None, duration_seconds=30, 
                       show_preview=True, fps=30):
    """
    Record video from RTSP stream
    
    Args:
        rtsp_url: RTSP stream URL
        output_filename: Output video filename (auto-generated if None)
        duration_seconds: How long to record (seconds)
        show_preview: Show live preview while recording
        fps: Target FPS for output video
    
    Returns:
        Path to saved video file
    """
    
    # Generate filename if not provided
    if output_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"recording_{timestamp}.mp4"
    
    # Ensure output directory exists
    output_dir = os.path.dirname(output_filename)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("\n" + "="*60)
    print("RTSP VIDEO RECORDER")
    print("="*60)
    print(f"Output file: {output_filename}")
    print(f"Duration: {duration_seconds} seconds")
    print(f"Target FPS: {fps}")
    print(f"Preview: {'ON' if show_preview else 'OFF'}")
    print("="*60 + "\n")
    
    # Initialize RTSP stream
    stream = RTSPStreamHandler(rtsp_url, buffer_size=1, reconnect_delay=2.0)
    
    try:
        stream.start()
        print("[RECORDER] Stream connected successfully")
    except RuntimeError as e:
        print(f"[ERROR] Failed to start stream: {e}")
        return None
    
    # Get first frame to determine video properties
    ret, first_frame = stream.read(timeout=2.0)
    if not ret or first_frame is None:
        print("[ERROR] Could not read first frame")
        stream.stop()
        return None
    
    height, width = first_frame.shape[:2]
    print(f"[RECORDER] Video resolution: {width}x{height}")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'avc1' for H.264
    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print("[ERROR] Failed to initialize video writer")
        stream.stop()
        return None
    
    print("[RECORDER] Recording started...")
    
    if show_preview:
        cv2.namedWindow("Recording Preview", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Recording Preview", 800, 600)
    
    start_time = time.time()
    frames_recorded = 0
    frames_dropped = 0
    frame_skip = 8
    frame_count = 0
    try:
        while True:
            elapsed = time.time() - start_time
            
            # Check if duration reached
            if elapsed >= duration_seconds:
                print(f"\n[RECORDER] Duration reached ({duration_seconds}s)")
                break
            
            # Read frame
            ret, frame = stream.read(timeout=1.0)
            
            if not ret or frame is None:
                frames_dropped += 1
                break
            
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            # Write frame to video
            video_writer.write(frame)
            frames_recorded += 1
            
            # Show preview
            if show_preview:
                # Add recording indicator
                preview_frame = frame.copy()
                
                # Recording indicator (red dot)
                cv2.circle(preview_frame, (30, 30), 15, (0, 0, 255), -1)
                
                # Timer
                remaining = duration_seconds - elapsed
                timer_text = f"REC {remaining:.1f}s"
                cv2.putText(preview_frame, timer_text, (60, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Frame count
                cv2.putText(preview_frame, f"Frames: {frames_recorded}", (width - 150, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow("Recording Preview", preview_frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[RECORDER] Recording stopped by user")
                    break
            
            # Print progress every 2 seconds
            if frames_recorded % (fps * 2) == 0:
                progress = (elapsed / duration_seconds) * 100
                actual_fps = frames_recorded / elapsed if elapsed > 0 else 0
                print(f"[PROGRESS] {progress:.1f}% | "
                      f"Frames: {frames_recorded} | "
                      f"FPS: {actual_fps:.1f} | "
                      f"Dropped: {frames_dropped}")
    
    except KeyboardInterrupt:
        print("\n[RECORDER] Recording interrupted by user")
    
    finally:
        # Cleanup
        video_writer.release()
        stream.stop()
        if show_preview:
            cv2.destroyAllWindows()
        
        # Final statistics
        total_time = time.time() - start_time
        actual_fps = frames_recorded / total_time if total_time > 0 else 0
        stats = stream.get_stats()
        
        print("\n" + "="*60)
        print("RECORDING COMPLETE")
        print("="*60)
        print(f"Output file: {output_filename}")
        print(f"Duration: {total_time:.2f} seconds")
        print(f"Frames recorded: {frames_recorded}")
        print(f"Frames dropped: {frames_dropped}")
        print(f"Average FPS: {actual_fps:.2f}")
        print(f"Stream errors: {stats['errors']}")
        print(f"Error rate: {stats['error_rate']:.2%}")
        print(f"File size: {os.path.getsize(output_filename) / (1024*1024):.2f} MB")
        print("="*60 + "\n")
        
        return output_filename

# =============================================================================
# PLAYBACK FUNCTION
# =============================================================================
def play_recorded_video(video_path):
    """
    Play the recorded video
    
    Args:
        video_path: Path to video file
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] Video file not found: {video_path}")
        return
    
    print(f"\n[PLAYER] Playing: {video_path}")
    print("[PLAYER] Press 'q' to quit, SPACE to pause/resume")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("[ERROR] Could not open video file")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"[INFO] FPS: {fps:.2f} | Frames: {frame_count} | Duration: {duration:.2f}s")
    
    cv2.namedWindow("Video Playback", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Video Playback", 800, 600)
    
    paused = False
    frame_delay = int(1000 / fps) if fps > 0 else 30
    
    while True:
        if not paused:
            ret, frame = cap.read()
            
            if not ret:
                print("[PLAYER] End of video")
                break
            
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            progress = (current_frame / frame_count) * 100 if frame_count > 0 else 0
            
            # Add progress indicator
            cv2.putText(frame, f"Frame: {current_frame}/{frame_count} ({progress:.1f}%)",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Video Playback", frame)
        
        key = cv2.waitKey(frame_delay if not paused else 100) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            print(f"[PLAYER] {'Paused' if paused else 'Resumed'}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("[PLAYER] Playback finished")

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # RTSP Configuration
    username = "Saicharan12"
    password = "Saicharan%40123"
    ip = "192.168.0.131"
    rtsp_url = f"rtsp://{username}:{password}@{ip}:554/stream2"
    
    # Recording settings
    OUTPUT_FILE = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working\ml\workout_recording.mp4"
    DURATION = 700  # seconds
    FPS = 30
    SHOW_PREVIEW = True
    
    print("\n🎥 RTSP VIDEO RECORDER")
    print("=" * 60)
    
    # Record video
    video_path = record_rtsp_stream(
        rtsp_url=rtsp_url,
        output_filename=OUTPUT_FILE,
        duration_seconds=DURATION,
        show_preview=SHOW_PREVIEW,
        fps=FPS
    )
    
    if video_path:
        print(f"\n✅ Video saved successfully: {video_path}")
        
        # Ask user if they want to play the video
        print("\n" + "="*60)
        response = input("Do you want to play the recorded video? (y/n): ").strip().lower()
        
        if response == 'y':
            play_recorded_video(video_path)
        else:
            print(f"\n[INFO] You can play the video later using:")
            print(f"       python -c \"from this_script import play_recorded_video; play_recorded_video('{video_path}')\"")
    else:
        print("\n❌ Recording failed")