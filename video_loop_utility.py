"""
Video Loop Utility - Helper functions for video playback management
"""
import cv2
import time

class VideoLooper:
    """Utility class to handle video looping and reconnection"""
    
    def __init__(self, video_path, max_retries=10):
        self.video_path = video_path
        self.max_retries = max_retries
        self.cap = None
        self.total_frames = 0
        self.current_frame = 0
        self.retry_count = 0
        self.fps = 30
        
    def open_video(self):
        """Open video and get properties"""
        self.cap = cv2.VideoCapture(self.video_path)
        if self.cap.isOpened():
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            print(f"[VIDEO] Opened: {self.total_frames} frames, {self.fps} FPS")
            return True
        return False
    
    def read_frame_with_loop(self):
        """Read frame with automatic looping"""
        if not self.cap or not self.cap.isOpened():
            if not self.open_video():
                return False, None
        
        ret, frame = self.cap.read()
        
        if not ret:
            # Check if we've reached end of video
            current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            
            if current_pos >= self.total_frames - 1:
                print(f"[VIDEO] End reached, looping back to start...")
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame = 0
                self.retry_count = 0
                ret, frame = self.cap.read()
                
                if ret:
                    return True, frame
            
            # Handle read failures
            self.retry_count += 1
            
            if self.retry_count > self.max_retries:
                print(f"[VIDEO] Too many retries ({self.retry_count}), reconnecting...")
                self.reconnect()
                return self.read_frame_with_loop()  # Try again after reconnect
            
            return False, None
        
        # Successful read
        self.current_frame += 1
        self.retry_count = 0
        return True, frame
    
    def reconnect(self):
        """Reconnect to video"""
        if self.cap:
            self.cap.release()
        
        time.sleep(0.5)  # Brief pause
        
        if self.open_video():
            self.retry_count = 0
            print(f"[VIDEO] Reconnected successfully")
        else:
            print(f"[VIDEO] Failed to reconnect")
    
    def release(self):
        """Release video capture"""
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def get_fps(self):
        """Get video FPS"""
        return self.fps
    
    def get_total_frames(self):
        """Get total frame count"""
        return self.total_frames
    
    def get_current_frame(self):
        """Get current frame number"""
        return self.current_frame