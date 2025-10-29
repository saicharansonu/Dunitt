"""
Video Frame Labeling Tool
Manually label frames from videos into exercise categories
"""

import cv2
import os
import glob
from datetime import datetime
import numpy as np

class FrameLabeler:
    def __init__(self, videos_folder, output_base_folder):
        """
        Initialize the frame labeling tool
        
        Args:
            videos_folder: Path to folder containing videos
            output_base_folder: Base folder containing exercise subfolders
        """
        self.videos_folder = videos_folder
        self.output_base_folder = output_base_folder
        
        # Get all video files
        self.video_files = self._get_video_files()
        if not self.video_files:
            raise ValueError(f"No video files found in {videos_folder}")
        
        # Get exercise categories from existing folders
        self.exercises = self._get_exercise_categories()
        if not self.exercises:
            raise ValueError(f"No exercise folders found in {output_base_folder}")
        
        print(f"Found {len(self.video_files)} videos")
        print(f"Found {len(self.exercises)} exercise categories: {self.exercises}")
        
        # State
        self.current_video_idx = 0
        self.current_frame_idx = 0
        self.cap = None
        self.current_frame = None
        self.paused = True  # Start paused
        self.total_frames = 0
        self.saved_count = {ex: 0 for ex in self.exercises}
        self.auto_advance = True  # Auto-advance after saving
        
        # UI Configuration
        self.window_name = "Frame Labeler"
        self.button_height = 50
        self.button_margin = 10
        self.display_width = 1200
        self.display_height = 800
        
        # Colors (BGR)
        self.colors = [
            (255, 100, 100),  # Blue
            (100, 255, 100),  # Green
            (100, 100, 255),  # Red
            (255, 255, 100),  # Cyan
            (255, 100, 255),  # Magenta
            (100, 255, 255),  # Yellow
            (200, 150, 100),  # Light blue
            (150, 200, 100),  # Light green
            (100, 150, 200),  # Light red
            (200, 200, 100),  # Light cyan
        ]
        
        self.buttons = []
        self._create_buttons()
        
    def _get_video_files(self):
        """Get all video files from the videos folder"""
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.MP4', '*.AVI']
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(self.videos_folder, ext)))
        return sorted(video_files)
    
    def _get_exercise_categories(self):
        """Get exercise categories from existing folders"""
        if not os.path.exists(self.output_base_folder):
            os.makedirs(self.output_base_folder)
        
        exercises = [d for d in os.listdir(self.output_base_folder) 
                    if os.path.isdir(os.path.join(self.output_base_folder, d))]
        return sorted(exercises)
    
    def _create_buttons(self):
        """Create button layout"""
        self.buttons = []
        buttons_per_row = 3
        button_width = (self.display_width - (buttons_per_row + 1) * self.button_margin) // buttons_per_row
        
        for idx, exercise in enumerate(self.exercises):
            row = idx // buttons_per_row
            col = idx % buttons_per_row
            
            x = self.button_margin + col * (button_width + self.button_margin)
            y = self.display_height - (row + 1) * (self.button_height + self.button_margin)
            
            color = self.colors[idx % len(self.colors)]
            
            self.buttons.append({
                'name': exercise,
                'x': x,
                'y': y,
                'width': button_width,
                'height': self.button_height,
                'color': color
            })
    
    def _load_video(self, video_idx):
        """Load a video file"""
        if self.cap is not None:
            self.cap.release()
        
        video_path = self.video_files[video_idx]
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            print(f"Failed to open video: {video_path}")
            return False
        
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame_idx = 0
        
        print(f"\n{'='*60}")
        print(f"Loaded: {os.path.basename(video_path)}")
        print(f"Video {video_idx + 1}/{len(self.video_files)}")
        print(f"Total frames: {self.total_frames}")
        print(f"{'='*60}\n")
        
        return True
    
    def _read_frame(self):
        """Read current frame"""
        if self.cap is None:
            return False
        
        # Set frame position
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_idx)
        ret, frame = self.cap.read()
        
        if ret:
            self.current_frame = frame
            return True
        return False
    
    def _save_frame(self, exercise_name):
        """Save current frame to exercise folder"""
        if self.current_frame is None:
            return
        
        # Create output folder if it doesn't exist
        output_folder = os.path.join(self.output_base_folder, exercise_name)
        os.makedirs(output_folder, exist_ok=True)
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        video_name = os.path.splitext(os.path.basename(self.video_files[self.current_video_idx]))[0]
        filename = f"{video_name}_frame{self.current_frame_idx}_{timestamp}.jpg"
        filepath = os.path.join(output_folder, filename)
        
        # Save frame
        cv2.imwrite(filepath, self.current_frame)
        self.saved_count[exercise_name] += 1
        
        print(f"✅ Saved to {exercise_name}: {filename}")
        
        # Auto-advance to next frame (skip 1 frame, so move by 2)
        if self.auto_advance:
            self.current_frame_idx = min(self.current_frame_idx + 2, self.total_frames - 1)
            self.paused = True  # Pause at next frame for decision
    
    def _draw_ui(self):
        """Draw the UI with frame and buttons"""
        if self.current_frame is None:
            return None
        
        # Resize frame to fit display
        frame = self.current_frame.copy()
        frame_height = self.display_height - len(self.buttons) // 3 * (self.button_height + self.button_margin) - self.button_margin * 2
        
        # Calculate resize dimensions maintaining aspect ratio
        h, w = frame.shape[:2]
        aspect = w / h
        new_width = self.display_width
        new_height = int(new_width / aspect)
        
        if new_height > frame_height:
            new_height = frame_height
            new_width = int(new_height * aspect)
        
        frame_resized = cv2.resize(frame, (new_width, new_height))
        
        # Add pause indicator if paused
        if self.paused:
            # Add yellow border
            frame_resized = cv2.copyMakeBorder(frame_resized, 5, 5, 5, 5, 
                                               cv2.BORDER_CONSTANT, value=(0, 255, 255))
            new_height += 10
            new_width += 10
        
        # Create display canvas
        display = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)
        display[:, :] = (30, 30, 30)  # Dark background
        
        # Place frame
        y_offset = self.button_margin
        x_offset = (self.display_width - new_width) // 2
        display[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = frame_resized
        
        # Draw buttons
        for button in self.buttons:
            x, y, w, h = button['x'], button['y'], button['width'], button['height']
            
            # Button background
            cv2.rectangle(display, (x, y), (x+w, y+h), button['color'], -1)
            cv2.rectangle(display, (x, y), (x+w, y+h), (255, 255, 255), 2)
            
            # Button text
            text = button['name']
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (h + text_size[1]) // 2
            
            cv2.putText(display, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)
            
            # Show count
            count_text = f"({self.saved_count[button['name']]})"
            count_size = cv2.getTextSize(count_text, font, 0.4, 1)[0]
            count_x = x + (w - count_size[0]) // 2
            count_y = y + h - 5
            cv2.putText(display, count_text, (count_x, count_y), font, 0.4, (0, 0, 0), 1)
        
        # Draw info bar
        info_y = y_offset + new_height + 20
        
        video_info = f"Video: {self.current_video_idx + 1}/{len(self.video_files)} | " \
                     f"Frame: {self.current_frame_idx + 1}/{self.total_frames}"
        
        # Add pause indicator
        if self.paused:
            video_info += " | [PAUSED - Click to label]"
            color = (100, 255, 255)  # Yellow when paused
        else:
            video_info += " | [PLAYING]"
            color = (100, 255, 100)  # Green when playing
        
        cv2.putText(display, video_info, (20, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Instructions
        instructions = [
            "Controls:",
            "Click button to save frame (auto-advances 2 frames) | SPACE - Play/Pause",
            "A/D - Previous/Next Frame | Q/E - Previous/Next Video",
            "S - Skip 10 frames | W - Back 10 frames | ESC - Quit"
        ]
        
        y_pos = info_y + 30
        for instruction in instructions:
            cv2.putText(display, instruction, (20, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            y_pos += 20
        
        return display
    
    def _handle_click(self, x, y):
        """Handle mouse click on buttons"""
        for button in self.buttons:
            bx, by, bw, bh = button['x'], button['y'], button['width'], button['height']
            
            if bx <= x <= bx + bw and by <= y <= by + bh:
                self._save_frame(button['name'])
                return True
        
        return False
    
    def run(self):
        """Run the labeling tool"""
        # Load first video
        if not self._load_video(0):
            print("Failed to load first video")
            return
        
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.display_width, self.display_height)
        
        # Mouse callback
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self._handle_click(x, y)
        
        cv2.setMouseCallback(self.window_name, mouse_callback)
        
        print("\n" + "="*60)
        print("FRAME LABELING TOOL - READY")
        print("="*60)
        print("\nControls:")
        print("  Click Button - Save frame & auto-advance 2 frames")
        print("  SPACE        - Play/Pause")
        print("  A / D        - Previous/Next Frame")
        print("  W / S        - Back/Forward 10 frames")
        print("  Q / E        - Previous/Next Video")
        print("  ESC          - Quit")
        print("\nWorkflow:")
        print("  1. Tool starts paused at frame 0")
        print("  2. Click exercise button to save frame")
        print("  3. Automatically advances 2 frames (skips 1)")
        print("  4. Pauses for your next decision")
        print("  5. Repeat!")
        print("="*60 + "\n")
        
        frame_delay = 30  # milliseconds
        
        while True:
            # Read frame
            if not self._read_frame():
                print("End of video reached")
                if self.current_video_idx < len(self.video_files) - 1:
                    self.current_video_idx += 1
                    self._load_video(self.current_video_idx)
                else:
                    print("All videos processed!")
                    break
            
            # Draw UI
            display = self._draw_ui()
            if display is not None:
                cv2.imshow(self.window_name, display)
            
            # Only auto-advance if playing (not paused)
            if not self.paused:
                self.current_frame_idx += 1
            
            # Handle keyboard input
            key = cv2.waitKey(frame_delay if not self.paused else 100) & 0xFF
            
            if key == 27:  # ESC
                print("\nQuitting...")
                break
            
            elif key == ord(' '):  # SPACE - Pause/Play
                self.paused = not self.paused
                print(f"{'Paused' if self.paused else 'Playing'}")
            
            elif key == ord('d') or key == 83:  # D or Right Arrow - Next frame
                self.current_frame_idx = min(self.current_frame_idx + 1, self.total_frames - 1)
                self.paused = True
            
            elif key == ord('a') or key == 81:  # A or Left Arrow - Previous frame
                self.current_frame_idx = max(self.current_frame_idx - 1, 0)
                self.paused = True
            
            elif key == ord('s'):  # S - Skip 10 frames
                self.current_frame_idx = min(self.current_frame_idx + 10, self.total_frames - 1)
                self.paused = True
            
            elif key == ord('w'):  # W - Back 10 frames
                self.current_frame_idx = max(self.current_frame_idx - 10, 0)
                self.paused = True
            
            elif key == ord('e'):  # E - Next video
                if self.current_video_idx < len(self.video_files) - 1:
                    self.current_video_idx += 1
                    self._load_video(self.current_video_idx)
                    self.paused = True
            
            elif key == ord('q'):  # Q - Previous video
                if self.current_video_idx > 0:
                    self.current_video_idx -= 1
                    self._load_video(self.current_video_idx)
                    self.paused = True
        
        # Cleanup
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("\n" + "="*60)
        print("LABELING SESSION SUMMARY")
        print("="*60)
        for exercise, count in self.saved_count.items():
            print(f"  {exercise}: {count} frames saved")
        print(f"\nTotal frames saved: {sum(self.saved_count.values())}")
        print("="*60 + "\n")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Paths
    VIDEOS_FOLDER = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\Live Version\data"
    OUTPUT_FOLDER = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\Live Version\extracted_frames"
    
    try:
        labeler = FrameLabeler(VIDEOS_FOLDER, OUTPUT_FOLDER)
        labeler.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()