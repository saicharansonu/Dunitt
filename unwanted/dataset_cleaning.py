"""
Interactive Keypoint Editor
Load images, visualize keypoints, adjust them manually, and save
"""

import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path

class KeypointEditor:
    """Interactive editor for keypoint adjustment"""
    
    def __init__(self, csv_path):
        """
        Initialize keypoint editor
        
        Args:
            csv_path: Path to CSV file with keypoints
        """
        # Load dataset
        self.df = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.initial_count = len(self.df)
        print(f"Loaded {len(self.df)} samples from {csv_path}")
        
        # Current state
        self.current_idx = 0
        self.current_image = None
        self.keypoints = None
        self.modified = False
        
        # Mouse interaction
        self.selected_keypoint = -1
        self.dragging = False
        
        # Keypoint names
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Skeleton connections
        self.connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),           # Head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 12),               # Torso
            (11, 13), (13, 15), (12, 14), (14, 16)    # Legs
        ]
        
        # Colors
        self.keypoint_color = (0, 255, 0)  # Green
        self.selected_color = (0, 255, 255)  # Yellow
        self.connection_color = (255, 100, 100)  # Blue
        self.hover_radius = 15
        
        # Window setup
        self.window_name = "Keypoint Editor"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1200, 900)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
    
    def _load_sample(self, idx):
        """Load a sample from the dataset"""
        if idx < 0 or idx >= len(self.df):
            return False
        
        self.current_idx = idx
        sample = self.df.iloc[idx]
        
        # Load image
        image_path = sample['filepath']
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return False
        
        self.current_image = cv2.imread(image_path)
        if self.current_image is None:
            print(f"Failed to load image: {image_path}")
            return False
        
        # Load keypoints
        self.keypoints = np.zeros((17, 3))
        for i, name in enumerate(self.keypoint_names):
            self.keypoints[i, 0] = sample[f'{name}_x']
            self.keypoints[i, 1] = sample[f'{name}_y']
            self.keypoints[i, 2] = sample[f'{name}_conf']
        
        self.modified = False
        return True
    
    def _save_current(self):
        """Save current keypoint modifications to DataFrame"""
        # Update DataFrame
        for i, name in enumerate(self.keypoint_names):
            self.df.at[self.current_idx, f'{name}_x'] = self.keypoints[i, 0]
            self.df.at[self.current_idx, f'{name}_y'] = self.keypoints[i, 1]
            self.df.at[self.current_idx, f'{name}_conf'] = self.keypoints[i, 2]
        
        # Save to CSV
        self.df.to_csv(self.csv_path, index=False)
        print(f"💾 Saved: Sample {self.current_idx + 1}")
        self.modified = False
    
    def _delete_current(self):
        """Delete current sample from dataset"""
        sample = self.df.iloc[self.current_idx]
        
        print(f"🗑️  Deleted: {sample['exercise']} - {sample['filename']}")
        
        # Delete from DataFrame
        self.df = self.df.drop(self.df.index[self.current_idx]).reset_index(drop=True)
        
        # Save to CSV
        self.df.to_csv(self.csv_path, index=False)
        
        # Adjust current index if needed
        if self.current_idx >= len(self.df):
            self.current_idx = len(self.df) - 1
        
        self.modified = False
        return True
    
    def _find_nearest_keypoint(self, x, y):
        """Find the nearest keypoint to mouse position"""
        min_dist = self.hover_radius
        nearest_idx = -1
        
        for i in range(17):
            if self.keypoints[i, 2] > 0.1:  # Only consider visible keypoints
                kp_x, kp_y = self.keypoints[i, 0], self.keypoints[i, 1]
                dist = np.sqrt((x - kp_x)**2 + (y - kp_y)**2)
                
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = i
        
        return nearest_idx
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events"""
        if self.current_image is None:
            return
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Start dragging
            nearest = self._find_nearest_keypoint(x, y)
            if nearest >= 0:
                self.selected_keypoint = nearest
                self.dragging = True
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging and self.selected_keypoint >= 0:
                # Update keypoint position
                self.keypoints[self.selected_keypoint, 0] = x
                self.keypoints[self.selected_keypoint, 1] = y
                self.modified = True
        
        elif event == cv2.EVENT_LBUTTONUP:
            # Stop dragging
            self.dragging = False
            self.selected_keypoint = -1
    
    def _draw_frame(self):
        """Draw current frame with keypoints"""
        if self.current_image is None:
            return None
        
        display = self.current_image.copy()
        
        # Draw connections (skeleton)
        for start_idx, end_idx in self.connections:
            if self.keypoints[start_idx, 2] > 0.3 and self.keypoints[end_idx, 2] > 0.3:
                start = (int(self.keypoints[start_idx, 0]), int(self.keypoints[start_idx, 1]))
                end = (int(self.keypoints[end_idx, 0]), int(self.keypoints[end_idx, 1]))
                cv2.line(display, start, end, self.connection_color, 2)
        
        # Draw keypoints
        for i in range(17):
            if self.keypoints[i, 2] > 0.3:
                x, y = int(self.keypoints[i, 0]), int(self.keypoints[i, 1])
                
                # Choose color
                if i == self.selected_keypoint:
                    color = self.selected_color
                    radius = 8
                else:
                    color = self.keypoint_color
                    radius = 6
                
                # Draw circle
                cv2.circle(display, (x, y), radius, color, -1)
                cv2.circle(display, (x, y), radius + 2, (255, 255, 255), 1)
                
                # Draw keypoint index
                cv2.putText(display, str(i), (x + 10, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw info panel
        h, w = display.shape[:2]
        
        # Semi-transparent background for info
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
        display = cv2.addWeighted(overlay, 0.7, display, 0.3, 0)
        
        # Sample info
        sample = self.df.iloc[self.current_idx]
        deleted_count = self.initial_count - len(self.df)
        info_lines = [
            f"Sample: {self.current_idx + 1}/{len(self.df)} (Deleted: {deleted_count})",
            f"Exercise: {sample['exercise']}",
            f"File: {sample['filename']}",
            f"Modified: {'YES' if self.modified else 'NO'}"
        ]
        
        y_pos = 25
        for line in info_lines:
            cv2.putText(display, line, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
        
        # Controls info
        controls = [
            "S: Save (instant) | X: Delete (instant) | A/D: Navigate | Q: Quit",
            "Drag keypoints to adjust • Navigate discards unsaved changes"
        ]
        
        y_pos = h - 60
        for line in controls:
            cv2.putText(display, line, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_pos += 25
        
        # Modified indicator
        if self.modified:
            cv2.rectangle(display, (w - 150, 10), (w - 10, 50), (0, 0, 255), -1)
            cv2.putText(display, "UNSAVED", (w - 140, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return display
    
    def run(self):
        """Run the interactive editor"""
        print("\n" + "="*70)
        print("INTERACTIVE KEYPOINT EDITOR")
        print("="*70)
        print("\nControls:")
        print("  A / ←     - Previous sample")
        print("  D / →     - Next sample")
        print("  S         - Save current changes (instant)")
        print("  X         - Delete/Reject current sample (instant)")
        print("  Q / ESC   - Quit")
        print("  Mouse     - Click and drag keypoints to adjust")
        print("\nWorkflow:")
        print("  - Adjust keypoints → Press S to save → Press D for next")
        print("  - Bad sample? Press X to delete instantly")
        print("  - Navigate with A/D without prompts (unsaved changes discarded)")
        print("  - Keypoints numbered 0-16 (shown next to each point)")
        print("  - Selected keypoint turns yellow")
        print("="*70 + "\n")
        
        # Load first sample
        if not self._load_sample(0):
            print("Failed to load first sample")
            return
        
        while True:
            # Draw frame
            display = self._draw_frame()
            if display is not None:
                cv2.imshow(self.window_name, display)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27 or key == ord('q'):  # ESC or Q
                # Quit without prompts
                if self.modified:
                    print("\n⚠️  Quitting with unsaved changes")
                print("\nQuitting...")
                break
            
            elif key == ord('s'):  # Save
                if self.modified:
                    self._save_current()
                else:
                    print("No changes to save")
            
            elif key == ord('x') or key == ord('X'):  # Delete/Reject
                if self._delete_current():
                    # Load the same index (which is now the next sample after deletion)
                    if len(self.df) > 0:
                        self._load_sample(self.current_idx)
                    else:
                        print("No more samples in dataset!")
                        break
            
            elif key == ord('d') or key == 83:  # D or Right Arrow
                # Next sample (auto-discard unsaved changes)
                next_idx = self.current_idx + 1
                if next_idx < len(self.df):
                    self._load_sample(next_idx)
                    print(f"→ Sample {next_idx + 1}/{len(self.df)}")
                else:
                    print("Already at last sample")
            
            elif key == ord('a') or key == 81:  # A or Left Arrow
                # Previous sample (auto-discard unsaved changes)
                prev_idx = self.current_idx - 1
                if prev_idx >= 0:
                    self._load_sample(prev_idx)
                    print(f"← Sample {prev_idx + 1}/{len(self.df)}")
                else:
                    print("Already at first sample")
        
        cv2.destroyAllWindows()
        
        deleted_count = self.initial_count - len(self.df)
        
        print("\n" + "="*70)
        print("EDITOR CLOSED")
        print("="*70)
        print(f"Initial samples: {self.initial_count}")
        print(f"Final samples: {len(self.df)}")
        if deleted_count > 0:
            print(f"🗑️  Deleted: {deleted_count} samples")
        print(f"CSV file: {self.csv_path}")
        print("="*70 + "\n")

# =============================================================================
# QUICK KEYPOINT VIEWER (No Editing)
# =============================================================================
class KeypointViewer:
    """Simple viewer to browse keypoints without editing"""
    
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.current_idx = 0
        
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        self.connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)
        ]
        
        print(f"Loaded {len(self.df)} samples")
    
    def run(self):
        """Run the viewer"""
        cv2.namedWindow("Keypoint Viewer", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Keypoint Viewer", 1200, 900)
        
        print("\nControls: A/D - Navigate | Q - Quit")
        
        while True:
            # Load sample
            sample = self.df.iloc[self.current_idx]
            image = cv2.imread(sample['filepath'])
            
            if image is None:
                print(f"Failed to load: {sample['filepath']}")
                self.current_idx = (self.current_idx + 1) % len(self.df)
                continue
            
            # Load keypoints
            keypoints = np.zeros((17, 3))
            for i, name in enumerate(self.keypoint_names):
                keypoints[i, 0] = sample[f'{name}_x']
                keypoints[i, 1] = sample[f'{name}_y']
                keypoints[i, 2] = sample[f'{name}_conf']
            
            # Draw
            display = image.copy()
            
            # Connections
            for start_idx, end_idx in self.connections:
                if keypoints[start_idx, 2] > 0.3 and keypoints[end_idx, 2] > 0.3:
                    start = (int(keypoints[start_idx, 0]), int(keypoints[start_idx, 1]))
                    end = (int(keypoints[end_idx, 0]), int(keypoints[end_idx, 1]))
                    cv2.line(display, start, end, (0, 255, 0), 2)
            
            # Keypoints
            for i in range(17):
                if keypoints[i, 2] > 0.3:
                    x, y = int(keypoints[i, 0]), int(keypoints[i, 1])
                    cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
            
            # Info
            cv2.putText(display, f"{self.current_idx + 1}/{len(self.df)} - {sample['exercise']}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("Keypoint Viewer", display)
            
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('q') or key == 27:
                break
            elif key == ord('d') or key == 83:
                self.current_idx = (self.current_idx + 1) % len(self.df)
            elif key == ord('a') or key == 81:
                self.current_idx = (self.current_idx - 1) % len(self.df)
        
        cv2.destroyAllWindows()

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    import sys
    
    CSV_FILE = "stance_keypoints_dataset.csv"
    
    if not os.path.exists(CSV_FILE):
        print(f"Error: CSV file not found: {CSV_FILE}")
        print("Please run keypoints_extractor.py first to generate the dataset")
        sys.exit(1)
    
    print("\n🎨 KEYPOINT EDITOR/VIEWER")
    print("="*70)
    print("1. Interactive Editor (adjust keypoints)")
    print("2. Quick Viewer (view only)")
    print("="*70)
    
    choice = input("Choose mode (1/2): ").strip()
    
    if choice == "1":
        editor = KeypointEditor(CSV_FILE)
        editor.run()
    elif choice == "2":
        viewer = KeypointViewer(CSV_FILE)
        viewer.run()
    else:
        print("Invalid choice")