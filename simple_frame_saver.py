"""
Simple frame extraction - Skip frames, save every 8th
"""
import cv2
import time
from pathlib import Path

# Configuration
VIDEO_PATHS = {
    'cam2': r"D:\GYM 2 data\sets.mov",
    'cam3': r"D:\GYM 2 data\sets.mov",  # Change to your actual paths
    'cam4': r"D:\GYM 2 data\sets.mov",
    'cam5': r"D:\GYM 2 data\sets.mov",
    'cam6': r"D:\GYM 2 data\sets.mov",
    'cam7': r"D:\GYM 2 data\sets.mov",
    'cam8': r"D:\GYM 2 data\sets.mov",
    'cam0': r"D:\GYM 2 data\sets.mov",
}

OUTPUT_DIR = Path("frames")
SKIP_INTERVAL = 10  # Save every 10th frame (30 FPS / 3 FPS)

def extract_frames(cam_id, video_path):
    """Extract frames by skipping"""
    output_dir = OUTPUT_DIR / cam_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[{cam_id}] Starting...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[{cam_id}] ERROR: Cannot open video")
        return
    
    frame_count = 0
    saved_count = 0
    start_time = time.time()
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Save every 10th frame
        if frame_count % SKIP_INTERVAL == 0:
            timestamp_ms = int(time.time() * 1000)
            filename = f"{timestamp_ms}.jpg"
            filepath = output_dir / filename
            
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            saved_count += 1
    
    cap.release()
    
    elapsed = time.time() - start_time
    print(f"[{cam_id}] Done: {saved_count} frames saved in {elapsed:.1f}s")

# Run for all cameras
if __name__ == "__main__":
    total_start = time.time()
    
    for cam_id, video_path in VIDEO_PATHS.items():
        extract_frames(cam_id, video_path)
    
    total_time = time.time() - total_start
    print(f"\nAll done in {total_time:.1f}s")