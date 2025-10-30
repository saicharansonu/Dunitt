"""
Fixed CAM1 Worker for ReID Tracker
Reads frames from frames/cam1/ directory (saved by RTSP service)
Instead of using cv2.VideoCapture directly
"""

import cv2
import numpy as np
import time
from pathlib import Path
from mmdet.apis import inference_detector
from mmengine.registry import init_default_scope
from supervision import Detections
from config import Config


def cam1_tracking_worker_disk_based(reid_tracker, video_manager, entry_lines, shutdown_check):
    """
    Fixed CAM1 tracking worker that reads frames from disk
    
    Args:
        reid_tracker: EnhancedReIDTracker instance
        video_manager: VideoManager instance (configured for disk reading)
        entry_lines: Entry line configuration
        shutdown_check: Function that returns True when shutdown requested
    """
    print("[CAM1-DISK] Starting CAM1 Tracking Worker (Disk-Based)")
    print("[CAM1-DISK] Reading frames from: frames/cam1/")
    
    # Check if cam1 is configured
    if hasattr(Config, 'is_cam1_configured') and not Config.is_cam1_configured():
        print("[CAM1-DISK] No cam1 configured, skipping cam1 worker")
        return
    
    cam1_frame_count = 0
    no_frame_count = 0
    max_no_frame_wait = 100  # Wait for ~3 seconds before considering no more frames
    cleanup_counter = 0
    
    # Statistics
    total_persons_detected = 0
    total_frames_processed = 0
    last_stats_time = time.time()
    stats_interval = 30  # Print stats every 30 seconds
    
    print("[CAM1-DISK] ✓ Ready to process frames from disk")
    print("[CAM1-DISK] Frame source: frames/cam1/*.jpg")
    print("[CAM1-DISK] Processing will continue until shutdown or no more frames")
    
    while not shutdown_check():
        # Read frame from disk (via VideoManager)
        ret, frame = video_manager.read_frame('cam1')
        
        if not ret or frame is None:
            no_frame_count += 1
            
            # Print waiting message periodically
            if no_frame_count % 30 == 0:
                queue_depth = video_manager.get_queue_depth('cam1') if hasattr(video_manager, 'get_queue_depth') else 0
                print(f"[CAM1-DISK] Waiting for frames... (queue: {queue_depth}, waited: {no_frame_count})")
            
            # Check if we should keep waiting
            if no_frame_count >= max_no_frame_wait:
                # Check shutdown before continuing to wait
                if shutdown_check():
                    print("[CAM1-DISK] Shutdown requested while waiting for frames")
                    break
                
                # No frames for a while, small sleep and reset counter
                time.sleep(0.1)
                no_frame_count = 0
                continue
            
            time.sleep(0.033)  # ~30 FPS wait
            continue
        
        # Frame successfully read
        no_frame_count = 0
        cam1_frame_count += 1
        total_frames_processed += 1
        
        # Periodic cleanup of old merge records
        cleanup_counter += 1
        if cleanup_counter % 300 == 0:  # Every 300 frames
            if hasattr(reid_tracker, 'cleanup_old_merges'):
                reid_tracker.cleanup_old_merges()
        
        # Rotate the frame for cam1 (if needed)
        if hasattr(reid_tracker, 'utils') and reid_tracker.utils:
            frame = reid_tracker.utils.rotate_if_needed("cam1", frame)
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            # Fallback rotation (if configured in Config)
            if hasattr(Config, 'CAMERA_ROTATIONS') and 'cam1' in Config.CAMERA_ROTATIONS:
                rotation = Config.CAMERA_ROTATIONS['cam1']
                if rotation == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif rotation == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        try:
            # Run detection and tracking for cam1
            init_default_scope('mmdet')
            result = inference_detector(reid_tracker.model_manager.get_detection_model(), frame)
            pred = result.pred_instances
            bboxes_all = pred.bboxes.cpu().numpy()
            scores = pred.scores.cpu().numpy()
            labels = pred.labels.cpu().numpy()
            
            # Filter for persons only
            person_mask = (labels == 0) & (scores >= Config.CONFIDENCE_THRESHOLD)
            bboxes = bboxes_all[person_mask].astype(np.float32)
            scores_filt = scores[person_mask]
            
            if len(bboxes) > 0:
                detections = Detections(
                    xyxy=bboxes,
                    confidence=scores_filt,
                    class_id=np.zeros(len(bboxes), dtype=int)
                )
                
                # Update tracker for cam1 (includes face recognition integration)
                tracked = reid_tracker.update_tracker("cam1", detections, frame, entry_lines)
                
                total_persons_detected += len(bboxes)
                
                # Show tracking info with proper names
                id_info = []
                current_ids = reid_tracker.current_ids.get('cam1', {})
                for local_id, global_id in current_ids.items():
                    display_name = reid_tracker.get_display_name(global_id) if hasattr(reid_tracker, 'get_display_name') else f"ID_{global_id}"
                    
                    # Check for merge/welcome status markers
                    merge_status = ""
                    welcome_status = ""
                    
                    if hasattr(reid_tracker, 'merging_in_progress') and global_id in reid_tracker.merging_in_progress:
                        merge_status = "*"
                    
                    if hasattr(reid_tracker, 'welcome_messages_sent') and global_id in reid_tracker.welcome_messages_sent:
                        welcome_status = "✓"
                    
                    id_info.append(f"{local_id}->{display_name}{merge_status}{welcome_status}")
                
                # Log detection
                if cam1_frame_count % 10 == 0:  # Log every 10 frames with detection
                    print(f"[CAM1-DISK] Frame {cam1_frame_count}: Detected {len(bboxes)} persons | Active: {id_info}")
            else:
                # No persons detected
                if cam1_frame_count % 60 == 0:  # Log every 60 frames without detection
                    print(f"[CAM1-DISK] Frame {cam1_frame_count}: No persons detected")
        
        except Exception as e:
            print(f"[CAM1-DISK] ✗ Error processing frame {cam1_frame_count}: {e}")
            import traceback
            traceback.print_exc()
        
        # Print periodic statistics
        current_time = time.time()
        if current_time - last_stats_time >= stats_interval:
            elapsed = current_time - last_stats_time
            fps = total_frames_processed / elapsed
            
            print("\n" + "=" * 80)
            print(f"[CAM1-DISK] STATISTICS (Last {int(elapsed)}s)")
            print("=" * 80)
            print(f"  Frames Processed: {total_frames_processed} ({fps:.2f} FPS)")
            print(f"  Persons Detected: {total_persons_detected}")
            print(f"  Total Frames: {cam1_frame_count}")
            
            # Show active tracking info
            if hasattr(reid_tracker, 'current_ids'):
                active_count = len(reid_tracker.current_ids.get('cam1', {}))
                print(f"  Active Tracks: {active_count}")
            
            if hasattr(reid_tracker, 'global_id_to_username'):
                recognized_count = len(reid_tracker.global_id_to_username)
                print(f"  Recognized Persons: {recognized_count}")
                
                # Show some recognized names
                if recognized_count > 0:
                    names = list(reid_tracker.global_id_to_username.items())[:5]
                    print(f"  Sample: {', '.join([f'{gid}->{name}' for gid, name in names])}")
            
            print("=" * 80 + "\n")
            
            # Reset counters
            total_frames_processed = 0
            total_persons_detected = 0
            last_stats_time = current_time
        
        # Small sleep to prevent CPU overload
        time.sleep(0.001)
        
        # Check for shutdown periodically
        if cam1_frame_count % 10 == 0 and shutdown_check():
            print("[CAM1-DISK] Shutdown requested")
            break
    
    # Final statistics
    print("\n" + "=" * 80)
    print("[CAM1-DISK] FINAL STATISTICS")
    print("=" * 80)
    print(f"  Total Frames Processed: {cam1_frame_count}")
    
    if hasattr(reid_tracker, 'global_id_to_username'):
        print(f"  Total Recognized Persons: {len(reid_tracker.global_id_to_username)}")
        for gid, name in sorted(reid_tracker.global_id_to_username.items()):
            print(f"    ID {gid} -> {name}")
    
    print("=" * 80)
    print("[CAM1-DISK] ✓ CAM1 Tracking Worker Stopped")


# Wrapper function for threading
def create_cam1_worker_thread(reid_tracker, video_manager, entry_lines, shutdown_check):
    """
    Create and return a function suitable for threading.Thread
    
    Usage:
        import threading
        cam1_thread = threading.Thread(
            target=create_cam1_worker_thread(reid_tracker, video_manager, entry_lines, lambda: shutdown_flag),
            daemon=True
        )
        cam1_thread.start()
    """
    def worker():
        cam1_tracking_worker_disk_based(reid_tracker, video_manager, entry_lines, shutdown_check)
    
    return worker