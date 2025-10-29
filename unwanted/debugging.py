"""
Test script: Process entire video ONCE with debugging
"""

import cv2
import time
import numpy as np
import sys
import json

sys.path.insert(0, '.')

from config import Config
from model_manager import ModelManager
from utils import Utils
from reid_tracker import EnhancedReIDTracker

from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope
from supervision import Detections
import torch

class VideoProcessingTest:
    """Process entire video once and measure time"""
    
    def __init__(self):
        print("\n" + "=" * 80)
        print("FULL VIDEO PROCESSING TEST")
        print("Process entire video ONCE (no looping)")
        print("=" * 80)
        
        # Initialize components
        init_start = time.time()
        self.model_manager = ModelManager()
        print(f"[INIT] ModelManager: {time.time() - init_start:.2f}s")
        
        self.utils = Utils()
        
        reid_start = time.time()
        self.reid_tracker = EnhancedReIDTracker(self.model_manager, self.utils)
        print(f"[INIT] ReIDTracker: {time.time() - reid_start:.2f}s")
        
        # Load entry lines
        try:
            with open('entry_lines.json', 'r') as f:
                self.entry_lines = json.load(f)
        except:
            self.entry_lines = {cam_id: [[0, 0], [1920, 0]] for cam_id in Config.VIDEO_PATHS.keys()}
        
        # Open cameras (skip cam1)
        self.cameras = {}
        self.video_info = {}
        self.frame_intervals = {}
        self.frame_counters = {}
        self.total_frames_read = {}  # Track total frames read per camera
        
        print(f"\n[INIT] Opening video files...")
        for cam_id, path in Config.VIDEO_PATHS.items():
            if cam_id == "cam1":
                continue
                
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"[ERROR] Failed to open {cam_id}: {path}")
                continue
            
            # Get video info
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            frame_interval = max(1, int(fps / Config.TARGET_FPS))
            
            self.cameras[cam_id] = cap
            self.frame_intervals[cam_id] = frame_interval
            self.frame_counters[cam_id] = 0  # Counts processed frames
            self.total_frames_read[cam_id] = 0  # Counts all frames read
            self.video_info[cam_id] = {
                'fps': fps,
                'total_frames': total_frames,
                'duration': duration,
                'frame_interval': frame_interval
            }
            
            print(f"[VIDEO] {cam_id}:")
            print(f"        Path: {path}")
            print(f"        Duration: {duration:.1f}s")
            print(f"        Frame interval: {frame_interval}")
        
        if not self.cameras:
            raise RuntimeError("No cameras opened!")
        
        print(f"\n[INFO] Opened {len(self.cameras)} cameras")
        
        # Find video duration
        self.target_video_length = self.video_info[list(self.cameras.keys())[0]]['duration']
        print(f"[INFO] Target video length: {self.target_video_length:.1f}s")
        
        # Metrics
        self.metrics = {
            'iterations': 0,
            'frames_processed': 0,
            'persons_detected': 0,
            'persons_tracked': 0,
            'detection_times': [],
            'pose_times': [],
            'tracking_times': [],
            'total_times': [],
        }
        
        print("=" * 80)
    
    def process_iteration(self):
        """
        Process one iteration
        Returns: (frames_processed, all_videos_ended)
        """
        iter_start = time.time()
        
        # Read frames from all cameras
        frames_to_process = {}
        videos_still_active = 0
        
        for cam_id, cap in self.cameras.items():
            # Try to read frame
            ret, frame = cap.read()
            self.total_frames_read[cam_id] += 1
            
            if not ret:
                # Video ended for this camera
                continue
            
            videos_still_active += 1
            
            # Check if we should process this frame (based on interval)
            if self.total_frames_read[cam_id] % self.frame_intervals[cam_id] == 0:
                frames_to_process[cam_id] = frame
                self.frame_counters[cam_id] += 1
        
        # Check if all videos ended
        if videos_still_active == 0:
            return 0, True  # All videos ended
        
        if not frames_to_process:
            return 0, False  # No frames to process this iteration, but videos still active
        
        batch_size = len(frames_to_process)
        cam_ids = list(frames_to_process.keys())
        frames_list = [frames_to_process[cam_id] for cam_id in cam_ids]
        
        # ========================================
        # DETECTION
        # ========================================
        det_start = time.time()
        init_default_scope('mmdet')
        
        detection_results = inference_detector(
            self.model_manager.get_detection_model(), 
            frames_list
        )
        
        det_time = time.time() - det_start
        self.metrics['detection_times'].append(det_time)
        
        # Extract bboxes
        batch_bboxes = []
        batch_scores = []
        total_persons = 0
        
        for result in detection_results:
            pred = result.pred_instances
            person_mask = (pred.labels == 0) & (pred.scores >= Config.CONFIDENCE_THRESHOLD)
            person_bboxes = pred.bboxes[person_mask].cpu().numpy()
            person_scores = pred.scores[person_mask].cpu().numpy()
            
            batch_bboxes.append(person_bboxes)
            batch_scores.append(person_scores)
            total_persons += len(person_bboxes)
        
        self.metrics['persons_detected'] += total_persons
        
        # ========================================
        # POSE
        # ========================================
        pose_start = time.time()
        if total_persons > 0:
            init_default_scope('mmpose')
            for frame, bboxes in zip(frames_list, batch_bboxes):
                if len(bboxes) == 0:
                    continue
                try:
                    pose_results = inference_topdown(
                        self.model_manager.get_pose_model(),
                        frame,
                        bboxes,
                        bbox_format='xyxy'
                    )
                except:
                    pass
        
        pose_time = time.time() - pose_start
        self.metrics['pose_times'].append(pose_time)
        
        # ========================================
        # TRACKING
        # ========================================
        track_start = time.time()
        init_default_scope('mmdet')
        
        tracked_persons = 0
        for cam_id, bboxes, scores in zip(cam_ids, batch_bboxes, batch_scores):
            if len(bboxes) == 0:
                continue
            
            detections = Detections(
                xyxy=bboxes,
                confidence=scores,
                class_id=np.zeros(len(bboxes), dtype=int)
            )
            
            tracked = self.reid_tracker.trackers[cam_id].update(detections)
            if tracked is not None:
                tracked_persons += len(tracked.tracker_id)
        
        track_time = time.time() - track_start
        self.metrics['tracking_times'].append(track_time)
        self.metrics['persons_tracked'] += tracked_persons
        
        # Total
        total_time = time.time() - iter_start
        self.metrics['iterations'] += 1
        self.metrics['frames_processed'] += batch_size
        self.metrics['total_times'].append(total_time)
        
        return batch_size, False
    
    def run_test(self):
        """Process entire video once"""
        print(f"\n[TEST] Starting video processing...")
        print(f"[TEST] Video length: {self.target_video_length:.1f}s\n")
        
        processing_start = time.time()
        last_report = processing_start
        iteration_count = 0
        
        try:
            while True:
                frames, ended = self.process_iteration()
                iteration_count += 1
                
                if ended:
                    print(f"[TEST] All videos ended after {iteration_count} iterations")
                    break
                
                # Report every 5 seconds
                elapsed = time.time() - processing_start
                if elapsed - (last_report - processing_start) >= 5:
                    progress = (elapsed / self.target_video_length) * 100
                    avg_time = np.mean(self.metrics['total_times'][-20:]) * 1000 if self.metrics['total_times'] else 0
                    
                    print(f"[PROGRESS] {elapsed:.1f}s | "
                          f"{progress:.1f}% of video | "
                          f"Iter: {self.metrics['iterations']} | "
                          f"Frames: {self.metrics['frames_processed']} | "
                          f"Avg: {avg_time:.1f}ms")
                    last_report = time.time()
                
                # Safety limit
                if iteration_count > 10000:
                    print("[WARNING] Exceeded iteration limit, stopping")
                    break
        
        except KeyboardInterrupt:
            print("\n[TEST] Interrupted by user")
        
        processing_end = time.time()
        total_processing_time = processing_end - processing_start
        
        self.print_final_report(total_processing_time)
    
    def print_final_report(self, total_processing_time):
        """Print comprehensive report"""
        print("\n" + "=" * 80)
        print("VIDEO PROCESSING RESULTS")
        print("=" * 80)
        
        if self.metrics['iterations'] == 0:
            print("\n❌ No iterations completed!")
            print("\nDEBUG INFO:")
            print(f"  Cameras opened: {len(self.cameras)}")
            for cam_id in self.cameras.keys():
                print(f"  {cam_id}: read {self.total_frames_read.get(cam_id, 0)} frames")
            return
        
        # Video info
        print(f"\n📹 VIDEO INFO:")
        print(f"  Video duration:     {self.target_video_length:.1f}s ({self.target_video_length/60:.2f} min)")
        print(f"  Processing time:    {total_processing_time:.1f}s ({total_processing_time/60:.2f} min)")
        
        speed_ratio = total_processing_time / self.target_video_length
        print(f"  Speed ratio:        {speed_ratio:.2f}x real-time")
        
        if speed_ratio < 1.0:
            print(f"  Status:             ✅ FASTER than real-time ({1/speed_ratio:.2f}x speedup)")
        else:
            print(f"  Status:             ❌ SLOWER than real-time ({speed_ratio:.2f}x)")
        
        # Processing stats
        print(f"\n📊 PROCESSING STATS:")
        print(f"  Total iterations:   {self.metrics['iterations']}")
        print(f"  Frames processed:   {self.metrics['frames_processed']}")
        print(f"  Persons detected:   {self.metrics['persons_detected']}")
        print(f"  Persons tracked:    {self.metrics['persons_tracked']}")
        
        # Per camera stats
        print(f"\n📹 PER CAMERA:")
        for cam_id in self.cameras.keys():
            frames_read = self.total_frames_read.get(cam_id, 0)
            frames_processed = self.frame_counters.get(cam_id, 0)
            print(f"  {cam_id}: {frames_read} frames read, {frames_processed} processed")
        
        # Timing breakdown
        if len(self.metrics['total_times']) > 0:
            print(f"\n⏱️  TIMING (Average per iteration):")
            avg_det = np.mean(self.metrics['detection_times']) * 1000
            avg_pose = np.mean(self.metrics['pose_times']) * 1000
            avg_track = np.mean(self.metrics['tracking_times']) * 1000
            avg_total = np.mean(self.metrics['total_times']) * 1000
            
            print(f"  Detection:      {avg_det:7.2f}ms")
            print(f"  Pose:           {avg_pose:7.2f}ms")
            print(f"  Tracking:       {avg_track:7.2f}ms")
            print(f"  TOTAL:          {avg_total:7.2f}ms")
            
            # Throughput
            print(f"\n🚀 THROUGHPUT:")
            fps = 1.0 / np.mean(self.metrics['total_times'])
            print(f"  Processing rate:    {fps:.2f} iterations/sec")
            print(f"  Effective FPS:      {fps * len(self.cameras):.2f} frames/sec")
        
        # Comparison to old system
        print(f"\n📈 COMPARISON TO OLD SYSTEM:")
        print(f"  Old system time:    520s (8min 40sec)")
        print(f"  Old system ratio:   {520 / self.target_video_length:.2f}x slower than real-time")
        print(f"  New system time:    {total_processing_time:.1f}s ({total_processing_time/60:.1f} min)")
        print(f"  New system ratio:   {speed_ratio:.2f}x")
        
        if total_processing_time < 520:
            speedup = 520 / total_processing_time
            time_saved = 520 - total_processing_time
            print(f"\n  🎉 IMPROVEMENT:     {speedup:.2f}x FASTER!")
            print(f"     Time saved:       {time_saved:.1f}s ({time_saved/60:.1f} min)")
        
        print("\n" + "=" * 80)
    
    def cleanup(self):
        """Cleanup"""
        print("\n[CLEANUP] Releasing resources...")
        for cam_id, cap in self.cameras.items():
            cap.release()
        print("[CLEANUP] Done")


if __name__ == "__main__":
    try:
        pipeline = VideoProcessingTest()
        pipeline.run_test()
        pipeline.cleanup()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()