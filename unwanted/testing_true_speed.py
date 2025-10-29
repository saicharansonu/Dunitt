"""
Optimized test with BATCHED ReID embedding extraction
"""

import cv2
import time
import numpy as np
import sys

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

class OptimizedReIDPipeline:
    """Pipeline with BATCHED ReID processing"""
    
    def __init__(self):
        print("\n" + "=" * 80)
        print("OPTIMIZED TEST - BATCHED REID")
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
            import json
            with open('entry_lines.json', 'r') as f:
                self.entry_lines = json.load(f)
        except:
            self.entry_lines = {cam_id: [[0, 0], [1920, 0]] for cam_id in Config.VIDEO_PATHS.keys()}
        
        # Open cameras
        self.cameras = {}
        self.frame_intervals = {}
        self.frame_counters = {}
        
        for cam_id, path in Config.VIDEO_PATHS.items():
            if cam_id == "cam1":
                continue
                
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                frame_interval = max(1, int(fps / Config.TARGET_FPS))
                
                self.cameras[cam_id] = cap
                self.frame_intervals[cam_id] = frame_interval
                self.frame_counters[cam_id] = 0
        
        print(f"[INIT] {len(self.cameras)} cameras ready")
        
        # Metrics
        self.metrics = {
            'iterations': 0,
            'frames_processed': 0,
            'persons_detected': 0,
            'persons_tracked': 0,
            'detection_times': [],
            'pose_times': [],
            'tracking_times': [],
            'reid_batch_times': [],  # Batched ReID
            'total_times': [],
            'batch_sizes': []
        }
        
        print("=" * 80)
    
    def process_iteration_optimized(self):
        """Process with BATCHED ReID embeddings"""
        iter_start = time.time()
        
        # Read frames
        frames_to_process = {}
        for cam_id, cap in self.cameras.items():
            ret, frame = cap.read()
            if not ret:
                #cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    continue
            
            self.frame_counters[cam_id] += 1
            if self.frame_counters[cam_id] % self.frame_intervals[cam_id] != 0:
                continue
            
            frames_to_process[cam_id] = frame
        
        if not frames_to_process:
            return 0
        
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
            all_pose_results = []
            for frame, bboxes in zip(frames_list, batch_bboxes):
                if len(bboxes) == 0:
                    all_pose_results.append([])
                    continue
                pose_results = inference_topdown(
                    self.model_manager.get_pose_model(),
                    frame,
                    bboxes,
                    bbox_format='xyxy'
                )
                all_pose_results.append(pose_results)
        
        pose_time = time.time() - pose_start
        self.metrics['pose_times'].append(pose_time)
        
        # ========================================
        # TRACKING - OPTIMIZED BATCHED REID
        # ========================================
        track_start = time.time()
        init_default_scope('mmdet')
        
        # Step 1: Run ByteTrack on all cameras (fast)
        all_tracked = []
        for cam_id, bboxes, scores in zip(cam_ids, batch_bboxes, batch_scores):
            if len(bboxes) == 0:
                all_tracked.append((cam_id, None, []))
                continue
            
            detections = Detections(
                xyxy=bboxes,
                confidence=scores,
                class_id=np.zeros(len(bboxes), dtype=int)
            )
            
            # Just run tracker (no ReID yet)
            tracked = self.reid_tracker.trackers[cam_id].update(detections)
            all_tracked.append((cam_id, tracked, bboxes))
        
        # Step 2: Collect ALL crops that need ReID (across ALL cameras)
        reid_batch_start = time.time()
        crops_needing_reid = []  # (cam_id, local_id, crop, bbox_idx)
        
        for cam_id, tracked, bboxes in all_tracked:
            if tracked is None:
                continue
            
            frame = frames_to_process[cam_id]
            
            for bbox_idx, (bbox, local_id) in enumerate(zip(tracked.xyxy, tracked.tracker_id)):
                # Check if needs ReID
                if local_id in self.reid_tracker.local_to_global[cam_id]:
                    continue  # Already tracked
                
                # Extract crop
                x1, y1, x2, y2 = map(int, bbox)
                crop = frame[y1:y2, x1:x2]
                
                if crop.size == 0:
                    continue
                
                # Check entry line (simplified for speed test)
                crops_needing_reid.append({
                    'cam_id': cam_id,
                    'local_id': local_id,
                    'crop': crop,
                    'bbox_idx': bbox_idx
                })
        
        # Step 3: BATCH extract ReID embeddings (if any needed)
        if len(crops_needing_reid) > 0:
            # Extract embeddings in BATCH
            all_crops = [item['crop'] for item in crops_needing_reid]
            
            # Batch ReID embedding extraction
            batch_embeddings = self._batch_extract_embeddings(all_crops)
            
            # Match each embedding
            for item, emb in zip(crops_needing_reid, batch_embeddings):
                if emb is None:
                    continue
                
                cam_id = item['cam_id']
                local_id = item['local_id']
                
                # Match against gallery
                matched_global_id = self.reid_tracker.match_reid_global(emb)
                
                if matched_global_id:
                    global_id = matched_global_id
                else:
                    global_id = self.reid_tracker.get_next_global_id()
                
                # Update tracker state
                self.reid_tracker.local_to_global[cam_id][local_id] = global_id
                self.reid_tracker.last_global_ids_seen[cam_id][local_id] = global_id
                
                # Add to gallery (limit per camera)
                if self.reid_tracker.global_crop_count[global_id][cam_id] < Config.MAX_GALLERY_EMB_PER_CAMERA:
                    self.reid_tracker.global_gallery_embeddings[global_id][cam_id].append(emb)
                    self.reid_tracker.global_crop_count[global_id][cam_id] += 1
        
        reid_batch_time = time.time() - reid_batch_start
        self.metrics['reid_batch_times'].append(reid_batch_time)
        
        # Count tracked persons
        tracked_persons = sum(
            len(tracked.tracker_id) if tracked is not None else 0
            for _, tracked, _ in all_tracked
        )
        self.metrics['persons_tracked'] += tracked_persons
        
        track_time = time.time() - track_start
        self.metrics['tracking_times'].append(track_time)
        
        # Total
        total_time = time.time() - iter_start
        self.metrics['iterations'] += 1
        self.metrics['frames_processed'] += batch_size
        self.metrics['total_times'].append(total_time)
        self.metrics['batch_sizes'].append(batch_size)
        
        return batch_size
    
    def _batch_extract_embeddings(self, crops):
        """
        Extract ReID embeddings in BATCH (much faster than one-by-one)
        """
        if len(crops) == 0:
            return []
        
        try:
            # Preprocess all crops
            preprocessed = []
            for crop in crops:
                # Resize to model input size (adjust based on your ReID model)
                resized = cv2.resize(crop, (128, 256))  # Common ReID size
                preprocessed.append(resized)
            
            # Stack into batch tensor
            batch_tensor = np.stack(preprocessed, axis=0)
            
            # Convert to tensor and normalize (adjust for your model)
            batch_tensor = torch.from_numpy(batch_tensor).float()
            batch_tensor = batch_tensor.permute(0, 3, 1, 2)  # BHWC -> BCHW
            batch_tensor = batch_tensor / 255.0
            
            # Normalize (ImageNet stats - adjust if needed)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            batch_tensor = (batch_tensor - mean) / std
            
            # Move to GPU
            batch_tensor = batch_tensor.to(Config.DEVICE)
            
            # Batch inference
            with torch.no_grad():
                embeddings = self.reid_tracker.model_manager.get_reid_model()(batch_tensor)
                embeddings = embeddings.cpu().numpy()
            
            return [emb for emb in embeddings]
        
        except Exception as e:
            print(f"[BATCH-REID-ERROR] {e}")
            # Fallback to one-by-one
            return [self.reid_tracker.extract_embedding(crop) for crop in crops]
    
    def run_test(self, duration_seconds=540):
        """Run test"""
        print(f"\n[TEST] Starting {duration_seconds}s OPTIMIZED test...")
        print(f"[TEST] Batched ReID extraction enabled\n")
        
        start_time = time.time()
        last_report = start_time
        
        try:
            while time.time() - start_time < duration_seconds:
                self.process_iteration_optimized()
                
                if time.time() - last_report >= 5:
                    self.print_live_stats()
                    last_report = time.time()
        except KeyboardInterrupt:
            print("\n[TEST] Interrupted")
        
        elapsed = time.time() - start_time
        print(f"\n[TEST] Completed in {elapsed:.2f}s")
        self.print_final_report()
    
    def print_live_stats(self):
        """Print live stats"""
        if self.metrics['iterations'] == 0:
            return
        
        recent = -20
        avg_total = np.mean(self.metrics['total_times'][recent:]) * 1000
        avg_det = np.mean(self.metrics['detection_times'][recent:]) * 1000
        avg_pose = np.mean(self.metrics['pose_times'][recent:]) * 1000
        avg_track = np.mean(self.metrics['tracking_times'][recent:]) * 1000
        avg_reid = np.mean(self.metrics['reid_batch_times'][recent:]) * 1000
        
        fps = 1000 / avg_total if avg_total > 0 else 0
        
        print(f"[LIVE] Iter: {self.metrics['iterations']:4d} | "
              f"Total: {avg_total:6.1f}ms | "
              f"Det: {avg_det:5.1f}ms | "
              f"Pose: {avg_pose:5.1f}ms | "
              f"Track: {avg_track:4.1f}ms | "
              f"ReID: {avg_reid:4.1f}ms | "
              f"FPS: {fps:.2f}")
    
    def print_final_report(self):
        """Print report"""
        print("\n" + "=" * 80)
        print("OPTIMIZED PERFORMANCE RESULTS")
        print("=" * 80)
        
        if self.metrics['iterations'] == 0:
            return
        
        print(f"\n📊 SUMMARY:")
        print(f"  Iterations:     {self.metrics['iterations']}")
        print(f"  Frames:         {self.metrics['frames_processed']}")
        print(f"  Persons:        {self.metrics['persons_tracked']}")
        
        print(f"\n⏱️  TIMING:")
        avg_det = np.mean(self.metrics['detection_times']) * 1000
        avg_pose = np.mean(self.metrics['pose_times']) * 1000
        avg_track = np.mean(self.metrics['tracking_times']) * 1000
        avg_reid = np.mean(self.metrics['reid_batch_times']) * 1000
        avg_total = np.mean(self.metrics['total_times']) * 1000
        
        print(f"  Detection:      {avg_det:7.2f}ms")
        print(f"  Pose:           {avg_pose:7.2f}ms")
        print(f"  Tracking:       {avg_track:7.2f}ms")
        print(f"    └─ ReID:      {avg_reid:7.2f}ms (batched)")
        print(f"  TOTAL:          {avg_total:7.2f}ms")
        
        print(f"\n🚀 THROUGHPUT:")
        fps = 1.0 / np.mean(self.metrics['total_times'])
        effective_fps = fps * np.mean(self.metrics['batch_sizes'])
        target_fps = Config.TARGET_FPS * len(self.cameras)
        ratio = effective_fps / target_fps
        
        print(f"  Effective FPS:  {effective_fps:.2f}")
        print(f"  Target FPS:     {target_fps:.2f}")
        print(f"  Ratio:          {ratio:.2f}x")
        
        print("\n" + "=" * 80)
    
    def cleanup(self):
        """Cleanup"""
        for cam_id, cap in self.cameras.items():
            cap.release()


if __name__ == "__main__":
    try:
        pipeline = OptimizedReIDPipeline()
        pipeline.run_test(duration_seconds=540)
        pipeline.cleanup()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()