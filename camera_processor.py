"""
Enhanced Camera frame processing - Redis Publishing Version
Core pipeline: Detection → Pose → Track → Publish to Redis (with frame dimensions)
"""
import cv2
import time
import json
import numpy as np
from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope
from supervision import Detections
from config import Config
from performance_monitor import init_performance_monitor

# Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    print("[CAMERA-PROCESSOR] Redis not available - install: pip install redis")
    REDIS_AVAILABLE = False
    redis = None


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy arrays"""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super(NumpyEncoder, self).default(obj)


class EnhancedCameraProcessor:
    """Enhanced camera processor with Redis publishing for exercise classification"""
    
    def __init__(self, model_manager, reid_tracker, utils, face_recognition_manager=None,
                 redis_host='localhost', redis_port=6379):
        """
        Initialize camera processor
        
        Args:
            model_manager: Model manager for detection/pose
            reid_tracker: ReID tracker for person tracking
            utils: Utility functions
            face_recognition_manager: Face recognition manager (optional)
            redis_host: Redis server host
            redis_port: Redis server port
        """
        self.model_manager = model_manager
        self.reid_tracker = reid_tracker
        self.utils = utils
        self.face_recognition_manager = face_recognition_manager or reid_tracker
        self.frame_counter = {}
        self.perf_monitor = init_performance_monitor()
        print("Performance monitoring enabled (press 'p' for report)")
        
        # Initialize frame counters
        from config import Config
        for cam_id in Config.get_camera_ids():
            self.frame_counter[cam_id] = 0
        print(f"[CAMERA-PROCESSOR] Initialized frame counters for {len(self.frame_counter)} cameras: {list(self.frame_counter.keys())}")
        
        # Redis connection for publishing tracking results
        self.redis_client = None
        if REDIS_AVAILABLE:
            try:
                self.redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=False
                )
                self.redis_client.ping()
                print(f"[CAMERA-PROCESSOR] ✅ Connected to Redis at {redis_host}:{redis_port}")
                print(f"[CAMERA-PROCESSOR] Publishing tracking results to: tracking:results")
            except:
                print(f"[CAMERA-PROCESSOR] ⚠️ Redis not available - tracking will NOT be published")
                self.redis_client = None
        else:
            print(f"[CAMERA-PROCESSOR] ⚠️ Redis not available - tracking will NOT be published")
        
        # Publishing metrics
        self.publish_count = 0
        self.publish_errors = 0
        
    def _publish_tracking_results(self, cam_id, tracking_data, global_frame_counter, frame_dimensions):
        """
        Publish tracking results to Redis for exercise classification service
        
        Args:
            cam_id: Camera identifier
            tracking_data: List of track dicts with person information
            global_frame_counter: Global frame counter
            frame_dimensions: (width, height) of frame for keypoint normalization
        """
        if not self.redis_client:
            return
        
        try:
            message = {
                'camera_id': cam_id,
                'timestamp': time.time(),
                'frame_counter': global_frame_counter,
                'frame_width': frame_dimensions[0],  # ADD FRAME DIMENSIONS
                'frame_height': frame_dimensions[1],  # ADD FRAME DIMENSIONS
                'tracks': tracking_data
            }
            
            message_json = json.dumps(message, cls=NumpyEncoder)
            self.redis_client.lpush('tracking:results', message_json)
            self.publish_count += 1
            
        except Exception as e:
            self.publish_errors += 1
            if self.publish_errors % 100 == 1:
                print(f"[CAMERA-PROCESSOR] Error publishing to Redis: {e}")
                
    def process_camera_batch(self, batch_data, global_frame_counter, entry_lines):

        """
        Process a batch of frames from multiple cameras
        Pipeline: Batch Detection → Per-Camera Pose → Tracking → Redis Publish
        
        Args:
            batch_data: List of dicts [{'cam_id': 'cam1', 'frame': frame_array}, ...]
            global_frame_counter: Global frame counter
            entry_lines: Entry lines for tracking
            
        Returns:
            dict: {cam_id: processed_frame}
        """
        
        if not batch_data:
            return {}
        
        batch_total_start = time.time()
        
        cam_ids = [item['cam_id'] for item in batch_data]
        frames  = [item['frame']  for item in batch_data]
        
        print(f"[BATCH] Processing {len(frames)} frames: {cam_ids}")
        
        # ==================================================================
        # STEP 1: BATCH DETECTION (all frames at once)
        # ==================================================================
        det_start = time.time()
        batch_detections = self._batch_detection(frames)
        det_time = time.time() - det_start
        
        # ==================================================================
        # STEP 2: PER-CAMERA PROCESSING (Pose, Tracking, Publishing)
        # ==================================================================
        processed_frames = {}
        
        # Timing accumulators
        pose_total = 0
        tracking_total = 0
        face_recog_total = 0
        redis_publish_total = 0
        frame_copy_total = 0
        loop_overhead_total = 0
        
        for idx, (cam_id, frame, detections) in enumerate(zip(cam_ids, frames, batch_detections)):
            loop_start = time.time()
            
            frame_height, frame_width = frame.shape[:2]
            
            copy_start = time.time()
            processed_frame = frame.copy()
            frame_copy_total += time.time() - copy_start
            
            if detections['count'] > 0:
                # Create Supervision Detections
                supervision_detections = Detections(
                    xyxy=detections['bboxes'],
                    confidence=detections['scores'],
                    class_id=np.zeros(detections['count'], dtype=int)
                )
                
                # Tracking
                track_start = time.time()
                tracked = self.reid_tracker.update_tracker(cam_id, supervision_detections, frame, entry_lines)
                tracking_total += time.time() - track_start
                
                if tracked is not None:
                    current_ids = self.reid_tracker.get_current_ids(cam_id)
                    person_results = []
                    person_to_global_mapping = {}
                    
                    for det, local_id in zip(tracked.xyxy, tracked.tracker_id):
                        if local_id in current_ids:
                            global_id = current_ids[local_id]
                            x1, y1, x2, y2 = map(int, det)
                            
                            face_start = time.time()
                            self.utils.draw_face_recognition_info(
                                processed_frame, (x1, y1, x2, y2), global_id,
                                self.face_recognition_manager, cam_id
                            )
                            face_recog_total += time.time() - face_start
                            
                            person_results.append([x1, y1, x2 - x1, y2 - y1])
                            person_to_global_mapping[len(person_results) - 1] = global_id
                    
                    # Pose estimation (per camera - can't batch)
                    if person_results:
                        pose_start = time.time()
                        # pose_results = inference_topdown(
                        #     self.model_manager.get_pose_model(),
                        #     frame,
                        #     person_results,
                        #     bbox_format='xywh'
                        # )
                        pose_model = self.model_manager.get_pose_model()
                        if self.model_manager.is_using_onnx('pose'):
                            # Convert xywh to xyxy for ONNX
                            bboxes_xyxy = []
                            for bbox in person_results:
                                x, y, w, h = bbox
                                bboxes_xyxy.append([x, y, x+w, y+h])
                            pose_results = pose_model(frame, bboxes_xyxy)
                        else:
                            pose_results = inference_topdown(
                                pose_model,
                                frame,
                                person_results,
                                bbox_format='xywh'
                            )
                        pose_total += time.time() - pose_start
                        
                        # Collect tracking data for Redis
                        tracking_data = []
                        unique_person_keys = set()
                        
                        for i, pose in enumerate(pose_results):
                            global_id = person_to_global_mapping.get(i)
                            if global_id is None:
                                continue
                            
                            person_key = f"{global_id}_{cam_id}"
                            if person_key in unique_person_keys:
                                print(f"[DUPLICATE ID] Skipping duplicate global_id {global_id} in {cam_id}")
                                continue
                            unique_person_keys.add(person_key)
                            
                            # if len(pose.pred_instances.keypoints) > 0:
                            #     keypoints = pose.pred_instances.keypoints[0]
                            #     bbox = person_results[i]
                            if isinstance(pose, dict):
                                # ONNX format
                                keypoints = pose['keypoints']
                                bbox = person_results[i]
                                print(f"[DEBUG-STANCE] ONNX keypoints shape from dict: {keypoints.shape}")  # ADD T
                            else:
                                # PyTorch format
                                if len(pose.pred_instances.keypoints) > 0:
                                    keypoints = pose.pred_instances.keypoints[0]
                                    bbox = person_results[i]
                                else:
                                    continue
                                
                            # Get display name
                            if hasattr(self.face_recognition_manager, 'get_display_name'):
                                display_name = self.face_recognition_manager.get_display_name(global_id)
                            elif hasattr(self.reid_tracker, 'get_display_name'):
                                display_name = self.reid_tracker.get_display_name(global_id)
                            else:
                                display_name = f"ID_{global_id}"
                            
                            self.draw_minimal_info(processed_frame, bbox, display_name)
                            
                            track_data = {
                                'global_id': int(global_id),
                                'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                                'keypoints': keypoints.tolist(),
                                'confidence': float(detections['scores'][i]) if i < len(detections['scores']) else 1.0
                            }
                            tracking_data.append(track_data)
                        
                        # Publish to Redis
                        if tracking_data:
                            redis_start = time.time()
                            self._publish_tracking_results(
                                cam_id, tracking_data, global_frame_counter,
                                (frame_width, frame_height)
                            )
                            redis_publish_total += time.time() - redis_start
            
            processed_frames[cam_id] = processed_frame
            
            # Calculate overhead for this iteration
            loop_overhead_total += time.time() - loop_start - tracking_total - face_recog_total - pose_total - redis_publish_total - frame_copy_total
        
        batch_total_time = time.time() - batch_total_start
        
        # Calculate unaccounted time
        accounted_time = det_time + pose_total + tracking_total + face_recog_total + redis_publish_total + frame_copy_total
        unaccounted_time = batch_total_time - accounted_time
        
        # Print detailed breakdown
        print(f"[BATCH-BREAKDOWN]")
        print(f"  Detection:   {det_time*1000:7.1f}ms  ({det_time/batch_total_time*100:5.1f}%)")
        print(f"  Pose:        {pose_total*1000:7.1f}ms  ({pose_total/batch_total_time*100:5.1f}%)")
        print(f"  Tracking:    {tracking_total*1000:7.1f}ms  ({tracking_total/batch_total_time*100:5.1f}%)")
        print(f"  Face Recog:  {face_recog_total*1000:7.1f}ms  ({face_recog_total/batch_total_time*100:5.1f}%)")
        print(f"  Redis Pub:   {redis_publish_total*1000:7.1f}ms  ({redis_publish_total/batch_total_time*100:5.1f}%)")
        print(f"  Frame Copy:  {frame_copy_total*1000:7.1f}ms  ({frame_copy_total/batch_total_time*100:5.1f}%)")
        print(f"  Unaccounted: {unaccounted_time*1000:7.1f}ms  ({unaccounted_time/batch_total_time*100:5.1f}%)")
        print(f"  ─────────────────────────────────────")
        print(f"  TOTAL:       {batch_total_time*1000:7.1f}ms  (100.0%)")
        print(f"  Per camera:  {batch_total_time*1000/len(frames):7.1f}ms\n")
        
        return processed_frames
    def _batch_detection(self, frames):
        """
        Run detection on batch of frames
        
        Args:
            frames: List of frame arrays
            
        Returns:
            List of dicts: [{'bboxes': array, 'scores': array, 'count': int}, ...]
        """
        init_default_scope('mmdet')
        batch_detections = []
        
        # Process each frame (MMDetection batch API varies by version)
        for frame in frames:
            # result = inference_detector(self.model_manager.get_detection_model(), frame)
            det_model = self.model_manager.get_detection_model()
            if self.model_manager.is_using_onnx('det'):
                result = det_model(frame)
            else:
                result = inference_detector(det_model, frame)
            pred = result.pred_instances
            bboxes_all = pred.bboxes.cpu().numpy()
            scores = pred.scores.cpu().numpy()
            labels = pred.labels.cpu().numpy()
            
            person_mask = (labels == 0) & (scores >= Config.CONFIDENCE_THRESHOLD)
            bboxes = bboxes_all[person_mask].astype(np.float32)
            scores_filt = scores[person_mask]
            
            batch_detections.append({
                'bboxes': bboxes,
                'scores': scores_filt,
                'count': len(bboxes)
            })
        
        return batch_detections
    def process_camera_frame(self, cam_id, frame, global_frame_counter, entry_lines):
        """
        Enhanced frame processing WITHOUT exercise classification
        Pipeline: Detection → Pose → Track → Publish to Redis
        """
        # Get frame dimensions for normalization
        frame_height, frame_width = frame.shape[:2]
        
        # Detection phase
        init_default_scope('mmdet')
        det_start = time.time()
        #result = inference_detector(self.model_manager.get_detection_model(), frame)
        det_model = self.model_manager.get_detection_model()
        if self.model_manager.is_using_onnx('det'):
            result = det_model(frame)
        else:
            result = inference_detector(det_model, frame)
        pred = result.pred_instances
        bboxes_all = pred.bboxes.cpu().numpy()
        scores = pred.scores.cpu().numpy()
        labels = pred.labels.cpu().numpy()

        person_mask = (labels == 0) & (scores >= Config.CONFIDENCE_THRESHOLD)
        bboxes = bboxes_all[person_mask].astype(np.float32)
        scores_filt = scores[person_mask]

        person_count = len(bboxes)
        processed_frame = frame.copy()

        if self.perf_monitor:
            self.perf_monitor.record_component('detection', time.time() - det_start)

        if person_count > 0:
            # Create detections and update tracker
            detections = Detections(
                xyxy=bboxes, 
                confidence=scores_filt, 
                class_id=np.zeros(person_count, dtype=int)
            )
            reid_start = time.time()
            tracked = self.reid_tracker.update_tracker(cam_id, detections, frame, entry_lines)
            if self.perf_monitor:
                self.perf_monitor.record_component('reid_tracking', time.time() - reid_start)

            if tracked is not None:
                # Get current IDs for this camera
                current_ids = self.reid_tracker.get_current_ids(cam_id)
                
                # Pose estimation and tracking data collection
                person_results = []
                person_to_global_mapping = {}
                tracking_data = []  # Data to publish to Redis
                
                for det, local_id in zip(tracked.xyxy, tracked.tracker_id):
                    if local_id in current_ids:
                        global_id = current_ids[local_id]
                        x1, y1, x2, y2 = map(int, det)
                        
                        # Draw face recognition info
                        self.utils.draw_face_recognition_info(
                            processed_frame, (x1, y1, x2, y2), global_id, 
                            self.face_recognition_manager, cam_id
                        )
                        
                        person_results.append([x1, y1, x2 - x1, y2 - y1])
                        person_to_global_mapping[len(person_results) - 1] = global_id

                if person_results:
                    # Run pose estimation
                    #pose_start = time.time()
                    # pose_results = inference_topdown(
                    #     self.model_manager.get_pose_model(), 
                    #     frame, 
                    #     person_results, 
                    #     bbox_format='xywh'
                    # )
                    pose_model = self.model_manager.get_pose_model()
                    if self.model_manager.is_using_onnx('pose'):
                        # Convert xywh to xyxy for ONNX
                        bboxes_xyxy = []
                        for bbox in person_results:
                            x, y, w, h = bbox
                            bboxes_xyxy.append([x, y, x+w, y+h])
                        pose_results = pose_model(frame, bboxes_xyxy)
                    else:
                        pose_results = inference_topdown(
                            pose_model, 
                            frame, 
                            person_results, 
                            bbox_format='xywh'
                        )

                    # if self.perf_monitor:
                    #     self.perf_monitor.record_component('pose_estimation', time.time() - pose_start)

                    unique_person_keys = set()

                    for i, pose in enumerate(pose_results):
                        global_id = person_to_global_mapping.get(i)
                        if global_id is None:
                            continue

                        person_key = f"{global_id}_{cam_id}"
                        if person_key in unique_person_keys:
                            print(f"[DUPLICATE ID] Skipping duplicate global_id {global_id} in {cam_id}")
                            continue
                        unique_person_keys.add(person_key)

                        # if len(pose.pred_instances.keypoints) > 0:
                        #     keypoints = pose.pred_instances.keypoints[0]
                        #     bbox = person_results[i]
                        # Handle both ONNX dict and PyTorch object formats
                        if isinstance(pose, dict):
                            # ONNX format
                            keypoints = pose['keypoints']
                            bbox = person_results[i]
                        else:
                            # PyTorch format
                            if len(pose.pred_instances.keypoints) > 0:
                                keypoints = pose.pred_instances.keypoints[0]
                                bbox = person_results[i]
                            else:
                                continue
                            
                            # Get display name for visualization
                            if hasattr(self.face_recognition_manager, 'get_display_name'):
                                display_name = self.face_recognition_manager.get_display_name(global_id)
                            elif hasattr(self.reid_tracker, 'get_display_name'):
                                display_name = self.reid_tracker.get_display_name(global_id)
                            else:
                                display_name = f"ID_{global_id}"
                            
                            # Draw minimal info on frame
                            self.draw_minimal_info(processed_frame, bbox, display_name)
                            
                            # Prepare tracking data for Redis
                            track_data = {
                                'global_id': int(global_id),
                                'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                                'keypoints': keypoints.tolist(),
                                'confidence': float(scores_filt[i]) if i < len(scores_filt) else 1.0
                            }
                            tracking_data.append(track_data)

                    # Publish tracking results to Redis WITH frame dimensions
                    if tracking_data:
                        self._publish_tracking_results(
                            cam_id, tracking_data, global_frame_counter,
                            (frame_width, frame_height)  # SEND FRAME DIMENSIONS
                        )
                    
                    # # Visualize pose keypoints
                    # pose_visualizer = self.model_manager.get_pose_visualizer()
                    # for pose in pose_results:
                    #     pose_visualizer.add_datasample(
                    #         name="vis",
                    #         image=processed_frame,
                    #         data_sample=pose,
                    #         draw_gt=False,
                    #         draw_pred=True,
                    #         show=False,
                    #         wait_time=1,
                    #         out_file=None,
                    #         kpt_thr=0.3,
                    #     )
                    #     processed_frame = pose_visualizer.get_image()

        return processed_frame

    def draw_minimal_info(self, frame, bbox, display_name):
        """Draw minimal information on frame (just name/ID)"""
        text_x, text_y = bbox[0], bbox[1]
        
        # Draw person name/ID
        cv2.putText(frame, display_name, (text_x, text_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def get_frame_counter(self, cam_id):
        """Get frame counter for a camera"""
        return self.frame_counter.get(cam_id, 0)
    
    def increment_frame_counter(self, cam_id):
        """Increment frame counter for a camera"""
        self.frame_counter[cam_id] += 1
        return self.frame_counter[cam_id]
    
    def get_publish_stats(self):
        """Get publishing statistics"""
        return {
            'published': self.publish_count,
            'errors': self.publish_errors
        }