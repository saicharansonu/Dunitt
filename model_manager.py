"""
Enhanced Model Manager with Custom ONNX Post-Processing
Handles NMS for detection and keypoint decoding for pose
"""
import os
import torch
import cv2
import numpy as np
from pathlib import Path
from config import Config
from mmengine.structures import InstanceData
from mmdet.structures import DetDataSample

# ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("[MODEL] ⚠️  ONNX Runtime not available - install: pip install onnxruntime-gpu")

# PyTorch models (fallback)
from mmdet.apis import init_detector, inference_detector
from mmpose.apis import init_model as init_pose_model, inference_topdown
from torchreid.utils import FeatureExtractor
from mmengine.registry import init_default_scope
from mmpose.registry import VISUALIZERS


def nms_boxes(boxes, scores, iou_threshold=0.5):
    """
    Non-Maximum Suppression
    Args:
        boxes: (N, 4) [x1, y1, x2, y2]
        scores: (N,)
        iou_threshold: float
    Returns:
        keep_indices: list of indices to keep
    """
    if len(boxes) == 0:
        return []
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


class ONNXDetectionModel:
    """ONNX Detection Model with custom NMS"""
    
    def __init__(self, onnx_path, device='cuda'):
        self.onnx_path = onnx_path
        self.device = device
        
        # Setup ONNX Runtime
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        # Detection parameters
        self.conf_threshold = 0.3
        self.nms_threshold = 0.5
        self.max_detections = 100
        # Add dummy cfg for MMDet compatibility
        from mmengine import Config as MMConfig
        self.cfg = MMConfig(dict(
            model=dict(
                type='RTMDet',
                data_preprocessor=dict(
                    type='DetDataPreprocessor',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    bgr_to_rgb=True
                )
            ),
            test_dataloader=dict(
                dataset=dict(
                    type='CocoDataset',
                    pipeline=[
                        dict(type='LoadImageFromFile'),
                        dict(type='Resize', scale=(640, 640), keep_ratio=False),
                        dict(type='PackDetInputs')
                    ]
                )
            ),
            test_pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='Resize', scale=(640, 640), keep_ratio=False),
                dict(type='PackDetInputs')
            ]
        ))
        print(f"[ONNX-DET] Loaded: {Path(onnx_path).name}")
        print(f"[ONNX-DET] Provider: {self.session.get_providers()[0]}")
    
    def preprocess(self, img):
        """Preprocess image for detection"""
        h, w = img.shape[:2]
        
        # Resize to 640x640
        img_resized = cv2.resize(img, (640, 640))
        
        # BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize (0-1)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        
        # Mean and std normalization (ImageNet)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_normalized = (img_normalized - mean) / std
        
        # HWC to CHW
        img_transposed = img_normalized.transpose(2, 0, 1)
        
        # Add batch dimension
        img_batched = np.expand_dims(img_transposed, axis=0)
        
        return img_batched, (h, w)
    
    def postprocess(self, cls_scores, bbox_preds, orig_shape):
        """
        Post-process detection outputs with NMS
        Args:
            cls_scores: list of tensors [batch, num_classes, H, W] for each FPN level
            bbox_preds: list of tensors [batch, 4, H, W] for each FPN level
            orig_shape: (H, W) original image shape
        Returns:
            boxes: (N, 4) [x1, y1, x2, y2] in original image scale
            scores: (N,)
            labels: (N,)
        """
        all_boxes = []
        all_scores = []
        all_labels = []
        
        h_orig, w_orig = orig_shape
        scale_x = w_orig / 640.0
        scale_y = h_orig / 640.0
        
        # Process each FPN level
        for cls_score, bbox_pred in zip(cls_scores, bbox_preds):
            # cls_score: [1, num_classes, H, W]
            # bbox_pred: [1, 4, H, W]
            
            cls_score = cls_score[0]  # Remove batch dimension
            bbox_pred = bbox_pred[0]
            
            num_classes, h, w = cls_score.shape
            
            # Flatten spatial dimensions
            cls_score = cls_score.reshape(num_classes, -1).T  # [H*W, num_classes]
            bbox_pred = bbox_pred.reshape(4, -1).T  # [H*W, 4]
            
            # Get max score and label for each position
            max_scores = cls_score.max(axis=1)
            max_labels = cls_score.argmax(axis=1)
            
            # Filter by confidence
            keep_mask = max_scores > self.conf_threshold
            
            if keep_mask.sum() == 0:
                continue
            
            filtered_boxes = bbox_pred[keep_mask]
            filtered_scores = max_scores[keep_mask]
            filtered_labels = max_labels[keep_mask]
            
            # Decode boxes (distance to bbox format)
            # Create grid
            stride = 640 // w
            grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            grid_xy = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2) * stride
            grid_xy = grid_xy[keep_mask]
            
            # Convert distance to bbox
            x1 = (grid_xy[:, 0] - filtered_boxes[:, 0]) * scale_x
            y1 = (grid_xy[:, 1] - filtered_boxes[:, 1]) * scale_y
            x2 = (grid_xy[:, 0] + filtered_boxes[:, 2]) * scale_x
            y2 = (grid_xy[:, 1] + filtered_boxes[:, 3]) * scale_y
            
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            
            all_boxes.append(boxes)
            all_scores.append(filtered_scores)
            all_labels.append(filtered_labels)
        
        if len(all_boxes) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Concatenate all levels
        all_boxes = np.concatenate(all_boxes, axis=0)
        all_scores = np.concatenate(all_scores, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # Apply NMS
        keep_indices = nms_boxes(all_boxes, all_scores, self.nms_threshold)
        
        if len(keep_indices) > self.max_detections:
            keep_indices = keep_indices[:self.max_detections]
        
        final_boxes = all_boxes[keep_indices]
        final_scores = all_scores[keep_indices]
        final_labels = all_labels[keep_indices]
        
        return final_boxes, final_scores, final_labels
    
    def __call__(self, img):
        """Run detection - returns MMDet compatible format"""
        # Preprocess
        input_tensor, orig_shape = self.preprocess(img)
        
        # Run inference
        onnx_input = {self.input_name: input_tensor}
        outputs = self.session.run(self.output_names, onnx_input)
        
        # outputs contains cls_scores and bbox_preds for each FPN level
        num_levels = len(outputs) // 2
        cls_scores = outputs[:num_levels]
        bbox_preds = outputs[num_levels:]
        
        # Postprocess
        boxes, scores, labels = self.postprocess(cls_scores, bbox_preds, orig_shape)
        
        # Return in MMDet format (DetDataSample compatible)
        from mmengine.structures import InstanceData
        from mmdet.structures import DetDataSample
        
        pred_instances = InstanceData()
        pred_instances.bboxes = torch.from_numpy(boxes).float()
        pred_instances.scores = torch.from_numpy(scores).float()
        pred_instances.labels = torch.from_numpy(labels).long()
        
        data_sample = DetDataSample()
        data_sample.pred_instances = pred_instances
        
        return data_sample


class ONNXPoseModel:
    """ONNX Pose Model with keypoint decoding"""
    
    def __init__(self, onnx_path, device='cuda'):
        self.onnx_path = onnx_path
        self.device = device
        
        # Setup ONNX Runtime
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        print(f"[ONNX-POSE] Loaded: {Path(onnx_path).name}")
        print(f"[ONNX-POSE] Provider: {self.session.get_providers()[0]}")
    
    def preprocess(self, img):
        """Preprocess crop for pose"""
        # Resize to 192x256
        img_resized = cv2.resize(img, (192, 256))
        
        # BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        img_normalized = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_normalized = (img_normalized - mean) / std
        
        # HWC to CHW
        img_transposed = img_normalized.transpose(2, 0, 1)
        
        # Add batch
        img_batched = np.expand_dims(img_transposed, axis=0)
        
        return img_batched
    
    # def decode_keypoints(self, output, crop_shape):
    #     """
    #     Decode RTMPose SimCC output to keypoints
    #     Args:
    #         output: model output
    #         crop_shape: (h, w) of crop
    #     Returns:
    #         keypoints: (17, 3) [x, y, confidence]
    #     """
    #     # RTMPose SimCC output format
    #     # Output shape varies, typically contains x and y coordinates
        
    #     if isinstance(output, (list, tuple)):
    #         output = output[0]
        
    #     # Simplified decoding - adjust based on actual output
    #     # This is a placeholder - needs to match RTMPose output format
    #     h, w = crop_shape
        
    #     # If output is heatmap-like
    #     if len(output.shape) == 4:  # [batch, joints, h, w]
    #         output = output[0]  # Remove batch
    #         num_joints = output.shape[0]
            
    #         keypoints = np.zeros((num_joints, 3))
    #         for i in range(num_joints):
    #             heatmap = output[i]
    #             max_idx = heatmap.argmax()
    #             y = max_idx // heatmap.shape[1]
    #             x = max_idx % heatmap.shape[1]
    #             conf = heatmap[y, x]
                
    #             # Scale to crop size
    #             keypoints[i, 0] = x * (w / heatmap.shape[1])
    #             keypoints[i, 1] = y * (h / heatmap.shape[0])
    #             keypoints[i, 2] = conf
    #     else:
    #         # Direct coordinate output
    #         keypoints = output.reshape(-1, 3)  # Assume [17, 3]
    #         keypoints[:, 0] *= w / 192.0
    #         keypoints[:, 1] *= h / 256.0
        
    #     return keypoints

    
    def decode_keypoints(self, output, crop_shape):
        """
        Decode RTMPose SimCC output to keypoints
        Args:
            output: model output
            crop_shape: (h, w) of crop
        Returns:
            keypoints: (17, 3) [x, y, confidence]
        """
        h, w = crop_shape
        
        # Debug: Check output format
        if isinstance(output, (list, tuple)):
            # RTMPose SimCC outputs two arrays: x_coords and y_coords
            if len(output) >= 2:
                simcc_x = output[0][0] if len(output[0].shape) > 2 else output[0]  # [17, width]
                simcc_y = output[1][0] if len(output[1].shape) > 2 else output[1]  # [17, height]
                
                num_keypoints = min(simcc_x.shape[0], 17)
                keypoints = np.zeros((17, 3), dtype=np.float32)
                
                for i in range(num_keypoints):
                    # Get max position for x and y
                    x_idx = simcc_x[i].argmax()
                    x_conf = float(simcc_x[i][x_idx])
                    
                    y_idx = simcc_y[i].argmax()
                    y_conf = float(simcc_y[i][y_idx])
                    
                    # Scale to original crop size (ONNX input was 192x256)
                    keypoints[i, 0] = (x_idx / simcc_x.shape[1]) * w
                    keypoints[i, 1] = (y_idx / simcc_y.shape[1]) * h
                    keypoints[i, 2] = (x_conf + y_conf) / 2.0
                
                return keypoints
            else:
                output = output[0]
        
        # Single output tensor
        if isinstance(output, np.ndarray):
            # Remove batch dimension if present
            while len(output.shape) > 2 and output.shape[0] == 1:
                output = output[0]
            
            # If output is (17, 3), it's already decoded
            if output.shape == (17, 3):
                # Scale x, y to crop size
                output[:, 0] *= w / 192.0
                output[:, 1] *= h / 256.0
                return output
            
            # If it's a flattened array, try to reshape
            if output.size == 51:  # 17 * 3
                keypoints = output.reshape(17, 3)
                keypoints[:, 0] *= w / 192.0
                keypoints[:, 1] *= h / 256.0
                return keypoints
            
            # If it's heatmaps [17, H, W]
            if len(output.shape) == 3 and output.shape[0] == 17:
                keypoints = np.zeros((17, 3), dtype=np.float32)
                for i in range(17):
                    heatmap = output[i]
                    max_idx = heatmap.argmax()
                    y_heat = max_idx // heatmap.shape[1]
                    x_heat = max_idx % heatmap.shape[1]
                    conf = float(heatmap[y_heat, x_heat])
                    
                    # Scale to crop size
                    keypoints[i, 0] = (x_heat / heatmap.shape[1]) * w
                    keypoints[i, 1] = (y_heat / heatmap.shape[0]) * h
                    keypoints[i, 2] = conf
                
                return keypoints
        
        # Fallback: return zeros
        print(f"[POSE-DECODE] Unknown format, shape: {output.shape if hasattr(output, 'shape') else type(output)}")
        return np.zeros((17, 3), dtype=np.float32)
    
    def __call__(self, img, bboxes):
        """Run pose estimation on crops"""
        results = []
        
        for bbox in bboxes:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            
            # Crop
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            crop_h, crop_w = crop.shape[:2]
            
            # Preprocess
            input_tensor = self.preprocess(crop)
            
            # Run inference
            onnx_input = {self.input_name: input_tensor}
            outputs = self.session.run(self.output_names, onnx_input)
            
            # Decode keypoints
            keypoints = self.decode_keypoints(outputs, (crop_h, crop_w))
            
            # Transform to original image coordinates
            keypoints[:, 0] += x1
            keypoints[:, 1] += y1
            
            results.append({
                'keypoints': keypoints,
                'bbox': bbox
            })
        
        return results


class ModelManager:
    """Enhanced model manager with custom ONNX post-processing"""
    
    def __init__(self, use_onnx=True):
        self.use_onnx = use_onnx and ONNX_AVAILABLE
        self.using_onnx = {'det': False, 'pose': False, 'reid': False}
        
        # Models
        self.det_model = None
        self.reid_model = None
        self.pose_model = None
        self.pose_visualizer = None
        
        # ONNX paths
        self.onnx_dir = Path("./onnx_models")
        self.onnx_paths = {
            'det': self.onnx_dir / "rtmdet_person.onnx",
            'pose': self.onnx_dir / "rtmpose_tiny.onnx"
        }
        
        # Initialize
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models"""
        print("=" * 60)
        print("MODEL INITIALIZATION")
        print("=" * 60)
        
        # Detection
        self._init_detection_model()
        
        # ReID
        self._init_reid_model()
        
        # Pose
        self._init_pose_model()
        
        # Visualizer
        self._init_pose_visualizer()
        
        # Summary
        print("\n" + "=" * 60)
        print("MODEL SUMMARY")
        print("=" * 60)
        print(f"Detection: {'🚀 ONNX' if self.using_onnx['det'] else '🐢 PyTorch'}")
        print(f"Pose:      {'🚀 ONNX' if self.using_onnx['pose'] else '🐢 PyTorch'}")
        print(f"ReID:      🐢 PyTorch")
        print("=" * 60 + "\n")
    
    def _init_detection_model(self):
        """Initialize detection model"""
        if self.use_onnx and self.onnx_paths['det'].exists():
            try:
                self.det_model = ONNXDetectionModel(
                    str(self.onnx_paths['det']),
                    Config.DEVICE
                )
                self.using_onnx['det'] = True
                return
            except Exception as e:
                print(f"[DET] ⚠️  ONNX load failed: {e}")
        
        # Fallback
        print("[DET] Loading PyTorch model...")
        init_default_scope("mmdet")
        self.det_model = init_detector(
            Config.DET_CONFIG,
            Config.DET_CHECKPOINT,
            device=Config.DEVICE
        )
        print("[DET] ✓ PyTorch model loaded")
    
    def _init_reid_model(self):
        """Initialize ReID model"""
        print("[REID] Loading PyTorch model...")
        self.reid_model = FeatureExtractor(
            model_name='osnet_ibn_x1_0',
            model_path=Config.REID_MODEL_PATH,
            device=Config.DEVICE
        )
        print("[REID] ✓ PyTorch model loaded")
    
    def _init_pose_model(self):
        """Initialize pose model"""
        if self.use_onnx and self.onnx_paths['pose'].exists():
            try:
                self.pose_model = ONNXPoseModel(
                    str(self.onnx_paths['pose']),
                    Config.DEVICE
                )
                self.using_onnx['pose'] = True
                return
            except Exception as e:
                print(f"[POSE] ⚠️  ONNX load failed: {e}")
        
        # Fallback
        print("[POSE] Loading PyTorch model...")
        self.pose_model = init_pose_model(
            Config.POSE_CONFIG,
            Config.POSE_CHECKPOINT,
            device=Config.DEVICE
        )
        print("[POSE] ✓ PyTorch model loaded")
    
    def _init_pose_visualizer(self):
        """Initialize pose visualizer"""
        if self.using_onnx['pose']:
            pose_model_pytorch = init_pose_model(
                Config.POSE_CONFIG,
                Config.POSE_CHECKPOINT,
                device=Config.DEVICE
            )
            self.pose_visualizer = VISUALIZERS.build(pose_model_pytorch.cfg.visualizer)
            self.pose_visualizer.set_dataset_meta(pose_model_pytorch.dataset_meta)
        else:
            self.pose_visualizer = VISUALIZERS.build(self.pose_model.cfg.visualizer)
            self.pose_visualizer.set_dataset_meta(self.pose_model.dataset_meta)
        
        print("[VISUALIZER] ✓ Initialized")
    
    def get_detection_model(self):
        return self.det_model
    
    def get_reid_model(self):
        return self.reid_model
    
    def get_pose_model(self):
        return self.pose_model
    
    def get_pose_visualizer(self):
        return self.pose_visualizer
    
    def is_using_onnx(self, model_type=None):
        if model_type:
            return self.using_onnx.get(model_type, False)
        return self.using_onnx