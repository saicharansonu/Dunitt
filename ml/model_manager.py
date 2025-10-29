"""
Model management for detection, pose estimation, and ReID
"""
from mmdet.apis import init_detector
from mmpose.apis import init_model as init_pose_model
from torchreid.utils import FeatureExtractor
from mmengine.registry import init_default_scope
from mmpose.registry import VISUALIZERS
from config import Config

class ModelManager:
    """Manages all AI models for the system"""
    
    def __init__(self):
        self.det_model = None
        self.reid_model = None
        self.pose_model = None
        self.pose_visualizer = None
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models"""
        print("[MODEL] Initializing detection model...")
        init_default_scope("mmdet")
        self.det_model = init_detector(
            Config.DET_CONFIG, 
            Config.DET_CHECKPOINT, 
            device=Config.DEVICE
        )
        
        print("[MODEL] Initializing ReID model...")
        self.reid_model = FeatureExtractor(
            model_name='osnet_ibn_x1_0',
            model_path=Config.REID_MODEL_PATH,
            device=Config.DEVICE
        )
        
        print("[MODEL] Initializing pose model...")
        self.pose_model = init_pose_model(
            Config.POSE_CONFIG, 
            Config.POSE_CHECKPOINT, 
            device=Config.DEVICE
        )
        
        print("[MODEL] Initializing pose visualizer...")
        self.pose_visualizer = VISUALIZERS.build(self.pose_model.cfg.visualizer)
        self.pose_visualizer.set_dataset_meta(self.pose_model.dataset_meta)
        
        print("[MODEL] All models initialized successfully!")
    
    def get_detection_model(self):
        """Get detection model"""
        return self.det_model
    
    def get_reid_model(self):
        """Get ReID model"""
        return self.reid_model
    
    def get_pose_model(self):
        """Get pose model"""
        return self.pose_model
    
    def get_pose_visualizer(self):
        """Get pose visualizer"""
        return self.pose_visualizer
