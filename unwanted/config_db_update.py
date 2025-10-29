"""
Configuration settings for the multi-camera exercise tracking system
"""
import os
import torch

class Config:
    """Main configuration class"""
    
    # ====== MODEL PATHS ======
    DET_CONFIG = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project\mmpose-main\mmpose-main\demo\mmdetection_cfg\rtmdet_m_640-8xb32_coco-person.py"
    DET_CHECKPOINT = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project\models\_base_\rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth"
    POSE_CONFIG = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project\mmpose-main\mmpose-main\configs\body_2d_keypoint\rtmpose\coco\rtmpose-t_8xb256-420e_aic-coco-256x192.py"
    POSE_CHECKPOINT = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project\models\_base_\rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth"
    REID_MODEL_PATH = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\log\osnet_ibn_x1_0_custom\model\model.pth.tar-80"
    
    # ====== DEVICE ======
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ====== FACE RECOGNITION ======
    DATABASE_PATH = r"C:\Users\Saicharan\KARMIQ\Facial Recognition\dataset"
    FACE_RECOGNITION_TEMP_PATH = "face_temp/"
    
    # ====== VIDEO PATHS ======
    VIDEO_PATHS = {
        "cam6": r"D:\GYM 2 data\cam5.mp4",
        "cam5": r"D:\GYM 2 data\cam4.mp4",
        "cam4": r"D:\GYM 2 data\cam2.mp4",
        "cam2": r"D:\GYM 2 data\entry.mp4",
        "cam3": r"D:\GYM 2 data\cam1.mp4",
        "cam1": r"D:\GYM 2 data\WhatsApp Video 2025-05-10 at 12.51.32_8d9c9976.mp4"
    }
    
    # ====== PROCESSING CONSTANTS ======
    MAX_GALLERY_EMB_PER_CAMERA = 20
    REID_SIM_THRESHOLD = 0.8
    CONFIDENCE_THRESHOLD = 0.5
    TARGET_FPS = 5
    OUTPUT_FPS = 15
    
    # ====== EXERCISE TRACKING ======
    LEG_THRESH = 15.0
    X_MOVEMENT_THRESH = 15.0
    MIN_STEP_INTERVAL = 5
    
    ARM_ANGLE_THRESH = 10.0
    ARM_MOVEMENT_THRESH = 15.0
    MIN_REP_INTERVAL = 2
    MIN_CONTINUOUS_REPS = 5
    CASUAL_MOVEMENT_TIMEOUT = 75
    
    SET_BREAK_FRAMES = int(5 * OUTPUT_FPS)
    CONTINUOUS_REP_MAX_FRAMES = 2
    
    # ====== DIRECTORIES ======
    GALLERY_DIR = "gallery"
    OUTPUT_FILENAME = 'steps_counter.mp4'
    ENTRY_LINES_FILE = "entry_lines.json"
    
    # ====== GRID SETTINGS ======
    GRID_SHAPE = (2, 3)
    TARGET_HEIGHT = 360
    
    # ====== DATABASE CONFIGURATION ======
    DATABASE_CONFIG = {
        'host': 'localhost',
        'port': 5432,
        'database': 'exercise_tracking_db',
        'user': 'postgres',          # Update with your PostgreSQL username
        'password': 'your_password'  # Update with your PostgreSQL password
    }
    
    # Database update settings
    DB_UPDATE_INTERVAL = 30  # seconds between batch updates
    DB_ENABLE_UPDATES = True  # Set to False to disable database updates
    DB_BACKUP_ON_EXIT = True  # Create backup when system exits
    DB_CLEANUP_OLD_DATA = True  # Clean up old data on startup
    DB_CLEANUP_DAYS = 30  # Days of data to keep
    
    # Database retry settings
    DB_MAX_RETRIES = 3
    DB_RETRY_DELAY = 5  # seconds
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        os.makedirs(cls.FACE_RECOGNITION_TEMP_PATH, exist_ok=True)
        os.makedirs(cls.GALLERY_DIR, exist_ok=True)
        
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print(f"[CONFIG] Using device: {cls.DEVICE}")
        print(f"[CONFIG] Target FPS: {cls.TARGET_FPS}")
        print(f"[CONFIG] Output FPS: {cls.OUTPUT_FPS}")
        print(f"[CONFIG] Gallery directory: {cls.GALLERY_DIR}")
        print(f"[CONFIG] Face recognition database: {cls.DATABASE_PATH}")
        print(f"[CONFIG] PostgreSQL database: {cls.DATABASE_CONFIG['database']}")
        print(f"[CONFIG] Database updates: {'Enabled' if cls.DB_ENABLE_UPDATES else 'Disabled'}")
        if cls.DB_ENABLE_UPDATES:
            print(f"[CONFIG] Database update interval: {cls.DB_UPDATE_INTERVAL}s")
    
    @classmethod
    def validate_database_config(cls):
        """Validate database configuration"""
        required_fields = ['host', 'port', 'database', 'user', 'password']
        missing_fields = []
        
        for field in required_fields:
            if field not in cls.DATABASE_CONFIG or not cls.DATABASE_CONFIG[field]:
                missing_fields.append(field)
        
        if missing_fields:
            print(f"⚠️ Missing database configuration fields: {missing_fields}")
            print("⚠️ Please update Config.DATABASE_CONFIG in config.py")
            return False
        
        if cls.DATABASE_CONFIG['password'] == 'your_password':
            print("⚠️ Please update the database password in config.py")
            return False
            
        return True
    
    @classmethod
    def get_database_url(cls):
        """Get database URL for SQLAlchemy if needed"""
        config = cls.DATABASE_CONFIG
        return f"postgresql://{config['user']}:{config['password']}@{config['host']}:{config['port']}/{config['database']}"
