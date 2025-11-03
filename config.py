"""
Enhanced Configuration with Redis caching, Celery workers, and comprehensive exercise tracking
Merges existing detailed exercise parameters with new notification system
"""

import os
import torch
from pathlib import Path

class Config:
    """Enhanced configuration class with comprehensive exercise tracking, Redis, and Celery support"""
    
    IS_LIVE_CAMERA = False  # Set to True for live cameras, False for video clips

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        print("[CONFIG] ✅ CUDA optimizations enabled") 
    # ====== PROJECT PATHS (LOCAL STRUCTURE) ======
    # Get the directory where this config file is located
    PROJECT_ROOT = Path(__file__).parent.absolute()
    
    # ====== MODEL PATHS (MMDetection Setup) ======
    DET_CONFIG = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project13\mmpose-main\demo\mmdetection_cfg\rtmdet_m_640-8xb32_coco-person.py"
    DET_CHECKPOINT = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project13\New folder\rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth" 
    POSE_CONFIG = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project13\mmpose-main\configs\body_2d_keypoint\rtmpose\coco\rtmpose-t_8xb256-420e_aic-coco-256x192.py"
    POSE_CHECKPOINT = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\project13\New folder\rtmpose-tiny_simcc-coco_pt-aic-coco_420e-256x192-e613ba3f_20230127.pth"
    #REID_MODEL_PATH = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\log\osnet_ain_x1_0_gym\model\model.pth.tar-45"
    REID_MODEL_PATH = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working\log\osnet_ibn_x1_0_custom\model\model.pth.tar-80"

    # ====== DEVICE ======
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ====== FACE RECOGNITION (LOCAL STRUCTURE) ======
    DATABASE_PATH = str(PROJECT_ROOT / "faces")  # Local faces directory
    ENCRYPTED_CACHE_PATH = str(PROJECT_ROOT / "encrypted_cache")  # Local encrypted cache
    FACE_RECOGNITION_TEMP_PATH = str(PROJECT_ROOT / "temp_faces")  # Local temp directory
    
    # ====== VIDEO PATHS ======
    VIDEO_PATHS = {
        # "cam2":r"D:\GYM 2 data\sets.mov",
        # "cam3":r"D:\GYM 2 data\sets.mov",
        # "cam4":r"D:\GYM 2 data\sets.mov",
        # "cam5":r"D:\GYM 2 data\sets.mov",
        # "cam6":r"D:\GYM 2 data\sets.mov",
        "cam9":r"D:\GYM 2 data\sets.mov",
        # "cam8":r"D:\GYM 2 data\sets.mov",
        # "cam0":r"D:\GYM 2 data\sets.mov",
        # "cam8": r"rtsp://Saicharan12:Saicharan%40123@192.168.0.131:554/stream2",
        # "cam0": r"rtsp://Saicharan12:Saicharan%40123@192.168.0.131:554/stream2",
        #"cam8": r"D:\GYM 1 data\cam22.mp4",
        # "cam7": r"D:\GYM 1 data\cam5.mp4",
        # "cam6": r"D:\GYM 2 data\cam5.mp4",
        # "cam5": r"D:\GYM 2 data\cam4.mp4",
        # "cam4": r"D:\GYM 2 data\cam2.mp4",
        # "cam2": r"D:\GYM 2 data\entry.mp4",
        # "cam3": r"D:\GYM 2 data\cam1.mp4",
        # "cam1":r"D:\GYM 2 data\WhatsApp Video 2025-05-10 at 12.51.32_8d9c9976.mp4",
        # "cam1": r'rtsp://Saicharan12:Saicharan%40123@192.168.0.131:554/stream1',  # Local webcam for testing
        # "cam8": r"rtsp://sai:Saicharan12@192.168.0.144:554/cam/realmonitor?channel=4&subtype=1"
    }

    # ====== ML EXERCISE CLASSIFICATION ======
    # Paths to ML model files
    ML_MODEL_PATH = "stance_classifier_final.keras"
    ML_LABEL_ENCODER_PATH = "label_encoder.pkl"

    # ====== RTSP FRAME BUFFERING ======
    ENABLE_RTSP_CONTINUOUS_CAPTURE = True  # Use shared memory buffering for RTSP
    RTSP_BUFFER_SIZE = 30  # Frames to buffer per camera (1 sec at 30 FPS)
    RTSP_WARMUP_SECONDS = 30  # Accumulate frames before processing starts

    # Optional: Disk backup for frame persistence
    ENABLE_FRAME_BACKUP = False  # Set True to write frames to disk
    FRAME_BACKUP_PATH = "./rtsp_frame_buffer"  # Directory for backup frames
    FRAME_BACKUP_FORMAT = "jpeg"  # jpeg or png
    FRAME_BACKUP_QUALITY = 85  # JPEG quality (60-95)

    # ML Classifier parameters
    ML_LOCK_FRAMES = 5                  # Frames needed for consistent detection before locking
    ML_CONFIDENCE_THRESHOLD = 0.7          # Minimum confidence to detect exercise
    ML_COOLDOWN_DURATION = 4.0             # Seconds to rest before allowing exercise change

    # ML Exercise support
    ML_SUPPORTED_EXERCISES = [
        'bicep curls',
        'triceps pushdown', 
        'shoulder press',
        'lat pulldown',
        'face pulls',
        'chest press',
        'rowing'
    ]


    # Enable/disable ML classification
    USE_ML_ARM_TRACKING = True             # Set to True to use ML, False for rule-based

    # ====== PROCESSING CONSTANTS ======
    MAX_GALLERY_EMB_PER_CAMERA = 20
    REID_SIM_THRESHOLD = 0.9
    CONFIDENCE_THRESHOLD = 0.5
    TARGET_FPS = 3
    OUTPUT_FPS = 15
    
    # ====== STEP TRACKING ======
    LEG_THRESH = 8
    X_MOVEMENT_THRESH = 8.0
    MIN_STEP_INTERVAL = 3
    
    # ====== ARM EXERCISE TRACKING ======
    ARM_ANGLE_THRESH = 15
    ARM_MOVEMENT_THRESH = 5
    MIN_REP_INTERVAL = 5
    MIN_CONTINUOUS_REPS = 2
    CASUAL_MOVEMENT_TIMEOUT = 30

    # ====== LEG EXERCISE TRACKING ======
    LEG_ANGLE_THRESH = 15.0                # Minimum angle change for leg rep detection
    LEG_MOVEMENT_THRESH = 20.0            # Minimum movement distance for legs
    LEG_MIN_REP_INTERVAL = 5             # Minimum frames between leg reps
    LEG_MIN_CONTINUOUS_REPS = 3           # Minimum continuous reps to count as leg exercise
    LEG_CASUAL_MOVEMENT_TIMEOUT = 30      # Frames to wait before resetting leg casual movement counter
    SQUAT_KNEE_THRESH = 120.0             # Maximum knee angle for squat detection
    
    # ====== PUSHUP EXERCISE TRACKING ======
    PUSHUP_ANGLE_THRESH = 15.0            # Minimum angle change for pushup rep detection
    PUSHUP_MOVEMENT_THRESH = 20.0         # Minimum movement distance for pushups
    PUSHUP_MIN_REP_INTERVAL = 3          # Minimum frames between pushup reps
    PUSHUP_MIN_CONTINUOUS_REPS = 3        # Minimum continuous reps to count as pushup exercise
    PUSHUP_CASUAL_MOVEMENT_TIMEOUT = 30   # Frames to wait before resetting pushup casual movement counter
    PUSHUP_ELBOW_THRESH = 90.0            # Maximum elbow angle for pushup detection
    
    # ====== COMBINED EXERCISE PARAMETERS ======
    LEG_PUSHUP_CONFIDENCE_THRESH = 0.4    # Keypoint confidence threshold for leg/pushup tracking
    LEG_PUSHUP_SMOOTHING_WINDOW = 3       # Smoothing window size for leg/pushup tracking
    
    # ====== EXISTING PARAMETERS ======
    SET_BREAK_FRAMES = int(5 * OUTPUT_FPS)
    CONTINUOUS_REP_MAX_FRAMES = 2
    
    # ====== CALORIE CALCULATION PARAMETERS ======
    # Base metabolic rates (calories per rep) - can be adjusted based on user weight/intensity
    CALORIES_PER_STEP = 0.04              # Calories per step (walking/running)
    
    # Arm exercise calories per rep
    ARM_CALORIES_PER_REP = {
        "bicep_curls": 0.5,
        "overhead_press": 0.7,
        "lateral_raises": 0.4,
        "tricep_extensions": 0.5,
        "front_raises": 0.4,
        "chest_press": 0.6,
        "rowing": 0.6,
        "unknown": 0.5
    }
    
    # Leg exercise calories per rep
    LEG_CALORIES_PER_REP = {
        "squats": 0.4,
        "lunges": 0.5,
        "leg_raises": 0.3,
        "calf_raises": 0.2,
        "wall_sit": 0.8,      # per second
        "side_lunges": 0.4,
        "step_ups": 0.6,
        "unknown": 0.3
    }
    
    # Pushup exercise calories per rep
    PUSHUP_CALORIES_PER_REP = {
        "standard_pushup": 0.5,
        "incline_pushup": 0.4,
        "decline_pushup": 0.6,
        "wide_pushup": 0.5,
        "diamond_pushup": 0.6,
        "unknown": 0.5
    }
    
    # ====== EXERCISE TYPE WEIGHTS (for determining primary exercise) ======
    EXERCISE_TYPE_PRIORITY = {
        "pushup_exercises": 3,    # Highest priority
        "leg_exercises": 2,
        "arm_exercises": 1,
        "cardio": 0              # Lowest priority
    }
    
    # ====== DIRECTORIES ======
    GALLERY_DIR = str(PROJECT_ROOT / "gallery")  # Local gallery directory
    OUTPUT_FILENAME = 'enhanced_steps_counter.mp4'
    ENTRY_LINES_FILE = "entry_lines.json"
    
    # ====== GRID SETTINGS ======
    GRID_SHAPE = (2, 4)
    TARGET_HEIGHT = 560
    
    # ====== DATABASE CONFIGURATION ======
    DATABASE_CONFIG = {
        'host': 'localhost',
        'port': 5432,
        'database': 'dunitt_gym',
        'user': 'postgres',
        'password': '12345'  # Update with your PostgreSQL password
    }
    # Twilio Configuration (move from enhanced_celery_workers.py)
    TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID', 'AC3456aa9710058e08d8dd484e8fd6e34e')
    TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '172808380df11588be4d1de71949f4f8')
    TWILIO_FROM_WHATSAPP = os.getenv('TWILIO_FROM_WHATSAPP', 'whatsapp:+14155238886')
    TWILIO_TO_WHATSAPP = os.getenv('TWILIO_TO_WHATSAPP', 'whatsapp:+916281270645')
    
        # Exercise Tracking Settings
    FACE_RECOGNITION_CONFIDENCE_THRESHOLD = float(os.getenv('FACE_RECOGNITION_CONFIDENCE_THRESHOLD', '0.7'))
    SESSION_TIMEOUT_MINUTES = int(os.getenv('SESSION_TIMEOUT_MINUTES', '30'))
    
    @classmethod
    def get_redis_url(cls):
        """Get complete Redis URL"""
        if cls.REDIS_PASSWORD:
            return f"redis://:{cls.REDIS_PASSWORD}@{cls.REDIS_HOST}:{cls.REDIS_PORT}/{cls.REDIS_DB}"
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/{cls.REDIS_DB}"
    
    @classmethod
    def get_celery_broker_url(cls):
        """Get Celery broker URL"""
        if cls.REDIS_PASSWORD:
            return f"redis://:{cls.REDIS_PASSWORD}@{cls.REDIS_HOST}:{cls.REDIS_PORT}/0"
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/1"
    
    @classmethod
    def get_celery_result_backend(cls):
        """Get Celery result backend URL"""
        if cls.REDIS_PASSWORD:
            return f"redis://:{cls.REDIS_PASSWORD}@{cls.REDIS_HOST}:{cls.REDIS_PORT}/0"
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/2"
    
    # Database update settings
    DB_UPDATE_INTERVAL = 60  # seconds between batch updates
    DB_ENABLE_UPDATES = True  # Set to False to disable database updates
    DB_BACKUP_ON_EXIT = True  # Create backup when system exits
    DB_CLEANUP_OLD_DATA = True  # Clean up old data on startup
    DB_CLEANUP_DAYS = 30  # Days of data to keep
    DB_MAX_RETRIES = 3
    DB_RETRY_DELAY = 5  # seconds
    
    # ====== EXERCISE DETECTION THRESHOLDS ======
    # Leg exercise specific thresholds
    SQUAT_MIN_KNEE_ANGLE = 60.0          # Minimum knee angle for squat bottom position
    SQUAT_MAX_KNEE_ANGLE = 160.0         # Maximum knee angle for squat top position
    LUNGE_HEIGHT_DIFF_THRESH = 40.0      # Minimum height difference between feet for lunge
    LEG_RAISE_HEIGHT_THRESH = 50.0       # Minimum height above hip for leg raise
    CALF_RAISE_ANKLE_MOVEMENT = 20.0     # Minimum ankle movement for calf raise
    
    # Pushup exercise specific thresholds
    PUSHUP_MIN_ELBOW_ANGLE = 45.0        # Minimum elbow angle for pushup bottom position
    PUSHUP_MAX_ELBOW_ANGLE = 160.0       # Maximum elbow angle for pushup top position
    PUSHUP_BODY_HORIZONTAL_THRESH = 100.0 # Maximum vertical difference for horizontal body position
    WIDE_PUSHUP_HAND_RATIO = 1.3         # Hand width to shoulder width ratio for wide pushup
    NARROW_PUSHUP_HAND_RATIO = 0.8       # Hand width to shoulder width ratio for narrow/diamond pushup
    
    # ====== MUSCLE GROUP MAPPING ======
    # Define which exercises target which muscle groups
    MUSCLE_GROUP_MAPPING = {
        # Arm exercises
        "bicep_curls": "biceps",
        "overhead_press": "shoulders", 
        "lateral_raises": "shoulders",
        "tricep_extensions": "triceps",
        "front_raises": "shoulders",
        "chest_press": "chest",
        "rowing": "back",
        
        # Leg exercises
        "squats": "quadriceps",
        "lunges": "quadriceps",
        "leg_raises": "hip_flexors",
        "calf_raises": "calves",
        "wall_sit": "quadriceps",
        "side_lunges": "adductors",
        "step_ups": "quadriceps",
        
        # Pushup exercises
        "standard_pushup": "chest",
        "incline_pushup": "chest",
        "decline_pushup": "chest", 
        "wide_pushup": "chest",
        "diamond_pushup": "triceps"
    }
    
    # ====== EXERCISE DIFFICULTY LEVELS ======
    EXERCISE_DIFFICULTY = {
        # Arm exercises (1=easy, 2=medium, 3=hard)
        "bicep_curls": 1,
        "overhead_press": 2,
        "lateral_raises": 2,
        "tricep_extensions": 2,
        "front_raises": 1,
        "chest_press": 2,
        "rowing": 2,
        
        # Leg exercises
        "squats": 2,
        "lunges": 2,
        "leg_raises": 2,
        "calf_raises": 1,
        "wall_sit": 3,
        "side_lunges": 2,
        "step_ups": 2,
        
        # Pushup exercises
        "standard_pushup": 2,
        "incline_pushup": 1,
        "decline_pushup": 3,
        "wide_pushup": 2,
        "diamond_pushup": 3
    }
    
    # ====== DISPLAY SETTINGS ======
    # Colors for different exercise types in display
    EXERCISE_DISPLAY_COLORS = {
        "arm_exercises": (255, 0, 0),      # Red
        "leg_exercises": (0, 0, 255),      # Blue  
        "pushup_exercises": (128, 0, 128), # Purple
        "cardio": (0, 255, 0),             # Green
        "unknown": (128, 128, 128)         # Gray
    }
    
    # Font sizes for display
    DISPLAY_FONT_SIZES = {
        "person_name": 0.6,
        "exercise_info": 0.5,
        "progress_info": 0.4,
        "summary_info": 0.4,
        "muscle_info": 0.3
    }
    
    # ====== PERFORMANCE MONITORING ======
    # Thresholds for performance warnings
    PERFORMANCE_THRESHOLDS = {
        "max_processing_time_ms": 300,     # Maximum time per frame processing
        "max_memory_usage_mb": 6144,       # Maximum memory usage
        "min_fps": 3,                      # Minimum processing FPS
        "max_detection_failures": 10       # Maximum consecutive detection failures
    }
    
    # ====== NEW: REDIS CONFIGURATION (Docker Setup) ======
    # Redis connection settings - configured for Docker Redis
    REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')  # Use 'localhost' for Docker with port mapping
    REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
    REDIS_DB = int(os.getenv('REDIS_DB', 0))
    REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', None)  # None for Docker Redis without auth
    
    # Docker-specific Redis settings
    REDIS_DOCKER_CONTAINER_NAME = os.getenv('REDIS_CONTAINER_NAME', 'redis-exercise-tracker')
    REDIS_DOCKER_IMAGE = os.getenv('REDIS_DOCKER_IMAGE', 'redis:alpine')
    REDIS_DOCKER_PORT_MAPPING = os.getenv('REDIS_DOCKER_PORT', '6379:6379')
    
    # Redis caching settings
    REDIS_ENABLE_CACHING = True
    REDIS_DAILY_METRICS_TTL = 7 * 24 * 60 * 60  # 7 days
    REDIS_SESSION_SUMMARY_TTL = 30 * 24 * 60 * 60  # 30 days
    REDIS_USER_CACHE_TTL = 24 * 60 * 60  # 24 hours
    REDIS_REALTIME_CACHE_TTL = 300  # 5 minutes for real-time data
    
    # Redis connection retry settings
    REDIS_RETRY_ATTEMPTS = 3
    REDIS_RETRY_DELAY = 2  # seconds
    REDIS_CONNECTION_TIMEOUT = 10  # seconds
    
    # Redis key prefixes
    REDIS_DAILY_METRICS_PREFIX = "exercise:daily:"
    REDIS_SESSION_SUMMARY_PREFIX = "exercise:session:"
    REDIS_USER_METRICS_PREFIX = "exercise:user:"
    REDIS_FACE_RECOGNITION_PREFIX = "face:recognition:"
    
    # ====== NEW: CELERY CONFIGURATION ======
    # Celery broker and backend
    CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/1')
    CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/2')
    
    # Celery worker settings
    CELERY_TASK_SERIALIZER = 'json'
    CELERY_ACCEPT_CONTENT = ['json']
    CELERY_RESULT_SERIALIZER = 'json'
    CELERY_TIMEZONE = 'UTC'
    CELERY_ENABLE_UTC = True
    
    # Celery queue configuration
    CELERY_TASK_ROUTES = {
        'enhanced_celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'enhanced_celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'enhanced_celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
    }
    
    # Celery worker performance settings
    CELERY_WORKER_PREFETCH_MULTIPLIER = 1
    CELERY_TASK_ACKS_LATE = True
    CELERY_WORKER_MAX_TASKS_PER_CHILD = 1000
    
    # Task retry settings
    CELERY_TASK_RETRY_KWARGS = {
        'max_retries': 3,
        'countdown': 60
    }
    
    # ====== NEW: OPENAI CONFIGURATION ======
    # OpenAI API settings
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'your_openai_api_key_here')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4_1-mini')
    OPENAI_MAX_TOKENS = int(os.getenv('OPENAI_MAX_TOKENS', 500))
    OPENAI_TEMPERATURE = float(os.getenv('OPENAI_TEMPERATURE', 0.7))
    
    # OpenAI task settings
    OPENAI_ENABLE_SUMMARIES = True
    OPENAI_SUMMARY_TYPES = ['welcome_message', 'daily_summary', 'session_summary']
    OPENAI_RETRY_ATTEMPTS = 3
    OPENAI_TIMEOUT = 30  # seconds
    
    # ====== NEW: WHATSAPP CONFIGURATION ======
    # WhatsApp API settings (placeholder - replace with actual service)
    WHATSAPP_API_URL = os.getenv('WHATSAPP_API_URL', 'https://api.whatsapp.com/send')
    WHATSAPP_API_TOKEN = os.getenv('WHATSAPP_API_TOKEN', 'your_whatsapp_token_here')
    WHATSAPP_PHONE_NUMBER_PREFIX = os.getenv('WHATSAPP_PHONE_PREFIX', '+1')
    
    # WhatsApp message settings
    WHATSAPP_ENABLE_NOTIFICATIONS = True
    WHATSAPP_MESSAGE_TYPES = ['welcome', 'session_end', 'daily_summary', 'test']
    WHATSAPP_RETRY_ATTEMPTS = 3
    WHATSAPP_TIMEOUT = 15  # seconds
    
    # Default phone numbers for testing (would be replaced with user database)
    WHATSAPP_DEFAULT_NUMBERS = {
        'admin': '+1234567890',
        'test_user': '+1234567891'
    }
    
    # ====== NEW: FACE ONBOARDING CONFIGURATION ======
    # Face onboarding settings
    FACE_ONBOARDING_ENABLE_WELCOME = True
    FACE_ONBOARDING_AUTO_NOTIFICATIONS = True
    FACE_ONBOARDING_FOLDER_PERMISSIONS = 0o755
    
    # Face onboarding workflow
    FACE_ONBOARDING_STEPS = [
        'create_face_folder',
        'initialize_user_profile',
        'setup_camera_permissions',
        'enable_exercise_tracking',
        'configure_notifications',
        'send_welcome_messages'
    ]
    
    # ====== NEW: NOTIFICATION CONFIGURATION ======
    # Notification triggers
    NOTIFICATION_TRIGGERS = {
        'face_onboarding': True,
        'session_start': False,  # Disabled by default
        'session_end': True,
        'daily_summary': True,
        'weekly_summary': False,  # Future feature
        'achievement_unlock': False  # Future feature
    }
    
    # Notification timing
    NOTIFICATION_DELAYS = {
        'welcome_message': 0,  # Immediate
        'session_end': 5,  # 5 seconds after session end
        'daily_summary': 300,  # 5 minutes after last activity
    }
    
    # ====== NEW: MONITORING AND LOGGING ======
    # Enhanced logging configuration
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_FILE_PATH = 'logs/exercise_tracker.log'
    
    # Component-specific logging
    LOG_COMPONENTS = {
        'redis': True,
        'celery': True,
        'openai': True,
        'whatsapp': True,
        'face_onboarding': True,
        'database': True,
        'exercise_tracking': True
    }
    
    # Performance monitoring
    PERFORMANCE_MONITORING = {
        'enable_metrics': True,
        'redis_monitoring': True,
        'celery_monitoring': True,
        'database_monitoring': True,
        'memory_monitoring': True
    }
    
    # ====== NEW: CACHE INVALIDATION SETTINGS ======
    # Cache invalidation triggers
    CACHE_INVALIDATION = {
        'on_face_recognition': True,
        'on_exercise_completion': True,
        'on_session_end': True,
        'on_daily_rollover': True
    }
    
    # Cache warming settings
    CACHE_WARMING = {
        'enable_on_startup': True,
        'preload_active_users': True,
        'preload_daily_metrics': True
    }
    
    # ====== NEW: PROMETHEUS MONITORING CONFIGURATION ======
    # Prometheus metrics settings
    PROMETHEUS_ENABLE_METRICS = True
    PROMETHEUS_PORT = int(os.getenv('PROMETHEUS_PORT', 8000))
    PROMETHEUS_HOST = os.getenv('PROMETHEUS_HOST', 'localhost')
    
    # Metrics collection intervals
    PROMETHEUS_COLLECTION_INTERVAL = 5  # seconds
    PROMETHEUS_SYSTEM_METRICS_INTERVAL = 10  # seconds
    PROMETHEUS_REDIS_METRICS_INTERVAL = 30  # seconds
    
    # Grafana integration
    GRAFANA_URL = os.getenv('GRAFANA_URL', 'http://localhost:3000')
    GRAFANA_API_KEY = os.getenv('GRAFANA_API_KEY', '')
    
    # Metrics retention
    PROMETHEUS_METRICS_RETENTION_DAYS = int(os.getenv('PROMETHEUS_RETENTION_DAYS', 15))
    # Feature toggles for new functionality
    FEATURE_FLAGS = {
        'redis_caching': True,
        'celery_workers': True,
        'openai_summaries': True,
        'whatsapp_notifications': True,
        'face_onboarding_automation': True,
        'realtime_metrics_caching': True,
        'session_analytics': True,
        'performance_monitoring': True
    }
    
    # Experimental features (disabled by default)
    EXPERIMENTAL_FEATURES = {
        'ai_coaching_suggestions': False,
        'social_features': False,
        'gamification': False,
        'voice_notifications': False,
        'video_summaries': False
    }
    
    # ====== METHODS ======
    @classmethod
    def create_directories(cls):
        """Create necessary directories with local structure"""
        directories = [
            cls.DATABASE_PATH,              # faces/
            cls.ENCRYPTED_CACHE_PATH,       # encrypted_cache/
            cls.FACE_RECOGNITION_TEMP_PATH, # temp_faces/
            cls.GALLERY_DIR,                # gallery/
            'logs',
            'cache',
            'celery_logs',
            'backup',
            'temp'
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            
        print(f"📁 Created/verified local directories:")
        print(f"   Face Images: {cls.DATABASE_PATH}")
        print(f"   Encrypted Cache: {cls.ENCRYPTED_CACHE_PATH}")
        print(f"   Temp Faces: {cls.FACE_RECOGNITION_TEMP_PATH}")
        print(f"   Gallery: {cls.GALLERY_DIR}")
        
        # Create Redis cache directory
        cache_dir = Path('cache/redis')
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Create Celery logs directory
        celery_logs_dir = Path('celery_logs')
        celery_logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Check face database contents
        cls._check_face_database()
        
        print("[CONFIG] ✅ All directories created/verified")
        
    @classmethod
    def _check_face_database(cls):
        """Check and report on face database contents"""
        faces_dir = Path(cls.DATABASE_PATH)
        
        if not faces_dir.exists():
            print("⚠️  Face database directory does not exist")
            return
            
        # Count people and images
        people_dirs = [d for d in faces_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        
        if not people_dirs:
            print("⚠️  No people found in face database")
            return
            
        total_images = 0
        print(f"👥 Found {len(people_dirs)} people in face database:")
        
        for person_dir in sorted(people_dirs):
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            images = [f for f in person_dir.iterdir() 
                     if f.is_file() and f.suffix.lower() in image_extensions]
            total_images += len(images)
            print(f"   - {person_dir.name}: {len(images)} images")
            
        print(f"📸 Total images: {total_images}")
    
    @classmethod
    def get_camera_ids(cls):
        """Get list of all camera IDs from VIDEO_PATHS"""
        return list(cls.VIDEO_PATHS.keys())

    @classmethod
    def get_camera_count(cls):  
        """Get total number of cameras configured"""
        return len(cls.VIDEO_PATHS)

    @classmethod
    def get_cam_ids(cls):
        """Get all camera IDs """
        return [cam_id for cam_id in cls.VIDEO_PATHS.keys()]

    @classmethod
    def is_cam1_configured(cls):
        """Check if cam1 is configured"""
        return "cam1" in cls.VIDEO_PATHS

    @classmethod
    def print_config(cls):
        """Print enhanced configuration summary"""
        print("\n" + "=" * 80)
        print("🏋️ ENHANCED EXERCISE TRACKER CONFIGURATION WITH REDIS & CELERY 🎯")
        print("=" * 80)
        
        # Core settings
        print(f"📹 Cameras: {len(cls.VIDEO_PATHS)} configured")
        print(f"🎯 Target FPS: {cls.TARGET_FPS}")
        print(f"📊 Output FPS: {cls.OUTPUT_FPS}")
        print(f"🔍 MMDet Config: {Path(cls.DET_CONFIG).name}")
        print(f"🧠 ReID Model: {Path(cls.REID_MODEL_PATH).name}")
        print(f"🏃 Pose Config: {Path(cls.POSE_CONFIG).name}")
        print(f"💻 Device: {cls.DEVICE}")
        
        # Local directory structure
        print(f"\n📁 LOCAL DIRECTORY STRUCTURE:")
        print(f"   Project Root: {cls.PROJECT_ROOT}")
        print(f"   Face Images: {cls.DATABASE_PATH}")
        print(f"   Encrypted Cache: {cls.ENCRYPTED_CACHE_PATH}")
        print(f"   Gallery: {cls.GALLERY_DIR}")
        print(f"   Temp Faces: {cls.FACE_RECOGNITION_TEMP_PATH}")
        
        # Database settings
        print(f"\n💾 Database:")
        print(f"  PostgreSQL: {'Enabled' if cls.DB_ENABLE_UPDATES else 'Disabled'}")
        print(f"  Host: {cls.DATABASE_CONFIG['host']}:{cls.DATABASE_CONFIG['port']}")
        print(f"  Database: {cls.DATABASE_CONFIG['database']}")
        print(f"  Update Interval: {cls.DB_UPDATE_INTERVAL}s")
        
        # NEW: Redis settings
        print(f"\n🔴 Redis Caching:")
        print(f"  Status: {'Enabled' if cls.REDIS_ENABLE_CACHING else 'Disabled'}")
        print(f"  Host: {cls.REDIS_HOST}:{cls.REDIS_PORT}")
        print(f"  Database: {cls.REDIS_DB}")
        print(f"  Daily Metrics TTL: {cls.REDIS_DAILY_METRICS_TTL // 3600}h")
        
        # NEW: Celery settings
        print(f"\n🐝 Celery Workers:")
        print(f"  Broker: {cls.CELERY_BROKER_URL}")
        print(f"  Backend: {cls.CELERY_RESULT_BACKEND}")
        print(f"  Queues: {len(cls.CELERY_TASK_ROUTES)}")
        
        # NEW: OpenAI settings
        print(f"\n🤖 OpenAI Integration:")
        print(f"  Status: {'Enabled' if cls.OPENAI_ENABLE_SUMMARIES else 'Disabled'}")
        print(f"  Model: {cls.OPENAI_MODEL}")
        print(f"  Max Tokens: {cls.OPENAI_MAX_TOKENS}")
        print(f"  Summary Types: {', '.join(cls.OPENAI_SUMMARY_TYPES)}")
        
        # NEW: WhatsApp settings
        print(f"\n📱 WhatsApp Notifications:")
        print(f"  Status: {'Enabled' if cls.WHATSAPP_ENABLE_NOTIFICATIONS else 'Disabled'}")
        print(f"  Message Types: {', '.join(cls.WHATSAPP_MESSAGE_TYPES)}")
        print(f"  Retry Attempts: {cls.WHATSAPP_RETRY_ATTEMPTS}")
        
        # Exercise tracking configuration
        print(f"\n🏋️ COMPREHENSIVE EXERCISE TRACKING:")
        print(f"   Arm exercises: {cls.MIN_CONTINUOUS_REPS} min continuous reps")
        print(f"   Leg exercises: {cls.LEG_MIN_CONTINUOUS_REPS} min continuous reps")
        print(f"   Pushup exercises: {cls.PUSHUP_MIN_CONTINUOUS_REPS} min continuous reps")
        print(f"   Supported exercise types: {len(cls.MUSCLE_GROUP_MAPPING)} total exercises")
        
        # Count exercises by category
        arm_count = len([k for k in cls.MUSCLE_GROUP_MAPPING.keys() if any(muscle in cls.MUSCLE_GROUP_MAPPING[k] for muscle in ['biceps', 'triceps', 'shoulders', 'chest', 'back'])])
        leg_count = len([k for k in cls.MUSCLE_GROUP_MAPPING.keys() if any(muscle in cls.MUSCLE_GROUP_MAPPING[k] for muscle in ['quadriceps', 'hamstrings', 'glutes', 'calves', 'hip_flexors', 'adductors'])])
        pushup_count = len([k for k in cls.MUSCLE_GROUP_MAPPING.keys() if 'pushup' in k])
        
        print(f"     - Arm exercises: {arm_count}")
        print(f"     - Leg exercises: {leg_count}")  
        print(f"     - Pushup exercises: {pushup_count}")
        
        # NEW: Prometheus settings
        print(f"\n📊 Prometheus Monitoring:")
        print(f"  Status: {'Enabled' if cls.PROMETHEUS_ENABLE_METRICS else 'Disabled'}")
        print(f"  Metrics Port: {cls.PROMETHEUS_PORT}")
        print(f"  Grafana URL: {cls.GRAFANA_URL}")
        print(f"  Collection Interval: {cls.PROMETHEUS_COLLECTION_INTERVAL}s")
        print(f"\n🚀 Feature Flags:")
        enabled_features = [k for k, v in cls.FEATURE_FLAGS.items() if v]
        print(f"  Enabled: {', '.join(enabled_features)}")
        
        experimental_enabled = [k for k, v in cls.EXPERIMENTAL_FEATURES.items() if v]
        if experimental_enabled:
            print(f"  Experimental: {', '.join(experimental_enabled)}")
        
        print("=" * 80)
    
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
    def validate_redis_config(cls):
        """Validate Redis configuration for Docker setup"""
        try:
            import redis
            
            print(f"[CONFIG] Testing Redis connection to Docker container...")
            print(f"[CONFIG] Host: {cls.REDIS_HOST}:{cls.REDIS_PORT}")
            
            client = redis.Redis(
                host=cls.REDIS_HOST,
                port=cls.REDIS_PORT,
                db=cls.REDIS_DB,
                password=cls.REDIS_PASSWORD,
                socket_timeout=cls.REDIS_CONNECTION_TIMEOUT,
                socket_connect_timeout=5,
                retry_on_timeout=True
            )
            
            # Test connection with retry
            for attempt in range(cls.REDIS_RETRY_ATTEMPTS):
                try:
                    result = client.ping()
                    if result:
                        print(f"[CONFIG] ✅ Redis Docker container connected successfully")
                        return True
                except Exception as e:
                    if attempt < cls.REDIS_RETRY_ATTEMPTS - 1:
                        print(f"[CONFIG] ⚠️ Redis connection attempt {attempt + 1} failed, retrying...")
                        time.sleep(cls.REDIS_RETRY_DELAY)
                    else:
                        print(f"[CONFIG] ❌ Redis Docker connection failed after {cls.REDIS_RETRY_ATTEMPTS} attempts: {e}")
                        print(f"[CONFIG] 🐳 Make sure Redis Docker container is running:")
                        print(f"[CONFIG]    docker run -d -p {cls.REDIS_PORT}:6379 --name {cls.REDIS_DOCKER_CONTAINER_NAME} {cls.REDIS_DOCKER_IMAGE}")
                        return False
            
            return False
            
        except ImportError:
            print(f"[CONFIG] ❌ Redis package not installed. Install with: pip install redis")
            return False
        except Exception as e:
            print(f"[CONFIG] ❌ Redis Docker validation failed: {e}")
            return False
    
    @classmethod
    def start_redis_docker_container(cls):
        """Helper method to start Redis Docker container if not running"""
        try:
            import subprocess
            
            print(f"[CONFIG] 🐳 Starting Redis Docker container...")
            
            # Check if container exists
            check_cmd = f"docker ps -a --filter name={cls.REDIS_DOCKER_CONTAINER_NAME} --format '{{{{.Names}}}}'"
            result = subprocess.run(check_cmd, shell=True, capture_output=True, text=True)
            
            if cls.REDIS_DOCKER_CONTAINER_NAME in result.stdout:
                print(f"[CONFIG] Container {cls.REDIS_DOCKER_CONTAINER_NAME} exists, starting...")
                start_cmd = f"docker start {cls.REDIS_DOCKER_CONTAINER_NAME}"
                subprocess.run(start_cmd, shell=True, check=True)
            else:
                print(f"[CONFIG] Creating new Redis container...")
                create_cmd = f"docker run -d -p {cls.REDIS_DOCKER_PORT_MAPPING} --name {cls.REDIS_DOCKER_CONTAINER_NAME} {cls.REDIS_DOCKER_IMAGE}"
                subprocess.run(create_cmd, shell=True, check=True)
            
            print(f"[CONFIG] ✅ Redis Docker container started successfully")
            print(f"[CONFIG] 🔗 Redis available at: {cls.REDIS_HOST}:{cls.REDIS_PORT}")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"[CONFIG] ❌ Failed to start Redis Docker container: {e}")
            print(f"[CONFIG] 💡 Try running manually:")
            print(f"[CONFIG]    docker run -d -p {cls.REDIS_DOCKER_PORT_MAPPING} --name {cls.REDIS_DOCKER_CONTAINER_NAME} {cls.REDIS_DOCKER_IMAGE}")
            return False
        except Exception as e:
            print(f"[CONFIG] ❌ Error starting Redis Docker container: {e}")
            return False
    
    @classmethod
    def validate_celery_config(cls):
        """Validate Celery configuration"""
        try:
            from celery import Celery
            app = Celery('test', broker=cls.CELERY_BROKER_URL)
            # Test broker connection
            with app.connection() as conn:
                conn.ensure_connection(max_retries=3)
            return True
        except Exception as e:
            print(f"[CONFIG] ❌ Celery validation failed: {e}")
            return False
    
    @classmethod
    def validate_face_database_config(cls):
        """Validate face database configuration"""
        faces_dir = Path(cls.DATABASE_PATH)
        
        if not faces_dir.exists():
            print(f"❌ Face database directory does not exist: {faces_dir}")
            print(f"   Run the setup script to create it")
            return False
        
        # Check for face subdirectories
        face_persons = [d for d in faces_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        
        if not face_persons:
            print(f"⚠️  No person directories found in: {faces_dir}")
            print("   This is okay - you can add faces later")
            return True
        
        # Check for images in person directories
        total_images = 0
        for person_dir in face_persons:
            images = [f for f in person_dir.iterdir() 
                     if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}]
            total_images += len(images)
        
        if total_images == 0:
            print(f"⚠️  No face images found in person directories")
            print("   Add face images to person subdirectories to enable face recognition")
        else:
            print(f"✅ Face database validated: {len(face_persons)} people, {total_images} total images")
        
        return True
    
    @classmethod
    def get_database_url(cls):
        """Get database URL for SQLAlchemy if needed"""
        config = cls.DATABASE_CONFIG
        return f"postgresql://{config['user']}:{config['password']}@{config['host']}:{config['port']}/{config['database']}"
    
    @classmethod
    def get_exercise_calories(cls, exercise_type, exercise_category="unknown"):
        """Get calories per rep for a specific exercise"""
        if exercise_category == "arm":
            return cls.ARM_CALORIES_PER_REP.get(exercise_type, 0.5)
        elif exercise_category == "leg":
            return cls.LEG_CALORIES_PER_REP.get(exercise_type, 0.3)
        elif exercise_category == "pushup":
            return cls.PUSHUP_CALORIES_PER_REP.get(exercise_type, 0.5)
        else:
            return 0.3  # Default
    
    @classmethod
    def get_muscle_group(cls, exercise_type):
        """Get muscle group for a specific exercise"""
        return cls.MUSCLE_GROUP_MAPPING.get(exercise_type, "unknown")
    
    @classmethod
    def get_exercise_difficulty(cls, exercise_type):
        """Get difficulty level for a specific exercise"""
        return cls.EXERCISE_DIFFICULTY.get(exercise_type, 2)  # Default to medium
    
    @classmethod
    def get_display_color(cls, exercise_category):
        """Get display color for an exercise category"""
        return cls.EXERCISE_DISPLAY_COLORS.get(exercise_category, (128, 128, 128))
    
    @classmethod
    def get_user_phone_number(cls, username: str) -> str:
        """Get phone number for user (placeholder - would query user database)"""
        return cls.WHATSAPP_DEFAULT_NUMBERS.get(username, cls.WHATSAPP_DEFAULT_NUMBERS['test_user'])
    
    @classmethod
    def is_feature_enabled(cls, feature_name: str) -> bool:
        """Check if a feature is enabled"""
        return cls.FEATURE_FLAGS.get(feature_name, False)
    
    @classmethod
    def is_experimental_feature_enabled(cls, feature_name: str) -> bool:
        """Check if an experimental feature is enabled"""
        return cls.EXPERIMENTAL_FEATURES.get(feature_name, False)
    
    @classmethod
    def get_notification_delay(cls, notification_type: str) -> int:
        """Get delay for notification type in seconds"""
        return cls.NOTIFICATION_DELAYS.get(notification_type, 0)
    
    @classmethod
    def should_trigger_notification(cls, trigger_type: str) -> bool:
        """Check if notification should be triggered for event type"""
        return cls.NOTIFICATION_TRIGGERS.get(trigger_type, False)
    
    @classmethod
    def get_cache_ttl(cls, cache_type: str) -> int:
        """Get TTL for cache type"""
        ttl_mapping = {
            'daily_metrics': cls.REDIS_DAILY_METRICS_TTL,
            'session_summary': cls.REDIS_SESSION_SUMMARY_TTL,
            'user_cache': cls.REDIS_USER_CACHE_TTL,
            'realtime': cls.REDIS_REALTIME_CACHE_TTL
        }
        return ttl_mapping.get(cache_type, cls.REDIS_USER_CACHE_TTL)
    
    @classmethod
    def validate_exercise_config(cls):
        """Validate exercise configuration"""
        print("\n[EXERCISE CONFIG VALIDATION]")
        
        # Check if all exercises have calorie mappings
        arm_exercises = [k for k in cls.MUSCLE_GROUP_MAPPING.keys() if any(muscle in cls.MUSCLE_GROUP_MAPPING[k] for muscle in ['biceps', 'triceps', 'shoulders', 'chest', 'back'])]
        leg_exercises = [k for k in cls.MUSCLE_GROUP_MAPPING.keys() if any(muscle in cls.MUSCLE_GROUP_MAPPING[k] for muscle in ['quadriceps', 'hamstrings', 'glutes', 'calves', 'hip_flexors', 'adductors'])]
        pushup_exercises = [k for k in cls.MUSCLE_GROUP_MAPPING.keys() if 'pushup' in k]
        
        missing_arm_calories = [ex for ex in arm_exercises if ex not in cls.ARM_CALORIES_PER_REP]
        missing_leg_calories = [ex for ex in leg_exercises if ex not in cls.LEG_CALORIES_PER_REP] 
        missing_pushup_calories = [ex for ex in pushup_exercises if ex not in cls.PUSHUP_CALORIES_PER_REP]
        
        if missing_arm_calories:
            print(f"⚠️ Missing arm exercise calorie mappings: {missing_arm_calories}")
        if missing_leg_calories:
            print(f"⚠️ Missing leg exercise calorie mappings: {missing_leg_calories}")
        if missing_pushup_calories:
            print(f"⚠️ Missing pushup exercise calorie mappings: {missing_pushup_calories}")
        
        # Check if all exercises have difficulty mappings
        missing_difficulties = [ex for ex in cls.MUSCLE_GROUP_MAPPING.keys() if ex not in cls.EXERCISE_DIFFICULTY]
        if missing_difficulties:
            print(f"⚠️ Missing exercise difficulty mappings: {missing_difficulties}")
        
        if not any([missing_arm_calories, missing_leg_calories, missing_pushup_calories, missing_difficulties]):
            print("✅ All exercise configurations are valid")
            
        return len(missing_arm_calories) + len(missing_leg_calories) + len(missing_pushup_calories) + len(missing_difficulties) == 0
    
    @classmethod
    def print_exercise_summary(cls):
        """Print summary of all supported exercises"""
        print("\n" + "="*60)
        print("           ENHANCED EXERCISE SUPPORT SUMMARY")
        print("="*60)
        
        # Group exercises by category
        arm_exercises = {}
        leg_exercises = {}
        pushup_exercises = {}
        
        for exercise, muscle in cls.MUSCLE_GROUP_MAPPING.items():
            calories = 0
            difficulty = cls.get_exercise_difficulty(exercise)
            
            if any(m in muscle for m in ['biceps', 'triceps', 'shoulders', 'chest', 'back']):
                calories = cls.ARM_CALORIES_PER_REP.get(exercise, 0.5)
                arm_exercises[exercise] = {"muscle": muscle, "calories": calories, "difficulty": difficulty}
            elif any(m in muscle for m in ['quadriceps', 'hamstrings', 'glutes', 'calves', 'hip_flexors', 'adductors']):
                calories = cls.LEG_CALORIES_PER_REP.get(exercise, 0.3)
                leg_exercises[exercise] = {"muscle": muscle, "calories": calories, "difficulty": difficulty}
            elif 'pushup' in exercise:
                calories = cls.PUSHUP_CALORIES_PER_REP.get(exercise, 0.5)
                pushup_exercises[exercise] = {"muscle": muscle, "calories": calories, "difficulty": difficulty}
        
        # Print arm exercises
        print(f"\n💪 ARM EXERCISES ({len(arm_exercises)} types):")
        for exercise, data in sorted(arm_exercises.items()):
            stars = "⭐" * data["difficulty"]
            print(f"  {exercise.replace('_', ' ').title()}: {data['muscle'].title()} | {data['calories']} cal/rep | {stars}")
        
        # Print leg exercises  
        print(f"\n🦵 LEG EXERCISES ({len(leg_exercises)} types):")
        for exercise, data in sorted(leg_exercises.items()):
            stars = "⭐" * data["difficulty"]
            print(f"  {exercise.replace('_', ' ').title()}: {data['muscle'].title()} | {data['calories']} cal/rep | {stars}")
        
        # Print pushup exercises
        print(f"\n👐 PUSHUP EXERCISES ({len(pushup_exercises)} types):")
        for exercise, data in sorted(pushup_exercises.items()):
            stars = "⭐" * data["difficulty"]
            print(f"  {exercise.replace('_', ' ').title()}: {data['muscle'].title()} | {data['calories']} cal/rep | {stars}")
        
        print(f"\n📊 TOTAL: {len(cls.MUSCLE_GROUP_MAPPING)} exercises across {len(set(cls.MUSCLE_GROUP_MAPPING.values()))} muscle groups")
        print("⭐ = Easy, ⭐⭐ = Medium, ⭐⭐⭐ = Hard")
        print("="*60)


# Environment-specific configurations
class DevelopmentConfig(Config):
    """Development environment configuration"""
    DB_ENABLE_UPDATES = True
    REDIS_ENABLE_CACHING = True
    OPENAI_ENABLE_SUMMARIES = True  # Use simulation in development
    WHATSAPP_ENABLE_NOTIFICATIONS = True  # Use simulation in development
    LOG_LEVEL = 'DEBUG'
    
    # Override with development-specific settings
    CELERY_TASK_ALWAYS_EAGER = True  # Execute tasks synchronously in development
    REDIS_DB = 0  # Use different Redis DB for development
    
    # CRITICAL FIX 1: Explicitly define Celery URLs in child classes
    CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/1')
    CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/2')
    
    # CRITICAL FIX 2: Updated task routes for enhanced_celery_workers + backward compatibility
    CELERY_TASK_ROUTES = {
        # New enhanced_celery_workers task names
        'enhanced_celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'enhanced_celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'enhanced_celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
        'enhanced_celery_workers.get_worker_status': {'queue': 'celery'},
        'enhanced_celery_workers.cleanup_completed_tasks': {'queue': 'celery'},
        'enhanced_celery_workers.test_whatsapp_integration': {'queue': 'whatsapp_queue'},
        # Old celery_workers task names for backward compatibility
        'celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
    }


class ProductionConfig(Config):
    """Production environment configuration"""
    DB_ENABLE_UPDATES = True
    REDIS_ENABLE_CACHING = True
    OPENAI_ENABLE_SUMMARIES = True
    WHATSAPP_ENABLE_NOTIFICATIONS = True
    LOG_LEVEL = 'INFO'
    
    # Production-specific settings
    CELERY_WORKER_PREFETCH_MULTIPLIER = 4
    CELERY_WORKER_MAX_TASKS_PER_CHILD = 500
    REDIS_DAILY_METRICS_TTL = 30 * 24 * 60 * 60  # 30 days in production
    
    # CRITICAL FIX 1: Explicitly define Celery URLs
    CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/1')
    CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/2')
    
    # CRITICAL FIX 2: Updated task routes
    CELERY_TASK_ROUTES = {
        'enhanced_celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'enhanced_celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'enhanced_celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
        'enhanced_celery_workers.get_worker_status': {'queue': 'celery'},
        'enhanced_celery_workers.cleanup_completed_tasks': {'queue': 'celery'},
        'enhanced_celery_workers.test_whatsapp_integration': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
    }


class TestingConfig(Config):
    """Testing environment configuration"""
    DB_ENABLE_UPDATES = True
    REDIS_ENABLE_CACHING = True
    OPENAI_ENABLE_SUMMARIES = True
    WHATSAPP_ENABLE_NOTIFICATIONS = True
    LOG_LEVEL = 'WARNING'
    
    # Testing-specific settings
    CELERY_TASK_ALWAYS_EAGER = True
    REDIS_DB = 0  # Use different Redis DB for testing
    
    # CRITICAL FIX 1: Explicitly define Celery URLs for testing
    CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL_TEST', 'redis://localhost:6379/3')
    CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND_TEST', 'redis://localhost:6379/4')
    
    # CRITICAL FIX 2: Updated task routes
    CELERY_TASK_ROUTES = {
        'enhanced_celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'enhanced_celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'enhanced_celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
        'enhanced_celery_workers.get_worker_status': {'queue': 'celery'},
        'enhanced_celery_workers.cleanup_completed_tasks': {'queue': 'celery'},
        'enhanced_celery_workers.test_whatsapp_integration': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
    }


# Also update the base Config class CELERY_TASK_ROUTES section:
# Replace the existing CELERY_TASK_ROUTES in the base Config class with:

    # Celery queue configuration - UPDATED for enhanced_celery_workers.py
    CELERY_TASK_ROUTES = {
        # Enhanced workers (new)
        'enhanced_celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'enhanced_celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'enhanced_celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
        'enhanced_celery_workers.get_worker_status': {'queue': 'celery'},
        'enhanced_celery_workers.cleanup_completed_tasks': {'queue': 'celery'},
        'enhanced_celery_workers.test_whatsapp_integration': {'queue': 'whatsapp_queue'},
        # Original workers (backward compatibility)
        'celery_workers.trigger_openai_summary': {'queue': 'openai_queue'},
        'celery_workers.trigger_whatsapp_notification': {'queue': 'whatsapp_queue'},
        'celery_workers.trigger_face_onboarding_welcome': {'queue': 'face_onboarding_queue'},
    }
# Configuration factory
def get_config(environment: str = 'development'):
    """Get configuration based on environment"""
    config_mapping = {
        'development': DevelopmentConfig,
        'production': ProductionConfig,
        'testing': TestingConfig
    }
    
    return config_mapping.get(environment, DevelopmentConfig)
# Add these methods at the end of the Config class:

# Load configuration based on environment variable
ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
Config = get_config(ENVIRONMENT)

if __name__ == "__main__":
    # Print configuration when run directly
    Config.print_config()
    
    # Validate configurations
    print("\n🔍 CONFIGURATION VALIDATION:")
    print(f"Database: {'✅' if Config.validate_database_config() else '❌'}")
    print(f"Face Database: {'✅' if Config.validate_face_database_config() else '❌'}")
    print(f"Exercise Config: {'✅' if Config.validate_exercise_config() else '❌'}")
    print(f"Redis: {'✅' if Config.validate_redis_config() else '❌'}")
    print(f"Celery: {'✅' if Config.validate_celery_config() else '❌'}")
    
    # Print exercise summary
    Config.print_exercise_summary()