"""
Exercise Classifier with Movement-Based Locking and Robust RTSP Stream Handling
Features:
- Robust RTSP stream handling with automatic reconnection
- Movement-based exercise locking
- Rep counting with exercise-specific thresholds
- Real-time pose estimation and classification
"""

import cv2
import numpy as np
import pickle
import time
import queue
from threading import Thread, Lock
from collections import deque, Counter
from enum import Enum

import tensorflow as tf
from tensorflow.keras.models import load_model
from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

from model_manager import ModelManager

# =============================================================================
# CONFIGURATION
# =============================================================================
CONF_THRESH = 0.5
MODEL_PATH = "exercise_classifier_final2.keras"
LABEL_ENCODER_PATH = "label_encoder2.pkl"

# =============================================================================
# EXERCISE STATES
# =============================================================================
class ExerciseState(Enum):
    """Possible states for the exercise classifier"""
    IDLE = "idle"
    DETECTING = "detecting"
    LOCKED = "locked"
    COOLDOWN = "cooldown"

# =============================================================================
# RTSP STREAM HANDLER
# =============================================================================
class RTSPStreamHandler:
    """Robust RTSP stream handler with buffering and error recovery"""
    
    def __init__(self, rtsp_url, buffer_size=1, reconnect_delay=2.0):
        """
        Initialize RTSP stream handler
        
        Args:
            rtsp_url: RTSP stream URL
            buffer_size: Size of frame buffer (1 for lowest latency)
            reconnect_delay: Delay between reconnection attempts
        """
        self.rtsp_url = rtsp_url
        self.buffer_size = buffer_size
        self.reconnect_delay = reconnect_delay
        
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.running = False
        self.thread = None
        self.lock = Lock()
        
        self.last_frame = None
        self.frame_count = 0
        self.error_count = 0
        self.last_successful_read = time.time()
        
    def _create_capture(self):
        """Create VideoCapture with optimal RTSP settings"""
        import os
        # Set FFMPEG environment variables for better RTSP handling
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;512000|"
            "max_delay;500000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer"
        )
        
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            return None
        
        # Critical RTSP optimizations
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        
        return cap
    
    def _reader_thread(self):
        """Background thread for continuous frame reading"""
        consecutive_failures = 0
        max_failures = 30
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[RTSP] Reconnecting...")
                self.cap = self._create_capture()
                
                if self.cap is None:
                    time.sleep(self.reconnect_delay)
                    continue
                    
                print("[RTSP] Reconnected")
                consecutive_failures = 0
            
            ret, frame = self.cap.read()
            
            if ret:
                consecutive_failures = 0
                self.last_successful_read = time.time()
                self.frame_count += 1
                
                with self.lock:
                    self.last_frame = frame.copy()
                
                # Drop old frames if buffer is full
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass
                    
            else:
                consecutive_failures += 1
                self.error_count += 1
                
                time_since_success = time.time() - self.last_successful_read
                
                if consecutive_failures >= max_failures or time_since_success > 5.0:
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    time.sleep(0.1)
                else:
                    time.sleep(0.01)
    
    def start(self):
        """Start the stream reader thread"""
        if self.running:
            return
        
        self.cap = self._create_capture()
        if self.cap is None:
            raise RuntimeError("Failed to connect to RTSP stream")
        
        self.running = True
        self.thread = Thread(target=self._reader_thread, daemon=True)
        self.thread.start()
        
        # Wait for first frame
        timeout = 5.0
        start = time.time()
        while self.last_frame is None and (time.time() - start) < timeout:
            time.sleep(0.1)
        
        if self.last_frame is None:
            self.stop()
            raise RuntimeError("No frames received within timeout")
        
        return True
    
    def read(self, timeout=1.0):
        """Read the latest frame"""
        if not self.running:
            return False, None
        
        try:
            frame = self.frame_queue.get(timeout=timeout)
            return True, frame
        except queue.Empty:
            with self.lock:
                if self.last_frame is not None:
                    return True, self.last_frame.copy()
            return False, None
    
    def stop(self):
        """Stop the stream reader"""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def get_stats(self):
        """Get stream statistics"""
        return {
            'frames': self.frame_count,
            'errors': self.error_count,
            'error_rate': self.error_count / max(self.frame_count, 1),
            'is_alive': self.running and (time.time() - self.last_successful_read) < 2.0
        }

# =============================================================================
# MOVEMENT DETECTOR
# =============================================================================
class MovementDetector:
    """Detect if person is actively moving or resting"""
    
    def __init__(self, movement_threshold=15, stability_frames=10):
        """
        Initialize movement detector
        
        Args:
            movement_threshold: Minimum angle range to consider as movement
            stability_frames: Number of frames to analyze for stability
        """
        self.movement_threshold = movement_threshold
        self.stability_frames = stability_frames
        self.angle_history = deque(maxlen=stability_frames)
        
    def is_moving(self, left_elbow, right_elbow):
        """Check if significant movement is happening"""
        avg_angle = (left_elbow + right_elbow) / 2
        self.angle_history.append(avg_angle)
        
        if len(self.angle_history) < self.stability_frames:
            return True  # Assume moving if not enough data
        
        angles = list(self.angle_history)
        angle_range = max(angles) - min(angles)
        
        return angle_range > self.movement_threshold
    
    def reset(self):
        """Reset movement history"""
        self.angle_history.clear()

# =============================================================================
# REP COUNTER
# =============================================================================
class RepCounter:
    """Enhanced rep counter with exercise-specific thresholds"""
    
    def __init__(self):
        self.reset()
        
        # Exercise-specific angle thresholds
        self.exercise_thresholds = {
            'biceps': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'triceps': {'min_angle': 30, 'max_angle': 170, 'range_threshold': 70},
            'shoulder': {'min_angle': 30, 'max_angle': 180, 'range_threshold': 80},
            'lat pulldown': {'min_angle': 40, 'max_angle': 180, 'range_threshold': 70},
            'chest': {'min_angle': 40, 'max_angle': 160, 'range_threshold': 60},
            'facepulls': {'min_angle': 60, 'max_angle': 160, 'range_threshold': 50},
            'rowing': {'min_angle': 50, 'max_angle': 160, 'range_threshold': 60},
        }
        
    def reset(self):
        """Reset rep counter"""
        self.rep_count = 0
        self.current_phase = "extended"
        self.angle_history = deque(maxlen=10)
        
    def calculate_elbow_angles(self, keypoints):
        """
        Calculate left and right elbow angles
        
        Args:
            keypoints: Array of keypoints (17, 3)
            
        Returns:
            Tuple of (left_angle, right_angle)
        """
        try:
            kps = keypoints.reshape(17, 3)
            
            def calculate_angle(p1, p2, p3):
                """Calculate angle between three points"""
                if not all(kps[i, 2] > 0.3 for i in [p1, p2, p3]):
                    return 150.0
                v1 = np.array(kps[p1][:2]) - np.array(kps[p2][:2])
                v2 = np.array(kps[p3][:2]) - np.array(kps[p2][:2])
                dot = np.dot(v1, v2)
                norms = np.linalg.norm(v1) * np.linalg.norm(v2)
                if norms == 0:
                    return 150.0
                cos_angle = np.clip(dot / norms, -1.0, 1.0)
                return np.degrees(np.arccos(cos_angle))
            
            # Left elbow: shoulder(5) -> elbow(7) -> wrist(9)
            left_angle = calculate_angle(5, 7, 9)
            # Right elbow: shoulder(6) -> elbow(8) -> wrist(10)
            right_angle = calculate_angle(6, 8, 10)
            
            return left_angle, right_angle
            
        except:
            return 150.0, 150.0
    
    def update(self, exercise, keypoints):
        """
        Update rep count
        
        Args:
            exercise: Current exercise name
            keypoints: Array of keypoints
            
        Returns:
            Tuple of (rep_count, phase, rep_completed)
        """
        if exercise not in self.exercise_thresholds:
            return self.rep_count, self.current_phase, False
        
        left_angle, right_angle = self.calculate_elbow_angles(keypoints)
        avg_angle = (left_angle + right_angle) / 2
        self.angle_history.append(avg_angle)
        
        if len(self.angle_history) < 5:
            return self.rep_count, self.current_phase, False
        
        thresholds = self.exercise_thresholds[exercise]
        rep_completed = False
        
        recent_angles = list(self.angle_history)[-5:]
        current_min = min(recent_angles)
        current_max = max(recent_angles)
        angle_range = current_max - current_min
        
        # Detect contraction phase
        if avg_angle < thresholds['min_angle'] + 20 and self.current_phase == "extended":
            self.current_phase = "contracted"
            
        # Detect extension phase - complete rep
        elif avg_angle > thresholds['max_angle'] - 20 and self.current_phase == "contracted":
            if angle_range >= thresholds['range_threshold']:
                self.rep_count += 1
                self.current_phase = "extended"
                rep_completed = True
                print(f"Rep {self.rep_count} - Range: {angle_range:.1f}°")
            else:
                self.current_phase = "extended"
        
        return self.rep_count, self.current_phase, rep_completed

# =============================================================================
# PREDICTION SMOOTHER
# =============================================================================
class PredictionSmoother:
    """Smooth predictions over time using moving average"""
    
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.predictions = []
        
    def update(self, pred_probs):
        """Update with new prediction and return smoothed result"""
        self.predictions.append(pred_probs)
        if len(self.predictions) > self.window_size:
            self.predictions.pop(0)
        return np.mean(self.predictions, axis=0)
    
    def reset(self):
        """Reset prediction history"""
        self.predictions = []

# =============================================================================
# EXERCISE CLASSIFIER WITH LOCKING
# =============================================================================
class ExerciseClassifierWithLocking:
    """Exercise classifier that locks during movement and only changes during rest"""
    
    def __init__(self, model, label_encoder, 
                 lock_frames=30, 
                 confidence_threshold=0.7,
                 cooldown_duration=2.0):
        """
        Initialize exercise classifier
        
        Args:
            model: TensorFlow model for exercise classification
            label_encoder: Label encoder for exercise classes
            lock_frames: Frames needed for consistent detection before locking
            confidence_threshold: Minimum confidence for detection
            cooldown_duration: Seconds to rest before allowing exercise change
        """
        self.model = model
        self.label_encoder = label_encoder
        self.lock_frames = lock_frames
        self.confidence_threshold = confidence_threshold
        self.cooldown_duration = cooldown_duration
        
        # State
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.locked_confidence = 0.0
        self.detection_buffer = deque(maxlen=lock_frames)
        
        # Movement and cooldown
        self.movement_detector = MovementDetector(movement_threshold=15, stability_frames=10)
        self.cooldown_start_time = None
        
        # Rep counter
        self.rep_counter = RepCounter()
        
        # Smoothing
        self.prediction_smoother = PredictionSmoother(window_size=5)
        
    def update(self, keypoints, frame):
        """
        Update classifier - only allows exercise change during rest periods
        
        Args:
            keypoints: Detected keypoints
            frame: Current video frame
            
        Returns:
            Tuple of (exercise, confidence, rep_count, phase, state, cooldown_remaining)
        """
        if keypoints is None:
            return "No Person", 0.0, 0, "extended", self.state, 0.0
        
        # Calculate elbow angles for movement detection
        left_angle, right_angle = self.rep_counter.calculate_elbow_angles(keypoints)
        is_moving = self.movement_detector.is_moving(left_angle, right_angle)
        
        # Preprocess and predict
        X_input = preprocess_keypoints(keypoints, frame, CONF_THRESH)
        pred_probs = self.model.predict(X_input, verbose=0)[0]
        pred_probs = self.prediction_smoother.update(pred_probs)
        
        pred_class_idx = np.argmax(pred_probs)
        pred_exercise = self.label_encoder.inverse_transform([pred_class_idx])[0]
        confidence = pred_probs[pred_class_idx]
        
        cooldown_remaining = 0.0
        
        # State machine
        if self.state == ExerciseState.IDLE:
            if confidence > self.confidence_threshold and pred_exercise != "idle":
                self.state = ExerciseState.DETECTING
                self.detection_buffer.clear()
                print(f"Detecting: {pred_exercise}")
                
        elif self.state == ExerciseState.DETECTING:
            if confidence > self.confidence_threshold:
                self.detection_buffer.append(pred_exercise)
            
            # Lock if consistent
            if len(self.detection_buffer) >= self.lock_frames:
                most_common = Counter(self.detection_buffer).most_common(1)[0]
                if most_common[1] >= self.lock_frames * 0.8:
                    self.locked_exercise = most_common[0]
                    self.locked_confidence = confidence
                    self.state = ExerciseState.LOCKED
                    self.rep_counter.reset()
                    self.movement_detector.reset()
                    print(f"LOCKED: {self.locked_exercise}")
                    
        elif self.state == ExerciseState.LOCKED:
            # Count reps for locked exercise
            rep_count, phase, rep_completed = self.rep_counter.update(
                self.locked_exercise, keypoints
            )
            
            # CRITICAL: Only allow exercise change when NOT moving
            if not is_moving:
                # Person is resting - start cooldown
                if self.cooldown_start_time is None:
                    self.cooldown_start_time = time.time()
                    print("Rest detected - Cooldown started")
                
                elapsed = time.time() - self.cooldown_start_time
                cooldown_remaining = max(0, self.cooldown_duration - elapsed)
                
                # Cooldown complete - can change exercise
                if elapsed >= self.cooldown_duration:
                    self.state = ExerciseState.COOLDOWN
                    print(f"Cooldown complete - Can change exercise")
            else:
                # Person is moving - stay locked, reset cooldown
                self.cooldown_start_time = None
                cooldown_remaining = self.cooldown_duration
            
            return (self.locked_exercise, self.locked_confidence, 
                   self.rep_counter.rep_count, self.rep_counter.current_phase, 
                   self.state, cooldown_remaining)
            
        elif self.state == ExerciseState.COOLDOWN:
            # In cooldown - can detect new exercise
            if confidence > self.confidence_threshold and pred_exercise != self.locked_exercise:
                print(f"Session ended: {self.locked_exercise} - Total reps: {self.rep_counter.rep_count}")
                self.state = ExerciseState.DETECTING
                self.locked_exercise = None
                self.cooldown_start_time = None
                self.detection_buffer.clear()
                self.detection_buffer.append(pred_exercise)
            elif not is_moving:
                # Still resting in same exercise - just wait
                pass
            else:
                # Started moving again with same exercise
                self.state = ExerciseState.LOCKED
                self.cooldown_start_time = None
                print(f"Resumed: {self.locked_exercise}")
        
        # Return current state
        rep_count = self.rep_counter.rep_count
        phase = self.rep_counter.current_phase
        exercise = self.locked_exercise if self.locked_exercise else pred_exercise
        conf = self.locked_confidence if self.locked_exercise else confidence
        
        return exercise, conf, rep_count, phase, self.state, cooldown_remaining
    
    def reset(self):
        """Manual reset"""
        print(f"Manual reset - Total reps: {self.rep_counter.rep_count}")
        self.state = ExerciseState.IDLE
        self.locked_exercise = None
        self.locked_confidence = 0.0
        self.detection_buffer.clear()
        self.cooldown_start_time = None
        self.rep_counter.reset()
        self.movement_detector.reset()
        self.prediction_smoother.reset()

# =============================================================================
# LOAD MODELS
# =============================================================================
print("Loading models...")
exercise_model = load_model(MODEL_PATH)
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print(f"Classes: {label_encoder.classes_}")

model_manager = ModelManager()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def preprocess_keypoints(keypoints, frame, conf_thresh=0.5):
    """
    Preprocess keypoints for model input
    
    Args:
        keypoints: Raw keypoints array
        frame: Video frame for normalization
        conf_thresh: Confidence threshold for keypoint validity
        
    Returns:
        Preprocessed keypoints ready for model input
    """
    kps = np.array(keypoints).reshape(17, 3).astype(np.float32)
    
    # Zero out low confidence keypoints
    low_conf_mask = kps[:, 2] < conf_thresh
    kps[low_conf_mask] = 0.0
    
    # Normalize by frame dimensions
    h, w = frame.shape[:2]
    kps[:, 0] /= w
    kps[:, 1] /= h
    
    return kps.reshape(1, -1)

def get_keypoints_from_frame(frame, model_manager):
    """
    Extract keypoints from frame using detection and pose estimation
    
    Args:
        frame: Input video frame
        model_manager: ModelManager instance
        
    Returns:
        Keypoints array or None if detection failed
    """
    try:
        # Person detection
        init_default_scope('mmdet')
        det_result = inference_detector(model_manager.get_detection_model(), frame)
        pred = det_result.pred_instances
        
        bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
        scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
        labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
        
        # Filter for person class
        person_mask = (labels == 0) & (scores >= 0.3)
        if not np.any(person_mask):
            return None
        
        # Get best detection
        best_idx = np.argmax(scores[person_mask])
        best_bbox = bboxes[person_mask][best_idx]
        
        person_results = [[int(best_bbox[0]), int(best_bbox[1]),
                          int(best_bbox[2] - best_bbox[0]), 
                          int(best_bbox[3] - best_bbox[1])]]
        
        # Pose estimation
        init_default_scope('mmpose')
        pose_results = inference_topdown(
            model_manager.get_pose_model(), frame, person_results, bbox_format='xywh'
        )
        
        if not pose_results or not hasattr(pose_results[0].pred_instances, "keypoints"):
            return None
        
        keypoints_raw = pose_results[0].pred_instances.keypoints[0]
        keypoints = keypoints_raw.cpu().numpy() if hasattr(keypoints_raw, 'cpu') else keypoints_raw
        
        # Add confidence if missing
        if keypoints.shape[1] == 2:
            conf = np.ones((keypoints.shape[0], 1)) * 0.8
            keypoints = np.hstack([keypoints, conf])
        
        return keypoints
    except Exception as e:
        return None

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def draw_results(frame, exercise, confidence, rep_count, phase, state, cooldown, fps=0):
    """
    Draw exercise information on frame
    
    Args:
        frame: Video frame
        exercise: Detected exercise
        confidence: Detection confidence
        rep_count: Current rep count
        phase: Current exercise phase
        state: Current state
        cooldown: Remaining cooldown time
        fps: Current FPS
        
    Returns:
        Frame with drawn information
    """
    h, w = frame.shape[:2]
    
    # State colors
    state_colors = {
        ExerciseState.IDLE: (128, 128, 128),
        ExerciseState.DETECTING: (0, 255, 255),
        ExerciseState.LOCKED: (0, 255, 0),
        ExerciseState.COOLDOWN: (0, 165, 255)
    }
    
    color = state_colors.get(state, (255, 255, 255))
    
    # Background box
    cv2.rectangle(frame, (10, 10), (w-10, 200), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (w-10, 200), color, 3)
    
    # Exercise name
    cv2.putText(frame, f"Exercise: {exercise}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    # State text
    state_text = state.value.upper()
    if state == ExerciseState.LOCKED and cooldown < 7.0:
        state_text = f"LOCKED (Rest for {cooldown:.1f}s to change)"
    elif state == ExerciseState.COOLDOWN:
        state_text = "READY TO CHANGE"
        
    cv2.putText(frame, f"[{state_text}]", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Confidence
    cv2.putText(frame, f"Conf: {confidence:.2%}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Reps (only when locked or cooldown)
    if state in [ExerciseState.LOCKED, ExerciseState.COOLDOWN]:
        rep_color = (0, 255, 255) if phase == "contracted" else (255, 255, 255)
        cv2.putText(frame, f"Reps: {rep_count}", (20, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, rep_color, 2)
        
        cv2.putText(frame, phase.upper(), (20, 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, rep_color, 1)
    
    # FPS
    if fps > 0:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def draw_keypoints(frame, keypoints, conf_thresh=0.5):
    """
    Draw skeleton keypoints on frame
    
    Args:
        frame: Video frame
        keypoints: Detected keypoints
        conf_thresh: Confidence threshold for drawing
        
    Returns:
        Frame with drawn skeleton
    """
    if keypoints is None:
        return frame
    
    kps = keypoints.reshape(17, 3)
    
    # COCO keypoint connections
    connections = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # Head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
        (5, 11), (6, 12), (11, 12),  # Torso
        (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
    ]
    
    # Draw connections
    for start_idx, end_idx in connections:
        if kps[start_idx, 2] > conf_thresh and kps[end_idx, 2] > conf_thresh:
            start = (int(kps[start_idx, 0]), int(kps[start_idx, 1]))
            end = (int(kps[end_idx, 0]), int(kps[end_idx, 1]))
            cv2.line(frame, start, end, (0, 255, 0), 2)
    
    # Draw keypoints
    for i in range(17):
        if kps[i, 2] > conf_thresh:
            cv2.circle(frame, (int(kps[i, 0]), int(kps[i, 1])), 4, (0, 0, 255), -1)
    
    return frame

# =============================================================================
# MAIN INFERENCE LOOP
# =============================================================================
def run_live_inference(camera_id=0, show_skeleton=True):
    """Main inference loop with improved RTSP handling"""
    
    # RTSP Configuration
    username = "Saicharan12"
    password = "Saicharan%40123"
    ip = "192.168.0.131"
    rtsp_url = f"rtsp://{username}:{password}@{ip}:554/stream2"
    
    # Initialize RTSP stream handler
    stream = RTSPStreamHandler(rtsp_url, buffer_size=1, reconnect_delay=2.0)
    
    try:
        stream.start()
        print("[RTSP] Stream started successfully")
    except RuntimeError as e:
        print(f"[ERROR] Failed to start stream: {e}")
        return
    
    print("\n" + "="*60)
    print("EXERCISE CLASSIFIER - MOVEMENT-BASED LOCKING")
    print("="*60)
    print("Stream optimizations:")
    print("- TCP transport for reliability")
    print("- Automatic error recovery")
    print("- Minimal buffering for low latency")
    print("\nHow it works:")
    print("- Exercise locks during movement")
    print("- Rest for 7 seconds to change exercise")
    print("\nControls: q=Quit | s=Skeleton | r=Reset | i=Info")
    print("="*60 + "\n")
    
    # Initialize classifier
    classifier = ExerciseClassifierWithLocking(
        exercise_model, label_encoder,
        lock_frames=30, confidence_threshold=0.7, cooldown_duration=2.0
    )
    
    fps_start = cv2.getTickCount()
    fps_counter = 0
    fps_display = 0
    frame_skip_count = 0
    max_frame_skip = 5

    cv2.namedWindow("Exercise Classifier", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Exercise Classifier", 800, 600)
    
    try:
        while True:
            # Read frame with timeout
            ret, frame = stream.read(timeout=1.0)
            
            if not ret or frame is None:
                frame_skip_count += 1
                
                # Check if too many consecutive frame drops
                if frame_skip_count > max_frame_skip:
                    print(f"[WARNING] {frame_skip_count} consecutive frame drops")
                    stats = stream.get_stats()
                    print(f"[STATS] Frames: {stats['frames']}, Errors: {stats['errors']}, "
                          f"Error Rate: {stats['error_rate']:.2%}, Alive: {stats['is_alive']}")
                    frame_skip_count = 0
                
                # Brief pause before retry
                time.sleep(0.01)
                continue
            
            # Successfully got frame
            frame_skip_count = 0
            
            # Process frame
            keypoints = get_keypoints_from_frame(frame, model_manager)
            exercise, confidence, rep_count, phase, state, cooldown = classifier.update(keypoints, frame)
            
            # Draw visualizations
            if show_skeleton and keypoints is not None:
                frame = draw_keypoints(frame, keypoints, CONF_THRESH)
            
            frame = draw_results(frame, exercise, confidence, rep_count, phase, state, cooldown, fps_display)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 10:
                fps_end = cv2.getTickCount()
                fps_display = fps_counter / ((fps_end - fps_start) / cv2.getTickFrequency())
                fps_counter = 0
                fps_start = cv2.getTickCount()
            
            # Display frame
            cv2.imshow("Exercise Classifier", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Quitting...")
                break
            elif key == ord('s'):
                show_skeleton = not show_skeleton
                print(f"[INFO] Skeleton display: {'ON' if show_skeleton else 'OFF'}")
            elif key == ord('r'):
                classifier.reset()
                print("[INFO] Classifier reset")
            elif key == ord('i'):
                stats = stream.get_stats()
                print(f"\n[STREAM STATS]")
                print(f"  Frames received: {stats['frames']}")
                print(f"  Decode errors: {stats['errors']}")
                print(f"  Error rate: {stats['error_rate']:.2%}")
                print(f"  Stream alive: {stats['is_alive']}")
                print(f"  Current FPS: {fps_display:.1f}\n")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        stream.stop()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")

# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    run_live_inference(camera_id=0, show_skeleton=True)