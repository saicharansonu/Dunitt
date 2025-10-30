import cv2
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope


# Import your ModelManager
from model_manager import ModelManager

# -----------------------
# Configuration
# -----------------------
CONF_THRESH = 0.5  # Same as training
MODEL_PATH = "exercise_classifier_final2.keras"
LABEL_ENCODER_PATH = "label_encoder2.pkl"

# -----------------------
# Load Model and Label Encoder
# -----------------------
print("Loading exercise classification model and label encoder...")
exercise_model = load_model(MODEL_PATH)
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print(f"✅ Model loaded: {MODEL_PATH}")
print(f"✅ Classes: {label_encoder.classes_}")

# -----------------------
# Initialize ModelManager
# -----------------------
print("Initializing ModelManager for pose detection...")
model_manager = ModelManager()
print("✅ ModelManager initialized")

# -----------------------
# Preprocessing Functions
# -----------------------
def preprocess_keypoints(keypoints, frame, conf_thresh=0.2):
    """
    Preprocess keypoints exactly like training:
    1. Zero out low confidence points
    2. Normalize by frame dimensions
    
    Parameters:
    - keypoints: (17, 3) array [x, y, confidence]
    - frame: The image frame
    - conf_thresh: Confidence threshold
    
    Returns:
    - (1, 51) normalized keypoints ready for prediction
    """
    kps = np.array(keypoints).reshape(17, 3).astype(np.float32)
    
    # Zero out low confidence keypoints
    low_conf_mask = kps[:, 2] < conf_thresh
    kps[low_conf_mask] = 0.0
    
    # Normalize by frame dimensions
    h, w = frame.shape[:2]
    kps[:, 0] /= w
    kps[:, 1] /= h
    # Confidence stays as-is
    
    return kps.reshape(1, -1)

# -----------------------
# Pose Estimation using ModelManager
# -----------------------
def get_keypoints_from_frame(frame, model_manager):
    """
    Run detection + pose estimation with model_manager.
    
    Returns:
    - keypoints: (17, 3) array or None if no person detected
    """
    try:
        # Step 1: Person detection
        init_default_scope('mmdet')
        det_result = inference_detector(model_manager.get_detection_model(), frame)
        pred = det_result.pred_instances
        
        bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
        scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
        labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
        
        # Keep only person class (label 0) with confidence >= 0.3
        person_mask = (labels == 0) & (scores >= 0.3)
        if not np.any(person_mask):
            return None
        
        # Pick best person (highest confidence)
        best_idx = np.argmax(scores[person_mask])
        best_bbox = bboxes[person_mask][best_idx]
        
        # Convert bbox to xywh format for pose estimation
        person_results = [[
            int(best_bbox[0]), 
            int(best_bbox[1]),
            int(best_bbox[2] - best_bbox[0]),  # width
            int(best_bbox[3] - best_bbox[1])   # height
        ]]
        
        # Step 2: Pose estimation
        init_default_scope('mmpose')
        pose_results = inference_topdown(
            model_manager.get_pose_model(),
            frame,
            person_results,
            bbox_format='xywh'
        )
        
        if not pose_results or not hasattr(pose_results[0].pred_instances, "keypoints"):
            return None
        
        keypoints_raw = pose_results[0].pred_instances.keypoints[0]
        keypoints = keypoints_raw.cpu().numpy() if hasattr(keypoints_raw, 'cpu') else keypoints_raw
        
        # Ensure keypoints have confidence scores (17, 3)
        if keypoints.shape[1] == 2:
            # If no confidence, add default confidence of 0.8
            conf = np.ones((keypoints.shape[0], 1)) * 0.8
            keypoints = np.hstack([keypoints, conf])
        
        return keypoints
        
    except Exception as e:
        print(f"[Pose Estimation ERROR] {str(e)[:100]}")
        return None

# -----------------------
# Prediction Smoothing
# -----------------------
class PredictionSmoother:
    """Smooth predictions over multiple frames to reduce jitter"""
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.predictions = []
        
    def update(self, pred_probs):
        """Add new prediction and return smoothed result"""
        self.predictions.append(pred_probs)
        if len(self.predictions) > self.window_size:
            self.predictions.pop(0)
        
        # Average probabilities over window
        avg_probs = np.mean(self.predictions, axis=0)
        return avg_probs
    
    def reset(self):
        """Reset the smoother"""
        self.predictions = []

# -----------------------
# Visualization
# -----------------------
def draw_predictions(frame, exercise, confidence, all_probs, label_encoder, fps=0):
    """Draw prediction results on frame"""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay for text background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (450, 150 + len(label_encoder.classes_) * 25), 
                  (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Main prediction with color coding
    color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.5 else (0, 0, 255)
    cv2.putText(frame, f"Exercise: {exercise}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.putText(frame, f"Confidence: {confidence:.2%}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # FPS
    if fps > 0:
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # All class probabilities with bars
    y_offset = 140
    for i, class_name in enumerate(label_encoder.classes_):
        prob = all_probs[i]
        bar_width = int(prob * 200)
        
        # Progress bar
        cv2.rectangle(frame, (220, y_offset - 15), (220 + bar_width, y_offset), 
                     (0, 255, 0), -1)
        cv2.rectangle(frame, (220, y_offset - 15), (420, y_offset), 
                     (255, 255, 255), 1)
        
        # Class name and probability
        text = f"{class_name}: {prob:.1%}"
        cv2.putText(frame, text, (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_offset += 25
    
    return frame

def draw_keypoints(frame, keypoints, conf_thresh=0.2):
    """Draw keypoints on frame"""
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
            start_point = (int(kps[start_idx, 0]), int(kps[start_idx, 1]))
            end_point = (int(kps[end_idx, 0]), int(kps[end_idx, 1]))
            cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
    
    # Draw keypoints
    for i in range(17):
        if kps[i, 2] > conf_thresh:
            x, y = int(kps[i, 0]), int(kps[i, 1])
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
    
    return frame

# -----------------------
# Main Webcam Loop
# -----------------------
def run_live_inference(camera_id=0, show_skeleton=True, smooth_predictions=True):
    """
    Run real-time exercise classification using ModelManager
    
    Parameters:
    - camera_id: Camera index (0 for default webcam) or RTSP URL string
    - show_skeleton: Whether to draw pose skeleton
    - smooth_predictions: Whether to smooth predictions over frames
    """
    cap = cv2.VideoCapture("D:\GYM 2 data\sets.mov")
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("\n" + "="*60)
    print("LIVE EXERCISE CLASSIFICATION")
    print("="*60)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to toggle skeleton")
    print("  - Press 'r' to reset smoothing")
    print("="*60 + "\n")
    
    smoother = PredictionSmoother(window_size=5) if smooth_predictions else None
    
    # FPS calculation
    fps_start_time = cv2.getTickCount()
    fps_counter = 0
    fps_display = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Could not read frame")
            break
        
        # Get pose keypoints
        keypoints = get_keypoints_from_frame(frame, model_manager)
        
        if keypoints is not None:
            # Draw skeleton if enabled
            if show_skeleton:
                frame = draw_keypoints(frame, keypoints, CONF_THRESH)
            
            # Preprocess keypoints
            X_input = preprocess_keypoints(keypoints, frame, conf_thresh=CONF_THRESH)
            
            # Predict
            pred_probs = exercise_model.predict(X_input, verbose=0)[0]
            
            # Apply smoothing
            if smoother:
                pred_probs = smoother.update(pred_probs)
            
            pred_class_idx = np.argmax(pred_probs)
            pred_exercise = label_encoder.inverse_transform([pred_class_idx])[0]
            confidence = pred_probs[pred_class_idx]
            
            # Draw predictions
            frame = draw_predictions(
                frame, pred_exercise, confidence,
                pred_probs, label_encoder, fps_display
            )
        else:
            # No person detected
            cv2.putText(frame, "No Person Detected", (30, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            if fps_display > 0:
                cv2.putText(frame, f"FPS: {fps_display:.1f}", (30, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Calculate FPS
        fps_counter += 1
        if fps_counter >= 10:
            fps_end_time = cv2.getTickCount()
            time_diff = (fps_end_time - fps_start_time) / cv2.getTickFrequency()
            fps_display = fps_counter / time_diff
            fps_counter = 0
            fps_start_time = cv2.getTickCount()
        
        # Display
        cv2.imshow("Exercise Classification", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nExiting...")
            break
        elif key == ord('s'):
            show_skeleton = not show_skeleton
            print(f"Skeleton display: {'ON' if show_skeleton else 'OFF'}")
        elif key == ord('r'):
            if smoother:
                smoother.reset()
                print("Prediction smoothing reset")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Camera released")

# -----------------------
# Run
# -----------------------
if __name__ == "__main__":
    # For webcam
    # run_live_inference(
    #     camera_id=0,
    #     show_skeleton=True,
    #     smooth_predictions=True
    # )
    username = "Saicharan12"
    password = "Saicharan%40123"
    ip = "192.168.0.131"
    rtsp_url = f"rtsp://{username}:{password}@{ip}:554/stream2"
    # For RTSP/CCTV (uncomment to use)
    run_live_inference(
        camera_id=rtsp_url,
        show_skeleton=True,
        smooth_predictions=True
    )
