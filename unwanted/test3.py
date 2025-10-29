"""
Real-Time Rep-Based Exercise Classification Testing
- Processes webcam at 3 FPS (matches training)
- Uses trained LSTM model from lstm/ folder
- Same normalization as training
- Predicts exercise type in real-time
"""

import cv2
import numpy as np
import os
import pickle
import time
from collections import Counter
import tensorflow as tf

from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Model folder
    MODEL_FOLDER = 'lstm'
    
    # Available models
    MODEL_SEQ3 = os.path.join(MODEL_FOLDER, 'lstm_model_seq3.h5')
    MODEL_SEQ4 = os.path.join(MODEL_FOLDER, 'lstm_model_seq4.h5')
    MODEL_SEQ5 = os.path.join(MODEL_FOLDER, 'lstm_model_seq5.h5')
    
    ENCODER_PATH = os.path.join(MODEL_FOLDER, 'label_encoder_reps.pkl')
    
    # Processing parameters
    TARGET_FPS = 3  # Match training FPS
    
    # Prediction parameters
    CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence to display prediction
    SMOOTHING_WINDOW = 3  # Number of predictions to smooth over


# ============================================================================
# REAL-TIME PREDICTOR
# ============================================================================
class RepExercisePredictor:
    """Real-time exercise prediction at 3 FPS"""
    
    def __init__(self, model_manager, model_path, encoder_path, sequence_length):
        """
        Initialize predictor
        
        Args:
            model_manager: Model manager for pose detection
            model_path: Path to trained LSTM model
            encoder_path: Path to label encoder
            sequence_length: Sequence length of the model (3, 4, or 5)
        """
        self.model_manager = model_manager
        self.sequence_length = sequence_length
        
        # Load LSTM model
        print(f"[PREDICTOR] Loading LSTM model: {model_path}")
        self.lstm_model = tf.keras.models.load_model(model_path)
        print(f"[PREDICTOR] Model loaded successfully!")
        
        # Load label encoder
        print(f"[PREDICTOR] Loading label encoder: {encoder_path}")
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print(f"[PREDICTOR] Classes: {self.label_encoder.classes_}")
        
        # Load pose estimation models
        print("[PREDICTOR] Loading pose models...")
        self.det_model = self.model_manager.get_detection_model()
        self.pose_model = self.model_manager.get_pose_model()
        print("[PREDICTOR] Pose models loaded!")
        
        # Prediction state
        self.keypoint_buffer = []
        self.prediction_history = []
        self.current_exercise = "Waiting..."
        self.current_confidence = 0.0
    
    def normalize_keypoints(self, keypoints, frame_width, frame_height):
        """
        Frame-size aware normalization (same as training)
        
        Returns:
            Normalized keypoints as flat array (51 values) or None
        """
        try:
            # Extract essential points
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            # Check validity
            essential_points = [left_shoulder, right_shoulder, left_hip, right_hip]
            if not all(self._is_valid(kp) for kp in essential_points):
                return None
            
            # Normalize to frame dimensions (0-1 range)
            frame_norm = keypoints.copy()
            frame_norm[:, 0] = keypoints[:, 0] / frame_width
            frame_norm[:, 1] = keypoints[:, 1] / frame_height
            
            # Body reference points
            shoulder_center = [
                (frame_norm[5, 0] + frame_norm[6, 0]) / 2,
                (frame_norm[5, 1] + frame_norm[6, 1]) / 2
            ]
            hip_center = [
                (frame_norm[11, 0] + frame_norm[12, 0]) / 2,
                (frame_norm[11, 1] + frame_norm[12, 1]) / 2
            ]
            body_center = [
                (shoulder_center[0] + hip_center[0]) / 2,
                (shoulder_center[1] + hip_center[1]) / 2
            ]
            
            # Body measurements
            shoulder_width = np.linalg.norm(
                np.array([frame_norm[5, 0], frame_norm[5, 1]]) - 
                np.array([frame_norm[6, 0], frame_norm[6, 1]])
            )
            torso_height = np.linalg.norm(
                np.array(shoulder_center) - np.array(hip_center)
            )
            
            if shoulder_width < 0.01 or torso_height < 0.01:
                return None
            
            # Normalize relative to body
            normalized = []
            for kp in frame_norm:
                if self._is_valid(kp):
                    norm_x = (kp[0] - body_center[0]) / shoulder_width
                    norm_y = (kp[1] - body_center[1]) / torso_height
                    confidence = kp[2] if len(kp) >= 3 else 1.0
                    normalized.extend([norm_x, norm_y, confidence])
                else:
                    normalized.extend([0.0, 0.0, 0.0])
            
            return np.array(normalized)
            
        except Exception as e:
            return None
    
    def _is_valid(self, keypoint):
        """Check if keypoint is valid"""
        if len(keypoint) < 2:
            return False
        if len(keypoint) >= 3 and keypoint[2] < 0.3:
            return False
        return keypoint[0] > 0 and keypoint[1] > 0
    
    def predict(self, keypoints, frame_width, frame_height):
        """
        Process keypoints and predict exercise
        
        Args:
            keypoints: Raw keypoints from pose estimation
            frame_width: Frame width
            frame_height: Frame height
        
        Returns:
            (exercise_name, confidence) or (None, 0.0)
        """
        # Normalize keypoints
        normalized_kp = self.normalize_keypoints(keypoints, frame_width, frame_height)
        
        if normalized_kp is None:
            return None, 0.0
        
        # Add to buffer
        self.keypoint_buffer.append(normalized_kp)
        
        # Keep only sequence_length frames
        if len(self.keypoint_buffer) > self.sequence_length:
            self.keypoint_buffer.pop(0)
        
        # Need exactly sequence_length frames to predict
        if len(self.keypoint_buffer) < self.sequence_length:
            return f"Collecting... ({len(self.keypoint_buffer)}/{self.sequence_length})", 0.0
        
        # Prepare sequence for prediction
        sequence = np.array(self.keypoint_buffer).reshape(1, self.sequence_length, -1)
        
        # Predict
        predictions = self.lstm_model.predict(sequence, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        predicted_exercise = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        # Apply confidence threshold
        if confidence < Config.CONFIDENCE_THRESHOLD:
            return "Low Confidence", confidence
        
        # Smooth predictions over time
        self.prediction_history.append(predicted_exercise)
        if len(self.prediction_history) > Config.SMOOTHING_WINDOW:
            self.prediction_history.pop(0)
        
        # Use most common prediction for stability
        if len(self.prediction_history) >= Config.SMOOTHING_WINDOW:
            most_common = Counter(self.prediction_history).most_common(1)[0][0]
            self.current_exercise = most_common
            self.current_confidence = confidence
        else:
            self.current_exercise = predicted_exercise
            self.current_confidence = confidence
        
        return self.current_exercise, self.current_confidence
    
    def reset_buffer(self):
        """Reset prediction buffer"""
        self.keypoint_buffer = []
        self.prediction_history = []
        self.current_exercise = "Waiting..."
        self.current_confidence = 0.0
        print("[RESET] Buffer cleared")
    
    def run_webcam(self):
        """Run real-time prediction from webcam"""
        cap = cv2.VideoCapture(0)
        
        # Get webcam properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        webcam_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        
        # Calculate frame skip for 3 FPS
        frame_skip = max(1, int(webcam_fps / Config.TARGET_FPS))
        
        print("\n" + "="*70)
        print("🎥 REAL-TIME REP CLASSIFICATION")
        print("="*70)
        print(f"Webcam: {frame_width}x{frame_height} @ {webcam_fps:.1f} FPS")
        print(f"Processing: Every {frame_skip}th frame (~{webcam_fps/frame_skip:.1f} FPS)")
        print(f"Model: Sequence length = {self.sequence_length} frames")
        print(f"Classes: {', '.join(self.label_encoder.classes_)}")
        print("\nControls:")
        print("  'q' - Quit")
        print("  'r' - Reset buffer (start new rep)")
        print("  SPACE - Pause/Resume")
        print("="*70)
        
        frame_count = 0
        paused = False
        last_exercise = "Waiting..."
        last_confidence = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Check for key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.reset_buffer()
            elif key == ord(' '):
                paused = not paused
                print(f"[{'PAUSED' if paused else 'RESUMED'}]")
            
            # Process frame (if not paused and at 3 FPS rate)
            should_process = (frame_count % frame_skip == 0) and not paused
            
            if should_process:
                try:
                    # Detection
                    init_default_scope('mmdet')
                    result = inference_detector(self.det_model, frame)
                    pred = result.pred_instances
                    
                    bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
                    scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
                    labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
                    
                    # Best person
                    person_mask = (labels == 0) & (scores >= 0.5)
                    
                    if np.any(person_mask):
                        best_idx = np.argmax(scores[person_mask])
                        bbox = bboxes[person_mask][best_idx]
                        
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Pose estimation
                        person_results = [[x1, y1, x2-x1, y2-y1]]
                        
                        init_default_scope('mmpose')
                        pose_results = inference_topdown(
                            self.pose_model, frame, person_results, bbox_format='xywh'
                        )
                        
                        if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                            kp_raw = pose_results[0].pred_instances.keypoints[0]
                            kp = kp_raw.cpu().numpy() if hasattr(kp_raw, 'cpu') else kp_raw
                            
                            # Predict
                            exercise, confidence = self.predict(kp, frame_width, frame_height)
                            
                            if exercise:
                                last_exercise = exercise
                                last_confidence = confidence
                            
                            # Draw keypoints
                            for keypoint in kp:
                                if len(keypoint) >= 3 and keypoint[2] > 0.5:
                                    x, y = int(keypoint[0]), int(keypoint[1])
                                    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
                
                except Exception as e:
                    print(f"Error: {e}")
            
            # Draw UI
            self._draw_ui(frame, last_exercise, last_confidence, paused, should_process, frame_count)
            
            # Display
            cv2.imshow('Rep Classification Testing', frame)
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n✅ Session ended. Total frames: {frame_count}")
    
    def _draw_ui(self, frame, exercise, confidence, paused, processing, frame_count):
        """Draw UI overlay on frame"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay for text background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # Exercise name (large)
        exercise_color = (0, 255, 0) if confidence > Config.CONFIDENCE_THRESHOLD else (0, 165, 255)
        cv2.putText(frame, f"Exercise: {exercise}", (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, exercise_color, 3)
        
        # Confidence
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Buffer status
        buffer_text = f"Buffer: {len(self.keypoint_buffer)}/{self.sequence_length}"
        buffer_color = (0, 255, 0) if len(self.keypoint_buffer) == self.sequence_length else (255, 165, 0)
        cv2.putText(frame, buffer_text, (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, buffer_color, 2)
        
        # Processing status
        if paused:
            status = "PAUSED"
            status_color = (0, 165, 255)
        elif processing:
            status = "PROCESSING"
            status_color = (0, 255, 0)
        else:
            status = "SKIPPED"
            status_color = (128, 128, 128)
        
        cv2.putText(frame, status, (20, 170),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Frame counter (bottom right)
        cv2.putText(frame, f"Frame: {frame_count}", (w - 200, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Controls reminder (bottom left)
        cv2.putText(frame, "Q:Quit | R:Reset | SPACE:Pause", (20, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


# ============================================================================
# MAIN
# ============================================================================
def main():
    """Main testing function"""
    
    print("\n" + "="*70)
    print("🏋️ REP-BASED EXERCISE CLASSIFICATION - TESTING")
    print("="*70)
    
    # Check if models exist
    available_models = []
    if os.path.exists(Config.MODEL_SEQ3):
        available_models.append((3, Config.MODEL_SEQ3))
    if os.path.exists(Config.MODEL_SEQ4):
        available_models.append((4, Config.MODEL_SEQ4))
    if os.path.exists(Config.MODEL_SEQ5):
        available_models.append((5, Config.MODEL_SEQ5))
    
    if not available_models:
        print(f"❌ No trained models found in {Config.MODEL_FOLDER}/")
        print("   Please run training script first!")
        return
    
    # Check encoder
    if not os.path.exists(Config.ENCODER_PATH):
        print(f"❌ Label encoder not found: {Config.ENCODER_PATH}")
        print("   Please run training script first!")
        return
    
    # Select model
    print("\nAvailable models:")
    for i, (seq_len, model_path) in enumerate(available_models):
        print(f"  {i+1}. Sequence Length {seq_len} ({model_path})")
    
    while True:
        try:
            choice = input(f"\nSelect model (1-{len(available_models)}): ").strip()
            choice_idx = int(choice) - 1
            
            if 0 <= choice_idx < len(available_models):
                selected_seq_len, selected_model_path = available_models[choice_idx]
                break
            else:
                print("Invalid choice. Try again.")
        except ValueError:
            print("Invalid input. Please enter a number.")
    
    print(f"\n✅ Selected: Sequence Length {selected_seq_len}")
    print(f"📁 Model: {selected_model_path}")
    
    # Initialize model manager
    from config import Config as ModelConfig
    from model_manager import ModelManager
    
    print("\n[INIT] Initializing model manager...")
    model_manager = ModelManager()
    
    # Create predictor
    predictor = RepExercisePredictor(
        model_manager=model_manager,
        model_path=selected_model_path,
        encoder_path=Config.ENCODER_PATH,
        sequence_length=selected_seq_len
    )
    
    # Run webcam prediction
    print("\n[START] Starting webcam prediction...")
    predictor.run_webcam()


if __name__ == "__main__":
    main()