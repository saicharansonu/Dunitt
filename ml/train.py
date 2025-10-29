"""
Complete ML Pipeline for Exercise Classification
Processes videos → Creates dataset → Trains LSTM → Real-time prediction
"""

import cv2
import numpy as np
import pandas as pd
import os
import glob
from pathlib import Path
import pickle
import json
import time
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns

# Import your existing pose estimation
from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

class ExerciseDataProcessor:
    """Process video clips to extract normalized keypoint sequences"""
    
    def __init__(self, model_manager):
        self.model_manager = model_manager
        self.exercise_mapping = {
            'latpulldowns': 'back',
            'shoulder_press': 'shoulders', 
            'bicep_curls': 'biceps'
        }
        
        # LOAD MODELS ONCE AT INITIALIZATION
        print("[PROCESSOR] Loading models once for all video processing...")
        self.det_model = self.model_manager.get_detection_model()
        self.pose_model = self.model_manager.get_pose_model()
        print("[PROCESSOR] Models loaded successfully!")
        
    def extract_keypoints_from_video(self, video_path):
        """Extract normalized keypoints from a single video - OPTIMIZED"""
        cap = cv2.VideoCapture(video_path)
        keypoint_sequence = []
        
        # Get models once (not per frame!)
        det_model = self.model_manager.get_detection_model()
        pose_model = self.model_manager.get_pose_model()
        
        # Set scopes once
        init_default_scope('mmdet')
        
        frame_skip = 2  # Process every 2nd frame for speed
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue
                
            try:
                # Detection - reuse model
                result = inference_detector(det_model, frame)
                pred = result.pred_instances
                
                # Handle both tensor and numpy formats
                if hasattr(pred.bboxes, 'cpu'):
                    bboxes = pred.bboxes.cpu().numpy()
                    scores = pred.scores.cpu().numpy()
                    labels = pred.labels.cpu().numpy()
                else:
                    bboxes = pred.bboxes
                    scores = pred.scores  
                    labels = pred.labels
                
                # Filter for person with highest confidence
                person_mask = (labels == 0) & (scores >= 0.5)
                if not np.any(person_mask):
                    continue
                    
                best_person_idx = np.argmax(scores[person_mask])
                best_bbox = bboxes[person_mask][best_person_idx]
                
                # Pose estimation - reuse model
                person_results = [[int(best_bbox[0]), int(best_bbox[1]), 
                                 int(best_bbox[2] - best_bbox[0]), 
                                 int(best_bbox[3] - best_bbox[1])]]
                
                # Switch scope only when needed
                init_default_scope('mmpose')
                pose_results = inference_topdown(pose_model, frame, person_results, bbox_format='xywh')
                
                if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                    # Handle both tensor and numpy array formats
                    keypoints_raw = pose_results[0].pred_instances.keypoints[0]
                    if hasattr(keypoints_raw, 'cpu'):
                        keypoints = keypoints_raw.cpu().numpy()
                    else:
                        keypoints = keypoints_raw
                    
                    normalized_kp = self.normalize_keypoints(keypoints)
                    if normalized_kp is not None:
                        keypoint_sequence.append(normalized_kp)
                        
            except Exception as e:
                print(f"Error processing frame: {e}")
                continue
                
        cap.release()
        return np.array(keypoint_sequence) if keypoint_sequence else None
    
    def normalize_keypoints(self, keypoints):
        """Normalize keypoints using existing logic"""
        try:
            # Extract key points for normalization
            nose = keypoints[0]
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            # Check if essential points are valid
            essential_points = [left_shoulder, right_shoulder, left_hip, right_hip]
            if not all(self._is_keypoint_valid(point) for point in essential_points):
                return None
            
            # Calculate normalization factors
            shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2]
            hip_center = [(left_hip[0] + right_hip[0]) / 2,
                         (left_hip[1] + right_hip[1]) / 2]
            
            # Body measurements for scaling
            shoulder_width = np.linalg.norm(np.array(left_shoulder[:2]) - np.array(right_shoulder[:2]))
            torso_height = np.linalg.norm(np.array(shoulder_center) - np.array(hip_center))
            
            if shoulder_width == 0 or torso_height == 0:
                return None
            
            # Normalize all keypoints
            normalized = []
            body_center = [(shoulder_center[0] + hip_center[0]) / 2,
                          (shoulder_center[1] + hip_center[1]) / 2]
            
            for kp in keypoints:
                if self._is_keypoint_valid(kp):
                    # Translate to body center origin
                    norm_x = (kp[0] - body_center[0]) / shoulder_width
                    norm_y = (kp[1] - body_center[1]) / torso_height
                    confidence = kp[2] if len(kp) >= 3 else 1.0
                    normalized.extend([norm_x, norm_y, confidence])
                else:
                    normalized.extend([0.0, 0.0, 0.0])  # Missing keypoint
            
            return np.array(normalized)
            
        except Exception as e:
            print(f"Normalization error: {e}")
            return None
    
    def _is_keypoint_valid(self, keypoint):
        """Check if keypoint is valid"""
        if len(keypoint) < 2:
            return False
        if len(keypoint) >= 3 and keypoint[2] < 0.3:  # Lower confidence threshold
            return False
        return keypoint[0] > 0 and keypoint[1] > 0
    
    def process_exercise_folder(self, folder_path, exercise_name):
        """Process all videos in an exercise folder - OPTIMIZED"""
        video_files = glob.glob(os.path.join(folder_path, "*.mp4")) + \
                     glob.glob(os.path.join(folder_path, "*.mov")) + \
                     glob.glob(os.path.join(folder_path, "*.avi"))
        exercise_data = []
        
        print(f"Processing {exercise_name}: {len(video_files)} videos")
        
        # Process in batches for memory efficiency
        batch_size = 10
        for batch_start in range(0, len(video_files), batch_size):
            batch_files = video_files[batch_start:batch_start + batch_size]
            
            for i, video_path in enumerate(batch_files):
                global_idx = batch_start + i + 1
                print(f"  Processing {global_idx}/{len(video_files)}: {os.path.basename(video_path)}", end="")
                
                start_time = time.time()
                keypoint_sequence = self.extract_keypoints_from_video(video_path)
                process_time = time.time() - start_time
                
                if keypoint_sequence is not None and len(keypoint_sequence) > 5:  # Minimum sequence length
                    exercise_data.append({
                        'keypoints': keypoint_sequence,
                        'exercise': exercise_name,
                        'muscle_group': self.exercise_mapping.get(exercise_name, 'unknown'),
                        'video_file': os.path.basename(video_path),
                        'sequence_length': len(keypoint_sequence)
                    })
                    print(f" ✓ ({len(keypoint_sequence)} frames, {process_time:.1f}s)")
                else:
                    print(f" ✗ (insufficient keypoints, {process_time:.1f}s)")
        
        return exercise_data
    
    def create_dataset(self, base_folder, quick_mode=False):
        """Create complete dataset from all exercise folders"""
        all_data = []
        
        # Quick mode: process only subset of videos for testing
        if quick_mode:
            print("⚡ QUICK MODE: Processing limited videos for fast testing")
        
        for exercise_folder in os.listdir(base_folder):
            folder_path = os.path.join(base_folder, exercise_folder)
            if os.path.isdir(folder_path):
                if quick_mode:
                    # Process only first 10 videos of each exercise
                    video_files = glob.glob(os.path.join(folder_path, "*.mp4")) + \
                                 glob.glob(os.path.join(folder_path, "*.mov"))
                    if len(video_files) > 10:
                        print(f"  Quick mode: Using {10}/{len(video_files)} videos for {exercise_folder}")
                        # Temporarily rename folder to limit processing
                        import shutil
                        temp_folder = folder_path + "_temp"
                        os.makedirs(temp_folder, exist_ok=True)
                        for i, video in enumerate(video_files[:10]):
                            shutil.copy2(video, temp_folder)
                        
                        exercise_data = self.process_exercise_folder(temp_folder, exercise_folder)
                        shutil.rmtree(temp_folder)  # Cleanup
                    else:
                        exercise_data = self.process_exercise_folder(folder_path, exercise_folder)
                else:
                    exercise_data = self.process_exercise_folder(folder_path, exercise_folder)
                    
                all_data.extend(exercise_data)
        
        if not all_data:
            raise ValueError("No valid exercise data found!")
        
        # Save raw dataset
        with open('exercise_dataset.pkl', 'wb') as f:
            pickle.dump(all_data, f)
        
        print(f"\nDataset created with {len(all_data)} exercise sequences:")
        for exercise in set(data['exercise'] for data in all_data):
            count = sum(1 for data in all_data if data['exercise'] == exercise)
            print(f"  {exercise}: {count} sequences")
        
        return all_data


class ExerciseLSTMModel:
    """LSTM model for exercise classification"""
    
    def __init__(self, sequence_length=30, features_per_frame=51):  # 17 keypoints * 3 (x,y,conf)
        self.sequence_length = sequence_length
        self.features_per_frame = features_per_frame
        self.model = None
        self.label_encoder = LabelEncoder()
        self.scaler = None
        
    def prepare_sequences(self, dataset):
        """Convert variable-length sequences to fixed-length for LSTM"""
        X, y = [], []
        
        for data in dataset:
            keypoints = data['keypoints']
            exercise = data['exercise']
            
            # Handle variable sequence lengths
            if len(keypoints) >= self.sequence_length:
                # Take multiple overlapping windows from longer sequences
                for i in range(len(keypoints) - self.sequence_length + 1):
                    sequence = keypoints[i:i + self.sequence_length]
                    X.append(sequence)
                    y.append(exercise)
            else:
                # Pad shorter sequences
                padded = np.zeros((self.sequence_length, self.features_per_frame))
                padded[:len(keypoints)] = keypoints
                X.append(padded)
                y.append(exercise)
        
        X = np.array(X)
        y = np.array(y)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"Prepared {len(X)} sequences for training")
        print(f"Input shape: {X.shape}")
        print(f"Classes: {self.label_encoder.classes_}")
        
        return X, y_encoded
    
    def build_model(self, num_classes):
        """Build LSTM model architecture"""
        self.model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, self.features_per_frame)),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Model architecture:")
        self.model.summary()
        
        return self.model
    
    def train(self, X, y, validation_split=0.2, epochs=100):
        """Train the LSTM model"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        # Build model
        num_classes = len(np.unique(y))
        self.build_model(num_classes)
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True),
            ModelCheckpoint('best_exercise_model.h5', save_best_only=True)
        ]
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Accuracy: {test_accuracy:.4f}")
        
        # Predictions for detailed analysis
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_classes, 
                                  target_names=self.label_encoder.classes_))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', 
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
        
        # Plot training history
        self.plot_training_history(history)
        
        return history
    
    def plot_training_history(self, history):
        """Plot training and validation metrics"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
    
    def save_model(self, model_path='exercise_classifier.h5', encoder_path='label_encoder.pkl'):
        """Save trained model and label encoder"""
        self.model.save(model_path)
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"Model saved to {model_path}")
        print(f"Label encoder saved to {encoder_path}")
    
    def load_model(self, model_path='exercise_classifier.h5', encoder_path='label_encoder.pkl'):
        """Load trained model and label encoder"""
        self.model = tf.keras.models.load_model(model_path)
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print("Model and encoder loaded successfully")


class RealTimeExercisePredictor:
    """Real-time exercise prediction using webcam"""
    
    def __init__(self, model_manager, model_path='exercise_classifier.h5', encoder_path='label_encoder.pkl'):
        self.model_manager = model_manager
        self.lstm_model = ExerciseLSTMModel()
        self.lstm_model.load_model(model_path, encoder_path)
        
        # Real-time tracking
        self.keypoint_buffer = []
        self.buffer_size = 30  # Same as training sequence length
        self.prediction_confidence_threshold = 0.7
        
        # Exercise tracking
        self.current_exercise = "No Exercise"
        self.exercise_confidence = 0.0
        self.prediction_history = []
        
    def normalize_keypoints(self, keypoints):
        """Same normalization as training data"""
        processor = ExerciseDataProcessor(self.model_manager)
        return processor.normalize_keypoints(keypoints)
    
    def predict_exercise(self, keypoints):
        """Predict exercise from current keypoint sequence"""
        normalized_kp = self.normalize_keypoints(keypoints)
        if normalized_kp is None:
            return None, 0.0
        
        # Add to buffer
        self.keypoint_buffer.append(normalized_kp)
        if len(self.keypoint_buffer) > self.buffer_size:
            self.keypoint_buffer.pop(0)
        
        # Need minimum sequence for prediction
        if len(self.keypoint_buffer) < self.buffer_size:
            return "Collecting Data...", 0.0
        
        # Prepare sequence for prediction
        sequence = np.array(self.keypoint_buffer).reshape(1, self.buffer_size, -1)
        
        # Predict
        predictions = self.lstm_model.model.predict(sequence, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        predicted_exercise = self.lstm_model.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        # Update tracking with smoothing
        if confidence > self.prediction_confidence_threshold:
            self.prediction_history.append(predicted_exercise)
            if len(self.prediction_history) > 5:
                self.prediction_history.pop(0)
            
            # Use most frequent prediction for stability
            if self.prediction_history:
                from collections import Counter
                most_common = Counter(self.prediction_history).most_common(1)[0][0]
                if most_common == predicted_exercise:
                    self.current_exercise = predicted_exercise
                    self.exercise_confidence = confidence
        
        return self.current_exercise, self.exercise_confidence
    
    def run_webcam_prediction(self):
        """Run real-time exercise prediction with webcam"""
        cap = cv2.VideoCapture(0)
        
        print("Starting real-time exercise prediction...")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                # Detection and pose estimation
                init_default_scope('mmdet')
                result = inference_detector(self.model_manager.get_detection_model(), frame)
                pred = result.pred_instances
                bboxes = pred.bboxes.cpu().numpy()
                scores = pred.scores.cpu().numpy()
                labels = pred.labels.cpu().numpy()
                
                # Filter for best person detection
                person_mask = (labels == 0) & (scores >= 0.5)
                
                if np.any(person_mask):
                    best_person_idx = np.argmax(scores[person_mask])
                    best_bbox = bboxes[person_mask][best_person_idx]
                    
                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, best_bbox)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Pose estimation
                    person_results = [[x1, y1, x2-x1, y2-y1]]
                    pose_results = inference_topdown(
                        self.model_manager.get_pose_model(), 
                        frame, 
                        person_results, 
                        bbox_format='xywh'
                    )
                    
                    if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                        # Handle both tensor and numpy array formats
                        keypoints_raw = pose_results[0].pred_instances.keypoints[0]
                        if hasattr(keypoints_raw, 'cpu'):
                            keypoints = keypoints_raw.cpu().numpy()
                        else:
                            keypoints = keypoints_raw
                        
                        # Predict exercise
                        exercise, confidence = self.predict_exercise(keypoints)
                        
                        # Draw keypoints
                        for i, kp in enumerate(keypoints):
                            if len(kp) >= 3 and kp[2] > 0.5:  # Confidence threshold
                                cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, (0, 0, 255), -1)
                        
                        # Display prediction
                        text = f"Exercise: {exercise}"
                        conf_text = f"Confidence: {confidence:.2f}"
                        
                        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(frame, conf_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Buffer status
                        buffer_text = f"Buffer: {len(self.keypoint_buffer)}/{self.buffer_size}"
                        cv2.putText(frame, buffer_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                
            except Exception as e:
                print(f"Prediction error: {e}")
            
            # Display frame
            cv2.imshow('Exercise Classification', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# Main execution functions
def main_training_pipeline(exercises_folder, model_manager, quick_mode=False):
    """Complete training pipeline"""
    print("=== Exercise Classification Training Pipeline ===")
    
    # Step 1: Process videos and create dataset
    print("\n1. Processing videos and extracting keypoints...")
    processor = ExerciseDataProcessor(model_manager)
    dataset = processor.create_dataset(exercises_folder, quick_mode=quick_mode)
    
    # Step 2: Prepare data for LSTM
    print("\n2. Preparing sequences for LSTM training...")
    lstm_model = ExerciseLSTMModel()
    X, y = lstm_model.prepare_sequences(dataset)
    
    # Step 3: Train model
    print("\n3. Training LSTM model...")
    epochs = 50 if quick_mode else 100  # Fewer epochs for quick mode
    history = lstm_model.train(X, y, epochs=epochs)
    
    # Step 4: Save model
    print("\n4. Saving trained model...")
    lstm_model.save_model()
    
    print("\n=== Training Complete! ===")
    return lstm_model

def main_realtime_testing(model_manager):
    """Real-time testing pipeline"""
    print("=== Real-time Exercise Prediction ===")
    
    predictor = RealTimeExercisePredictor(model_manager)
    predictor.run_webcam_prediction()

# Usage example:
"""
# For training:
from config import Config
from model_manager import ModelManager  # Your existing model manager

model_manager = ModelManager()  # No arguments needed
exercises_folder = "path/to/your/exercises"  # Folder containing latpulldowns/, shoulder_press/, bicep_curls/
trained_model = main_training_pipeline(exercises_folder, model_manager)

# For real-time testing:
main_realtime_testing(model_manager)
"""

# Quick test script - create this as a separate file:
if __name__ == "__main__":
    from config import Config
    from model_manager import ModelManager
    
    # Initialize model manager
    model_manager = ModelManager()  # Fixed: No arguments
    
    # Set your exercises folder path here
    exercises_folder = r"D:\exercise data\exercises"  # UPDATE THIS PATH
    
    print("Choose an option:")
    print("1. Train model (full dataset)")
    print("2. Train model (quick mode - 10 videos per exercise)")
    print("3. Real-time testing")
    choice = input("Enter choice (1, 2, or 3): ")
    
    if choice in ["1", "2"]:
        if os.path.exists(exercises_folder):
            quick_mode = (choice == "2")
            trained_model = main_training_pipeline(exercises_folder, model_manager, quick_mode=quick_mode)
        else:
            print(f"Error: Exercises folder not found at {exercises_folder}")
            print("Please update the exercises_folder path in the script")
    elif choice == "3":
        if os.path.exists('exercise_classifier.h5'):
            main_realtime_testing(model_manager)
        else:
            print("Error: No trained model found. Please train the model first (option 1 or 2)")
    else:
        print("Invalid choice")