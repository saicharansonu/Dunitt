"""
Enhanced LSTM Trainer and Tester for Enhanced Feature DataFrame
Works with the enhanced features including posture, arm positions, distances, etc.
"""

import numpy as np
import pandas as pd
import pickle
import cv2
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from collections import deque, Counter

# Import pose estimation
try:
    from mmdet.apis import inference_detector
    from mmpose.apis import inference_topdown
    from mmengine.registry import init_default_scope
    POSE_AVAILABLE = True
except ImportError:
    print("Pose estimation not available")
    POSE_AVAILABLE = False

class EnhancedLSTMTrainer:
    """Train LSTM with enhanced features from enhanced dataframe"""
    
    def __init__(self, dataframe_path='manually_adjusted_keypoints_enhanced.csv'):
        """Initialize with enhanced feature DataFrame"""
        if os.path.exists(dataframe_path):
            self.df = pd.read_csv(dataframe_path)
        else:
            raise FileNotFoundError(f"Enhanced keypoint data not found: {dataframe_path}")
        
        print(f"Loaded enhanced keypoint data: {self.df.shape}")
        print(f"Classes: {sorted(self.df['exercise'].unique())}")
        print("Class distribution:")
        print(self.df['exercise'].value_counts())
        
        # Define joint names
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Standard image dimensions for normalization
        self.img_width = 1920.0
        self.img_height = 1080.0
        
        # Identify feature columns automatically
        self._identify_feature_columns()
        
        # Prepare data
        self._prepare_enhanced_data()
    
    def _identify_feature_columns(self):
        """Automatically identify all feature columns from enhanced dataframe"""
        # Exclude non-feature columns
        exclude_cols = ['exercise', 'image_path', 'image_name', 'valid', 
                       'valid_keypoints_count', 'stance_quality_score', 'selected_for_training']
        
        # Get all feature columns
        self.feature_columns = [col for col in self.df.columns if col not in exclude_cols]
        
        print(f"\nIdentified {len(self.feature_columns)} feature columns:")
        
        # Categorize features for better understanding
        coord_features = [col for col in self.feature_columns if col.endswith(('_x', '_y', '_conf'))]
        angle_features = [col for col in self.feature_columns if 'angle' in col]
        distance_features = [col for col in self.feature_columns if 'distance' in col or 'spread' in col]
        posture_features = [col for col in self.feature_columns if 'posture' in col or 'hip_flexion' in col]
        discriminator_features = [col for col in self.feature_columns if 'indicator' in col or 'close_to_body' in col]
        other_features = [col for col in self.feature_columns 
                         if col not in coord_features + angle_features + distance_features + posture_features + discriminator_features]
        
        print(f"  Coordinate features: {len(coord_features)}")
        print(f"  Angle features: {len(angle_features)}")
        print(f"  Distance features: {len(distance_features)}")
        print(f"  Posture features: {len(posture_features)}")
        print(f"  Discriminator features: {len(discriminator_features)}")
        print(f"  Other features: {len(other_features)}")
        
        # Store for later use
        self.coord_features = coord_features
        self.angle_features = angle_features
        self.distance_features = distance_features
        self.posture_features = posture_features
        self.discriminator_features = discriminator_features
        self.other_features = other_features
    
    def _prepare_enhanced_data(self):
        """Prepare features from enhanced dataframe"""
        print("\nPreparing enhanced feature data...")
        
        # Extract features directly from dataframe
        X = self.df[self.feature_columns].values
        y = self.df['exercise'].values
        
        # Handle any missing values
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"Feature range: [{np.min(X):.3f}, {np.max(X):.3f}]")
        
        # Store for use
        self.X = X.astype(np.float32)
        self.y = y
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        self.y_encoded = self.label_encoder.fit_transform(self.y)
        self.num_classes = len(self.label_encoder.classes_)
        
        print(f"Encoded {self.num_classes} classes: {list(self.label_encoder.classes_)}")
        
        # Create sequences for LSTM
        self.X_sequences, self.y_sequences = self._create_sequences()
        
        print(f"Created {len(self.X_sequences)} sequences for LSTM training")
    
    def _create_sequences(self, sequence_length=3):
        """Create sequences from enhanced features"""
        sequences_X = []
        sequences_y = []
        
        # Group by exercise class
        for exercise_class in self.label_encoder.classes_:
            class_indices = np.where(self.y_encoded == self.label_encoder.transform([exercise_class])[0])[0]
            class_label = self.label_encoder.transform([exercise_class])[0]
            
            if len(class_indices) < sequence_length:
                # Pad with repeated samples if needed
                while len(class_indices) < sequence_length:
                    class_indices = np.concatenate([class_indices, class_indices])
            
            class_features = self.X[class_indices]
            
            # Create overlapping sequences
            for i in range(len(class_features) - sequence_length + 1):
                sequence = class_features[i:i+sequence_length]
                sequences_X.append(sequence)
                sequences_y.append(class_label)
            
            # Add repeated sequences (simulating static poses)
            for i in range(min(3, len(class_features))):
                repeated_sequence = np.array([class_features[i]] * sequence_length)
                sequences_X.append(repeated_sequence)
                sequences_y.append(class_label)
        
        self.sequence_length = sequence_length
        return np.array(sequences_X), np.array(sequences_y)
    
    def train_enhanced_lstm_model(self, epochs=80):
        """Train LSTM with enhanced features"""
        print(f"\n{'='*50}")
        print("TRAINING ENHANCED LSTM MODEL")
        print(f"{'='*50}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_sequences, self.y_sequences, 
            test_size=0.2, random_state=42, stratify=self.y_sequences
        )
        
        print(f"Training sequences: {X_train.shape}")
        print(f"Test sequences: {X_test.shape}")
        print(f"Features per timestep: {X_train.shape[2]}")
        
        # Scale features
        self.scaler = StandardScaler()
        
        # Fit scaler on training data
        n_samples, seq_len, n_features = X_train.shape
        X_train_reshaped = X_train.reshape(-1, n_features)
        self.scaler.fit(X_train_reshaped)
        
        # Apply scaling
        X_train_scaled = self.scaler.transform(X_train_reshaped).reshape(n_samples, seq_len, n_features)
        
        X_test_reshaped = X_test.reshape(-1, n_features)
        X_test_scaled = self.scaler.transform(X_test_reshaped).reshape(X_test.shape)
        
        # Compute class weights
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = dict(zip(np.unique(y_train), class_weights))
        print(f"Class weights: {class_weight_dict}")
        
        # Build enhanced LSTM model (larger architecture for more features)
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, n_features)),
            Dropout(0.3),
            
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.1),
            
            Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\nEnhanced LSTM Architecture (input features: {n_features}):")
        model.summary()
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', patience=10, factor=0.5, min_lr=1e-6)
        ]
        
        # Train
        print(f"\nTraining for {epochs} epochs...")
        history = model.fit(
            X_train_scaled, y_train,
            validation_data=(X_test_scaled, y_test),
            epochs=epochs,
            batch_size=16,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )
        
        # Evaluate
        train_loss, train_acc = model.evaluate(X_train_scaled, y_train, verbose=0)
        test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
        
        print(f"\n{'='*30}")
        print("ENHANCED TRAINING RESULTS")
        print(f"{'='*30}")
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        # Detailed evaluation
        y_pred = np.argmax(model.predict(X_test_scaled, verbose=0), axis=1)
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        # Save enhanced model
        model_data = {
            'model': model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'sequence_length': self.sequence_length,
            'img_width': self.img_width,
            'img_height': self.img_height,
            'joint_names': self.joint_names,
            'feature_columns': self.feature_columns,
            'coord_features': self.coord_features,
            'angle_features': self.angle_features,
            'distance_features': self.distance_features,
            'posture_features': self.posture_features,
            'discriminator_features': self.discriminator_features,
            'other_features': self.other_features,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'classes': list(self.label_encoder.classes_)
        }
        
        model_filename = 'enhanced_lstm_model.pkl'
        with open(model_filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nEnhanced model saved: {model_filename}")
        
        self.model = model
        return model, history

class EnhancedLiveTester:
    """Live tester that extracts enhanced features matching training"""
    
    def __init__(self, model_manager, model_path='enhanced_lstm_model.pkl'):
        """Initialize enhanced live tester"""
        self.model_manager = model_manager
        
        # Load enhanced model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.sequence_length = model_data['sequence_length']
        self.img_width = model_data['img_width']
        self.img_height = model_data['img_height']
        self.joint_names = model_data['joint_names']
        self.feature_columns = model_data['feature_columns']
        self.classes = model_data['classes']
        
        # Feature categories for extraction
        self.coord_features = model_data.get('coord_features', [])
        self.angle_features = model_data.get('angle_features', [])
        self.distance_features = model_data.get('distance_features', [])
        self.posture_features = model_data.get('posture_features', [])
        self.discriminator_features = model_data.get('discriminator_features', [])
        
        # Initialize buffers
        self.keypoint_sequence = deque(maxlen=self.sequence_length)
        self.prediction_history = deque(maxlen=20)
        
        # Import enhanced feature extractor
        from enhanced_feature_extractor import EnhancedFeatureExtractor
        self.feature_extractor = EnhancedFeatureExtractor()
        
        print(f"Enhanced LSTM Live Tester initialized")
        print(f"Classes: {self.classes}")
        print(f"Feature dimensions: {len(self.feature_columns)}")
        print(f"Sequence length: {self.sequence_length}")
    
    def extract_keypoints_from_frame(self, frame):
        """Extract keypoints from webcam frame"""
        try:
            # Person detection and pose estimation (same as before)
            init_default_scope('mmdet')
            det_result = inference_detector(self.model_manager.get_detection_model(), frame)
            pred = det_result.pred_instances
            
            if hasattr(pred.bboxes, 'cpu'):
                bboxes = pred.bboxes.cpu().numpy()
                scores = pred.scores.cpu().numpy()
                labels = pred.labels.cpu().numpy()
            else:
                bboxes = pred.bboxes
                scores = pred.scores
                labels = pred.labels
            
            person_mask = (labels == 0) & (scores >= 0.3)
            if not np.any(person_mask):
                return None
            
            best_person_idx = np.argmax(scores[person_mask])
            best_bbox = bboxes[person_mask][best_person_idx]
            
            person_results = [[int(best_bbox[0]), int(best_bbox[1]), 
                              int(best_bbox[2] - best_bbox[0]), 
                              int(best_bbox[3] - best_bbox[1])]]
            
            init_default_scope('mmpose')
            pose_results = inference_topdown(
                self.model_manager.get_pose_model(), 
                frame, 
                person_results, 
                bbox_format='xywh'
            )
            
            if len(pose_results) == 0 or len(pose_results[0].pred_instances.keypoints) == 0:
                return None
                
            keypoints_raw = pose_results[0].pred_instances.keypoints[0]
            if hasattr(keypoints_raw, 'cpu'):
                keypoints = keypoints_raw.cpu().numpy()
            else:
                keypoints = keypoints_raw
            
            if keypoints.shape[1] == 2:
                confidence_scores = np.ones((keypoints.shape[0], 1)) * 0.8
                keypoints = np.hstack([keypoints, confidence_scores])
            
            return keypoints
                
        except Exception as e:
            return None
    
    def create_enhanced_features(self, keypoints):
        """Create enhanced feature vector matching training data"""
        if keypoints is None or len(keypoints) < 17:
            return None
        
        try:
            # Extract all enhanced features using the same method as training
            enhanced_features = self.feature_extractor.extract_enhanced_features(keypoints)
            
            if enhanced_features is None:
                return None
            
            # Create feature vector in the same order as training
            feature_vector = []
            
            for feature_name in self.feature_columns:
                if feature_name in enhanced_features:
                    feature_vector.append(enhanced_features[feature_name])
                else:
                    # Default value if feature is missing
                    if 'angle' in feature_name:
                        feature_vector.append(0.5)  # Normalized angle default
                    elif any(keyword in feature_name for keyword in ['distance', 'spread', 'offset']):
                        feature_vector.append(0.5)  # Distance default
                    elif any(keyword in feature_name for keyword in ['posture', 'sitting', 'standing']):
                        feature_vector.append(0.5)  # Posture default
                    else:
                        feature_vector.append(0.5)  # General default
            
            return np.array(feature_vector, dtype=np.float32)
            
        except Exception as e:
            print(f"Enhanced feature extraction error: {e}")
            return None
    
    def predict_exercise(self, keypoints):
        """Predict exercise with enhanced features"""
        if keypoints is None:
            return "No Person", 0.0
        
        features = self.create_enhanced_features(keypoints)
        if features is None:
            return "Feature Error", 0.0
        
        # Validate feature dimensions
        if len(features) != len(self.feature_columns):
            return f"Feature Mismatch ({len(features)}!={len(self.feature_columns)})", 0.0
        
        self.keypoint_sequence.append(features)
        
        if len(self.keypoint_sequence) < self.sequence_length:
            return f"Building Sequence ({len(self.keypoint_sequence)}/{self.sequence_length})", 0.5
        
        try:
            # Create and scale sequence
            sequence = np.array(list(self.keypoint_sequence))
            sequence = sequence.reshape(1, self.sequence_length, -1)
            
            # Apply same scaling as training
            n_samples, seq_len, n_features = sequence.shape
            sequence_scaled = self.scaler.transform(sequence.reshape(-1, n_features))
            sequence_scaled = sequence_scaled.reshape(n_samples, seq_len, n_features)
            
            # Predict
            prediction_prob = self.model.predict(sequence_scaled, verbose=0)[0]
            predicted_idx = np.argmax(prediction_prob)
            confidence = float(prediction_prob[predicted_idx])
            
            predicted_class = self.label_encoder.inverse_transform([predicted_idx])[0]
            
            self.prediction_history.append((predicted_class, confidence))
            return predicted_class, confidence
            
        except Exception as e:
            return f"Prediction Error: {str(e)[:20]}", 0.0
    
    def run_live_test(self):
        """Run live webcam testing with enhanced features"""
        print(f"\n{'='*50}")
        print("ENHANCED LSTM LIVE TESTING")
        print(f"{'='*50}")
        print("Controls: Q=Quit, R=Reset, SPACE=Stats")
        
        # Open camera
        cap = None
        for camera_id in [0, 1, 2]:
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                print(f"Camera {camera_id} opened")
                break
            cap.release()
        
        if cap is None or not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        fps = 0
        last_time = time.time()
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = time.time()
            fps = 1.0 / (current_time - last_time) if (current_time - last_time) > 0 else 0
            last_time = current_time
            
            # Process frame
            keypoints = self.extract_keypoints_from_frame(frame)
            exercise, confidence = self.predict_exercise(keypoints)
            
            # Draw results
            self.draw_results(frame, exercise, confidence, fps, frame_count)
            
            cv2.imshow('Enhanced LSTM Exercise Classification', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.keypoint_sequence.clear()
                self.prediction_history.clear()
                print("Sequence reset")
            elif key == ord(' '):
                self.show_stats()
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Session complete: {frame_count} frames")
    
    def draw_results(self, frame, exercise, confidence, fps, frame_count):
        """Draw enhanced results on frame"""
        height, width = frame.shape[:2]
        
        # Color coding
        if confidence > 0.8:
            color = (0, 255, 0)  # Green
        elif confidence > 0.6:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        # Display panel
        cv2.rectangle(frame, (10, 10), (width-10, 160), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (width-10, 160), color, 2)
        
        # Text
        cv2.putText(frame, f"Exercise: {exercise}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.3f}", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(frame, f"Sequence: {len(self.keypoint_sequence)}/{self.sequence_length}", 
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, f"Features: {len(self.feature_columns)}", (20, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps:.1f} | Frame: {frame_count}", (20, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, "ENHANCED FEATURES", (20, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Controls
        cv2.putText(frame, "Q=Quit, R=Reset, SPACE=Stats", (20, height-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    def show_stats(self):
        """Show prediction statistics"""
        if not self.prediction_history:
            print("No predictions yet")
            return
        
        print(f"\nStats (last {len(self.prediction_history)} predictions):")
        pred_counts = Counter([pred for pred, conf in self.prediction_history])
        
        for exercise, count in pred_counts.most_common():
            percentage = (count / len(self.prediction_history)) * 100
            avg_conf = np.mean([conf for pred, conf in self.prediction_history if pred == exercise])
            print(f"  {exercise}: {count} ({percentage:.1f}%), avg conf: {avg_conf:.3f}")

def main():
    # """Main execution function for enhanced LSTM"""
    # print("Enhanced LSTM Exercise Classification")
    # print("="*50)
    
    # # Train enhanced model
    # print("Training enhanced LSTM with all discriminative features...")
    # trainer = EnhancedLSTMTrainer('manually_adjusted_keypoints_enhanced.csv')
    # model, history = trainer.train_enhanced_lstm_model()
    
    # print("\nEnhanced training complete!")
    
    # Initialize model manager and start live testing
    print("Initializing model manager for enhanced live testing...")
    try:
        from model_manager import ModelManager
        model_manager = ModelManager()
        
        print("Starting enhanced live webcam testing...")
        tester = EnhancedLiveTester(model_manager, 'enhanced_lstm_model.pkl')
        tester.run_live_test()
        
    except Exception as e:
        print(f"Enhanced live testing error: {e}")

if __name__ == "__main__":
    main()