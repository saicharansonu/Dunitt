"""
Fixed Neural Network Stance Classifier Training
Addresses common training data issues
"""

import numpy as np
import pandas as pd
import pickle
import os
import glob
import cv2
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from collections import defaultdict, Counter

class FixedNeuralStanceFrameProcessor:
    """Enhanced processor with robust error handling"""
    
    def __init__(self, model_manager):
        self.model_manager = model_manager
        self.extraction_stats = {'successful': 0, 'failed': 0}
        
    def extract_keypoints_from_image(self, image_path):
        """Robust keypoint extraction with detailed error handling"""
        try:
            # Read and validate image
            frame = cv2.imread(image_path)
            if frame is None:
                print(f"Warning: Could not read image {image_path}")
                self.extraction_stats['failed'] += 1
                return None
            
            # Check image dimensions
            if frame.shape[0] < 100 or frame.shape[1] < 100:
                print(f"Warning: Image too small {image_path}")
                self.extraction_stats['failed'] += 1
                return None
            
            # Import pose estimation modules
            try:
                from mmdet.apis import inference_detector
                from mmpose.apis import inference_topdown
                from mmengine.registry import init_default_scope
            except ImportError:
                print("Error: MMPose/MMDet not available")
                self.extraction_stats['failed'] += 1
                return None
            
            # Person detection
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
            
            # Filter for person detections with higher confidence threshold
            person_mask = (labels == 0) & (scores >= 0.5)  # Increased threshold
            if not np.any(person_mask):
                print(f"Warning: No confident person detection in {image_path}")
                self.extraction_stats['failed'] += 1
                return None
            
            # Select best person detection
            best_person_idx = np.argmax(scores[person_mask])
            best_bbox = bboxes[person_mask][best_person_idx]
            
            # Validate bbox
            bbox_w = best_bbox[2] - best_bbox[0]
            bbox_h = best_bbox[3] - best_bbox[1]
            if bbox_w < 50 or bbox_h < 100:  # Too small
                print(f"Warning: Person detection too small in {image_path}")
                self.extraction_stats['failed'] += 1
                return None
            
            person_results = [[int(best_bbox[0]), int(best_bbox[1]), 
                             int(bbox_w), int(bbox_h)]]
            
            # Pose estimation
            init_default_scope('mmpose')
            pose_results = inference_topdown(
                self.model_manager.get_pose_model(), 
                frame, 
                person_results, 
                bbox_format='xywh'
            )
            
            if len(pose_results) == 0 or len(pose_results[0].pred_instances.keypoints) == 0:
                print(f"Warning: No pose keypoints in {image_path}")
                self.extraction_stats['failed'] += 1
                return None
                
            keypoints_raw = pose_results[0].pred_instances.keypoints[0]
            if hasattr(keypoints_raw, 'cpu'):
                keypoints = keypoints_raw.cpu().numpy()
            else:
                keypoints = keypoints_raw
            
            # Validate keypoints shape
            if keypoints.shape[0] < 17:
                print(f"Warning: Insufficient keypoints ({keypoints.shape[0]}) in {image_path}")
                self.extraction_stats['failed'] += 1
                return None
            
            # Ensure confidence scores
            if keypoints.shape[1] == 2:
                confidence_scores = np.ones((keypoints.shape[0], 1)) * 0.8
                keypoints = np.hstack([keypoints, confidence_scores])
            
            # Validate keypoint quality for stance classification
            if self._validate_stance_keypoints(keypoints):
                self.extraction_stats['successful'] += 1
                return keypoints
            else:
                print(f"Warning: Poor keypoint quality for stance in {image_path}")
                self.extraction_stats['failed'] += 1
                return None
                
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            self.extraction_stats['failed'] += 1
            return None
    
    def _validate_stance_keypoints(self, keypoints):
        """Validate keypoints specifically for stance classification"""
        if keypoints is None or len(keypoints) < 17:
            return False
        
        # Key joints for stance: shoulders, elbows, wrists
        stance_joints = [5, 6, 7, 8, 9, 10]
        valid_joints = 0
        
        for joint_idx in stance_joints:
            if joint_idx < len(keypoints):
                conf = keypoints[joint_idx][2] if len(keypoints[joint_idx]) >= 3 else 0.0
                x, y = keypoints[joint_idx][0], keypoints[joint_idx][1]
                
                # Check confidence and reasonable coordinates
                if conf > 0.4 and x > 0 and y > 0 and x < 2000 and y < 2000:
                    valid_joints += 1
        
        # Need at least 5 out of 6 key joints for reliable stance classification
        return valid_joints >= 5

    def extract_stance_features(self, keypoints):
        """Robust feature extraction with enhanced validation"""
        if keypoints is None or len(keypoints) < 17:
            return None
            
        try:
            features = []
            
            # 1. NORMALIZED POSITIONAL FEATURES
            key_joints = [5, 6, 7, 8, 9, 10]  # shoulders, elbows, wrists
            
            for joint_idx in key_joints:
                if joint_idx < len(keypoints):
                    kp = keypoints[joint_idx]
                    x = float(kp[0]) if len(kp) > 0 else 0.0
                    y = float(kp[1]) if len(kp) > 1 else 0.0
                    conf = float(kp[2]) if len(kp) > 2 else 0.0
                    
                    # Robust normalization
                    norm_x = np.clip(x / 1920.0, 0, 1) if x > 0 else 0.5
                    norm_y = np.clip(y / 1080.0, 0, 1) if y > 0 else 0.5
                    
                    features.extend([norm_x, norm_y, conf])
                else:
                    features.extend([0.5, 0.5, 0.0])
            
            # 2. RELATIVE POSITION FEATURES (more robust than absolute)
            # Shoulder center as reference point
            if len(keypoints) > 6:
                left_shoulder = keypoints[5][:2]
                right_shoulder = keypoints[6][:2]
                shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                                 (left_shoulder[1] + right_shoulder[1]) / 2]
                
                # Relative positions of wrists to shoulder center
                for wrist_idx in [9, 10]:  # left and right wrist
                    if wrist_idx < len(keypoints):
                        wrist_pos = keypoints[wrist_idx][:2]
                        rel_x = (wrist_pos[0] - shoulder_center[0]) / 200.0  # Normalize by typical arm length
                        rel_y = (wrist_pos[1] - shoulder_center[1]) / 200.0
                        features.extend([rel_x, rel_y])
                    else:
                        features.extend([0.0, 0.0])
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])
            
            # 3. ANGULAR FEATURES (enhanced)
            def compute_robust_angle(p1_idx, p2_idx, p3_idx):
                """Compute angle with robust error handling"""
                if not all(idx < len(keypoints) for idx in [p1_idx, p2_idx, p3_idx]):
                    return 0.5  # Neutral value (90 degrees normalized)
                
                try:
                    p1 = keypoints[p1_idx][:2]
                    p2 = keypoints[p2_idx][:2] 
                    p3 = keypoints[p3_idx][:2]
                    
                    # Vectors
                    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=np.float32)
                    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=np.float32)
                    
                    # Handle zero/small vectors
                    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if norm1 < 1e-6 or norm2 < 1e-6:
                        return 0.5
                    
                    # Compute angle
                    cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
                    angle_deg = np.degrees(np.arccos(cos_angle))
                    
                    # Normalize to [0, 1] range
                    return np.clip(angle_deg / 180.0, 0, 1)
                    
                except:
                    return 0.5
            
            # Key angles for stance classification
            angles = [
                compute_robust_angle(5, 7, 9),   # left shoulder-elbow-wrist
                compute_robust_angle(6, 8, 10),  # right shoulder-elbow-wrist
                compute_robust_angle(11, 5, 7),  # left hip-shoulder-elbow (if available)
                compute_robust_angle(12, 6, 8),  # right hip-shoulder-elbow (if available)
            ]
            features.extend(angles)
            
            # 4. SYMMETRY FEATURES
            # Left-right arm symmetry (useful for stance classification)
            left_elbow_y = keypoints[7][1] if len(keypoints) > 7 else 0
            right_elbow_y = keypoints[8][1] if len(keypoints) > 8 else 0
            left_wrist_y = keypoints[9][1] if len(keypoints) > 9 else 0
            right_wrist_y = keypoints[10][1] if len(keypoints) > 10 else 0
            
            # Normalize symmetry features
            elbow_symmetry = abs(left_elbow_y - right_elbow_y) / 100.0  # Normalize by typical variation
            wrist_symmetry = abs(left_wrist_y - right_wrist_y) / 100.0
            features.extend([elbow_symmetry, wrist_symmetry])
            
            # 5. ARM SPAN AND POSITIONING
            if len(keypoints) > 10:
                left_wrist = keypoints[9][:2]
                right_wrist = keypoints[10][:2]
                arm_span = np.linalg.norm(np.array(left_wrist) - np.array(right_wrist)) / 300.0  # Normalize
                features.append(arm_span)
            else:
                features.append(0.5)
            
            # Convert to numpy array and clean
            features = np.array(features, dtype=np.float32)
            
            # Handle any remaining NaN or infinite values
            features = np.nan_to_num(features, nan=0.5, posinf=1.0, neginf=0.0)
            
            # Ensure all features are in reasonable range [0, 1] or [-1, 1]
            features = np.clip(features, -2.0, 2.0)
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {str(e)}")
            return None

def train_robust_neural_stance_classifier(stance_frames_folder, model_manager, output_model="robust_neural_stance_classifier.pkl"):
    """
    Robust neural network stance classifier training with enhanced data validation
    """
    print("=== TRAINING ROBUST NEURAL STANCE CLASSIFIER ===")
    
    processor = FixedNeuralStanceFrameProcessor(model_manager)
    
    all_features = []
    all_labels = []
    exercise_stats = defaultdict(int)
    failed_images = []
    
    # Check if folder exists
    if not os.path.exists(stance_frames_folder):
        print(f"❌ Error: Folder {stance_frames_folder} does not exist!")
        return None
    
    exercise_folders = [f for f in os.listdir(stance_frames_folder) 
                       if os.path.isdir(os.path.join(stance_frames_folder, f))]
    
    if len(exercise_folders) < 2:
        print(f"❌ Error: Need at least 2 exercise folders, found {len(exercise_folders)}")
        return None
    
    print(f"Found {len(exercise_folders)} exercise folders: {exercise_folders}")
    
    # Process each exercise with progress tracking
    for exercise_idx, exercise in enumerate(exercise_folders):
        print(f"\n[{exercise_idx+1}/{len(exercise_folders)}] Processing {exercise}...")
        exercise_folder = os.path.join(stance_frames_folder, exercise)
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(glob.glob(os.path.join(exercise_folder, ext)))
        
        if len(image_files) == 0:
            print(f"  ❌ No images found in {exercise}")
            continue
        
        print(f"  Found {len(image_files)} images")
        
        valid_samples = 0
        processed_count = 0
        
        # Process images with progress updates
        for i, image_path in enumerate(image_files):
            if i % 10 == 0 and i > 0:
                print(f"  Progress: {i}/{len(image_files)} processed, {valid_samples} valid")
            
            processed_count += 1
            keypoints = processor.extract_keypoints_from_image(image_path)
            
            if keypoints is not None:
                features = processor.extract_stance_features(keypoints)
                
                if features is not None and len(features) > 0:
                    # Additional validation
                    if not np.any(np.isnan(features)) and not np.any(np.isinf(features)):
                        all_features.append(features)
                        all_labels.append(exercise)
                        valid_samples += 1
                    else:
                        print(f"  Invalid features in {os.path.basename(image_path)}")
                        failed_images.append(image_path)
                else:
                    failed_images.append(image_path)
            else:
                failed_images.append(image_path)
        
        exercise_stats[exercise] = valid_samples
        success_rate = (valid_samples / max(processed_count, 1)) * 100
        print(f"  ✓ Valid samples: {valid_samples}/{processed_count} ({success_rate:.1f}%)")
        
        if valid_samples < 5:
            print(f"  ⚠️  WARNING: Very few valid samples for {exercise}")
    
    # Print extraction statistics
    total_successful = processor.extraction_stats['successful']
    total_failed = processor.extraction_stats['failed']
    total_processed = total_successful + total_failed
    
    if total_processed > 0:
        print(f"\n=== EXTRACTION SUMMARY ===")
        print(f"Total images processed: {total_processed}")
        print(f"Successful extractions: {total_successful} ({(total_successful/total_processed)*100:.1f}%)")
        print(f"Failed extractions: {total_failed} ({(total_failed/total_processed)*100:.1f}%)")
    
    # Validate minimum requirements
    if len(all_features) < 10:
        print(f"❌ CRITICAL ERROR: Only {len(all_features)} valid samples collected!")
        print("Need at least 10 samples for training. Issues likely:")
        print("- Poor image quality or pose visibility")
        print("- Pose estimation model not working properly")
        print("- Images don't contain clear exercise poses")
        return None
    
    # Convert to numpy arrays
    X = np.array(all_features)
    y = np.array(all_labels)
    
    print(f"\n=== TRAINING DATA SUMMARY ===")
    print(f"Total valid samples: {len(X)}")
    print(f"Feature dimensions: {X.shape[1]}")
    print(f"Classes: {len(set(y))}")
    
    print("\nClass distribution:")
    for exercise, count in exercise_stats.items():
        percentage = (count / len(X)) * 100
        print(f"  {exercise}: {count} samples ({percentage:.1f}%)")
    
    # Check for severe class imbalance
    class_counts = list(exercise_stats.values())
    if max(class_counts) / max(min(class_counts), 1) > 10:
        print("⚠️  WARNING: Severe class imbalance detected!")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)
    
    print(f"Encoded classes: {list(label_encoder.classes_)}")
    
    # Feature scaling and validation
    print(f"\n=== FEATURE ANALYSIS ===")
    print(f"Feature range: [{np.min(X):.3f}, {np.max(X):.3f}]")
    print(f"Feature mean: {np.mean(X):.3f}")
    print(f"Feature std: {np.std(X):.3f}")
    
    # Check for problematic features
    if np.any(np.isnan(X)):
        print("❌ ERROR: NaN values in features!")
        return None
    if np.any(np.isinf(X)):
        print("❌ ERROR: Infinite values in features!")
        return None
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"After scaling - mean: {np.mean(X_scaled):.3f}, std: {np.std(X_scaled):.3f}")
    
    # Split data with stratification if possible
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, 
            stratify=y_encoded if len(set(y_encoded)) > 1 else None
        )
    except ValueError:
        print("⚠️  Cannot stratify - using random split")
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42
        )
    
    print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Compute class weights for imbalanced data
    class_weights = None
    if len(set(y_train)) > 1:
        try:
            weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
            class_weights = dict(zip(np.unique(y_train), weights))
            print(f"Using class weights: {class_weights}")
        except:
            print("Could not compute class weights")
    
    # Build neural network architecture
    print(f"\n=== BUILDING NEURAL NETWORK ===")
    
    model = Sequential([
        # Input layer with batch normalization
        Dense(64, activation='relu', input_shape=(X.shape[1],)),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden layer
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        # Smaller hidden layer
        Dense(16, activation='relu'),
        Dropout(0.2),
        
        # Output layer
        Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    
    # Compile model
    loss_function = 'sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=loss_function,
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Enhanced callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            patience=8,
            factor=0.5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train model
    print(f"\n=== TRAINING ===")
    print("Starting training...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,  # Reduced for smaller datasets
        batch_size=min(16, len(X_train)//4),  # Adaptive batch size
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # Evaluate model
    print(f"\n=== EVALUATION ===")
    
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"Training accuracy: {train_acc:.3f}")
    print(f"Test accuracy: {test_acc:.3f}")
    print(f"Training loss: {train_loss:.3f}")
    print(f"Test loss: {test_loss:.3f}")
    
    # Detailed evaluation on test set
    if len(X_test) > 0:
        y_pred_prob = model.predict(X_test, verbose=0)
        if num_classes > 2:
            y_pred = np.argmax(y_pred_prob, axis=1)
        else:
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        print(f"\nDetailed Classification Report:")
        print("=" * 50)
        print(classification_report(
            y_test, y_pred, 
            target_names=label_encoder.classes_, 
            zero_division=0
        ))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
    
    # Save model and all components
    print(f"\n=== SAVING MODEL ===")
    
    model_data = {
        'model': model,
        'label_encoder': label_encoder,
        'scaler': scaler,
        'exercise_classes': list(label_encoder.classes_),
        'feature_count': X.shape[1],
        'training_accuracy': train_acc,
        'test_accuracy': test_acc,
        'sample_count': len(X),
        'class_distribution': dict(exercise_stats),
        'training_history': {
            'loss': history.history['loss'],
            'accuracy': history.history['accuracy'],
            'val_loss': history.history['val_loss'],
            'val_accuracy': history.history['val_accuracy']
        }
    }
    
    try:
        with open(output_model, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"✓ Model saved successfully to: {output_model}")
    except Exception as e:
        print(f"❌ Error saving model: {str(e)}")
        return None
    
    # Final summary
    print(f"\n=== TRAINING COMPLETE ===")
    print(f"✓ Model trained on {len(X)} samples")
    print(f"✓ {num_classes} exercise classes")
    print(f"✓ Test accuracy: {test_acc:.3f}")
    print(f"✓ Ready for real-time classification!")
    
    if test_acc < 0.7:
        print("\n⚠️  LOW ACCURACY WARNING:")
        print("- Consider collecting more training data")
        print("- Check image quality and pose visibility")
        print("- Verify exercise classes are distinct")
    
    return model

# Enhanced real-time classifier
class RobustNeuralStanceClassifier:
    """Enhanced neural network classifier for real-time use"""
    
    def __init__(self, model_path="robust_neural_stance_classifier.pkl"):
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.label_encoder = model_data['label_encoder']
            self.scaler = model_data['scaler']
            self.exercise_classes = model_data['exercise_classes']
            self.feature_count = model_data['feature_count']
            
            print(f"✓ Robust neural stance classifier loaded")
            print(f"  Classes: {self.exercise_classes}")
            print(f"  Features: {self.feature_count}")
            print(f"  Training accuracy: {model_data.get('training_accuracy', 'N/A'):.3f}")
            print(f"  Test accuracy: {model_data.get('test_accuracy', 'N/A'):.3f}")
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
    
    def classify_setup(self, setup_keypoints, confidence_threshold=0.6):
        """Enhanced classification with confidence filtering"""
        if not setup_keypoints or len(setup_keypoints) < 3:
            return "unknown", 0.0
        
        try:
            # Average keypoints across frames for stability
            avg_keypoints = np.mean(setup_keypoints, axis=0)
            
            # Handle different keypoint formats
            if len(avg_keypoints.shape) == 1 and len(avg_keypoints) == 51:
                # Flattened format (17 * 3)
                avg_keypoints = avg_keypoints.reshape(17, 3)
            elif avg_keypoints.shape[1] == 2:
                # Add confidence scores
                confidence_scores = np.ones((avg_keypoints.shape[0], 1)) * 0.8
                avg_keypoints = np.hstack([avg_keypoints, confidence_scores])
            
            # Extract features using the same processor
            processor = FixedNeuralStanceFrameProcessor(None)
            features = processor.extract_stance_features(avg_keypoints)
            
            if features is None or len(features) != self.feature_count:
                print(f"Warning: Feature extraction failed or wrong dimensions")
                return "unknown", 0.0
            
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Predict
            prediction_prob = self.model.predict(features_scaled, verbose=0)[0]
            
            if len(self.exercise_classes) == 2:
                # Binary classification
                confidence = float(prediction_prob[0])
                predicted_idx = 1 if confidence > 0.5 else 0
                confidence = max(confidence, 1 - confidence)
            else:
                # Multi-class classification
                predicted_idx = np.argmax(prediction_prob)
                confidence = float(prediction_prob[predicted_idx])
            
            if confidence >= confidence_threshold:
                predicted_class = self.label_encoder.inverse_transform([predicted_idx])[0]
                return predicted_class, confidence
            else:
                return "unknown", confidence
                
        except Exception as e:
            print(f"Classification error: {str(e)}")
            return "unknown", 0.0

# Usage examples:
"""
from model_manager import ModelManager

# First, diagnose your data
from stance_diagnostic import diagnose_stance_training_data
model_manager = ModelManager()
results = diagnose_stance_training_data("stance_frames", model_manager)

# If diagnostic passes, train the model
model = train_robust_neural_stance_classifier("stance_frames", model_manager)

# Use in real-time
classifier = RobustNeuralStanceClassifier("robust_neural_stance_classifier.pkl")
exercise, confidence = classifier.classify_setup(keypoint_frames)
"""