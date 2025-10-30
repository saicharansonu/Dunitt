"""
Rep-Based Exercise Classification Training Script
- Each video = 1 rep = 1 sequence
- Process at 3 FPS (matches real-time)
- Variable length sequences (no padding)
- Lower body augmentation (5x data except rowing)
- Try LSTM with sequence lengths: 3, 4, 5
"""

import cv2
import numpy as np
import pandas as pd
import os
import glob
import json
import time
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns

from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Folder containing exercise subfolders with rep videos
    EXERCISE_REPS_FOLDER = r'F:\exercises'
    
    # Output folder (all files will be saved here)
    OUTPUT_FOLDER = 'lstm'
    
    # Output paths (all in lstm subfolder)
    CSV_PATH = os.path.join(OUTPUT_FOLDER, 'reps_exercise_lstm.csv')
    
    # Model paths for different sequence lengths
    MODEL_PATH_SEQ3 = os.path.join(OUTPUT_FOLDER, 'lstm_model_seq3.h5')
    MODEL_PATH_SEQ4 = os.path.join(OUTPUT_FOLDER, 'lstm_model_seq4.h5')
    MODEL_PATH_SEQ5 = os.path.join(OUTPUT_FOLDER, 'lstm_model_seq5.h5')
    
    ENCODER_PATH = os.path.join(OUTPUT_FOLDER, 'label_encoder_reps.pkl')
    
    # Confusion matrix paths
    CONFUSION_MATRIX_SEQ3 = os.path.join(OUTPUT_FOLDER, 'confusion_matrix_seq3.png')
    CONFUSION_MATRIX_SEQ4 = os.path.join(OUTPUT_FOLDER, 'confusion_matrix_seq4.png')
    CONFUSION_MATRIX_SEQ5 = os.path.join(OUTPUT_FOLDER, 'confusion_matrix_seq5.png')
    
    # Processing parameters
    TARGET_FPS = 3  # Sample at 3 FPS
    MIN_FRAMES = 3  # Minimum frames required (skip videos with less)
    
    # Augmentation
    NO_AUGMENTATION_EXERCISES = ['rowing']  # Don't augment rowing
    
    # Keypoint indices
    UPPER_BODY_KEYPOINTS = list(range(0, 11))  # 0-10
    LOWER_BODY_KEYPOINTS = list(range(11, 17))  # 11-16
    KNEE_INDICES = [13, 14]
    ANKLE_INDICES = [15, 16]
    
    # Training parameters
    VALIDATION_SPLIT = 0.2
    EPOCHS = 100
    BATCH_SIZE = 16  # Smaller batch for variable length sequences
    LEARNING_RATE = 0.001


# ============================================================================
# LOWER BODY AUGMENTATION
# ============================================================================
class RepAugmenter:
    """Augment single rep data with lower body variations"""
    
    @staticmethod
    def should_augment(exercise_name):
        """Check if exercise should be augmented"""
        return exercise_name not in Config.NO_AUGMENTATION_EXERCISES
    
    @staticmethod
    def augment_sequence(keypoint_sequence, variation_type):
        """
        Create augmented variation
        
        Args:
            keypoint_sequence: Array of shape (frames, 51)
            variation_type: 'zero_legs', 'noise_small', 'noise_medium', 'noise_large'
        
        Returns:
            Augmented sequence
        """
        augmented = keypoint_sequence.copy()
        num_frames = len(augmented)
        
        if variation_type == 'zero_legs':
            # Zero out knees and ankles
            for frame_idx in range(num_frames):
                for kp_idx in Config.KNEE_INDICES + Config.ANKLE_INDICES:
                    start_idx = kp_idx * 3
                    augmented[frame_idx, start_idx:start_idx+3] = [0.0, 0.0, 0.0]
        
        elif variation_type.startswith('noise_'):
            # Add noise to lower body
            if variation_type == 'noise_small':
                std_dev = 0.05
            elif variation_type == 'noise_medium':
                std_dev = 0.1
            else:  # noise_large
                std_dev = 0.15
            
            for frame_idx in range(num_frames):
                for kp_idx in Config.LOWER_BODY_KEYPOINTS:
                    start_idx = kp_idx * 3
                    # Add noise only if keypoint exists
                    if augmented[frame_idx, start_idx+2] > 0:
                        augmented[frame_idx, start_idx] += np.random.normal(0, std_dev)
                        augmented[frame_idx, start_idx+1] += np.random.normal(0, std_dev)
        
        return augmented
    
    @staticmethod
    def create_variations(data_entry):
        """
        Create 5 variations: original + 4 augmentations
        
        Returns:
            List of data entries
        """
        if not RepAugmenter.should_augment(data_entry['exercise']):
            return [data_entry]  # Only original
        
        variations = []
        
        # 1. Original
        original = data_entry.copy()
        original['augmentation'] = 'original'
        variations.append(original)
        
        # 2. Zero legs
        aug_1 = data_entry.copy()
        aug_1['keypoints'] = RepAugmenter.augment_sequence(
            data_entry['keypoints'], 'zero_legs'
        )
        aug_1['augmentation'] = 'zero_legs'
        variations.append(aug_1)
        
        # 3. Small noise
        aug_2 = data_entry.copy()
        aug_2['keypoints'] = RepAugmenter.augment_sequence(
            data_entry['keypoints'], 'noise_small'
        )
        aug_2['augmentation'] = 'noise_small'
        variations.append(aug_2)
        
        # 4. Medium noise
        aug_3 = data_entry.copy()
        aug_3['keypoints'] = RepAugmenter.augment_sequence(
            data_entry['keypoints'], 'noise_medium'
        )
        aug_3['augmentation'] = 'noise_medium'
        variations.append(aug_3)
        
        # 5. Large noise
        aug_4 = data_entry.copy()
        aug_4['keypoints'] = RepAugmenter.augment_sequence(
            data_entry['keypoints'], 'noise_large'
        )
        aug_4['augmentation'] = 'noise_large'
        variations.append(aug_4)
        
        return variations


# ============================================================================
# VIDEO PROCESSOR
# ============================================================================
class RepVideoProcessor:
    """Process rep videos at 3 FPS with frame-size normalization"""
    
    def __init__(self, model_manager):
        self.model_manager = model_manager
        
        print("[PROCESSOR] Loading detection and pose models...")
        self.det_model = self.model_manager.get_detection_model()
        self.pose_model = self.model_manager.get_pose_model()
        print("[PROCESSOR] Models loaded!")
    
    def normalize_keypoints(self, keypoints, frame_width, frame_height):
        """
        Frame-size aware normalization
        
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
    
    def process_video(self, video_path):
        """
        Process single rep video at 3 FPS
        
        Returns:
            dict with keypoints, frame_width, frame_height or None
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        
        if frame_width == 0 or frame_height == 0 or video_fps == 0:
            cap.release()
            return None
        
        # Calculate frame skip for 3 FPS sampling
        frame_skip = max(1, int(video_fps / Config.TARGET_FPS))
        
        keypoint_sequence = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue
            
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
                if not np.any(person_mask):
                    continue
                
                best_idx = np.argmax(scores[person_mask])
                bbox = bboxes[person_mask][best_idx]
                
                # Pose estimation
                person_results = [[
                    int(bbox[0]), int(bbox[1]),
                    int(bbox[2] - bbox[0]),
                    int(bbox[3] - bbox[1])
                ]]
                
                init_default_scope('mmpose')
                pose_results = inference_topdown(
                    self.pose_model, frame, person_results, bbox_format='xywh'
                )
                
                if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                    kp_raw = pose_results[0].pred_instances.keypoints[0]
                    kp = kp_raw.cpu().numpy() if hasattr(kp_raw, 'cpu') else kp_raw
                    
                    normalized = self.normalize_keypoints(kp, frame_width, frame_height)
                    if normalized is not None:
                        keypoint_sequence.append(normalized)
            
            except Exception as e:
                continue
        
        cap.release()
        
        # Check minimum frames
        if len(keypoint_sequence) < Config.MIN_FRAMES:
            return None
        
        return {
            'keypoints': np.array(keypoint_sequence),
            'frame_width': frame_width,
            'frame_height': frame_height,
            'num_frames': len(keypoint_sequence)
        }
    
    def process_all_reps(self):
        """
        Process all rep videos from exercise folders
        
        Returns:
            List of data entries (before augmentation)
        """
        all_data = []
        
        if not os.path.exists(Config.EXERCISE_REPS_FOLDER):
            print(f"❌ Folder not found: {Config.EXERCISE_REPS_FOLDER}")
            return all_data
        
        print("\n" + "="*60)
        print("📹 PROCESSING REP VIDEOS AT 3 FPS")
        print("="*60)
        
        # Process each exercise subfolder
        for exercise_folder in os.listdir(Config.EXERCISE_REPS_FOLDER):
            folder_path = os.path.join(Config.EXERCISE_REPS_FOLDER, exercise_folder)
            
            if not os.path.isdir(folder_path):
                continue
            
            # Get all video files
            video_files = glob.glob(os.path.join(folder_path, "*.mp4")) + \
                         glob.glob(os.path.join(folder_path, "*.mov")) + \
                         glob.glob(os.path.join(folder_path, "*.avi"))
            
            print(f"\n{exercise_folder}: {len(video_files)} videos")
            
            processed_count = 0
            skipped_count = 0
            
            for i, video_path in enumerate(video_files):
                video_name = os.path.basename(video_path)
                print(f"  [{i+1}/{len(video_files)}] {video_name}", end="")
                
                start_time = time.time()
                result = self.process_video(video_path)
                elapsed = time.time() - start_time
                
                if result is not None:
                    data_entry = {
                        'keypoints': result['keypoints'],
                        'exercise': exercise_folder,
                        'video_file': video_name,
                        'frame_width': result['frame_width'],
                        'frame_height': result['frame_height'],
                        'num_frames': result['num_frames'],
                        'augmentation': 'none'
                    }
                    all_data.append(data_entry)
                    processed_count += 1
                    print(f" ✓ {result['num_frames']}f ({elapsed:.1f}s)")
                else:
                    skipped_count += 1
                    print(f" ✗ (skipped, {elapsed:.1f}s)")
            
            print(f"  → Processed: {processed_count}, Skipped: {skipped_count}")
        
        print(f"\n✅ Total processed: {len(all_data)} reps")
        return all_data
    
    @staticmethod
    def save_to_csv(dataset):
        """Save dataset to CSV"""
        rows = []
        for data in dataset:
            kp_json = json.dumps(data['keypoints'].tolist())
            
            row = {
                'video_file': data['video_file'],
                'exercise': data['exercise'],
                'num_frames': data['num_frames'],
                'frame_width': data['frame_width'],
                'frame_height': data['frame_height'],
                'augmentation': data['augmentation'],
                'keypoints_sequence': kp_json
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(Config.CSV_PATH, index=False)
        
        csv_size_mb = os.path.getsize(Config.CSV_PATH) / (1024 * 1024)
        print(f"\n💾 CSV saved: {Config.CSV_PATH} ({csv_size_mb:.2f} MB)")
    
    @staticmethod
    def load_from_csv():
        """Load dataset from CSV"""
        print(f"\n📂 Loading from {Config.CSV_PATH}...")
        df = pd.read_csv(Config.CSV_PATH)
        
        dataset = []
        for _, row in df.iterrows():
            kp_list = json.loads(row['keypoints_sequence'])
            kp_array = np.array(kp_list)
            
            data_entry = {
                'keypoints': kp_array,
                'exercise': row['exercise'],
                'video_file': row['video_file'],
                'num_frames': row['num_frames'],
                'frame_width': row['frame_width'],
                'frame_height': row['frame_height'],
                'augmentation': row['augmentation']
            }
            dataset.append(data_entry)
        
        print(f"✅ Loaded {len(dataset)} sequences")
        return dataset


# ============================================================================
# LSTM MODEL
# ============================================================================
class RepLSTMModel:
    """LSTM for variable-length rep sequences"""
    
    def __init__(self, sequence_length=3):
        self.sequence_length = sequence_length
        self.features_per_frame = 51
        self.model = None
        self.label_encoder = LabelEncoder()
    
    def prepare_sequences(self, dataset):
        """
        Prepare sequences for training
        - Use first sequence_length frames from each rep
        - Skip reps with < sequence_length frames
        """
        X, y = [], []
        skipped = 0
        
        for data in dataset:
            keypoints = data['keypoints']
            exercise = data['exercise']
            
            if len(keypoints) < self.sequence_length:
                skipped += 1
                continue
            
            # Take first sequence_length frames
            sequence = keypoints[:self.sequence_length]
            X.append(sequence)
            y.append(exercise)
        
        X = np.array(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"\n✅ Prepared sequences (length={self.sequence_length}):")
        print(f"   Used: {len(X)} sequences")
        print(f"   Skipped: {skipped} (< {self.sequence_length} frames)")
        print(f"   Shape: {X.shape}")
        print(f"   Classes: {self.label_encoder.classes_}")
        
        return X, y_encoded
    
    def build_model(self, num_classes):
        """Build LSTM model"""
        self.model = Sequential([
            LSTM(64, return_sequences=True,
                 input_shape=(self.sequence_length, self.features_per_frame)),
            Dropout(0.3),
            
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=Config.LEARNING_RATE),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n📊 Model (seq_len={self.sequence_length}):")
        self.model.summary()
        
        return self.model
    
    def train(self, X, y):
        """Train model"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=Config.VALIDATION_SPLIT, random_state=42, stratify=y
        )
        
        num_classes = len(np.unique(y))
        self.build_model(num_classes)
        
        # Model path based on sequence length
        model_path = os.path.join(Config.OUTPUT_FOLDER, f'lstm_model_seq{self.sequence_length}.h5')
        
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
            ModelCheckpoint(model_path, save_best_only=True, verbose=1)
        ]
        
        print(f"\n🚀 Training (seq_len={self.sequence_length})...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✅ Test Accuracy: {test_acc:.4f}")
        
        # Predictions
        y_pred = np.argmax(self.model.predict(X_test), axis=1)
        
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_,
                   cmap='Blues')
        plt.title(f'Confusion Matrix (seq_len={self.sequence_length})')
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        # Save confusion matrix in lstm folder
        cm_path = os.path.join(Config.OUTPUT_FOLDER, f'confusion_matrix_seq{self.sequence_length}.png')
        plt.savefig(cm_path)
        plt.close()
        
        return history, test_acc
    
    def save_model(self):
        """Save model and encoder"""
        # Model path based on sequence length
        model_path = os.path.join(Config.OUTPUT_FOLDER, f'lstm_model_seq{self.sequence_length}.h5')
        self.model.save(model_path)
        
        import pickle
        with open(Config.ENCODER_PATH, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"💾 Saved: {model_path}, {Config.ENCODER_PATH}")


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================
def main_training_pipeline(model_manager):
    """Complete training pipeline"""
    
    print("\n" + "="*60)
    print("🏋️ REP-BASED EXERCISE CLASSIFICATION TRAINING")
    print("="*60)
    
    # Create output folder if it doesn't exist
    os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
    print(f"📁 Output folder: {Config.OUTPUT_FOLDER}")
    
    # Step 1: Process videos or load CSV
    if os.path.exists(Config.CSV_PATH):
        print("\n📂 Found existing CSV. Use it?")
        choice = input("  (y)es to load, (n)o to reprocess: ").strip().lower()
        
        if choice == 'y':
            dataset = RepVideoProcessor.load_from_csv()
        else:
            processor = RepVideoProcessor(model_manager)
            dataset = processor.process_all_reps()
            
            # Apply augmentation
            print("\n🔄 Applying augmentation...")
            augmented = []
            for data in dataset:
                variations = RepAugmenter.create_variations(data)
                augmented.extend(variations)
            
            print(f"   Original: {len(dataset)}")
            print(f"   Augmented: {len(augmented)}")
            
            dataset = augmented
            
            # Save to CSV
            RepVideoProcessor.save_to_csv(dataset)
    else:
        processor = RepVideoProcessor(model_manager)
        dataset = processor.process_all_reps()
        
        # Apply augmentation
        print("\n🔄 Applying augmentation...")
        augmented = []
        for data in dataset:
            variations = RepAugmenter.create_variations(data)
            augmented.extend(variations)
        
        print(f"   Original: {len(dataset)}")
        print(f"   Augmented: {len(augmented)}")
        
        dataset = augmented
        
        # Save to CSV
        RepVideoProcessor.save_to_csv(dataset)
    
    # Step 2: Train with different sequence lengths
    print("\n" + "="*60)
    print("🎯 TRAINING WITH DIFFERENT SEQUENCE LENGTHS")
    print("="*60)
    
    results = {}
    
    for seq_len in [3, 4, 5]:
        print(f"\n{'='*60}")
        print(f"Training with sequence_length = {seq_len}")
        print(f"{'='*60}")
        
        model = RepLSTMModel(sequence_length=seq_len)
        X, y = model.prepare_sequences(dataset)
        
        if len(X) == 0:
            print(f"⚠️  No sequences available for seq_len={seq_len}")
            continue
        
        history, test_acc = model.train(X, y)
        model.save_model()
        
        results[seq_len] = test_acc
    
    # Step 3: Compare results
    print("\n" + "="*60)
    print("📊 RESULTS COMPARISON")
    print("="*60)
    
    for seq_len, acc in results.items():
        print(f"  Sequence Length {seq_len}: {acc:.4f}")
    
    if results:
        best_seq_len = max(results, key=results.get)
        print(f"\n🏆 Best: Sequence Length {best_seq_len} ({results[best_seq_len]:.4f})")
        print(f"💾 Best model: {os.path.join(Config.OUTPUT_FOLDER, f'lstm_model_seq{best_seq_len}.h5')}")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"📂 All files saved in: {Config.OUTPUT_FOLDER}/")
    print(f"   - CSV: {Config.CSV_PATH}")
    print(f"   - Models: lstm_model_seq3.h5, lstm_model_seq4.h5, lstm_model_seq5.h5")
    print(f"   - Encoder: {Config.ENCODER_PATH}")
    print(f"   - Confusion matrices: confusion_matrix_seq*.png")


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    from config import Config as ModelConfig
    from model_manager import ModelManager
    
    print("\n🏋️ Rep-Based Exercise Classification Training")
    print(f"📁 Exercise folder: {Config.EXERCISE_REPS_FOLDER}")
    print(f"💾 Output folder: {Config.OUTPUT_FOLDER}/")
    print(f"📊 Target FPS: {Config.TARGET_FPS}")
    print(f"📏 Min frames: {Config.MIN_FRAMES}")
    print(f"🔄 Sequence lengths to try: 3, 4, 5")
    
    proceed = input("\nProceed with training? (y/n): ").strip().lower()
    
    if proceed == 'y':
        model_manager = ModelManager()
        main_training_pipeline(model_manager)
    else:
        print("Cancelled.")