"""
Exercise Stance Data Collection and Training System
Collects real stance images and trains a dedicated stance classifier
"""

import cv2
import numpy as np
import os
import pickle
import json
from datetime import datetime
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from collections import defaultdict

# Import pose estimation
try:
    from mmdet.apis import inference_detector
    from mmpose.apis import inference_topdown
    from mmengine.registry import init_default_scope
    POSE_AVAILABLE = True
except ImportError:
    print("Pose estimation not available")
    POSE_AVAILABLE = False

class StanceDataCollector:
    """Collect stance images and keypoints for each exercise"""
    
    def __init__(self, model_manager, data_folder="stance_data"):
        self.model_manager = model_manager
        self.data_folder = data_folder
        
        # Create folder structure
        self.exercises = ["shoulder_press", "lat_pulldown", "bicep_curl", "tricep_pushdown", "idleness"]
        self.setup_folders()
        
        # Data storage
        self.stance_data = defaultdict(list)
        
        print("Stance Data Collector initialized")
        print("Available exercises:", self.exercises)
        
    def setup_folders(self):
        """Create folder structure for stance data"""
        os.makedirs(self.data_folder, exist_ok=True)
        
        for exercise in self.exercises:
            exercise_folder = os.path.join(self.data_folder, exercise)
            os.makedirs(exercise_folder, exist_ok=True)
            os.makedirs(os.path.join(exercise_folder, "images"), exist_ok=True)
            os.makedirs(os.path.join(exercise_folder, "keypoints"), exist_ok=True)
    
    def collect_stance_data(self, exercise_name):
        """Interactive data collection for a specific exercise"""
        if exercise_name not in self.exercises:
            print(f"Unknown exercise: {exercise_name}")
            return
            
        print(f"\nCollecting stance data for: {exercise_name}")
        print("Instructions:")
        print("- Get into the STARTING POSITION for the exercise")
        print("- Press SPACE to capture stance")
        print("- Press Q to quit")
        print("- Collect 20-30 good stance samples")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        sample_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Show current frame
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Exercise: {exercise_name}", (20, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Samples collected: {sample_count}", (20, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(display_frame, "SPACE = Capture, Q = Quit", (20, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow('Stance Data Collection', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):  # Space key
                success = self.capture_stance(frame, exercise_name, sample_count)
                if success:
                    sample_count += 1
                    print(f"Captured sample {sample_count} for {exercise_name}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"Collection complete: {sample_count} samples for {exercise_name}")
        
    def capture_stance(self, frame, exercise_name, sample_id):
        """Capture and process a single stance sample"""
        try:
            # Extract keypoints
            keypoints = self.extract_keypoints(frame)
            if keypoints is None:
                print("No valid pose detected")
                return False
            
            # Save image
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_filename = f"{exercise_name}_{sample_id:03d}_{timestamp}.jpg"
            image_path = os.path.join(self.data_folder, exercise_name, "images", image_filename)
            cv2.imwrite(image_path, frame)
            
            # Save keypoints
            keypoint_filename = f"{exercise_name}_{sample_id:03d}_{timestamp}.pkl"
            keypoint_path = os.path.join(self.data_folder, exercise_name, "keypoints", keypoint_filename)
            with open(keypoint_path, 'wb') as f:
                pickle.dump(keypoints, f)
            
            # Store in memory for immediate training
            stance_features = self.extract_stance_features(keypoints)
            self.stance_data[exercise_name].append({
                'keypoints': keypoints,
                'features': stance_features,
                'image_path': image_path,
                'sample_id': sample_id
            })
            
            return True
            
        except Exception as e:
            print(f"Error capturing stance: {e}")
            return False
    
    def extract_keypoints(self, frame):
        """Extract keypoints from frame using pose estimation"""
        try:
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
            
            person_mask = (labels == 0) & (scores >= 0.5)
            if not np.any(person_mask):
                return None
            
            best_person_idx = np.argmax(scores[person_mask])
            best_bbox = bboxes[person_mask][best_person_idx]
            
            # Pose estimation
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
            
            if len(pose_results) > 0 and len(pose_results[0].pred_instances.keypoints) > 0:
                keypoints_raw = pose_results[0].pred_instances.keypoints[0]
                if hasattr(keypoints_raw, 'cpu'):
                    keypoints = keypoints_raw.cpu().numpy()
                else:
                    keypoints = keypoints_raw
                
                return keypoints
                
            return None
            
        except Exception as e:
            print(f"Keypoint extraction error: {e}")
            return None
    
    def extract_stance_features(self, keypoints):
        """Extract numerical features from keypoints for stance classification"""
        if keypoints is None or len(keypoints) < 17:
            return None
            
        features = []
        
        # Normalize keypoints first (simplified version)
        try:
            # Key body points
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            # Calculate body center and scale
            shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2]
            hip_center = [(left_hip[0] + right_hip[0]) / 2,
                         (left_hip[1] + right_hip[1]) / 2]
            
            shoulder_width = np.linalg.norm(np.array(left_shoulder[:2]) - np.array(right_shoulder[:2]))
            torso_height = np.linalg.norm(np.array(shoulder_center) - np.array(hip_center))
            
            if shoulder_width == 0 or torso_height == 0:
                return None
            
            body_center = [(shoulder_center[0] + hip_center[0]) / 2,
                          (shoulder_center[1] + hip_center[1]) / 2]
            
            # Extract relative positions for key joints
            key_joints = [5, 6, 7, 8, 9, 10, 11, 12]  # shoulders, elbows, wrists, hips
            
            for joint_idx in key_joints:
                if len(keypoints[joint_idx]) >= 3 and keypoints[joint_idx][2] >= 0.3:
                    # Normalized position relative to body center and scale
                    norm_x = (keypoints[joint_idx][0] - body_center[0]) / shoulder_width
                    norm_y = (keypoints[joint_idx][1] - body_center[1]) / torso_height
                    confidence = keypoints[joint_idx][2]
                    
                    features.extend([norm_x, norm_y, confidence])
                else:
                    features.extend([0.0, 0.0, 0.0])
            
            # Calculate key angles
            def calc_angle(p1, p2, p3):
                try:
                    v1 = np.array(p1[:2]) - np.array(p2[:2])
                    v2 = np.array(p3[:2]) - np.array(p2[:2])
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                except:
                    return 0.0
            
            # Add angle features
            left_elbow_angle = calc_angle(keypoints[5], keypoints[7], keypoints[9])
            right_elbow_angle = calc_angle(keypoints[6], keypoints[8], keypoints[10])
            left_shoulder_angle = calc_angle(keypoints[11], keypoints[5], keypoints[7])
            right_shoulder_angle = calc_angle(keypoints[12], keypoints[6], keypoints[8])
            
            features.extend([left_elbow_angle, right_elbow_angle, left_shoulder_angle, right_shoulder_angle])
            
            # Add relative distances
            wrist_distance = np.linalg.norm(np.array(keypoints[9][:2]) - np.array(keypoints[10][:2])) / shoulder_width
            elbow_height_diff = abs(keypoints[7][1] - keypoints[8][1]) / torso_height
            
            features.extend([wrist_distance, elbow_height_diff])
            
            return np.array(features)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def collect_all_exercises(self):
        """Interactive collection for all exercises"""
        print("Starting comprehensive stance data collection")
        print("You will collect data for each exercise type")
        
        for exercise in self.exercises:
            print(f"\n{'='*50}")
            print(f"Ready to collect data for: {exercise.upper()}")
            input("Position yourself for the exercise and press Enter to continue...")
            
            self.collect_stance_data(exercise)
            
            print(f"Completed {exercise}")
            
        print("\nData collection complete!")
        self.save_collected_data()
    
    def save_collected_data(self):
        """Save all collected data to files"""
        summary_file = os.path.join(self.data_folder, "collection_summary.json")
        
        summary = {}
        for exercise, samples in self.stance_data.items():
            summary[exercise] = {
                'sample_count': len(samples),
                'feature_dimension': len(samples[0]['features']) if samples else 0
            }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Collection summary saved to: {summary_file}")
        print("Summary:", summary)

class StanceClassifier:
    """Train and use a stance-based exercise classifier"""
    
    def __init__(self, data_folder="stance_data"):
        self.data_folder = data_folder
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.feature_scaler = None
        self.exercises = ["shoulder_press", "lat_pulldown", "bicep_curl", "tricep_pushdown", "idleness"]
        
    def load_collected_data(self):
        """Load all collected stance data"""
        all_features = []
        all_labels = []
        
        for exercise in self.exercises:
            keypoint_folder = os.path.join(self.data_folder, exercise, "keypoints")
            
            if not os.path.exists(keypoint_folder):
                print(f"No data found for {exercise}")
                continue
            
            keypoint_files = [f for f in os.listdir(keypoint_folder) if f.endswith('.pkl')]
            
            for kp_file in keypoint_files:
                try:
                    with open(os.path.join(keypoint_folder, kp_file), 'rb') as f:
                        keypoints = pickle.load(f)
                    
                    # Extract features using the same method as collection
                    collector = StanceDataCollector(None)  # We only need the feature extraction method
                    features = collector.extract_stance_features(keypoints)
                    
                    if features is not None:
                        all_features.append(features)
                        all_labels.append(exercise)
                        
                except Exception as e:
                    print(f"Error loading {kp_file}: {e}")
        
        if not all_features:
            raise ValueError("No valid stance data found")
        
        return np.array(all_features), np.array(all_labels)
    
    def train(self):
        """Train the stance classifier"""
        print("Loading collected stance data...")
        X, y = self.load_collected_data()
        
        print(f"Training data: {len(X)} samples, {X.shape[1]} features")
        print("Class distribution:")
        for exercise in self.exercises:
            count = np.sum(y == exercise)
            print(f"  {exercise}: {count} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train classifier
        print("Training stance classifier...")
        self.classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nStance Classifier Performance:")
        print(f"Accuracy: {accuracy:.3f}")
        print("\nDetailed Results:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        if hasattr(self.classifier, 'feature_importances_'):
            importances = self.classifier.feature_importances_
            top_features = np.argsort(importances)[-10:]
            print(f"\nTop 10 most important features:")
            for i, feat_idx in enumerate(reversed(top_features)):
                print(f"  {i+1}. Feature {feat_idx}: {importances[feat_idx]:.3f}")
        
        return accuracy
    
    def save_model(self, model_path="stance_classifier.pkl"):
        """Save trained classifier"""
        model_data = {
            'classifier': self.classifier,
            'exercises': self.exercises,
            'training_date': datetime.now().isoformat()
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Stance classifier saved to: {model_path}")
    
    def load_model(self, model_path="stance_classifier.pkl"):
        """Load trained classifier"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.classifier = model_data['classifier']
            self.exercises = model_data['exercises']
            
            print(f"Stance classifier loaded from: {model_path}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_stance(self, keypoints):
        """Predict exercise stance from keypoints"""
        if not hasattr(self.classifier, 'predict'):
            raise ValueError("Classifier not trained or loaded")
        
        # Extract features using the same method
        collector = StanceDataCollector(None)
        features = collector.extract_stance_features(keypoints)
        
        if features is None:
            return "unknown", 0.0
        
        # Predict
        features = features.reshape(1, -1)
        prediction = self.classifier.predict(features)[0]
        probabilities = self.classifier.predict_proba(features)[0]
        
        confidence = float(np.max(probabilities))
        
        return prediction, confidence

# Usage functions
def collect_stance_data_interactive(model_manager):
    """Interactive data collection session"""
    collector = StanceDataCollector(model_manager)
    collector.collect_all_exercises()

def train_stance_classifier():
    """Train classifier from collected data"""
    classifier = StanceClassifier()
    accuracy = classifier.train()
    classifier.save_model()
    return accuracy

def quick_stance_collection_and_training(model_manager):
    """Complete pipeline: collect data and train classifier"""
    print("Starting complete stance classification pipeline")
    print("1. Collecting stance data for all exercises")
    
    collect_stance_data_interactive(model_manager)
    
    print("\n2. Training stance classifier")
    accuracy = train_stance_classifier()
    
    print(f"\nPipeline complete! Classifier accuracy: {accuracy:.3f}")
    print("Stance classifier saved as: stance_classifier.pkl")

# Example usage:
"""
from model_manager import ModelManager
model_manager = ModelManager()

# Option 1: Full pipeline
quick_stance_collection_and_training(model_manager)

# Option 2: Just collect data
collect_stance_data_interactive(model_manager)

# Option 3: Just train from existing data
train_stance_classifier()
"""