"""
Keypoints Extractor for Stance Classifier
Extracts pose keypoints from labeled exercise images using MMDetection and MMPose
"""

import cv2
import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import glob

from mmdet.apis import inference_detector
from mmpose.apis import inference_topdown
from mmengine.registry import init_default_scope

# Import ModelManager
from model_manager import ModelManager

# =============================================================================
# KEYPOINTS EXTRACTOR CLASS
# =============================================================================
class KeypointsExtractor:
    """Extract pose keypoints from exercise images"""
    
    def __init__(self, model_manager):
        """
        Initialize keypoints extractor
        
        Args:
            model_manager: ModelManager instance
        """
        print("[EXTRACTOR] Initializing with ModelManager")
        self.model_manager = model_manager
        self.det_model = model_manager.get_detection_model()
        self.pose_model = model_manager.get_pose_model()
    
    def extract_keypoints_from_frame(self, frame):
        """
        Extract keypoints from a single frame
        
        Args:
            frame: Input image frame (BGR format from cv2.imread)
            
        Returns:
            Keypoints array (17, 3) with [x, y, confidence] or None if no person detected
        """
        try:
            # Step 1: Person detection using MMDetection
            init_default_scope('mmdet')
            det_result = inference_detector(self.det_model, frame)
            pred = det_result.pred_instances
            
            # Extract detection results
            bboxes = pred.bboxes.cpu().numpy() if hasattr(pred.bboxes, 'cpu') else pred.bboxes
            scores = pred.scores.cpu().numpy() if hasattr(pred.scores, 'cpu') else pred.scores
            labels = pred.labels.cpu().numpy() if hasattr(pred.labels, 'cpu') else pred.labels
            
            # Filter for person class (class 0 in COCO) with confidence >= 0.3
            person_mask = (labels == 0) & (scores >= 0.3)
            
            if not np.any(person_mask):
                return None  # No person detected
            
            # Get the person with highest confidence
            best_idx = np.argmax(scores[person_mask])
            best_bbox = bboxes[person_mask][best_idx]
            
            # Format bounding box for MMPose (x, y, width, height)
            person_results = [[
                int(best_bbox[0]),                    # x
                int(best_bbox[1]),                    # y
                int(best_bbox[2] - best_bbox[0]),    # width
                int(best_bbox[3] - best_bbox[1])     # height
            ]]
            
            # Step 2: Pose estimation using MMPose
            init_default_scope('mmpose')
            pose_results = inference_topdown(
                self.pose_model, 
                frame, 
                person_results, 
                bbox_format='xywh'
            )
            
            # Check if pose estimation succeeded
            if not pose_results or not hasattr(pose_results[0].pred_instances, "keypoints"):
                return None
            
            # Extract keypoints
            keypoints_raw = pose_results[0].pred_instances.keypoints[0]
            keypoints = keypoints_raw.cpu().numpy() if hasattr(keypoints_raw, 'cpu') else keypoints_raw
            
            # Add confidence scores if missing (shape should be [17, 3])
            if keypoints.shape[1] == 2:
                conf = np.ones((keypoints.shape[0], 1)) * 0.8
                keypoints = np.hstack([keypoints, conf])
            
            return keypoints
            
        except Exception as e:
            print(f"  ⚠️ Error extracting keypoints: {e}")
            return None
    
    def process_image(self, image_path, exercise_name):
        """
        Process a single image and extract keypoints
        
        Args:
            image_path: Path to image file
            exercise_name: Name of the exercise category
            
        Returns:
            Dictionary with image info and keypoints, or None if extraction failed
        """
        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"  ⚠️ Failed to read image: {image_path}")
            return None
        
        # Extract keypoints
        keypoints = self.extract_keypoints_from_frame(frame)
        
        if keypoints is None:
            return None
        
        # Get image metadata
        filename = os.path.basename(image_path)
        
        # Create result dictionary
        result = {
            'filename': filename,
            'filepath': image_path,
            'exercise': exercise_name,
            'image_width': frame.shape[1],
            'image_height': frame.shape[0]
        }
        
        # Add keypoints (17 keypoints × 3 values each = 51 columns)
        # COCO keypoint format: 17 keypoints
        keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        for i, name in enumerate(keypoint_names):
            result[f'{name}_x'] = keypoints[i, 0]
            result[f'{name}_y'] = keypoints[i, 1]
            result[f'{name}_conf'] = keypoints[i, 2]
        
        return result
    
    def process_folder(self, folder_path, exercise_name):
        """
        Process all images in a folder
        
        Args:
            folder_path: Path to exercise folder
            exercise_name: Name of the exercise
            
        Returns:
            List of result dictionaries
        """
        # Get all image files (use set to avoid duplicates on case-insensitive filesystems)
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        image_files = set()  # Use set to avoid duplicates
        for ext in image_extensions:
            image_files.update(glob.glob(os.path.join(folder_path, ext)))
        
        # Convert back to list
        image_files = list(image_files)
        
        if not image_files:
            print(f"  ⚠️ No images found in {folder_path}")
            return []
        
        print(f"\n[PROCESSING] {exercise_name}: {len(image_files)} images")
        
        results = []
        failed_count = 0
        
        # Process each image with progress bar
        for image_path in tqdm(image_files, desc=f"  {exercise_name:15}", ncols=80):
            result = self.process_image(image_path, exercise_name)
            
            if result is not None:
                results.append(result)
            else:
                failed_count += 1
        
        success_rate = (len(results) / len(image_files)) * 100 if image_files else 0
        print(f"  ✅ Success: {len(results)}/{len(image_files)} ({success_rate:.1f}%)")
        
        if failed_count > 0:
            print(f"  ⚠️  Failed: {failed_count} images (no person detected or pose estimation failed)")
        
        return results
    
    def process_all_exercises(self, base_folder):
        """
        Process all exercise folders
        
        Args:
            base_folder: Base folder containing exercise subfolders
            
        Returns:
            DataFrame with all keypoints and metadata
        """
        if not os.path.exists(base_folder):
            raise ValueError(f"Folder not found: {base_folder}")
        
        # Get all exercise folders (subdirectories)
        exercise_folders = [d for d in os.listdir(base_folder) 
                          if os.path.isdir(os.path.join(base_folder, d))]
        
        if not exercise_folders:
            raise ValueError(f"No exercise folders found in {base_folder}")
        
        print("\n" + "="*70)
        print("KEYPOINTS EXTRACTION FOR STANCE CLASSIFIER")
        print("="*70)
        print(f"Base folder: {base_folder}")
        print(f"Exercise categories found: {len(exercise_folders)}")
        print(f"Categories: {', '.join(sorted(exercise_folders))}")
        print("="*70)
        
        all_results = []
        
        # Process each exercise folder
        for exercise_name in sorted(exercise_folders):
            folder_path = os.path.join(base_folder, exercise_name)
            results = self.process_folder(folder_path, exercise_name)
            all_results.extend(results)
        
        # Convert to DataFrame
        if not all_results:
            print("\n❌ ERROR: No keypoints extracted from any images!")
            return None
        
        df = pd.DataFrame(all_results)
        
        # Print summary statistics
        print("\n" + "="*70)
        print("EXTRACTION SUMMARY")
        print("="*70)
        print(f"Total images successfully processed: {len(df)}")
        print(f"\nBreakdown by exercise:")
        exercise_counts = df['exercise'].value_counts().sort_index()
        for exercise, count in exercise_counts.items():
            print(f"  {exercise:20}: {count:4} images")
        print("="*70 + "\n")
        
        return df

# =============================================================================
# VISUALIZATION HELPER
# =============================================================================
def visualize_keypoints(image_path, keypoints, output_path=None):
    """
    Visualize keypoints on an image
    
    Args:
        image_path: Path to source image
        keypoints: Keypoints array (17, 3) with [x, y, confidence]
        output_path: Path to save visualization (optional, displays if None)
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to read image: {image_path}")
        return
    
    # COCO keypoint connections (skeleton structure)
    connections = [
        (0, 1), (0, 2), (1, 3), (2, 4),           # Head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
        (5, 11), (6, 12), (11, 12),               # Torso
        (11, 13), (13, 15), (12, 14), (14, 16)    # Legs
    ]
    
    kps = keypoints.reshape(17, 3)
    conf_threshold = 0.3
    
    # Draw skeleton connections
    for start_idx, end_idx in connections:
        if kps[start_idx, 2] > conf_threshold and kps[end_idx, 2] > conf_threshold:
            start = (int(kps[start_idx, 0]), int(kps[start_idx, 1]))
            end = (int(kps[end_idx, 0]), int(kps[end_idx, 1]))
            cv2.line(frame, start, end, (0, 255, 0), 3)
    
    # Draw keypoints
    for i in range(17):
        if kps[i, 2] > conf_threshold:
            cv2.circle(frame, (int(kps[i, 0]), int(kps[i, 1])), 6, (0, 0, 255), -1)
    
    if output_path:
        cv2.imwrite(output_path, frame)
        print(f"  Saved: {output_path}")
    else:
        cv2.imshow("Keypoints Visualization", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def save_keypoints_csv(df, output_path):
    """
    Save keypoints DataFrame to CSV
    
    Args:
        df: DataFrame with keypoints and metadata
        output_path: Output CSV file path
    """
    df.to_csv(output_path, index=False)
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    
    print("\n" + "="*70)
    print("CSV FILE SAVED")
    print("="*70)
    print(f"📁 File path: {output_path}")
    print(f"📊 Total rows: {len(df)}")
    print(f"📊 Total columns: {len(df.columns)}")
    print(f"💾 File size: {file_size_mb:.2f} MB")
    print("="*70 + "\n")

def create_sample_visualizations(df, output_folder="visualizations"):
    """
    Create sample visualizations from the dataset (one per exercise)
    
    Args:
        df: DataFrame with keypoints
        output_folder: Folder to save visualizations
    """
    os.makedirs(output_folder, exist_ok=True)
    
    print("\n[VISUALIZATION] Creating sample visualizations...")
    
    keypoint_names = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    # Create one visualization per exercise
    for exercise in df['exercise'].unique():
        exercise_df = df[df['exercise'] == exercise]
        sample = exercise_df.iloc[0]  # Take first sample
        
        # Reconstruct keypoints array
        keypoints = np.zeros((17, 3))
        for i, name in enumerate(keypoint_names):
            keypoints[i, 0] = sample[f'{name}_x']
            keypoints[i, 1] = sample[f'{name}_y']
            keypoints[i, 2] = sample[f'{name}_conf']
        
        # Create visualization
        output_path = os.path.join(output_folder, f"{exercise}_sample.jpg")
        visualize_keypoints(sample['filepath'], keypoints, output_path)
    
    print(f"✅ Sample visualizations saved to: {output_folder}/")

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Configuration
    EXTRACTED_FRAMES_FOLDER = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\Live Version\extracted_frames"
    OUTPUT_CSV = "stance_keypoints_dataset.csv"
    VISUALIZATIONS_FOLDER = "keypoints_visualizations"
    
    print("\n🎯 STANCE CLASSIFIER - KEYPOINTS EXTRACTION TOOL")
    print("="*70)
    
    try:
        # Step 1: Initialize models
        print("\n[STEP 1/4] Loading AI models...")
        model_manager = ModelManager()
        print("✅ Models loaded successfully")
        
        # Step 2: Initialize extractor
        print("\n[STEP 2/4] Initializing keypoints extractor...")
        extractor = KeypointsExtractor(model_manager)
        print("✅ Extractor initialized")
        
        # Step 3: Process all exercises
        print("\n[STEP 3/4] Processing all exercise folders...")
        df = extractor.process_all_exercises(EXTRACTED_FRAMES_FOLDER)
        
        if df is None:
            print("\n❌ No data extracted. Please check your images and try again.")
            exit(1)
        
        # Step 4: Save results
        print("\n[STEP 4/4] Saving results...")
        save_keypoints_csv(df, OUTPUT_CSV)
        
        # Optional: Create visualizations
        print("\n" + "="*70)
        response = input("Create sample visualizations? (y/n): ").strip().lower()
        if response == 'y':
            create_sample_visualizations(df, VISUALIZATIONS_FOLDER)
        
        # Show dataset preview
        print("\n" + "="*70)
        print("DATASET PREVIEW")
        print("="*70)
        print(f"\nDataFrame shape: {df.shape} (rows × columns)")
        print(f"\nFirst 3 rows:")
        print(df[['filename', 'exercise', 'nose_x', 'nose_y', 'left_shoulder_x', 'right_shoulder_x']].head(3))
        print(f"\nColumn names ({len(df.columns)} total):")
        print(f"  Metadata: filename, filepath, exercise, image_width, image_height")
        print(f"  Keypoints: 17 keypoints × 3 values (x, y, conf) = 51 columns")
        print("="*70)
        
        print("\n✅ SUCCESS! Your stance classifier dataset is ready!")
        print(f"\n📁 Output file: {OUTPUT_CSV}")
        print(f"📊 Total samples: {len(df)}")
        print(f"🎯 Target column: 'exercise'")
        print(f"📈 Feature columns: 51 keypoint values")
        print("\n💡 Next step: Train your stance classifier using this CSV!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()