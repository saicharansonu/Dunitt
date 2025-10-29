"""
Stance Training Data Diagnostic Tool
Identify issues preventing proper neural network training from real stance frames
"""

import numpy as np
import pandas as pd
import pickle
import os
import glob
import cv2
from sklearn.preprocessing import LabelEncoder, StandardScaler
from collections import defaultdict
import matplotlib.pyplot as plt

class StanceDataDiagnostic:
    """Diagnose issues with stance training data"""
    
    def __init__(self, model_manager):
        self.model_manager = model_manager
        self.diagnostic_results = {}
        
    def diagnose_training_data(self, stance_frames_folder):
        """Comprehensive diagnosis of training data issues"""
        print("=== STANCE TRAINING DATA DIAGNOSTIC ===\n")
        
        # 1. Check folder structure
        self._check_folder_structure(stance_frames_folder)
        
        # 2. Check image quality and distribution
        self._check_image_distribution(stance_frames_folder)
        
        # 3. Test keypoint extraction on sample images
        self._test_keypoint_extraction(stance_frames_folder)
        
        # 4. Analyze feature extraction
        self._analyze_feature_quality(stance_frames_folder)
        
        # 5. Check for data imbalance
        self._check_class_balance(stance_frames_folder)
        
        # 6. Generate diagnostic report
        self._generate_report()
        
        return self.diagnostic_results
    
    def _check_folder_structure(self, stance_frames_folder):
        """Check if folder structure is correct"""
        print("1. CHECKING FOLDER STRUCTURE")
        print("-" * 30)
        
        if not os.path.exists(stance_frames_folder):
            print(f"❌ ERROR: Folder {stance_frames_folder} does not exist!")
            self.diagnostic_results['folder_exists'] = False
            return
        
        self.diagnostic_results['folder_exists'] = True
        
        # Check exercise subfolders
        exercise_folders = [f for f in os.listdir(stance_frames_folder) 
                           if os.path.isdir(os.path.join(stance_frames_folder, f))]
        
        print(f"✓ Found {len(exercise_folders)} exercise folders:")
        for folder in exercise_folders:
            print(f"  - {folder}")
        
        if len(exercise_folders) < 2:
            print("❌ WARNING: Need at least 2 different exercise classes for classification!")
        
        self.diagnostic_results['exercise_folders'] = exercise_folders
        self.diagnostic_results['num_classes'] = len(exercise_folders)
        print()
    
    def _check_image_distribution(self, stance_frames_folder):
        """Check image count and quality distribution"""
        print("2. CHECKING IMAGE DISTRIBUTION")
        print("-" * 30)
        
        image_stats = {}
        total_images = 0
        
        for exercise in self.diagnostic_results['exercise_folders']:
            exercise_folder = os.path.join(stance_frames_folder, exercise)
            
            # Count different image formats
            jpg_files = glob.glob(os.path.join(exercise_folder, "*.jpg"))
            png_files = glob.glob(os.path.join(exercise_folder, "*.png"))
            jpeg_files = glob.glob(os.path.join(exercise_folder, "*.jpeg"))
            
            total_exercise_images = len(jpg_files) + len(png_files) + len(jpeg_files)
            image_stats[exercise] = {
                'total': total_exercise_images,
                'jpg': len(jpg_files),
                'png': len(png_files),
                'jpeg': len(jpeg_files)
            }
            
            total_images += total_exercise_images
            
            print(f"  {exercise}:")
            print(f"    Total images: {total_exercise_images}")
            print(f"    JPG: {len(jpg_files)}, PNG: {len(png_files)}, JPEG: {len(jpeg_files)}")
            
            if total_exercise_images < 10:
                print(f"    ❌ WARNING: Only {total_exercise_images} images - need at least 20 per class")
            elif total_exercise_images < 20:
                print(f"    ⚠️  CAUTION: Only {total_exercise_images} images - recommend 50+ per class")
            else:
                print(f"    ✓ Good: {total_exercise_images} images")
        
        print(f"\nTotal images across all classes: {total_images}")
        
        if total_images < 50:
            print("❌ CRITICAL: Too few images for neural network training!")
        
        self.diagnostic_results['image_stats'] = image_stats
        self.diagnostic_results['total_images'] = total_images
        print()
    
    def _test_keypoint_extraction(self, stance_frames_folder):
        """Test keypoint extraction on sample images"""
        print("3. TESTING KEYPOINT EXTRACTION")
        print("-" * 30)
        
        extraction_stats = {
            'successful': 0,
            'failed': 0,
            'no_person': 0,
            'poor_keypoints': 0,
            'errors': []
        }
        
        # Test 5 images from each exercise
        for exercise in self.diagnostic_results['exercise_folders']:
            exercise_folder = os.path.join(stance_frames_folder, exercise)
            image_files = glob.glob(os.path.join(exercise_folder, "*.jpg"))
            image_files.extend(glob.glob(os.path.join(exercise_folder, "*.png")))
            
            print(f"\n  Testing {exercise} (sampling {min(5, len(image_files))} images):")
            
            for i, image_path in enumerate(image_files[:5]):  # Test first 5
                try:
                    keypoints = self._extract_keypoints_sample(image_path)
                    
                    if keypoints is None:
                        extraction_stats['no_person'] += 1
                        print(f"    ❌ {os.path.basename(image_path)}: No person detected")
                    elif len(keypoints) < 17:
                        extraction_stats['poor_keypoints'] += 1
                        print(f"    ❌ {os.path.basename(image_path)}: Insufficient keypoints ({len(keypoints)})")
                    elif not self._validate_keypoints_quality(keypoints):
                        extraction_stats['poor_keypoints'] += 1
                        print(f"    ⚠️  {os.path.basename(image_path)}: Poor keypoint quality")
                    else:
                        extraction_stats['successful'] += 1
                        print(f"    ✓ {os.path.basename(image_path)}: Good keypoints")
                        
                except Exception as e:
                    extraction_stats['failed'] += 1
                    extraction_stats['errors'].append(str(e))
                    print(f"    ❌ {os.path.basename(image_path)}: ERROR - {str(e)}")
        
        total_tested = sum([extraction_stats['successful'], extraction_stats['failed'], 
                           extraction_stats['no_person'], extraction_stats['poor_keypoints']])
        
        success_rate = (extraction_stats['successful'] / max(total_tested, 1)) * 100
        
        print(f"\nKeypoint Extraction Results:")
        print(f"  Successful: {extraction_stats['successful']}/{total_tested} ({success_rate:.1f}%)")
        print(f"  No person detected: {extraction_stats['no_person']}")
        print(f"  Poor keypoints: {extraction_stats['poor_keypoints']}")
        print(f"  Errors: {extraction_stats['failed']}")
        
        if success_rate < 30:
            print("❌ CRITICAL: Very low keypoint extraction success rate!")
            print("   Possible issues:")
            print("   - Images don't contain clear human poses")
            print("   - Pose estimation model not working")
            print("   - Image quality too poor")
        elif success_rate < 60:
            print("⚠️  WARNING: Low keypoint extraction success rate")
        else:
            print("✓ Good keypoint extraction success rate")
        
        self.diagnostic_results['keypoint_extraction'] = extraction_stats
        self.diagnostic_results['success_rate'] = success_rate
        print()
    
    def _extract_keypoints_sample(self, image_path):
        """Sample keypoint extraction for testing"""
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                return None
            
            # Import pose estimation
            from mmdet.apis import inference_detector
            from mmpose.apis import inference_topdown
            from mmengine.registry import init_default_scope
            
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
            
            person_mask = (labels == 0) & (scores >= 0.1)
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
            
            # Handle format
            if keypoints.shape[1] == 2:
                confidence_scores = np.ones((keypoints.shape[0], 1)) * 0.8
                keypoints = np.hstack([keypoints, confidence_scores])
            
            return keypoints
                
        except Exception as e:
            raise e
    
    def _validate_keypoints_quality(self, keypoints):
        """Validate keypoint quality"""
        if keypoints is None or len(keypoints) < 17:
            return False
        
        # Check key joints for stance classification have reasonable confidence
        key_joints = [5, 6, 7, 8, 9, 10]  # shoulders, elbows, wrists
        valid_joints = 0
        
        for joint_idx in key_joints:
            if joint_idx < len(keypoints):
                conf = keypoints[joint_idx][2] if len(keypoints[joint_idx]) >= 3 else 0.0
                if conf > 0.3:
                    valid_joints += 1
        
        # Need at least 4 out of 6 key joints with good confidence
        return valid_joints >= 4
    
    def _analyze_feature_quality(self, stance_frames_folder):
        """Analyze the quality of extracted features"""
        print("4. ANALYZING FEATURE QUALITY")
        print("-" * 30)
        
        from neural_stance_classifier import NeuralStanceFrameProcessor
        processor = NeuralStanceFrameProcessor(self.model_manager)
        
        feature_stats = {
            'valid_features': 0,
            'invalid_features': 0,
            'feature_samples': [],
            'feature_dimensions': None
        }
        
        # Test feature extraction on successful keypoint samples
        for exercise in self.diagnostic_results['exercise_folders']:
            exercise_folder = os.path.join(stance_frames_folder, exercise)
            image_files = glob.glob(os.path.join(exercise_folder, "*.jpg"))
            
            print(f"\n  Testing features for {exercise}:")
            
            for image_path in image_files[:3]:  # Test 3 per exercise
                try:
                    keypoints = self._extract_keypoints_sample(image_path)
                    if keypoints is not None:
                        features = processor.extract_stance_features(keypoints)
                        
                        if features is not None and len(features) > 0:
                            feature_stats['valid_features'] += 1
                            feature_stats['feature_samples'].append(features)
                            
                            if feature_stats['feature_dimensions'] is None:
                                feature_stats['feature_dimensions'] = len(features)
                            
                            print(f"    ✓ {os.path.basename(image_path)}: {len(features)} features")
                        else:
                            feature_stats['invalid_features'] += 1
                            print(f"    ❌ {os.path.basename(image_path)}: Failed feature extraction")
                except Exception as e:
                    feature_stats['invalid_features'] += 1
                    print(f"    ❌ {os.path.basename(image_path)}: {str(e)}")
        
        if len(feature_stats['feature_samples']) > 0:
            features_array = np.array(feature_stats['feature_samples'])
            
            print(f"\nFeature Analysis:")
            print(f"  Valid feature extractions: {feature_stats['valid_features']}")
            print(f"  Feature dimensions: {feature_stats['feature_dimensions']}")
            print(f"  Feature range: [{np.min(features_array):.3f}, {np.max(features_array):.3f}]")
            print(f"  Feature mean: {np.mean(features_array):.3f}")
            print(f"  Feature std: {np.std(features_array):.3f}")
            
            # Check for problematic features
            if np.any(np.isnan(features_array)):
                print("  ❌ WARNING: NaN values detected in features!")
            if np.any(np.isinf(features_array)):
                print("  ❌ WARNING: Infinite values detected in features!")
            if np.std(features_array) < 1e-6:
                print("  ❌ WARNING: Features have very low variance!")
        else:
            print("❌ CRITICAL: No valid features extracted from any images!")
        
        self.diagnostic_results['feature_stats'] = feature_stats
        print()
    
    def _check_class_balance(self, stance_frames_folder):
        """Check for severe class imbalance"""
        print("5. CHECKING CLASS BALANCE")
        print("-" * 30)
        
        class_counts = {}
        for exercise in self.diagnostic_results['exercise_folders']:
            exercise_folder = os.path.join(stance_frames_folder, exercise)
            image_count = len(glob.glob(os.path.join(exercise_folder, "*.jpg"))) + \
                         len(glob.glob(os.path.join(exercise_folder, "*.png")))
            class_counts[exercise] = image_count
        
        min_count = min(class_counts.values()) if class_counts else 0
        max_count = max(class_counts.values()) if class_counts else 0
        
        imbalance_ratio = max_count / max(min_count, 1)
        
        print("Class distribution:")
        for exercise, count in class_counts.items():
            print(f"  {exercise}: {count} images")
        
        print(f"\nImbalance ratio: {imbalance_ratio:.2f}")
        
        if imbalance_ratio > 5:
            print("❌ WARNING: Severe class imbalance detected!")
            print("   Consider balancing your dataset or using class weights")
        elif imbalance_ratio > 2:
            print("⚠️  CAUTION: Moderate class imbalance")
        else:
            print("✓ Classes are reasonably balanced")
        
        self.diagnostic_results['class_balance'] = {
            'counts': class_counts,
            'imbalance_ratio': imbalance_ratio
        }
        print()
    
    def _generate_report(self):
        """Generate final diagnostic report with recommendations"""
        print("6. DIAGNOSTIC SUMMARY & RECOMMENDATIONS")
        print("=" * 50)
        
        issues_found = []
        recommendations = []
        
        # Check each diagnostic result
        if not self.diagnostic_results.get('folder_exists', False):
            issues_found.append("Stance frames folder not found")
            recommendations.append("Create the stance_frames folder with exercise subfolders")
        
        if self.diagnostic_results.get('num_classes', 0) < 2:
            issues_found.append("Insufficient exercise classes")
            recommendations.append("Need at least 2 different exercise types")
        
        if self.diagnostic_results.get('total_images', 0) < 50:
            issues_found.append("Too few training images")
            recommendations.append("Collect at least 20-50 images per exercise class")
        
        if self.diagnostic_results.get('success_rate', 0) < 30:
            issues_found.append("Very low keypoint extraction success")
            recommendations.append("Check image quality and pose visibility")
        
        if self.diagnostic_results.get('feature_stats', {}).get('valid_features', 0) == 0:
            issues_found.append("No valid features extracted")
            recommendations.append("Review feature extraction code and keypoint quality")
        
        if self.diagnostic_results.get('class_balance', {}).get('imbalance_ratio', 1) > 5:
            issues_found.append("Severe class imbalance")
            recommendations.append("Balance your dataset or use class weights in training")
        
        # Print results
        if issues_found:
            print("❌ ISSUES FOUND:")
            for i, issue in enumerate(issues_found, 1):
                print(f"  {i}. {issue}")
            
            print("\n💡 RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec}")
        else:
            print("✓ No major issues found - data looks ready for training!")
        
        print(f"\nNext steps:")
        if issues_found:
            print("  1. Fix the issues above")
            print("  2. Re-run this diagnostic")
            print("  3. Once clean, proceed with neural network training")
        else:
            print("  1. Proceed with neural network training")
            print("  2. Monitor training metrics for overfitting")
            print("  3. Test on validation set")

# Usage function
def diagnose_stance_training_data(stance_frames_folder, model_manager):
    """Main function to diagnose stance training data issues"""
    diagnostic = StanceDataDiagnostic(model_manager)
    results = diagnostic.diagnose_training_data(stance_frames_folder)
    return results

# Example usage:
"""
from model_manager import ModelManager
model_manager = ModelManager()

# Run comprehensive diagnostic
results = diagnose_stance_training_data("stance_frames", model_manager)
"""