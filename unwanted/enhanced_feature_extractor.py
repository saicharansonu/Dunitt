"""
Enhanced Feature Extractor for LSTM Exercise Classification
Extracts comprehensive features from keypoints matching training data structure
"""

import numpy as np
import math

class EnhancedFeatureExtractor:
    """Extract enhanced features from keypoints matching training CSV structure"""
    
    def __init__(self):
        """Initialize feature extractor"""
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Joint indices for easier access
        self.joint_idx = {name: i for i, name in enumerate(self.joint_names)}
    
    def extract_enhanced_features(self, keypoints):
        """
        Extract all enhanced features from keypoints
        Returns dictionary with feature names matching CSV columns
        """
        if keypoints is None or len(keypoints) < 17:
            return None
        
        try:
            features = {}
            
            # Add basic keypoint coordinates and confidence scores
            for i, joint_name in enumerate(self.joint_names):
                if i < len(keypoints):
                    features[f"{joint_name}_x"] = float(keypoints[i][0])
                    features[f"{joint_name}_y"] = float(keypoints[i][1])
                    features[f"{joint_name}_conf"] = float(keypoints[i][2]) if keypoints.shape[1] > 2 else 1.0
                else:
                    features[f"{joint_name}_x"] = 0.0
                    features[f"{joint_name}_y"] = 0.0
                    features[f"{joint_name}_conf"] = 0.0
            
            # Extract joint angles
            self._extract_joint_angles(keypoints, features)
            
            # Extract posture features
            self._extract_posture_features(keypoints, features)
            
            # Extract distance features
            self._extract_distance_features(keypoints, features)
            
            # Extract spatial relationships
            self._extract_spatial_features(keypoints, features)
            
            # Extract movement indicators
            self._extract_movement_indicators(keypoints, features)
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def _get_point(self, keypoints, joint_name):
        """Get keypoint coordinates by joint name"""
        idx = self.joint_idx[joint_name]
        if idx < len(keypoints):
            return np.array([keypoints[idx][0], keypoints[idx][1]])
        return None
    
    def _calculate_angle(self, point1, point2, point3):
        """Calculate angle at point2 formed by point1-point2-point3"""
        if any(p is None for p in [point1, point2, point3]):
            return 0.5  # Default normalized angle
        
        vector1 = point1 - point2
        vector2 = point3 - point2
        
        # Handle zero vectors
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        if norm1 == 0 or norm2 == 0:
            return 0.5
        
        cos_angle = np.dot(vector1, vector2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        
        # Normalize to 0-1
        return angle_rad / np.pi
    
    def _calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        if point1 is None or point2 is None:
            return 0.0
        return np.linalg.norm(point1 - point2)
    
    def _extract_joint_angles(self, keypoints, features):
        """Extract joint angles"""
        # Elbow angles
        left_shoulder = self._get_point(keypoints, 'left_shoulder')
        left_elbow = self._get_point(keypoints, 'left_elbow')
        left_wrist = self._get_point(keypoints, 'left_wrist')
        features['left_elbow_angle'] = self._calculate_angle(left_shoulder, left_elbow, left_wrist)
        
        right_shoulder = self._get_point(keypoints, 'right_shoulder')
        right_elbow = self._get_point(keypoints, 'right_elbow')
        right_wrist = self._get_point(keypoints, 'right_wrist')
        features['right_elbow_angle'] = self._calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        # Shoulder angles (torso-shoulder-elbow)
        left_hip = self._get_point(keypoints, 'left_hip')
        right_hip = self._get_point(keypoints, 'right_hip')
        torso_center = (left_hip + right_hip) / 2 if left_hip is not None and right_hip is not None else None
        
        if torso_center is not None:
            features['left_shoulder_angle'] = self._calculate_angle(torso_center, left_shoulder, left_elbow)
            features['right_shoulder_angle'] = self._calculate_angle(torso_center, right_shoulder, right_elbow)
        else:
            features['left_shoulder_angle'] = 0.5
            features['right_shoulder_angle'] = 0.5
        
        # Knee angles
        left_knee = self._get_point(keypoints, 'left_knee')
        left_ankle = self._get_point(keypoints, 'left_ankle')
        features['left_knee_angle'] = self._calculate_angle(left_hip, left_knee, left_ankle)
        
        right_knee = self._get_point(keypoints, 'right_knee')
        right_ankle = self._get_point(keypoints, 'right_ankle')
        features['right_knee_angle'] = self._calculate_angle(right_hip, right_knee, right_ankle)
        
        # Armpit angles (shoulder-torso-arm)
        if torso_center is not None:
            features['left_armpit_angle'] = self._calculate_angle(left_shoulder, torso_center, left_elbow)
            features['right_armpit_angle'] = self._calculate_angle(right_shoulder, torso_center, right_elbow)
        else:
            features['left_armpit_angle'] = 0.5
            features['right_armpit_angle'] = 0.5
        
        # Arm spread angle
        if left_elbow is not None and right_elbow is not None and torso_center is not None:
            features['arm_spread_angle'] = self._calculate_angle(left_elbow, torso_center, right_elbow)
        else:
            features['arm_spread_angle'] = 0.5
        
        # Hip-knee-ankle angles
        features['left_hip_knee_ankle_angle'] = self._calculate_angle(left_hip, left_knee, left_ankle)
        features['right_hip_knee_ankle_angle'] = self._calculate_angle(right_hip, right_knee, right_ankle)
        
        # Average leg angle
        features['avg_leg_angle'] = (features['left_hip_knee_ankle_angle'] + features['right_hip_knee_ankle_angle']) / 2
        
        # Arm vertical angles
        if left_shoulder is not None and left_elbow is not None:
            vertical_vector = np.array([0, 1])  # Pointing down
            arm_vector = left_elbow - left_shoulder
            if np.linalg.norm(arm_vector) > 0:
                cos_angle = np.dot(arm_vector, vertical_vector) / np.linalg.norm(arm_vector)
                features['left_arm_vertical_angle'] = np.arccos(np.clip(cos_angle, -1, 1)) / np.pi
            else:
                features['left_arm_vertical_angle'] = 0.5
        else:
            features['left_arm_vertical_angle'] = 0.5
        
        if right_shoulder is not None and right_elbow is not None:
            vertical_vector = np.array([0, 1])
            arm_vector = right_elbow - right_shoulder
            if np.linalg.norm(arm_vector) > 0:
                cos_angle = np.dot(arm_vector, vertical_vector) / np.linalg.norm(arm_vector)
                features['right_arm_vertical_angle'] = np.arccos(np.clip(cos_angle, -1, 1)) / np.pi
            else:
                features['right_arm_vertical_angle'] = 0.5
        else:
            features['right_arm_vertical_angle'] = 0.5
        
        features['avg_arm_vertical_angle'] = (features['left_arm_vertical_angle'] + features['right_arm_vertical_angle']) / 2
    
    def _extract_posture_features(self, keypoints, features):
        """Extract posture-related features"""
        left_hip = self._get_point(keypoints, 'left_hip')
        right_hip = self._get_point(keypoints, 'right_hip')
        left_knee = self._get_point(keypoints, 'left_knee')
        right_knee = self._get_point(keypoints, 'right_knee')
        left_shoulder = self._get_point(keypoints, 'left_shoulder')
        right_shoulder = self._get_point(keypoints, 'right_shoulder')
        
        # Hip flexion angles (torso bend)
        if left_hip is not None and left_knee is not None and left_shoulder is not None:
            torso_vector = left_shoulder - left_hip
            thigh_vector = left_knee - left_hip
            features['left_hip_flexion'] = self._calculate_angle(left_shoulder, left_hip, left_knee)
        else:
            features['left_hip_flexion'] = 0.5
        
        if right_hip is not None and right_knee is not None and right_shoulder is not None:
            features['right_hip_flexion'] = self._calculate_angle(right_shoulder, right_hip, right_knee)
        else:
            features['right_hip_flexion'] = 0.5
        
        features['avg_hip_flexion'] = (features['left_hip_flexion'] + features['right_hip_flexion']) / 2
        
        # Posture classification (standing vs sitting)
        hip_knee_dist = 0
        if left_hip is not None and left_knee is not None:
            hip_knee_dist += self._calculate_distance(left_hip, left_knee)
        if right_hip is not None and right_knee is not None:
            hip_knee_dist += self._calculate_distance(right_hip, right_knee)
        hip_knee_dist /= 2
        
        # Normalized posture indicators (0-1)
        if hip_knee_dist > 100:  # Standing threshold
            features['posture_standing'] = min(1.0, hip_knee_dist / 200)
            features['posture_sitting'] = 1.0 - features['posture_standing']
        else:  # Sitting
            features['posture_sitting'] = min(1.0, (100 - hip_knee_dist) / 100)
            features['posture_standing'] = 1.0 - features['posture_sitting']
    
    def _extract_distance_features(self, keypoints, features):
        """Extract distance-based features"""
        left_wrist = self._get_point(keypoints, 'left_wrist')
        right_wrist = self._get_point(keypoints, 'right_wrist')
        left_shoulder = self._get_point(keypoints, 'left_shoulder')
        right_shoulder = self._get_point(keypoints, 'right_shoulder')
        left_elbow = self._get_point(keypoints, 'left_elbow')
        right_elbow = self._get_point(keypoints, 'right_elbow')
        
        # Shoulder center
        if left_shoulder is not None and right_shoulder is not None:
            shoulder_center = (left_shoulder + right_shoulder) / 2
            
            # Wrist to shoulder center distances
            features['left_wrist_to_shoulder_center_dist'] = self._calculate_distance(left_wrist, shoulder_center) if left_wrist is not None else 0.0
            features['right_wrist_to_shoulder_center_dist'] = self._calculate_distance(right_wrist, shoulder_center) if right_wrist is not None else 0.0
            features['avg_wrist_to_shoulder_center_dist'] = (features['left_wrist_to_shoulder_center_dist'] + features['right_wrist_to_shoulder_center_dist']) / 2
            
            # Shoulder width
            features['shoulder_width'] = self._calculate_distance(left_shoulder, right_shoulder)
        else:
            features['left_wrist_to_shoulder_center_dist'] = 0.0
            features['right_wrist_to_shoulder_center_dist'] = 0.0
            features['avg_wrist_to_shoulder_center_dist'] = 0.0
            features['shoulder_width'] = 0.0
        
        # Wrist to own shoulder distances
        features['left_wrist_to_left_shoulder_dist'] = self._calculate_distance(left_wrist, left_shoulder) if left_wrist is not None and left_shoulder is not None else 0.0
        features['right_wrist_to_right_shoulder_dist'] = self._calculate_distance(right_wrist, right_shoulder) if right_wrist is not None and right_shoulder is not None else 0.0
        
        # Torso center for elbow distances
        left_hip = self._get_point(keypoints, 'left_hip')
        right_hip = self._get_point(keypoints, 'right_hip')
        if left_hip is not None and right_hip is not None:
            torso_center = (left_hip + right_hip) / 2
            features['left_elbow_torso_distance'] = self._calculate_distance(left_elbow, torso_center) if left_elbow is not None else 0.0
            features['right_elbow_torso_distance'] = self._calculate_distance(right_elbow, torso_center) if right_elbow is not None else 0.0
            features['avg_elbow_torso_distance'] = (features['left_elbow_torso_distance'] + features['right_elbow_torso_distance']) / 2
        else:
            features['left_elbow_torso_distance'] = 0.0
            features['right_elbow_torso_distance'] = 0.0
            features['avg_elbow_torso_distance'] = 0.0
        
        # Arms close to body indicator
        elbow_threshold = 80  # pixels
        left_close = 1.0 if features['left_elbow_torso_distance'] < elbow_threshold else 0.0
        right_close = 1.0 if features['right_elbow_torso_distance'] < elbow_threshold else 0.0
        features['arms_close_to_body'] = (left_close + right_close) / 2
    
    def _extract_spatial_features(self, keypoints, features):
        """Extract spatial relationship features"""
        left_elbow = self._get_point(keypoints, 'left_elbow')
        right_elbow = self._get_point(keypoints, 'right_elbow')
        left_wrist = self._get_point(keypoints, 'left_wrist')
        right_wrist = self._get_point(keypoints, 'right_wrist')
        left_shoulder = self._get_point(keypoints, 'left_shoulder')
        right_shoulder = self._get_point(keypoints, 'right_shoulder')
        
        # Spread measurements
        features['elbow_spread'] = self._calculate_distance(left_elbow, right_elbow) if left_elbow is not None and right_elbow is not None else 0.0
        features['wrist_spread'] = self._calculate_distance(left_wrist, right_wrist) if left_wrist is not None and right_wrist is not None else 0.0
        
        # Ratios
        shoulder_width = features.get('shoulder_width', 1.0)
        if shoulder_width > 0:
            features['elbow_to_shoulder_width_ratio'] = features['elbow_spread'] / shoulder_width
            features['wrist_to_shoulder_width_ratio'] = features['wrist_spread'] / shoulder_width
        else:
            features['elbow_to_shoulder_width_ratio'] = 0.0
            features['wrist_to_shoulder_width_ratio'] = 0.0
        
        if features['elbow_spread'] > 0:
            features['wrist_to_elbow_spread_ratio'] = features['wrist_spread'] / features['elbow_spread']
        else:
            features['wrist_to_elbow_spread_ratio'] = 0.0
        
        # Height relationships
        if left_shoulder is not None and right_shoulder is not None:
            avg_shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
            
            # Wrist height relative to shoulders
            if left_wrist is not None and right_wrist is not None:
                avg_wrist_y = (left_wrist[1] + right_wrist[1]) / 2
                features['wrist_height_relative_to_shoulders'] = (avg_shoulder_y - avg_wrist_y) / 100  # Normalized
            else:
                features['wrist_height_relative_to_shoulders'] = 0.0
            
            # Elbow height relative to shoulders
            if left_elbow is not None and right_elbow is not None:
                avg_elbow_y = (left_elbow[1] + right_elbow[1]) / 2
                features['elbow_height_relative_to_shoulders'] = (avg_shoulder_y - avg_elbow_y) / 100  # Normalized
            else:
                features['elbow_height_relative_to_shoulders'] = 0.0
        else:
            features['wrist_height_relative_to_shoulders'] = 0.0
            features['elbow_height_relative_to_shoulders'] = 0.0
        
        # Symmetry measures
        if left_shoulder is not None and right_shoulder is not None:
            features['shoulder_height_symmetry'] = 1.0 - abs(left_shoulder[1] - right_shoulder[1]) / 50  # Normalized
        else:
            features['shoulder_height_symmetry'] = 0.5
        
        left_hip = self._get_point(keypoints, 'left_hip')
        right_hip = self._get_point(keypoints, 'right_hip')
        if left_hip is not None and right_hip is not None:
            features['hip_height_symmetry'] = 1.0 - abs(left_hip[1] - right_hip[1]) / 50  # Normalized
        else:
            features['hip_height_symmetry'] = 0.5
    
    def _extract_movement_indicators(self, keypoints, features):
        """Extract movement and pose indicators"""
        nose = self._get_point(keypoints, 'nose')
        left_shoulder = self._get_point(keypoints, 'left_shoulder')
        right_shoulder = self._get_point(keypoints, 'right_shoulder')
        left_wrist = self._get_point(keypoints, 'left_wrist')
        right_wrist = self._get_point(keypoints, 'right_wrist')
        
        # View angle indicators (front vs side view)
        if left_shoulder is not None and right_shoulder is not None:
            shoulder_width = self._calculate_distance(left_shoulder, right_shoulder)
            # Wider shoulders indicate more frontal view
            features['front_view'] = min(1.0, shoulder_width / 200)
            features['side_view'] = 1.0 - features['front_view']
        else:
            features['front_view'] = 0.5
            features['side_view'] = 0.5
        
        # Nose-shoulder offset (head position)
        if nose is not None and left_shoulder is not None and right_shoulder is not None:
            shoulder_center = (left_shoulder + right_shoulder) / 2
            offset = abs(nose[0] - shoulder_center[0])
            features['nose_shoulder_offset'] = min(1.0, offset / 100)
        else:
            features['nose_shoulder_offset'] = 0.0
        
        # Elbow-shoulder horizontal separation
        if left_shoulder is not None and right_shoulder is not None:
            left_elbow = self._get_point(keypoints, 'left_elbow')
            right_elbow = self._get_point(keypoints, 'right_elbow')
            
            if left_elbow is not None and right_elbow is not None:
                shoulder_center_x = (left_shoulder[0] + right_shoulder[0]) / 2
                elbow_center_x = (left_elbow[0] + right_elbow[0]) / 2
                features['elbow_shoulder_horizontal_separation'] = abs(elbow_center_x - shoulder_center_x) / 100
            else:
                features['elbow_shoulder_horizontal_separation'] = 0.0
        else:
            features['elbow_shoulder_horizontal_separation'] = 0.0
        
        # Wrist center offset
        if left_wrist is not None and right_wrist is not None and left_shoulder is not None and right_shoulder is not None:
            wrist_center_x = (left_wrist[0] + right_wrist[0]) / 2
            shoulder_center_x = (left_shoulder[0] + right_shoulder[0]) / 2
            features['wrist_center_offset'] = abs(wrist_center_x - shoulder_center_x) / 100
        else:
            features['wrist_center_offset'] = 0.0
        
        # Movement indicators for specific exercises
        # Tricep movement indicator (elbows close to body, wrists moving)
        arms_close = features.get('arms_close_to_body', 0.0)
        wrist_movement = features.get('wrist_height_relative_to_shoulders', 0.0)
        features['tricep_movement_indicator'] = arms_close * abs(wrist_movement)
        
        # Shoulder press indicator (arms wide, wrists above shoulders)
        arms_wide = 1.0 - arms_close
        wrists_high = max(0, wrist_movement)  # Positive means above shoulders
        features['shoulder_press_movement_indicator'] = arms_wide * wrists_high
        
        # Wrist-shoulder height alignment
        if left_wrist is not None and left_shoulder is not None and right_wrist is not None and right_shoulder is not None:
            left_alignment = 1.0 - abs(left_wrist[1] - left_shoulder[1]) / 50
            right_alignment = 1.0 - abs(right_wrist[1] - right_shoulder[1]) / 50
            features['wrist_shoulder_height_alignment'] = (left_alignment + right_alignment) / 2
        else:
            features['wrist_shoulder_height_alignment'] = 0.0
        
        # Ensure all values are valid floats
        for key, value in features.items():
            if not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
                features[key] = 0.5  # Safe default