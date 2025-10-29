"""
Frame-by-Frame Joint Angle Calculator
Calculate angles for every frame in the keypoint sequence
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def reshape_keypoints(flattened_keypoints):
    """Convert flattened 51-value array to 17x3 keypoints"""
    return np.array(flattened_keypoints).reshape(17, 3)

def is_keypoint_valid(keypoint, conf_threshold=0.3):
    """Check if keypoint is valid"""
    if len(keypoint) < 3:
        return False
    return keypoint[2] >= conf_threshold and keypoint[0] > 0 and keypoint[1] > 0

def calculate_angle_3points(p1, p2, p3):
    """
    Calculate angle at p2 formed by p1-p2-p3
    p1, p2, p3 are keypoints with [x, y, confidence]
    Returns angle in degrees
    """
    try:
        # Extract x, y coordinates
        p1, p2, p3 = np.array(p1[:2]), np.array(p2[:2]), np.array(p3[:2])
        
        # Create vectors from center point p2
        v1 = p1 - p2  # Vector from p2 to p1
        v2 = p3 - p2  # Vector from p2 to p3
        
        # Calculate angle using dot product
        dot_product = np.dot(v1, v2)
        norms = np.linalg.norm(v1) * np.linalg.norm(v2)
        
        if norms == 0:
            return 0.0
        
        cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        return angle_deg
        
    except Exception as e:
        return 0.0

def calculate_single_frame_angles(keypoints_17x3):
    """
    Calculate all important angles for a single frame
    keypoints_17x3: numpy array of shape (17, 3) with [x, y, confidence]
    Returns: dictionary of angles
    """
    # COCO-17 keypoint indices
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    
    angles = {}
    
    # 1. LEFT ELBOW ANGLE (shoulder-elbow-wrist)
    if all(is_keypoint_valid(keypoints_17x3[i]) for i in [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]):
        angles['left_elbow'] = calculate_angle_3points(
            keypoints_17x3[LEFT_SHOULDER], 
            keypoints_17x3[LEFT_ELBOW], 
            keypoints_17x3[LEFT_WRIST]
        )
    else:
        angles['left_elbow'] = 0.0
    
    # 2. RIGHT ELBOW ANGLE (shoulder-elbow-wrist)
    if all(is_keypoint_valid(keypoints_17x3[i]) for i in [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]):
        angles['right_elbow'] = calculate_angle_3points(
            keypoints_17x3[RIGHT_SHOULDER], 
            keypoints_17x3[RIGHT_ELBOW], 
            keypoints_17x3[RIGHT_WRIST]
        )
    else:
        angles['right_elbow'] = 0.0
    
    # 3. LEFT SHOULDER ANGLE (hip-shoulder-elbow)
    if all(is_keypoint_valid(keypoints_17x3[i]) for i in [LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW]):
        angles['left_shoulder'] = calculate_angle_3points(
            keypoints_17x3[LEFT_HIP], 
            keypoints_17x3[LEFT_SHOULDER], 
            keypoints_17x3[LEFT_ELBOW]
        )
    else:
        angles['left_shoulder'] = 0.0
    
    # 4. RIGHT SHOULDER ANGLE (hip-shoulder-elbow)
    if all(is_keypoint_valid(keypoints_17x3[i]) for i in [RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW]):
        angles['right_shoulder'] = calculate_angle_3points(
            keypoints_17x3[RIGHT_HIP], 
            keypoints_17x3[RIGHT_SHOULDER], 
            keypoints_17x3[RIGHT_ELBOW]
        )
    else:
        angles['right_shoulder'] = 0.0
    
    return angles

def calculate_sequence_angles(keypoint_sequence):
    """
    Calculate angles for entire sequence of keypoints
    keypoint_sequence: list/array where each element is flattened keypoints (51 values)
    Returns: dictionary with angle sequences
    """
    angle_sequences = {
        'left_elbow': [],
        'right_elbow': [],
        'left_shoulder': [],
        'right_shoulder': []
    }
    
    print(f"  Calculating angles for {len(keypoint_sequence)} frames...")
    
    for frame_idx, frame_keypoints in enumerate(keypoint_sequence):
        # Reshape flattened keypoints to 17x3
        keypoints_17x3 = reshape_keypoints(frame_keypoints)
        
        # Calculate angles for this frame
        frame_angles = calculate_single_frame_angles(keypoints_17x3)
        
        # Store angles
        for angle_name in angle_sequences.keys():
            angle_sequences[angle_name].append(frame_angles[angle_name])
    
    # Convert lists to numpy arrays
    for angle_name in angle_sequences.keys():
        angle_sequences[angle_name] = np.array(angle_sequences[angle_name])
    
    return angle_sequences

def add_angles_to_dataframe(df, keypoints_column='keypoints'):
    """
    Add angle sequences to your dataframe
    df: your pandas dataframe
    keypoints_column: name of column containing keypoint sequences
    """
    print(f"Adding angle calculations to {len(df)} rows...")
    
    # Initialize new columns
    angle_columns = ['left_elbow_angles', 'right_elbow_angles', 'left_shoulder_angles', 'right_shoulder_angles']
    for col in angle_columns:
        df[col] = None
    
    for idx, row in df.iterrows():
        print(f"Processing row {idx + 1}/{len(df)}: {row['video_file']}")
        
        keypoint_sequence = row[keypoints_column]
        
        if keypoint_sequence is not None and len(keypoint_sequence) > 0:
            # Calculate angles for the entire sequence
            angle_sequences = calculate_sequence_angles(keypoint_sequence)
            
            # Add to dataframe
            df.at[idx, 'left_elbow_angles'] = angle_sequences['left_elbow']
            df.at[idx, 'right_elbow_angles'] = angle_sequences['right_elbow']
            df.at[idx, 'left_shoulder_angles'] = angle_sequences['left_shoulder']
            df.at[idx, 'right_shoulder_angles'] = angle_sequences['right_shoulder']
            
            print(f"  ✓ Angles calculated - Left elbow range: {angle_sequences['left_elbow'].min():.1f}° to {angle_sequences['left_elbow'].max():.1f}°")
        else:
            print(f"  ✗ No valid keypoints found")
    
    print("✅ Angle calculation completed!")
    return df

def analyze_angle_changes(df, exercise_type=None):
    """
    Analyze how angles change during exercises
    df: dataframe with angle columns
    exercise_type: specific exercise to analyze (optional)
    """
    if exercise_type:
        df_filtered = df[df['exercise'] == exercise_type]
        print(f"\nAnalyzing angle changes for: {exercise_type}")
    else:
        df_filtered = df
        print("\nAnalyzing angle changes for all exercises")
    
    print("=" * 50)
    
    for idx, row in df_filtered.iterrows():
        if row['left_elbow_angles'] is not None:
            left_elbow = row['left_elbow_angles']
            right_elbow = row['right_elbow_angles']
            
            print(f"\nVideo: {row['video_file']} ({row['exercise']})")
            print(f"  Left elbow:  {left_elbow.min():.1f}° → {left_elbow.max():.1f}° (range: {left_elbow.max()-left_elbow.min():.1f}°)")
            print(f"  Right elbow: {right_elbow.min():.1f}° → {right_elbow.max():.1f}° (range: {right_elbow.max()-right_elbow.min():.1f}°)")
            
            if len(left_elbow) > 1:
                left_change = np.std(left_elbow)
                right_change = np.std(right_elbow)
                print(f"  Variation:   Left: {left_change:.1f}°, Right: {right_change:.1f}°")

def plot_angle_sequences(df, row_index, save_plot=True):
    """
    Plot angle sequences for a specific video
    df: dataframe with angle columns
    row_index: which row to plot
    """
    row = df.iloc[row_index]
    
    if row['left_elbow_angles'] is None:
        print("No angle data found for this row")
        return
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get frame indices
    frames = range(len(row['left_elbow_angles']))
    
    # Plot left elbow
    ax1.plot(frames, row['left_elbow_angles'], 'b-', linewidth=2, label='Left Elbow')
    ax1.set_title('Left Elbow Angle Over Time')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Angle (degrees)')
    ax1.grid(True)
    ax1.set_ylim(0, 180)
    
    # Plot right elbow
    ax2.plot(frames, row['right_elbow_angles'], 'r-', linewidth=2, label='Right Elbow')
    ax2.set_title('Right Elbow Angle Over Time')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Angle (degrees)')
    ax2.grid(True)
    ax2.set_ylim(0, 180)
    
    # Plot left shoulder
    ax3.plot(frames, row['left_shoulder_angles'], 'g-', linewidth=2, label='Left Shoulder')
    ax3.set_title('Left Shoulder Angle Over Time')
    ax3.set_xlabel('Frame')
    ax3.set_ylabel('Angle (degrees)')
    ax3.grid(True)
    ax3.set_ylim(0, 180)
    
    # Plot right shoulder
    ax4.plot(frames, row['right_shoulder_angles'], 'm-', linewidth=2, label='Right Shoulder')
    ax4.set_title('Right Shoulder Angle Over Time')
    ax4.set_xlabel('Frame')
    ax4.set_ylabel('Angle (degrees)')
    ax4.grid(True)
    ax4.set_ylim(0, 180)
    
    plt.suptitle(f'Joint Angles - {row["video_file"]} ({row["exercise"]})', fontsize=16)
    plt.tight_layout()
    
    if save_plot:
        plt.savefig(f'angle_plot_row_{row_index}.png', dpi=300, bbox_inches='tight')
    
    plt.show()

def create_angle_features_for_ml(df, sequence_length=30):
    """
    Create ML-ready features from angle sequences
    df: dataframe with angle columns
    sequence_length: fixed length for sequences
    """
    X = []
    y = []
    
    print(f"Creating ML features with sequence_length={sequence_length}")
    
    for idx, row in df.iterrows():
        if row['left_elbow_angles'] is not None:
            # Get all angle sequences
            left_elbow = row['left_elbow_angles']
            right_elbow = row['right_elbow_angles']
            left_shoulder = row['left_shoulder_angles']
            right_shoulder = row['right_shoulder_angles']
            
            # Combine all angles for each frame
            combined_angles = []
            min_length = min(len(left_elbow), len(right_elbow), len(left_shoulder), len(right_shoulder))
            
            for frame_idx in range(min_length):
                frame_angles = [
                    left_elbow[frame_idx],
                    right_elbow[frame_idx], 
                    left_shoulder[frame_idx],
                    right_shoulder[frame_idx]
                ]
                combined_angles.append(frame_angles)
            
            combined_angles = np.array(combined_angles)
            
            # Handle variable sequence lengths
            if len(combined_angles) >= sequence_length:
                # Take multiple overlapping windows
                for i in range(0, len(combined_angles) - sequence_length + 1, 5):
                    window = combined_angles[i:i + sequence_length]
                    X.append(window.flatten())  # Shape: (sequence_length * 4,)
                    y.append(row['exercise'])
            else:
                # Pad shorter sequences
                padded = np.zeros((sequence_length, 4))
                padded[:len(combined_angles)] = combined_angles
                X.append(padded.flatten())
                y.append(row['exercise'])
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Created {len(X)} samples with {X.shape[1]} features each")
    return X, y

# Example usage
def example_usage():
    """Example of how to use these functions"""
    print("Example Usage:")
    print("=" * 40)
    
    # 1. Load your dataframe
    print("1. Load your dataframe:")
    print("   df = pd.read_pickle('your_exercise_data.pkl')")
    
    # 2. Add angles
    print("\n2. Add angle calculations:")
    print("   df_with_angles = add_angles_to_dataframe(df)")
    
    # 3. Analyze changes
    print("\n3. Analyze angle changes:")
    print("   analyze_angle_changes(df_with_angles, 'bicep_curls')")
    
    # 4. Plot specific video
    print("\n4. Plot angles for specific video:")
    print("   plot_angle_sequences(df_with_angles, row_index=0)")
    
    # 5. Create ML features
    print("\n5. Create ML features:")
    print("   X, y = create_angle_features_for_ml(df_with_angles)")
    print("   # Then train your model with X, y")

if __name__ == "__main__":
    example_usage()