"""
Keypoint Sequence Visualization Tool
Analyzes and visualizes skeletal sequences from the CSV dataset
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import cv2

# COCO keypoint pairs for skeleton connections
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),  # nose to eyes
    (1, 3), (2, 4),  # eyes to ears
    (0, 5), (0, 6),  # nose to shoulders
    (5, 6),          # shoulders
    (5, 7), (7, 9),  # left arm
    (6, 8), (8, 10), # right arm
    (5, 11), (6, 12),# shoulders to hips
    (11, 12),        # hips
    (11, 13), (13, 15), # left leg
    (12, 14), (14, 16)  # right leg
]

def load_csv_dataset(csv_path='exercise_dataset.csv'):
    """Load dataset from CSV"""
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} sequences")
    return df

def denormalize_keypoints(normalized_kp, frame_width=640, frame_height=480):
    """
    Convert normalized keypoints back to pixel coordinates for visualization
    
    Args:
        normalized_kp: Flattened array of normalized keypoints (51 values: 17 keypoints * 3)
        frame_width: Width to denormalize to
        frame_height: Height to denormalize to
    
    Returns:
        Array of shape (17, 3) with (x, y, confidence)
    """
    # Reshape from flat array to keypoints
    keypoints = normalized_kp.reshape(17, 3)
    
    # Denormalize x, y coordinates
    # The original normalization was relative to body center and proportions
    # For visualization, we'll scale to a standard frame size
    denormalized = keypoints.copy()
    
    # Scale x coordinates to frame width (centered)
    denormalized[:, 0] = (keypoints[:, 0] + 1) * frame_width / 2
    denormalized[:, 1] = (keypoints[:, 1] + 1) * frame_height / 2
    
    return denormalized

def visualize_skeleton(ax, keypoints, title="", show_confidence=True):
    """
    Draw skeleton on matplotlib axis
    
    Args:
        ax: Matplotlib axis
        keypoints: Array of shape (17, 3) with (x, y, confidence)
        title: Title for the subplot
        show_confidence: Whether to color by confidence
    """
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)  # Inverted y-axis (image coordinates)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=8)
    ax.axis('off')
    
    # Draw skeleton connections
    for connection in SKELETON_CONNECTIONS:
        kp1, kp2 = keypoints[connection[0]], keypoints[connection[1]]
        
        # Check if both keypoints are valid
        if kp1[2] > 0 and kp2[2] > 0:  # confidence > 0
            # Color based on average confidence
            avg_conf = (kp1[2] + kp2[2]) / 2
            if show_confidence:
                color = plt.cm.RdYlGn(avg_conf)  # Red to Green based on confidence
            else:
                color = 'blue'
            
            ax.plot([kp1[0], kp2[0]], [kp1[1], kp2[1]], 
                   color=color, linewidth=2, alpha=0.7)
    
    # Draw keypoints
    for i, kp in enumerate(keypoints):
        if kp[2] > 0:  # confidence > 0
            if show_confidence:
                color = plt.cm.RdYlGn(kp[2])
            else:
                color = 'red'
            
            ax.scatter(kp[0], kp[1], c=[color], s=30, alpha=0.8, edgecolors='black', linewidths=1)
            
            # Add keypoint index
            ax.text(kp[0]+5, kp[1]-5, str(i), fontsize=6, color='black')

def visualize_sequence(sequence_data, max_frames=None):
    """
    Visualize all frames in a sequence on a single figure
    
    Args:
        sequence_data: Dictionary with sequence information from CSV row
        max_frames: Maximum number of frames to display (None = all)
    """
    # Parse keypoints
    keypoints_sequence = np.array(json.loads(sequence_data['keypoints_sequence']))
    
    num_frames = len(keypoints_sequence)
    display_frames = min(num_frames, max_frames) if max_frames else num_frames
    
    print(f"\nSequence Info:")
    print(f"  Video: {sequence_data['video_filename']}")
    print(f"  Exercise: {sequence_data['exercise']}")
    print(f"  Muscle Group: {sequence_data['muscle_group']}")
    print(f"  Total Frames: {num_frames}")
    print(f"  Displaying: {display_frames} frames")
    
    # Calculate grid size
    cols = min(5, display_frames)  # Max 5 columns
    rows = (display_frames + cols - 1) // cols
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    fig.suptitle(f"{sequence_data['exercise']} - {sequence_data['video_filename']}", 
                 fontsize=14, fontweight='bold')
    
    # Flatten axes array for easier indexing
    if display_frames == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten() if display_frames > 1 else np.array([axes])
    
    # Select frames to display (evenly spaced if limiting)
    if max_frames and num_frames > max_frames:
        frame_indices = np.linspace(0, num_frames-1, max_frames, dtype=int)
    else:
        frame_indices = range(num_frames)
    
    # Plot each frame
    for idx, frame_idx in enumerate(frame_indices):
        frame_keypoints = keypoints_sequence[frame_idx]
        denormalized = denormalize_keypoints(frame_keypoints)
        
        visualize_skeleton(axes[idx], denormalized, 
                          title=f"Frame {frame_idx+1}/{num_frames}",
                          show_confidence=True)
    
    # Hide unused subplots
    for idx in range(display_frames, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()

def analyze_dataset_statistics(df):
    """Print dataset statistics"""
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nTotal sequences: {len(df)}")
    
    print("\nSequences per exercise:")
    for exercise in df['exercise'].unique():
        count = len(df[df['exercise'] == exercise])
        print(f"  {exercise}: {count} sequences")
    
    print("\nSequence length statistics:")
    lengths = df['sequence_length'].values
    print(f"  Min length: {lengths.min()} frames")
    print(f"  Max length: {lengths.max()} frames")
    print(f"  Mean length: {lengths.mean():.1f} frames")
    print(f"  Median length: {np.median(lengths):.1f} frames")
    
    # Check for very short sequences (potential issues)
    short_sequences = df[df['sequence_length'] < 10]
    if len(short_sequences) > 0:
        print(f"\n⚠️  WARNING: {len(short_sequences)} sequences have < 10 frames")
        print("    Short sequences may indicate poor keypoint detection")

def interactive_sequence_browser(df):
    """Browse through sequences interactively"""
    print("\n" + "="*60)
    print("INTERACTIVE SEQUENCE BROWSER")
    print("="*60)
    
    exercises = df['exercise'].unique()
    
    while True:
        print("\nAvailable exercises:")
        for i, ex in enumerate(exercises):
            count = len(df[df['exercise'] == ex])
            print(f"  {i+1}. {ex} ({count} sequences)")
        print(f"  {len(exercises)+1}. Exit")
        
        try:
            choice = input("\nSelect exercise (number): ").strip()
            if not choice:
                continue
            
            choice = int(choice)
            
            if choice == len(exercises) + 1:
                break
            
            if 1 <= choice <= len(exercises):
                selected_exercise = exercises[choice-1]
                exercise_df = df[df['exercise'] == selected_exercise]
                
                print(f"\n{selected_exercise} sequences ({len(exercise_df)} total):")
                for i, (idx, row) in enumerate(exercise_df.head(20).iterrows()):
                    print(f"  {i+1}. {row['video_filename']} ({row['sequence_length']} frames)")
                
                if len(exercise_df) > 20:
                    print(f"  ... and {len(exercise_df)-20} more")
                
                seq_choice = input(f"\nSelect sequence (1-{min(20, len(exercise_df))}) or 'b' for back: ").strip()
                
                if seq_choice.lower() == 'b':
                    continue
                
                try:
                    seq_idx = int(seq_choice) - 1
                    if 0 <= seq_idx < len(exercise_df):
                        selected_row = exercise_df.iloc[seq_idx]
                        
                        max_frames_input = input("Max frames to display (press Enter for all): ").strip()
                        max_frames = int(max_frames_input) if max_frames_input else None
                        
                        visualize_sequence(selected_row, max_frames=max_frames)
                except ValueError:
                    print("Invalid input")
            else:
                print("Invalid choice")
                
        except ValueError:
            print("Invalid input")
        except KeyboardInterrupt:
            print("\nExiting...")
            break

def quick_inspect_all_exercises(df, frames_per_sequence=5):
    """Show first sequence from each exercise"""
    print("\n" + "="*60)
    print("QUICK INSPECTION: First sequence from each exercise")
    print("="*60)
    
    exercises = df['exercise'].unique()
    
    for exercise in exercises:
        exercise_df = df[df['exercise'] == exercise]
        first_sequence = exercise_df.iloc[0]
        
        print(f"\nShowing {exercise}...")
        visualize_sequence(first_sequence, max_frames=frames_per_sequence)
        
        proceed = input("Press Enter for next exercise, or 'q' to quit: ").strip()
        if proceed.lower() == 'q':
            break

# Main execution
if __name__ == "__main__":
    # Load dataset
    CSV_PATH = r'exercise_dataset.csv'
    
    try:
        df = load_csv_dataset(CSV_PATH)
        
        # Show statistics
        analyze_dataset_statistics(df)
        
        print("\n" + "="*60)
        print("VISUALIZATION OPTIONS")
        print("="*60)
        print("1. Quick inspect (first sequence from each exercise)")
        print("2. Browse sequences interactively")
        print("3. Inspect specific sequence by index")
        print("4. Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            quick_inspect_all_exercises(df, frames_per_sequence=8)
        
        elif choice == '2':
            interactive_sequence_browser(df)
        
        elif choice == '3':
            seq_idx = int(input("Enter sequence index (0-{}): ".format(len(df)-1)))
            if 0 <= seq_idx < len(df):
                max_frames = input("Max frames to display (press Enter for all): ").strip()
                max_frames = int(max_frames) if max_frames else None
                visualize_sequence(df.iloc[seq_idx], max_frames=max_frames)
            else:
                print("Invalid index")
        
        else:
            print("Exiting...")
    
    except FileNotFoundError:
        print(f"Error: CSV file not found at {CSV_PATH}")
        print("Please update CSV_PATH in the script or create the dataset first")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()