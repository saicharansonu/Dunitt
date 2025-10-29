# Multi-Camera Exercise Tracker with Face Recognition

A comprehensive system for tracking exercise activities across multiple cameras with person re-identification and face recognition capabilities.

## 🏗️ Project Structure

### Core Components

1. **`config.py`** - Configuration settings and constants
   - Model paths and device settings
   - Video paths and camera configurations
   - Processing parameters and thresholds
   - Directory management

2. **`model_manager.py`** - AI Model Management
   - Detection model (MMDetection)
   - Pose estimation model (MMPose)
   - Person Re-identification model (TorchReID)
   - Model initialization and management

3. **`face_recognition_manager.py`** - Face Recognition System
   - DeepFace integration for face recognition
   - Face-to-person ID mapping
   - Background worker for cam1 face recognition
   - Recognition result management

4. **`reid_tracker.py`** - Person Re-identification and Tracking
   - Cross-camera person tracking using ReID embeddings
   - SORT tracker integration
   - Global ID assignment and management
   - Gallery management for person crops

5. **`exercise_tracker.py`** - Exercise Counting and Metrics
   - Step counting integration
   - Arm exercise tracking
   - Set-based exercise detection
   - Metrics aggregation and management

6. **`utils.py`** - Utility Functions
   - Image processing utilities
   - Geometric calculations
   - Grid layout creation
   - Visualization helpers

7. **`camera_processor.py`** - Camera Frame Processing
   - Single camera frame processing pipeline
   - Detection, tracking, and pose estimation integration
   - Exercise counting coordination
   - Frame annotation and visualization

8. **`results_manager.py`** - Results Processing and Export
   - CSV export functionality
   - Statistics calculation
   - Results aggregation
   - Processing summary generation

9. **`video_manager.py`** - Video Input/Output Management
   - Camera initialization and management
   - FPS control and frame skipping
   - Video recording functionality
   - Resource cleanup

10. **`main.py`** - Main System Controller
    - System orchestration
    - Background worker management
    - Main processing loop
    - User interface and shutdown handling

## 🚀 Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

### Required Files
- `entry_lines.json` - Entry line definitions for each camera
- `trackers.py` - SORT tracker implementation
- `pose_counter.py` - Step counting logic
- `arm_counter.py` - Arm exercise counting logic

### Running the System
```bash
python main.py
```

### Configuration
Update `config.py` with your specific:
- Model paths
- Video file paths
- Face recognition database path
- Processing parameters

## 🎯 Key Features

### Multi-Camera Processing
- **5 FPS Processing**: Maintains consistent 5 FPS across all cameras
- **Background CAM1 Tracking**: CAM1 runs in background for face recognition
- **Grid Display**: Cameras 2-6 displayed in 2x3 grid layout

### Person Tracking
- **Global ID Assignment**: Consistent person IDs across cameras
- **ReID Integration**: Cross-camera person matching using embeddings
- **Entry Line Filtering**: Only track persons beyond entry lines

### Face Recognition
- **DeepFace Integration**: Automatic face recognition using database
- **Real-time Processing**: Continuous face recognition on CAM1
- **Name Display**: Shows recognized names instead of ID numbers

### Exercise Tracking
- **Step Counting**: Automated step counting with pose estimation
- **Arm Exercise Detection**: Comprehensive arm exercise tracking
- **Set-based Counting**: Distinguishes exercise sets from casual movements
- **Multi-metric Tracking**: Steps, reps, sets, and exercise types

### Data Export
- **CSV Reports**: Multiple CSV files with comprehensive metrics
- **Face Recognition Mapping**: Person-to-name associations
- **Combined Metrics**: Integrated step and exercise data
- **Processing Statistics**: System performance and recognition rates

## 🔧 System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Config.py     │────│  ModelManager    │────│   VideoManager  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│FaceRecognition  │────│   ReIDTracker    │────│ CameraProcessor │
│    Manager      │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ ExerciseTracker │────│     Utils        │────│ ResultsManager  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  ▼
                        ┌─────────────────┐
                        │     main.py     │
                        │ (System Controller)
                        └─────────────────┘
```

## 🎮 Controls
- **'q'**: Quit main window and shutdown system
- **'f'**: Close face recognition window (processing continues)
- **'r'**: Refresh and display current face recognition mappings

## 📊 Output Files
- `step_counts_with_face_recognition.csv`
- `arm_exercise_with_face_recognition.csv`
- `combined_exercise_metrics_with_faces.csv`
- `face_recognition_mappings.csv`
- `steps_counter.mp4` (recorded video output)

## 🔍 Key Improvements Over Original Code

1. **Modular Design**: Clear separation of concerns with focused classes
2. **Maintainable**: Easy to modify individual components without affecting others
3. **Extensible**: Simple to add new cameras, exercises, or recognition methods
4. **Robust Error Handling**: Better error management across components
5. **Resource Management**: Proper cleanup and resource management
6. **Configuration Management**: Centralized configuration system
7. **Threading Safety**: Proper thread management for background workers

## 🛠️ Customization

### Adding New Cameras
1. Update `Config.VIDEO_PATHS` in `config.py`
2. Modify grid layout in `utils.py`
3. Update entry lines in `entry_lines.json`

### Adding New Exercise Types
1. Extend `arm_counter.py` with new exercise detection
2. Update `exercise_tracker.py` metrics handling
3. Modify visualization in `utils.py`

### Changing Processing Parameters
1. Update thresholds in `config.py`
2. Modify FPS settings in `Config.TARGET_FPS`
3. Adjust confidence thresholds for detection/recognition

This modular architecture maintains the exact same 5fps processing logic while providing a clean, maintainable codebase that's easy to understand and extend.
