import numpy as np
import math

class CCTVStepCounter:
    def __init__(self, 
                 leg_thresh=15.0,            # Further reduced threshold
                 x_movement_thresh=15.0,    # Further reduced horizontal movement
                 min_step_interval=5,       # Allow faster step detection
                 confidence_thresh=0.5,     # Much lower confidence threshold
                 max_hip_ankle_ratio=2.5):  # Maximum hip-ankle distance ratio
        
        self.leg_thresh = leg_thresh
        self.x_movement_thresh = x_movement_thresh
        self.min_step_interval = min_step_interval
        self.confidence_thresh = confidence_thresh
        self.max_hip_ankle_ratio = max_hip_ankle_ratio
        self.person_states = {}
        
    def _init_person(self, person_id):
        """Initialize tracking state for a new person"""
        self.person_states[person_id] = {
            # Left foot tracking
            "left_prev_y": None,
            "left_prev_x": None,
            "left_dir": None,
            "left_peak_y": None,
            
            # Right foot tracking
            "right_prev_y": None,
            "right_prev_x": None,
            "right_dir": None,
            "right_peak_y": None,
            
            # Step counting
            "leg_steps": 0,
            "last_step_foot": None,
            "frames_since_last_step": 0,
            
            # Hip reference for normalization
            "hip_center_y": None,
            "person_height": None,
            
            # Smoothing
            "left_ankle_history": [],
            "right_ankle_history": [],
            "history_size": 3
        }
    
    def _is_keypoint_valid(self, keypoint):
        """Check if keypoint is valid - very lenient for CCTV"""
        if len(keypoint) < 2:
            return False
        # Just check if coordinates are non-zero (ignore confidence for now)
        return keypoint[0] > 0 and keypoint[1] > 0
    
    def _smooth_position(self, history, new_pos, max_size=3):
        """Simple moving average for position smoothing"""
        history.append(new_pos)
        if len(history) > max_size:
            history.pop(0)
        return sum(history) / len(history)
    
    def _calculate_lower_body_metrics(self, keypoints):
        """Return hip center y and person height (hip-to-ankle) for step normalization"""
        try:
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            left_ankle = keypoints[15]
            right_ankle = keypoints[16]

            if (self._is_keypoint_valid(left_hip) and 
                self._is_keypoint_valid(right_hip)):

                # Hip center Y
                hip_center_y = (left_hip[1] + right_hip[1]) / 2

                # Height reference = hip center â†’ average ankle
                if self._is_keypoint_valid(left_ankle) and self._is_keypoint_valid(right_ankle):
                    ankle_center_y = (left_ankle[1] + right_ankle[1]) / 2
                    person_height = abs(hip_center_y - ankle_center_y)
                else:
                    person_height = None

                return hip_center_y, person_height
        except:
            pass

        return None, None

    def _validate_leg_keypoints(self, left_ankle, right_ankle, left_hip, right_hip):
        """Additional validation to ensure these are actually legs, not arms"""
        # Check that ankles are below hips
        if left_ankle[1] < left_hip[1] or right_ankle[1] < right_hip[1]:
            return False  # Ankles above hips - probably misidentified
        
        # Check reasonable leg spread
        ankle_distance = abs(left_ankle[0] - right_ankle[0])
        hip_distance = abs(left_hip[0] - right_hip[0])
        
        # Legs shouldn't spread more than 3x hip width
        if ankle_distance > hip_distance * 3:
            return False
        
        return True
    
    # In the _detect_step method, add vertical movement validation
    def _detect_step(self, foot, ankle_y, ankle_x, hip_y, state):
        """Detect step for a specific foot using simplified algorithm"""
        foot_key = f"{foot}_"
        prev_y = state.get(f"{foot_key}prev_y")
        prev_x = state.get(f"{foot_key}prev_x")
        
        # Smooth the ankle position
        history_key = f"{foot}_ankle_history"
        smooth_y = self._smooth_position(state[history_key], ankle_y)
        
        step_detected = False
        
        if prev_y is not None and prev_x is not None:
            delta_y = smooth_y - prev_y
            delta_x = abs(ankle_x - prev_x)
            
            # FIX 1: Ensure ankle is BELOW hip
            if ankle_y <= hip_y:  
                state[f"{foot_key}prev_y"] = smooth_y
                state[f"{foot_key}prev_x"] = ankle_x
                return False
            
            ankle_hip_distance = abs(ankle_y - hip_y)
            expected_leg_length = state.get("person_height", 100)
            
            if expected_leg_length is not None:
                min_leg_extension = expected_leg_length * 0.3
                max_leg_extension = expected_leg_length * 1.3  # FIX 2: Add maximum
            else:
                min_leg_extension = 50
                max_leg_extension = 250
            
            # FIX 3: Add max_leg_extension check
            if (abs(delta_y) > self.leg_thresh and 
                delta_x > self.x_movement_thresh and
                ankle_hip_distance > min_leg_extension and
                ankle_hip_distance < max_leg_extension and  # NEW
                state["frames_since_last_step"] >= self.min_step_interval and
                state["last_step_foot"] != foot):
                
                step_detected = True
                state["leg_steps"] += 1
                state["last_step_foot"] = foot
                state["frames_since_last_step"] = 0
        
        state[f"{foot_key}prev_y"] = smooth_y
        state[f"{foot_key}prev_x"] = ankle_x
        
        return step_detected

    def update(self, person_id: str, keypoints: np.ndarray):
        """Main update function for step counting"""
        if person_id not in self.person_states:
            self._init_person(person_id)
        
        state = self.person_states[person_id]
        state["frames_since_last_step"] += 1
        
        #print(f"[STEP_DEBUG] Person {person_id}: Processing frame")

        try:
            # Get required keypoints
            left_ankle = keypoints[15]   # Left ankle
            right_ankle = keypoints[16]  # Right ankle
            left_hip = keypoints[11]     # Left hip
            right_hip = keypoints[12]    # Right hip
            
            #print(f"[STEP_DEBUG] Person {person_id}: Left ankle: {left_ankle}")
            #print(f"[STEP_DEBUG] Person {person_id}: Right ankle: {right_ankle}")
            #print(f"[STEP_DEBUG] Person {person_id}: Left hip: {left_hip}")
            #print(f"[STEP_DEBUG] Person {person_id}: Right hip: {right_hip}")
            
            # Validate keypoints with debug
            valid_keypoints = [self._is_keypoint_valid(kp) for kp in [left_ankle, right_ankle, left_hip, right_hip]]
            #print(f"[STEP_DEBUG] Person {person_id}: Valid keypoints: {valid_keypoints}")
            
            # Add after keypoint validation
            if not self._validate_leg_keypoints(left_ankle, right_ankle, left_hip, right_hip):
                return {"steps": state["leg_steps"], "reps": 0, "status": "invalid_leg_position"}
            
            if not all(valid_keypoints):
                print(f"[STEP_DEBUG] Person {person_id}: Invalid keypoints - skipping")
                return {"steps": state["leg_steps"], "reps": 0, "status": "invalid_keypoints"}
            
            # Check for overlapping ankles
            ankle_distance = np.linalg.norm(np.array(left_ankle[:2]) - np.array(right_ankle[:2]))
            if state.get("person_height") is not None and ankle_distance < state["person_height"] * 0.1:
                #print(f"[STEP_DEBUG] Person {person_id}: Skipping due to overlapping ankles (dist: {ankle_distance:.1f})")
                return {"steps": state["leg_steps"], "reps": 0, "status": "ankle_overlap"}


            # Calculate person metrics for normalization
            hip_center_y, person_height = self._calculate_lower_body_metrics(keypoints)
            if hip_center_y is not None:
                state["hip_center_y"] = hip_center_y
                state["person_height"] = person_height
            
            # Use hip center or average of hips
            reference_hip_y = state.get("hip_center_y", (left_hip[1] + right_hip[1]) / 2)
            #print(f"[STEP_DEBUG] Person {person_id}: Reference hip Y: {reference_hip_y:.1f}")
            
            # Detect steps for both feet
            #print(f"[STEP_DEBUG] Person {person_id}: Detecting left foot steps...")
            left_step = self._detect_step("left", left_ankle[1], left_ankle[0], reference_hip_y, state)
            
            #print(f"[STEP_DEBUG] Person {person_id}: Detecting right foot steps...")
            right_step = self._detect_step("right", right_ankle[1], right_ankle[0], reference_hip_y, state)
            
            #print(f"[STEP_DEBUG] Person {person_id}: Left step: {left_step}, Right step: {right_step}")
            #print(f"[STEP_DEBUG] Person {person_id}: Total steps so far: {state['leg_steps']}")
            
            # Calculate walking speed (steps per second)
            walking_speed = 0
            if state["frames_since_last_step"] > 0 and state["leg_steps"] > 0:
                walking_speed = (state["leg_steps"] / (state["frames_since_last_step"] + 1)) * 5
            
            return {
                "steps": state["leg_steps"],
                "reps": 0,  # Added for compatibility - not tracking reps
                "walking_speed": walking_speed,
                "status": "tracking",
                "last_step_foot": state["last_step_foot"]
            }
            
        except Exception as e:
            print(f"[Error] Person ID {person_id}: {e}")
            import traceback
            traceback.print_exc()
            return {"steps": state["leg_steps"], "reps": 0, "status": "error", "error": str(e)}
    
    def get_person_stats(self, person_id):
        """Get detailed statistics for a person"""
        if person_id not in self.person_states:
            return None
        
        state = self.person_states[person_id]
        return {
            "total_steps": state["leg_steps"],
            "last_step_foot": state["last_step_foot"],
            "frames_since_last_step": state["frames_since_last_step"],
            "person_height": state.get("person_height", "unknown")
        }
    
    def reset_person(self, person_id):
        """Reset tracking for a specific person"""
        if person_id in self.person_states:
            del self.person_states[person_id]
    
    def reset_all(self):
        """Reset all tracking data"""
        self.person_states = {}

# Usage example for CCTV system
# def process_cctv_frame(step_counter, frame_data):
#     """
#     Process a single frame from CCTV
#     frame_data should be a dict with person_id -> keypoints mapping
#     """
#     results = {}
    
#     for person_id, keypoints in frame_data.items():
#         if keypoints is not None:
#             result = step_counter.update(person_id, keypoints)
#             results[person_id] = result
    
#     return results

def process_cctv_frame(step_counter, frame_data_list):
    """
    frame_data_list: list of (person_id, keypoints)
    Handles duplicate person_ids by keeping the most visible one.
    """
    results = {}
    id_entries = {}

    # Step 1: Gather all detections per ID
    for person_id, keypoints in frame_data_list:
        if person_id not in id_entries:
            id_entries[person_id] = []
        id_entries[person_id].append(keypoints)

    # Step 2: Pick most visible per ID
    filtered_entries = {}
    for person_id, keypoints_list in id_entries.items():
        if len(keypoints_list) == 1:
            filtered_entries[person_id] = keypoints_list[0]
        else:
            print(f"[WARNING] Duplicate ID detected: {person_id} with {len(keypoints_list)} instances")
            best_index = 0
            lowest_y = float('inf')
            for i, kp in enumerate(keypoints_list):
                if kp is not None and len(kp) >= 1 and kp[0][1] > 0:
                    y = kp[0][1]  # Nose Y
                    if y < lowest_y:
                        lowest_y = y
                        best_index = i
            filtered_entries[person_id] = keypoints_list[best_index]

    # Step 3: Run step counter on filtered data
    for person_id, keypoints in filtered_entries.items():
        if keypoints is not None:
            result = step_counter.update(person_id, keypoints)
            results[person_id] = result

    return results



