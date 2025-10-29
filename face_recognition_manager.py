"""
Complete Face recognition management system with secure persistent encodings
File: face_recognition_manager.py (COMPLETE VERSION - REPLACE YOUR EXISTING FILE)
"""
import os
import cv2
import time
import threading
from collections import deque
from datetime import datetime
from deepface import DeepFace
from trackers import SORTTracker
from mmdet.apis import inference_detector
from mmengine.registry import init_default_scope
from supervision import Detections
import numpy as np
from config import Config

# Import the secure persistent face manager
try:
    from persistent_face_manager import SecurePersistentFaceEncodingManager
    SECURE_FACE_MANAGER_AVAILABLE = True
except ImportError:
    print("⚠️ SecurePersistentFaceEncodingManager not available")
    SECURE_FACE_MANAGER_AVAILABLE = False

class FaceRecognitionManager:
    """Manages face recognition functionality with secure persistent encodings"""
    
    def __init__(self, model_manager, utils, reid_tracker=None, use_persistent_cache=True, encryption_password=None):
        self.model_manager = model_manager
        self.utils = utils
        self.reid_tracker = reid_tracker  # Shared ReID tracker
        self.face_recognition_results = {}
        self.face_recognition_lock = threading.Lock()
        self.global_id_to_username = {}
        self.username_to_global_id = {}
        self.face_detection_active = True
        
        # SECURE PERSISTENT FACE ENCODING SUPPORT
        self.use_persistent_cache = use_persistent_cache and SECURE_FACE_MANAGER_AVAILABLE
        self.persistent_face_manager = None
        
        if self.use_persistent_cache:
            print("🔐 Initializing secure persistent face encoding cache...")
            self._initialize_secure_face_manager(encryption_password)
        else:
            if not SECURE_FACE_MANAGER_AVAILABLE:
                print("⚠️ Secure face manager not available - using traditional DeepFace")
            else:
                print("⚠️ Using traditional DeepFace recognition (persistent cache disabled)")
        
        print(f"[FACE] Initialized with {'SHARED' if reid_tracker else 'STANDALONE'} ReID gallery")
    
    def _initialize_secure_face_manager(self, encryption_password):
            """Initialize the secure persistent face manager with proper error handling"""
            try:
                # Use Config paths for consistency
                from pathlib import Path
                from config import Config
                
                # Use paths from Config (which are now local)
                source_dir = Path(Config.DATABASE_PATH)
                cache_dir = Path(Config.ENCRYPTED_CACHE_PATH)
                
                # Create directories if they don't exist
                if not source_dir.exists():
                    print(f"📁 Creating faces directory: {source_dir}")
                    source_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Create sample structure with UTF-8 encoding
                    sample_readme = source_dir / "README.txt"
                    readme_content = """Face Database Directory Structure:

    faces/
    ├── person1/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    ├── person2/
    │   ├── image1.png
    │   └── image2.jpg

    Instructions:
    1. Create a subdirectory for each person
    2. Place 1-3 clear face photos in each person's directory
    3. Use descriptive person names as directory names
    4. Supported formats: .jpg, .jpeg, .png, .bmp, .tiff
    """
                    with open(sample_readme, 'w', encoding='utf-8') as f:
                        f.write(readme_content)
                
                # Create cache directory
                cache_dir.mkdir(exist_ok=True, mode=0o700)
                
                print(f"📁 Using local project directories:")
                print(f"   Face Images: {source_dir.absolute()}")
                print(f"   Encrypted Cache: {cache_dir.absolute()}")
                
                # Initialize secure persistent face encoding manager
                self.persistent_face_manager = SecurePersistentFaceEncodingManager(
                    known_faces_dir=str(source_dir),
                    encodings_cache_dir=str(cache_dir),
                    encryption_password=encryption_password,
                    auto_update=True,
                    cache_expiry_days=30
                )
                
                # Get cache information
                cache_info = self.persistent_face_manager.get_cache_info()
                print(f"🔒 Secure cache status: {cache_info.get('status', 'unknown')}")
                
                if cache_info.get('status') == 'cached':
                    print(f"   ✅ Cache age: {cache_info.get('age_days', 0)} days")
                    print(f"   ✅ Total encodings: {cache_info.get('total_encodings', 0)}")
                    print(f"   ✅ Unique people: {cache_info.get('unique_people', 0)}")
                    print(f"   ✅ Cache size: {cache_info.get('cache_size_mb', 0):.1f} MB")
                    print(f"   🔐 Encryption: {cache_info.get('encryption_enabled', False)}")
                elif cache_info.get('status') == 'no_cache':
                    print("   🔄 Building secure face encodings for the first time...")
                else:
                    print(f"   ⚠️ Cache status: {cache_info}")
                
                print("✅ Secure persistent face encoding system ready!")
                
            except Exception as e:
                print(f"❌ Failed to initialize secure persistent face encoding: {e}")
                print(f"🔍 Error details: {str(e)}")
                import traceback
                traceback.print_exc()
                print("⚠️ Falling back to traditional DeepFace recognition")
                self.persistent_face_manager = None
                self.use_persistent_cache = False
                
    def recognize_face_in_crop(self, crop, global_id):
        """Recognize face in person crop using secure persistent encodings or fallback to DeepFace"""
        try:
            # OPTION 1: Use secure persistent face encodings (if available)
            if self.persistent_face_manager:
                return self._recognize_with_persistent_encodings(crop, global_id)
            
            # OPTION 2: Fallback to original DeepFace method
            else:
                return self._recognize_with_deepface(crop, global_id)
                
        except Exception as e:
            print(f"❌ Face recognition error for Global ID {global_id}: {e}")
            return None
    
    def _recognize_with_persistent_encodings(self, crop, global_id):
        """NEW: Recognize face using secure persistent face encodings"""
        try:
            import face_recognition
            
            # Extract face encoding from crop
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            face_encodings = face_recognition.face_encodings(rgb_crop)
            
            if len(face_encodings) == 0:
                return None
            
            # Use the first face encoding
            unknown_encoding = face_encodings[0]
            
            # Get known face encodings from persistent manager
            known_encodings, known_names = self.persistent_face_manager.get_encodings()
            
            if not known_encodings:
                return None
            
            # Compare with known faces
            matches = face_recognition.compare_faces(known_encodings, unknown_encoding, tolerance=0.6)
            face_distances = face_recognition.face_distance(known_encodings, unknown_encoding)
            
            if True in matches:
                # Find the best match
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    user_name = known_names[best_match_index]
                    confidence = 1.0 - face_distances[best_match_index]  # Convert distance to confidence
                    distance = face_distances[best_match_index]
                    
                    return {
                        "user_name": user_name,
                        "confidence": confidence,
                        "distance": distance,  # For compatibility with existing code
                        "bbox": None  # face_recognition doesn't provide bbox info
                    }
            
            return None
            
        except Exception as e:
            print(f"❌ Persistent face recognition error: {e}")
            # Fallback to DeepFace if persistent method fails
            return self._recognize_with_deepface(crop, global_id)
    
    def _recognize_with_deepface(self, crop, global_id):
        """ORIGINAL: Recognize face using DeepFace (fallback method)"""
        try:
            # Save crop temporarily
            temp_face_path = os.path.join(
                Config.FACE_RECOGNITION_TEMP_PATH, 
                f"face_{global_id}_{int(time.time())}.jpg"
            )
            cv2.imwrite(temp_face_path, crop)
            
            # Perform face recognition
            result = DeepFace.find(img_path=temp_face_path, db_path=Config.DATABASE_PATH)
            
            # Clean up temp file
            if os.path.exists(temp_face_path):
                os.remove(temp_face_path)
            
            if len(result) > 0 and len(result[0]) > 0:
                match = result[0].iloc[0]
                identity_path = match["identity"]
                user_name = os.path.basename(os.path.dirname(identity_path))
                distance = match["distance"]
                confidence = 1.0 - distance  # Convert distance to confidence
                
                return {
                    "user_name": user_name,
                    "confidence": confidence,
                    "distance": distance,
                    "bbox": (int(match['source_x']), int(match['source_y']), 
                            int(match['source_w']), int(match['source_h'])) if 'source_x' in match else None
                }
            else:
                return None
                
        except Exception as e:
            if "Face could not be detected" in str(e):
                pass  # Normal case, no face in crop
            else:
                print(f"❌ DeepFace recognition error for Global ID {global_id}: {e}")
            return None

    def update_face_recognition_mapping(self, global_id, user_name, confidence):
        """Update the global ID to username mapping"""
        with self.face_recognition_lock:
            # Check for conflicts before updating
            existing_username = self.global_id_to_username.get(global_id)
            if existing_username and existing_username != user_name:
                print(f"[FACE CONFLICT] Global ID {global_id}: '{existing_username}' -> '{user_name}'")
            
            # Update global_id to username mapping
            self.global_id_to_username[global_id] = user_name
            
            # Handle username conflicts across different global IDs
            if user_name in self.username_to_global_id and self.username_to_global_id[user_name] != global_id:
                old_global_id = self.username_to_global_id[user_name]
                print(f"[FACE MERGE] User '{user_name}' found with different Global IDs: {old_global_id} -> {global_id}")
                
                # If using shared ReID, merge the global IDs
                if self.reid_tracker:
                    self.reid_tracker.merge_global_ids(old_global_id, global_id)
                    print(f"[REID MERGE] Merged embeddings from Global ID {old_global_id} to {global_id}")
            
            self.username_to_global_id[user_name] = global_id
            
            # Update face recognition results
            self.face_recognition_results[global_id] = {
                "user_name": user_name,
                "confidence": confidence,
                "last_updated": datetime.now()
            }
            
            # Show which recognition method was used
            method = "SECURE-PERSISTENT" if self.persistent_face_manager else "DEEPFACE"
            print(f"✅ Face recognized ({method}): Global ID {global_id} -> '{user_name}' (confidence: {confidence:.3f})")

    def get_display_name(self, global_id):
        """Get display name for a global ID"""
        with self.face_recognition_lock:
            if global_id in self.global_id_to_username:
                return self.global_id_to_username[global_id]
            else:
                return f"ID:{global_id}"

    def face_recognition_worker_controlled(self, video_paths, current_ids, shutdown_check):
        """Background worker for face recognition with secure persistent encodings"""
        method_name = "SECURE-PERSISTENT" if self.persistent_face_manager else "DEEPFACE"
        print(f"🔍 Face Recognition Worker Started for cam1 - {method_name} MODE")

        cap = cv2.VideoCapture(video_paths["cam1"])
        if not cap.isOpened():
            print("❌ Failed to open cam1 for face recognition")
            return
            
        frame_count = 0
        match_queue = deque(maxlen=3)
        
        # Local face tracker for CAM1 only (for face detection)
        face_tracker = SORTTracker(minimum_iou_threshold=0.3, minimum_consecutive_frames=1)
        face_local_to_global = {}
        show_face_window = True
        recognition_interval = 10

        print(f"[FACE] Using database: {Config.DATABASE_PATH}")
        print(f"[FACE] Using SHARED ReID gallery with {len(self.reid_tracker.global_gallery_embeddings) if self.reid_tracker else 0} existing global IDs")
        
        # Show cache status for secure manager
        if self.persistent_face_manager:
            cache_info = self.get_cache_status()
            print(f"[FACE] Secure cache: {cache_info.get('status')} with {cache_info.get('total_encodings', 0)} encodings")

        while self.face_detection_active and not shutdown_check():
            ret, frame = cap.read()
            if not ret:
                if shutdown_check():
                    break
                time.sleep(0.1)
                continue

            frame_count += 1
            frame = self.utils.rotate_if_needed('cam1', frame)
            display_frame = frame.copy()

            try:
                # Run detection every 3 frames
                if frame_count % 3 == 0:
                    init_default_scope("mmdet")
                    result = inference_detector(self.model_manager.get_detection_model(), frame)
                    pred = result.pred_instances
                    bboxes_all = pred.bboxes.cpu().numpy()
                    scores = pred.scores.cpu().numpy()
                    labels = pred.labels.cpu().numpy()

                    person_mask = (labels == 0) & (scores >= Config.CONFIDENCE_THRESHOLD)
                    bboxes = bboxes_all[person_mask].astype(np.float32)
                    scores_filt = scores[person_mask]

                    if len(bboxes) > 0:
                        detections = Detections(
                            xyxy=bboxes, 
                            confidence=scores_filt, 
                            class_id=np.zeros(len(bboxes), dtype=int)
                        )
                        tracked = face_tracker.update(detections)

                        # Store all face detections for display
                        face_detections_for_display = []

                        for det, face_local_id in zip(tracked.xyxy, tracked.tracker_id):
                            x1, y1, x2, y2 = map(int, det)
                            crop = frame[y1:y2, x1:x2]
                            if crop.size == 0:
                                continue

                            # SHARED ReID MATCHING: Use shared gallery to find global ID
                            matched_global_id = None
                            
                            if face_local_id not in face_local_to_global:
                                if self.reid_tracker:
                                    # Extract ReID embedding from crop
                                    emb = self.reid_tracker.extract_embedding(crop)
                                    if emb is not None:
                                        # Match against SHARED global gallery from all cameras
                                        matched_global_id = self.reid_tracker.match_reid_global(emb)
                                        
                                        if matched_global_id:
                                            print(f"[FACE-REID MATCH] CAM1 face_local_id {face_local_id} matched to existing Global ID {matched_global_id}")
                                            face_local_to_global[face_local_id] = matched_global_id
                                            
                                            # Add this embedding to the shared gallery for CAM1
                                            if self.reid_tracker.global_crop_count[matched_global_id]["cam1"] < Config.MAX_GALLERY_EMB_PER_CAMERA:
                                                self.reid_tracker.global_gallery_embeddings[matched_global_id]["cam1"].append(emb)
                                                self.reid_tracker.save_reference_crop(matched_global_id, "cam1", crop)
                                                print(f"[GALLERY] Added CAM1 embedding for Global ID {matched_global_id}")
                                        else:
                                            # No match found - create new global ID using shared counter
                                            matched_global_id = self.reid_tracker.get_next_global_id()
                                            face_local_to_global[face_local_id] = matched_global_id
                                            
                                            # Add to shared gallery
                                            self.reid_tracker.global_gallery_embeddings[matched_global_id]["cam1"].append(emb)
                                            self.reid_tracker.save_reference_crop(matched_global_id, "cam1", crop)
                                            print(f"[NEW GLOBAL ID] CAM1 assigned new Global ID {matched_global_id} (from shared counter)")
                                else:
                                    # Fallback if no ReID tracker available
                                    print(f"[FACE] No ReID tracker available - skipping")
                                    continue
                            else:
                                matched_global_id = face_local_to_global[face_local_id]

                            if matched_global_id is None:
                                continue

                            # Get current display name for this person
                            current_display_name = self.get_display_name(matched_global_id)
                            
                            # Store detection info for display (always show current name)
                            detection_info = {
                                'bbox': (x1, y1, x2, y2),
                                'global_id': matched_global_id,
                                'display_name': current_display_name,
                                'face_recognition_result': None  # Will be filled by face recognition
                            }

                            # Face recognition processing - every Nth frame
                            if frame_count % recognition_interval == 0:
                                # Ensure crop is large enough for face detection
                                crop_h, crop_w = crop.shape[:2]
                                if crop_h < 50 or crop_w < 50:
                                    face_detections_for_display.append(detection_info)
                                    continue
                                
                                # UPDATED: Use the new recognize_face_in_crop method (handles both secure and DeepFace)
                                face_result = self.recognize_face_in_crop(crop, matched_global_id)
                                
                                if face_result:
                                    user_name = face_result["user_name"]
                                    confidence = face_result.get("confidence", 0.0)
                                    distance = face_result.get("distance", 1.0)

                                    # Use different thresholds for different methods
                                    threshold = 0.4 if self.persistent_face_manager else 0.6
                                    
                                    if (self.persistent_face_manager and confidence > threshold) or (not self.persistent_face_manager and distance < threshold):
                                        match_queue.append(user_name)
                                        consistent_match = match_queue.count(user_name) >= 2

                                        if consistent_match:
                                            final_confidence = confidence if self.persistent_face_manager else distance
                                            self.update_face_recognition_mapping(matched_global_id, user_name, final_confidence)
                                            # Update display name after recognition
                                            detection_info['display_name'] = user_name

                                        # Store face recognition result for display
                                        detection_info['face_recognition_result'] = {
                                            'user_name': user_name,
                                            'distance': distance,
                                            'confidence': confidence,
                                            'source_bbox': face_result.get("bbox")
                                        }
                                    else:
                                        match_queue.clear()
                                else:
                                    match_queue.clear()
                            
                            # Add detection to display list
                            face_detections_for_display.append(detection_info)

                        # NOW DRAW ALL DETECTIONS (outside the loop)
                        if show_face_window:
                            for detection in face_detections_for_display:
                                x1, y1, x2, y2 = detection['bbox']
                                global_id = detection['global_id']
                                display_name = detection['display_name']
                                face_result = detection['face_recognition_result']
                                
                                # Draw person bounding box
                                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                                
                                # Draw global ID and name
                                cv2.putText(display_frame, f"ID: {display_name}", (x1, y1 - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                                
                                # Draw face recognition result if available
                                if face_result and face_result.get('source_bbox'):
                                    sx, sy, sw, sh = face_result['source_bbox']
                                    user_name = face_result['user_name']
                                    confidence = face_result.get('confidence', 0.0)
                                    distance = face_result.get('distance', 1.0)
                                    
                                    # Draw face detection box
                                    cv2.rectangle(display_frame, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)
                                    
                                    # Draw recognized name and confidence (show confidence or distance based on method)
                                    if self.persistent_face_manager:
                                        cv2.putText(display_frame, f"{user_name} ({confidence:.2f})", (sx, sy - 30),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                    else:
                                        cv2.putText(display_frame, f"{user_name} ({distance:.2f})", (sx, sy - 30),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                
                                # If no face recognition yet, just show the ReID-based name
                                elif not face_result:
                                    cv2.putText(display_frame, f"Tracking: {display_name}", (x1, y1 - 30),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                    else:
                        if frame_count % 60 == 0:  # Print every 60 frames
                            print(f"[FACE] Frame {frame_count}: No persons detected")

            except Exception as e:
                print(f"❌ Face recognition worker error: {e}")

            # Handle window display (UPDATED window title to show method)
            window_title = f"🔍 Face Recognition - CAM1 (SHARED GALLERY - {method_name})"
            if show_face_window:
                cv2.imshow(window_title, display_frame)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('f'):
                    print(f"[INFO] Face recognition window closed by user (pressing 'f')")
                    show_face_window = False
                    cv2.destroyWindow(window_title)
                elif key == ord('r') and self.persistent_face_manager:
                    print("[INFO] Refreshing secure face cache (pressing 'r')")
                    self.refresh_face_cache()
                elif key == ord('b') and self.persistent_face_manager:
                    print("[INFO] Creating secure face cache backup (pressing 'b')")
                    backup_path = self.backup_face_cache()
                    if backup_path:
                        print(f"💾 Backup created: {backup_path}")
                
                # Check if window was closed by clicking X
                try:
                    prop = cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE)
                    if prop < 0:
                        show_face_window = False
                except cv2.error:
                    show_face_window = False
            else:
                time.sleep(0.033)
                
            # Check for shutdown more frequently
            if frame_count % 10 == 0 and shutdown_check():
                print("[FACE] Shutdown requested")
                break

        # Cleanup
        cap.release()
        if show_face_window:
            cv2.destroyWindow(window_title)
        print(f"🔍 Face Recognition Worker Stopped (SHARED GALLERY - {method_name})")

    # SECURE CACHE MANAGEMENT METHODS
    def refresh_face_cache(self):
        """Refresh the secure persistent face encoding cache"""
        if self.persistent_face_manager:
            print("🔄 Refreshing secure face encoding cache...")
            self.persistent_face_manager.refresh_encodings()
            cache_info = self.persistent_face_manager.get_cache_info()
            print(f"✅ Secure cache refreshed: {cache_info.get('total_encodings', 0)} encodings loaded")
        else:
            print("⚠️ Secure persistent cache not enabled")

    def add_new_person_to_cache(self, person_name, image_paths):
        """Add a new person to the secure persistent cache"""
        if self.persistent_face_manager:
            success = self.persistent_face_manager.add_new_person(person_name, image_paths)
            if success:
                print(f"✅ Added {person_name} to secure persistent face cache")
                return True
            else:
                print(f"❌ Failed to add {person_name} to secure cache")
                return False
        else:
            print("⚠️ Secure persistent cache not enabled")
            return False

    def get_cache_status(self):
        """Get detailed secure cache information"""
        if self.persistent_face_manager:
            return self.persistent_face_manager.get_cache_info()
        else:
            return {"status": "not_using_secure_cache"}

    def backup_face_cache(self):
        """Create backup of secure face encoding cache"""
        if self.persistent_face_manager:
            backup_path = self.persistent_face_manager.backup_cache()
            if backup_path:
                print(f"✅ Secure face cache backed up to: {backup_path}")
                return backup_path
        else:
            print("⚠️ Secure persistent cache not enabled")
        return None

    def clear_face_cache(self):
        """Clear the secure persistent face encoding cache"""
        if self.persistent_face_manager:
            self.persistent_face_manager.clear_cache()
            print("🗑️ Secure face encoding cache cleared")
        else:
            print("⚠️ Secure persistent cache not enabled")

    def change_encryption_password(self, new_password):
        """Change the encryption password for face encodings"""
        if self.persistent_face_manager:
            success = self.persistent_face_manager.change_encryption_password(new_password)
            if success:
                print("🔐 Encryption password changed successfully")
                return True
            else:
                print("❌ Failed to change encryption password")
                return False
        else:
            print("⚠️ Secure persistent cache not enabled")
            return False

    # EXISTING METHODS (unchanged)
    def get_username_mappings(self):
        """Get username mappings"""
        with self.face_recognition_lock:
            return self.global_id_to_username.copy(), self.username_to_global_id.copy()

    def stop_face_recognition(self):
        """Stop face recognition worker"""
        self.face_detection_active = False

    def get_face_recognition_results(self):
        """Get current face recognition results"""
        with self.face_recognition_lock:
            return self.face_recognition_results.copy()

    def print_face_recognition_statistics(self):
        """Print detailed face recognition statistics"""
        print("\n[FACE RECOGNITION STATISTICS]")
        print("=" * 50)
        
        # Show method being used
        method = "SECURE-PERSISTENT" if self.persistent_face_manager else "DEEPFACE"
        print(f"Recognition Method: {method}")
        
        # Show cache statistics if using secure method
        if self.persistent_face_manager:
            cache_info = self.get_cache_status()
            print(f"Cache Status: {cache_info.get('status')}")
            print(f"Total Encodings: {cache_info.get('total_encodings', 0)}")
            print(f"Unique People: {cache_info.get('unique_people', 0)}")
            print(f"Cache Size: {cache_info.get('cache_size_mb', 0):.1f} MB")
            print(f"Encryption: {'Enabled' if cache_info.get('encryption_enabled') else 'Disabled'}")
        
        # Show current mappings
        with self.face_recognition_lock:
            print(f"Current Mappings: {len(self.global_id_to_username)}")
            for global_id, username in sorted(self.global_id_to_username.items()):
                result = self.face_recognition_results.get(global_id, {})
                confidence = result.get('confidence', 0.0)
                last_updated = result.get('last_updated', 'Never')
                print(f"  Global ID {global_id} -> '{username}' (conf: {confidence:.3f}, updated: {last_updated})")
        
        print("=" * 50)