"""
Face Recognition Compatibility Adapter
Bridges Enhanced ReID Tracker with existing system components
"""

class FaceRecognitionCompatibilityAdapter:
    """Adapter to make EnhancedReIDTracker compatible with existing face recognition interfaces"""
    
    def __init__(self, enhanced_reid_tracker):
        self.enhanced_reid_tracker = enhanced_reid_tracker
    
    def get_face_recognition_results(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.get_face_recognition_results()
    
    def get_username_mappings(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.get_username_mappings()
    
    def get_face_recognition_statistics(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.get_face_recognition_statistics()
    
    @property
    def face_recognition_lock(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.face_recognition_lock
    
    @property
    def global_id_to_username(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.global_id_to_username
    
    @property
    def username_to_global_id(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.username_to_global_id
    
    def stop_face_recognition(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.stop_face_recognition()
    
    def print_face_recognition_statistics(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.print_face_recognition_stats()
    
    def get_display_name(self, global_id):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.get_display_name(global_id)
    
    def stop_face_recognition_worker(self):
        """Delegate to enhanced reid tracker"""
        return self.enhanced_reid_tracker.stop_face_recognition_worker()