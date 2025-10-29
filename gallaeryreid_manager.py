"""
Gallery-Based ReID Manager with Physical Folder Merging
Handles:
- Physical folder merging (not just runtime variables)
- Periodic merge checks for temporal mismatches
- Gallery as ground truth (survives power loss)
- Cam1-only folder cleanup/merging
- Merge history tracking in gallery
"""

import os
import json
import shutil
import threading
import time
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GalleryReIDManager:
    """
    Manages ReID merging with physical folder operations
    Gallery structure:
    gallery/
        id_{global_id}/
            cam1/          # Face crops
            cam2/          # Body crops
            cam3/          # Body crops
            metadata.json  # Contains merge history, face recognition status
    """
    
    def __init__(self, gallery_base_dir='gallery', similarity_threshold=0.85):
        self.gallery_base_dir = Path(gallery_base_dir)
        self.gallery_base_dir.mkdir(exist_ok=True)
        
        # Configuration
        self.similarity_threshold = similarity_threshold
        self.min_cam1_embeddings = 3  # Minimum cam1 embeddings to keep an ID
        
        # Runtime state (rebuilt from gallery on startup)
        self.global_embeddings = {}  # {global_id: {cam_id: [embeddings]}}
        self.merge_lock = threading.Lock()
        
        # Merge tracking (persisted in gallery metadata)
        self.merge_history_file = self.gallery_base_dir / 'merge_history.json'
        self.merge_history = self._load_merge_history()
        
        # Periodic merge configuration
        self.periodic_merge_interval = 120  # 5 minutes
        self.last_periodic_merge = time.time()
        self.periodic_merge_enabled = True
        self.merge_thread = None
        
        # Statistics
        self.stats = {
            'total_merges': 0,
            'cam1_only_cleaned': 0,
            'periodic_merges': 0,
            'manual_merges': 0
        }
        
        # Initialize from existing gallery
        self._rebuild_from_gallery()
        
        # Start periodic merge worker
        self._start_periodic_merge_worker()
        
        logger.info(f"GalleryReIDManager initialized with {len(self.global_embeddings)} global IDs")
    
    def _load_merge_history(self) -> Dict:
        """Load merge history from gallery"""
        if self.merge_history_file.exists():
            try:
                with open(self.merge_history_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load merge history: {e}")
        
        return {
            'merges': [],  # List of {source_id, target_id, timestamp, reason}
            'last_updated': None
        }
    
    def _save_merge_history(self):
        """Save merge history to gallery"""
        try:
            self.merge_history['last_updated'] = datetime.now().isoformat()
            with open(self.merge_history_file, 'w') as f:
                json.dump(self.merge_history, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save merge history: {e}")
    
    def _rebuild_from_gallery(self):
        """Rebuild runtime state from gallery folders (ground truth)"""
        logger.info("Rebuilding state from gallery...")
        
        self.global_embeddings.clear()
        
        for id_dir in self.gallery_base_dir.iterdir():
            if not id_dir.is_dir() or not id_dir.name.startswith('id_'):
                continue
            
            try:
                global_id = int(id_dir.name.replace('id_', ''))
            except ValueError:
                continue
            
            # Load embeddings from each camera folder
            cam_embeddings = {}
            for cam_dir in id_dir.iterdir():
                if not cam_dir.is_dir():
                    continue
                
                cam_id = cam_dir.name
                embeddings = self._load_embeddings_from_folder(cam_dir)
                
                if embeddings:
                    cam_embeddings[cam_id] = embeddings
            
            if cam_embeddings:
                self.global_embeddings[global_id] = cam_embeddings
        
        logger.info(f"Rebuilt {len(self.global_embeddings)} global IDs from gallery")
    
    def _load_embeddings_from_folder(self, folder: Path) -> List[np.ndarray]:
        """Load embeddings from .npy files in a folder"""
        embeddings = []
        
        for emb_file in folder.glob('*.npy'):
            try:
                emb = np.load(emb_file)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"Failed to load {emb_file}: {e}")
        
        return embeddings
    
    def _get_global_id_dir(self, global_id: int) -> Path:
        """Get directory path for a global ID"""
        return self.gallery_base_dir / f"id_{global_id}"
    
    def _get_metadata_path(self, global_id: int) -> Path:
        """Get metadata file path for a global ID"""
        return self._get_global_id_dir(global_id) / 'metadata.json'
    
    def _load_metadata(self, global_id: int) -> Dict:
        """Load metadata for a global ID"""
        metadata_path = self._get_metadata_path(global_id)
        
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load metadata for ID {global_id}: {e}")
        
        return {
            'global_id': global_id,
            'created_at': datetime.now().isoformat(),
            'merged_from': [],  # List of source IDs that were merged into this
            'face_recognition': None,  # {username, confidence, timestamp}
            'cameras_seen': [],
            'last_updated': None
        }
    
    def _save_metadata(self, global_id: int, metadata: Dict):
        """Save metadata for a global ID"""
        metadata_path = self._get_metadata_path(global_id)
        metadata['last_updated'] = datetime.now().isoformat()
        
        try:
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save metadata for ID {global_id}: {e}")
    
    def merge_global_ids(self, source_id: int, target_id: int, reason: str = "similarity") -> bool:
        """
        Merge source_id into target_id with PHYSICAL folder operations
        
        Steps:
        1. Merge runtime embeddings
        2. Move all physical folders from source to target
        3. Update metadata in target
        4. Delete source folder
        5. Record merge in history
        """
        with self.merge_lock:
            logger.info(f"Merging Global ID {source_id} -> {target_id} (reason: {reason})")
            
            source_dir = self._get_global_id_dir(source_id)
            target_dir = self._get_global_id_dir(target_id)
            
            if not source_dir.exists():
                logger.warning(f"Source ID {source_id} folder not found")
                return False
            
            if not target_dir.exists():
                logger.warning(f"Target ID {target_id} folder not found")
                return False
            
            try:
                # 1. Merge runtime embeddings
                if source_id in self.global_embeddings:
                    source_embs = self.global_embeddings[source_id]
                    
                    if target_id not in self.global_embeddings:
                        self.global_embeddings[target_id] = {}
                    
                    target_embs = self.global_embeddings[target_id]
                    
                    for cam_id, embs in source_embs.items():
                        if cam_id not in target_embs:
                            target_embs[cam_id] = []
                        target_embs[cam_id].extend(embs)
                
                # 2. Move physical folders
                for cam_dir in source_dir.iterdir():
                    if not cam_dir.is_dir():
                        continue
                    
                    cam_id = cam_dir.name
                    target_cam_dir = target_dir / cam_id
                    target_cam_dir.mkdir(exist_ok=True)
                    
                    # Move all files from source to target camera folder
                    for file_path in cam_dir.iterdir():
                        if file_path.is_file():
                            dest_path = target_cam_dir / file_path.name
                            
                            # Handle name conflicts by appending timestamp
                            if dest_path.exists():
                                stem = file_path.stem
                                suffix = file_path.suffix
                                timestamp = int(time.time() * 1000)
                                dest_path = target_cam_dir / f"{stem}_{timestamp}{suffix}"
                            
                            shutil.move(str(file_path), str(dest_path))
                    
                    logger.info(f"Moved {cam_id} folder from ID {source_id} to ID {target_id}")
                
                # 3. Update target metadata
                target_metadata = self._load_metadata(target_id)
                source_metadata = self._load_metadata(source_id)
                
                # Record source ID in merged_from list
                target_metadata['merged_from'].append({
                    'source_id': source_id,
                    'timestamp': datetime.now().isoformat(),
                    'reason': reason,
                    'source_metadata': source_metadata
                })
                
                # Merge cameras_seen
                source_cameras = set(source_metadata.get('cameras_seen', []))
                target_cameras = set(target_metadata.get('cameras_seen', []))
                target_metadata['cameras_seen'] = sorted(source_cameras | target_cameras)
                
                # Keep face recognition from target (or source if target doesn't have it)
                if not target_metadata.get('face_recognition') and source_metadata.get('face_recognition'):
                    target_metadata['face_recognition'] = source_metadata['face_recognition']
                
                self._save_metadata(target_id, target_metadata)
                
                # 4. Delete source folder
                shutil.rmtree(source_dir)
                logger.info(f"Deleted source folder for ID {source_id}")
                
                # Remove from runtime state
                if source_id in self.global_embeddings:
                    del self.global_embeddings[source_id]
                
                # 5. Record in merge history
                self.merge_history['merges'].append({
                    'source_id': source_id,
                    'target_id': target_id,
                    'timestamp': datetime.now().isoformat(),
                    'reason': reason
                })
                self._save_merge_history()
                
                # Update stats
                self.stats['total_merges'] += 1
                
                logger.info(f"Successfully merged ID {source_id} -> {target_id}")
                return True
                
            except Exception as e:
                logger.error(f"Failed to merge ID {source_id} -> {target_id}: {e}")
                import traceback
                traceback.print_exc()
                return False
    
    def find_similar_global_ids(self, threshold: Optional[float] = None) -> List[Tuple[int, int, float]]:
        """
        Find pairs of global IDs that should be merged based on embedding similarity
        
        Returns:
            List of (id1, id2, similarity_score) tuples
        """
        if threshold is None:
            threshold = self.similarity_threshold
        
        similar_pairs = []
        global_ids = list(self.global_embeddings.keys())
        
        for i, id1 in enumerate(global_ids):
            for id2 in global_ids[i+1:]:
                similarity = self._compute_cross_id_similarity(id1, id2)
                
                if similarity >= threshold:
                    similar_pairs.append((id1, id2, similarity))
        
        # Sort by similarity (highest first)
        similar_pairs.sort(key=lambda x: x[2], reverse=True)
        
        return similar_pairs
    
    def _compute_cross_id_similarity(self, id1: int, id2: int) -> float:
        """
        Compute similarity between two global IDs across all cameras
        Returns average similarity across common cameras
        """
        if id1 not in self.global_embeddings or id2 not in self.global_embeddings:
            return 0.0
        
        embs1 = self.global_embeddings[id1]
        embs2 = self.global_embeddings[id2]
        
        # Find common cameras
        common_cams = set(embs1.keys()) & set(embs2.keys())
        
        if not common_cams:
            return 0.0
        
        similarities = []
        
        for cam_id in common_cams:
            cam_embs1 = embs1[cam_id]
            cam_embs2 = embs2[cam_id]
            
            # Compute pairwise similarities
            for e1 in cam_embs1:
                for e2 in cam_embs2:
                    sim = self._cosine_similarity(e1, e2)
                    similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def cleanup_cam1_only_folders(self, min_embeddings: Optional[int] = None) -> List[int]:
        """
        Clean up or merge global ID folders that only have cam1 data
        
        Strategy:
        1. If cam1-only ID has < min_embeddings: try to merge with closest ID
        2. If no good merge candidate: delete the folder
        
        Returns:
            List of cleaned up global IDs
        """
        if min_embeddings is None:
            min_embeddings = self.min_cam1_embeddings
        
        cleaned_ids = []
        
        for global_id, cam_dict in list(self.global_embeddings.items()):
            # Check if only cam1 exists
            if set(cam_dict.keys()) == {'cam1'}:
                cam1_embs = cam_dict['cam1']
                
                # If insufficient embeddings, try to merge or delete
                if len(cam1_embs) < min_embeddings:
                    logger.info(f"ID {global_id} has only cam1 with {len(cam1_embs)} embeddings")
                    
                    # Find best merge candidate
                    best_candidate, best_similarity = self._find_best_merge_candidate(global_id)
                    
                    if best_candidate and best_similarity >= self.similarity_threshold:
                        logger.info(f"Merging cam1-only ID {global_id} -> {best_candidate} (sim: {best_similarity:.3f})")
                        success = self.merge_global_ids(global_id, best_candidate, reason="cam1_cleanup")
                        
                        if success:
                            cleaned_ids.append(global_id)
                            self.stats['cam1_only_cleaned'] += 1
                    else:
                        # No good merge candidate - delete
                        logger.info(f"Deleting cam1-only ID {global_id} (no merge candidate)")
                        self._delete_global_id(global_id)
                        cleaned_ids.append(global_id)
                        self.stats['cam1_only_cleaned'] += 1
        
        logger.info(f"Cleaned up {len(cleaned_ids)} cam1-only folders")
        return cleaned_ids
    
    def _find_best_merge_candidate(self, source_id: int) -> Tuple[Optional[int], float]:
        """Find the best candidate to merge source_id into"""
        best_candidate = None
        best_similarity = 0.0
        
        for target_id in self.global_embeddings.keys():
            if target_id == source_id:
                continue
            
            similarity = self._compute_cross_id_similarity(source_id, target_id)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_candidate = target_id
        
        return best_candidate, best_similarity
    
    def _delete_global_id(self, global_id: int):
        """Delete a global ID folder and remove from runtime state"""
        id_dir = self._get_global_id_dir(global_id)
        
        if id_dir.exists():
            shutil.rmtree(id_dir)
            logger.info(f"Deleted folder for ID {global_id}")
        
        if global_id in self.global_embeddings:
            del self.global_embeddings[global_id]
    
    def perform_periodic_merge_check(self):
        """
        Periodic merge check to catch temporal mismatches
        This runs in background to find and merge IDs that should be merged
        """
        logger.info("Starting periodic merge check...")
        
        # 1. Find similar IDs
        similar_pairs = self.find_similar_global_ids()
        
        if similar_pairs:
            logger.info(f"Found {len(similar_pairs)} similar ID pairs")
            
            # Merge similar pairs (limit to avoid too many merges at once)
            max_merges_per_check = 5
            merged_count = 0
            
            for id1, id2, similarity in similar_pairs[:max_merges_per_check]:
                logger.info(f"Periodic merge: ID {id1} -> {id2} (similarity: {similarity:.3f})")
                success = self.merge_global_ids(id1, id2, reason="periodic_check")
                
                if success:
                    merged_count += 1
                    self.stats['periodic_merges'] += 1
            
            logger.info(f"Periodic merge check completed: {merged_count} merges")
        else:
            logger.info("No similar ID pairs found")
        
        # 2. Cleanup cam1-only folders
        cleaned = self.cleanup_cam1_only_folders()
        logger.info(f"Cleaned up {len(cleaned)} cam1-only folders")
        
        # 3. Rebuild from gallery to ensure consistency
        self._rebuild_from_gallery()
    
    def _start_periodic_merge_worker(self):
        """Start background worker for periodic merging"""
        def merge_worker():
            while self.periodic_merge_enabled:
                current_time = time.time()
                elapsed = current_time - self.last_periodic_merge
                
                if elapsed >= self.periodic_merge_interval:
                    try:
                        self.perform_periodic_merge_check()
                        self.last_periodic_merge = current_time
                    except Exception as e:
                        logger.error(f"Periodic merge check failed: {e}")
                        import traceback
                        traceback.print_exc()
                
                # Sleep for 10 seconds before checking again
                time.sleep(10)
        
        self.merge_thread = threading.Thread(target=merge_worker, daemon=True)
        self.merge_thread.start()
        logger.info("Periodic merge worker started")
    
    def get_merge_history_for_id(self, global_id: int) -> Dict:
        """Get merge history for a specific global ID"""
        metadata = self._load_metadata(global_id)
        return {
            'global_id': global_id,
            'merged_from': metadata.get('merged_from', []),
            'merge_count': len(metadata.get('merged_from', []))
        }
    
    def get_statistics(self) -> Dict:
        """Get manager statistics"""
        cam1_only_count = sum(
            1 for cam_dict in self.global_embeddings.values()
            if set(cam_dict.keys()) == {'cam1'}
        )
        
        multi_cam_count = len(self.global_embeddings) - cam1_only_count
        
        return {
            'total_global_ids': len(self.global_embeddings),
            'cam1_only_ids': cam1_only_count,
            'multi_camera_ids': multi_cam_count,
            'total_merges': self.stats['total_merges'],
            'periodic_merges': self.stats['periodic_merges'],
            'manual_merges': self.stats['manual_merges'],
            'cam1_cleanups': self.stats['cam1_only_cleaned'],
            'merge_history_entries': len(self.merge_history['merges'])
        }
    
    def print_statistics(self):
        """Print detailed statistics"""
        stats = self.get_statistics()
        
        print("\n" + "=" * 60)
        print("GALLERY REID MANAGER STATISTICS")
        print("=" * 60)
        print(f"Total Global IDs: {stats['total_global_ids']}")
        print(f"  Multi-camera IDs: {stats['multi_camera_ids']}")
        print(f"  Cam1-only IDs: {stats['cam1_only_ids']}")
        print(f"\nMerge Operations:")
        print(f"  Total merges: {stats['total_merges']}")
        print(f"  Periodic merges: {stats['periodic_merges']}")
        print(f"  Manual merges: {stats['manual_merges']}")
        print(f"  Cam1 cleanups: {stats['cam1_cleanups']}")
        print(f"\nMerge History: {stats['merge_history_entries']} recorded")
        print("=" * 60 + "\n")
    
    def shutdown(self):
        """Shutdown the manager"""
        logger.info("Shutting down GalleryReIDManager...")
        self.periodic_merge_enabled = False
        
        if self.merge_thread:
            self.merge_thread.join(timeout=5)
        
        # Final save
        self._save_merge_history()
        
        # Print final stats
        self.print_statistics()
        
        logger.info("GalleryReIDManager shutdown complete")


if __name__ == "__main__":
    # Test the manager
    manager = GalleryReIDManager(gallery_base_dir='gallery')
    
    try:
        # Keep running
        while True:
            time.sleep(10)
            manager.print_statistics()
    except KeyboardInterrupt:
        manager.shutdown()