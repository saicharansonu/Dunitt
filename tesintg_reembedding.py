import sys
import time
from pathlib import Path

# ✅ Import the existing gallery ReID manager
from gallaeryreid_manager import GalleryReIDManager

def run_reid_merge(gallery_path: str, similarity_threshold: float = 0.85):
    """
    Rebuild embeddings and merge similar persons in gallery.
    """
    print(f"📁 Using gallery path: {gallery_path}")
    manager = GalleryReIDManager(
        gallery_base_dir=gallery_path,
        similarity_threshold=similarity_threshold
    )

    # Step 1: Rebuild state
    manager._rebuild_from_gallery()
    print(f"♻️  Rebuilt embeddings from gallery with {len(manager.global_embeddings)} IDs")

    # Step 2: Find similar ID pairs
    similar_pairs = manager.find_similar_global_ids()
    if not similar_pairs:
        print("⚠️  No similar ID pairs found for merging.")
        manager.print_statistics()
        manager.shutdown()
        return

    print(f"🔍 Found {len(similar_pairs)} similar pairs above threshold {similarity_threshold}")
    for id1, id2, sim in similar_pairs:
        print(f"  - ID {id1} and ID {id2}: similarity {sim:.3f}")

    # Step 3: Merge similar pairs
    merged_count = 0
    for id1, id2, sim in similar_pairs:
        if id1 in manager.global_embeddings and id2 in manager.global_embeddings:
            if manager.merge_global_ids(id1, id2, reason=f"auto_merge_sim_{sim:.2f}"):
                merged_count += 1

    print(f"✅ Completed merging. Total merges performed: {merged_count}")

    # Step 4: Cleanup cam1-only folders (optional)
    cleaned_ids = manager.cleanup_cam1_only_folders()
    if cleaned_ids:
        print(f"🧹 Cleaned up {len(cleaned_ids)} cam1-only folders: {cleaned_ids}")

    # Step 5: Final statistics
    manager.print_statistics()
    manager.shutdown()


if __name__ == "__main__":
    # ✅ Directly use your gallery path
    GALLERY_PATH = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working\gallery"
    run_reid_merge(GALLERY_PATH, similarity_threshold=0.80)

