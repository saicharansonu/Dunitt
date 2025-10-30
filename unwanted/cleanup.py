import os
import shutil

# 📁 Your gallery path
GALLERY_PATH = r"C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working\gallery"

# 🖼️ Count only images (ignore .npy)
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def count_images_in_id_folder(id_folder):
    total = 0
    for cam_folder in os.listdir(id_folder):
        cam_path = os.path.join(id_folder, cam_folder)
        if not os.path.isdir(cam_path):
            continue

        for f in os.listdir(cam_path):
            if f.lower().endswith(IMAGE_EXTENSIONS):
                total += 1
    return total

def cleanup_small_ids(threshold=5):
    deleted = []
    for folder_name in os.listdir(GALLERY_PATH):
        full_path = os.path.join(GALLERY_PATH, folder_name)

        # Only process id_x folders
        if not os.path.isdir(full_path) or not folder_name.startswith("id_"):
            continue

        total_images = count_images_in_id_folder(full_path)
        if total_images < threshold:
            shutil.rmtree(full_path)
            deleted.append((folder_name, total_images))
            print(f"🗑️ Deleted {folder_name} (total images: {total_images})")

    print(f"\n✅ Cleanup complete. Deleted {len(deleted)} folders below threshold {threshold}.")
    if deleted:
        print("📋 Deleted IDs:")
        for name, count in deleted:
            print(f" - {name}: {count} images")

if __name__ == "__main__":
    cleanup_small_ids(threshold=5)
