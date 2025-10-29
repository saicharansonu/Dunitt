from torchreid.data.datasets import ImageDataset
import os

class CustomGymDataset(ImageDataset):
    dataset_dir = 'dataset'

    def __init__(self, root='data', **kwargs):
        self.dataset_dir = root
        
        train_dir = os.path.join(root, 'train')
        query_dir = os.path.join(root, 'query')
        gallery_dir = os.path.join(root, 'gallery')
        
        print(f"\n{'='*60}")
        print(f"Loading CustomGym Dataset from: {root}")
        print(f"{'='*60}")
        
        train = self.process_dir(train_dir, 'TRAIN')
        query = self.process_dir(query_dir, 'QUERY')
        gallery = self.process_dir(gallery_dir, 'GALLERY')
        
        print(f"\n{'='*60}")
        print(f"Dataset Summary:")
        print(f"  Train:   {len(train):>6} images")
        print(f"  Query:   {len(query):>6} images")
        print(f"  Gallery: {len(gallery):>6} images")
        print(f"{'='*60}\n")
        
        super(CustomGymDataset, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, split_name=''):
        """
        Expected filename format: personID_cameraID_frameID.jpg
        Example: 0045_c9_f0339.jpg
        - personID: 4 digits (e.g., 0045)
        - cameraID: 'c' followed by number (e.g., c9)
        - frameID: 'f' followed by number (e.g., f0339)
        """
        img_paths = []
        
        if not os.path.exists(dir_path):
            print(f"⚠️  WARNING: Directory does not exist: {dir_path}")
            return img_paths
        
        print(f"\nProcessing {split_name} directory: {dir_path}")
        
        # Count files first
        total_files = 0
        valid_images = 0
        error_files = []
        
        for root, _, files in os.walk(dir_path):
            for fname in files:
                total_files += 1
                
                # Check file extension
                if not (fname.lower().endswith('.jpg') or fname.lower().endswith('.png')):
                    continue
                
                try:
                    # Expected format: 0045_c9_f0339.jpg
                    parts = fname.split('_')
                    
                    if len(parts) < 3:
                        error_files.append((fname, "Not enough underscore separators"))
                        continue
                    
                    # Parse person ID (first part: "0045")
                    pid = int(parts[0])
                    
                    # Parse camera ID (second part: "c9")
                    cam_str = parts[1]
                    if cam_str.startswith('c') or cam_str.startswith('C'):
                        camid = int(cam_str[1:])
                    else:
                        camid = int(cam_str)
                    
                    # Full path
                    path = os.path.join(root, fname)
                    
                    # Add to list
                    img_paths.append((path, pid, camid))
                    valid_images += 1
                    
                except (ValueError, IndexError) as e:
                    error_files.append((fname, str(e)))
                    continue
        
        # Report results
        print(f"  ✓ Found {total_files} total files")
        print(f"  ✓ Successfully parsed {valid_images} images")
        
        if error_files:
            print(f"  ⚠️  Failed to parse {len(error_files)} files")
            if len(error_files) <= 5:
                for fname, err in error_files:
                    print(f"     - {fname}: {err}")
            else:
                for fname, err in error_files[:3]:
                    print(f"     - {fname}: {err}")
                print(f"     ... and {len(error_files) - 3} more")
        
        # Show sample of parsed data
        if img_paths:
            print(f"  Sample entries:")
            for i, (path, pid, camid) in enumerate(img_paths[:3]):
                filename = os.path.basename(path)
                print(f"     {i+1}. {filename} -> PID={pid}, CamID={camid}")
        
        return img_paths