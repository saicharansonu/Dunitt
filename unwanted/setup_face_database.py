"""
Utility script to help set up the face recognition database
"""
import os
import cv2
import face_recognition
from pathlib import Path
from config import Config

def check_face_database():
    """Check the current face database setup"""
    database_path = Path(Config.DATABASE_PATH)
    
    print("=" * 60)
    print("         FACE DATABASE SETUP CHECKER")
    print("=" * 60)
    
    print(f"Database path: {database_path}")
    print(f"Path exists: {database_path.exists()}")
    
    if not database_path.exists():
        print("❌ Database path does not exist!")
        print(f"Please create directory: {database_path}")
        return False
    
    # Check for person directories
    person_dirs = [d for d in database_path.iterdir() if d.is_dir()]
    print(f"Found {len(person_dirs)} person directories:")
    
    total_images = 0
    valid_faces = 0
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        # Skip system directories like .ipynb_checkpoints
        if person_name.startswith('.'):
            print(f"  {person_name}: (skipping system directory)")
            continue
            
        # Look for various image formats
        images = (list(person_dir.glob("*.jpg")) + 
                 list(person_dir.glob("*.jpeg")) + 
                 list(person_dir.glob("*.png")) +
                 list(person_dir.glob("*.JPG")) +
                 list(person_dir.glob("*.JPEG")) +
                 list(person_dir.glob("*.PNG")))
        
        print(f"  {person_name}: {len(images)} images")
        total_images += len(images)
        
        if len(images) == 0:
            print(f"    ❌ No image files found in {person_name}")
            # List all files to see what's there
            all_files = list(person_dir.iterdir())
            if all_files:
                print(f"    Files found: {[f.name for f in all_files[:5]]}")  # Show first 5
            continue
        
        # Check if images contain detectable faces (check first 3 images)
        for img_path in images[:3]:
            try:
                print(f"    Checking {img_path.name}...")
                image = face_recognition.load_image_file(str(img_path))
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    valid_faces += 1
                    print(f"    ✅ {img_path.name}: Face detected ({len(encodings)} faces)")
                else:
                    print(f"    ❌ {img_path.name}: No face detected")
            except Exception as e:
                print(f"    ❌ {img_path.name}: Error - {e}")
    
    print(f"\nSummary:")
    print(f"  Total person directories: {len([d for d in person_dirs if not d.name.startswith('.')])}")
    print(f"  Total images: {total_images}")
    print(f"  Images with detectable faces: {valid_faces}")
    
    if len(person_dirs) == 0:
        print("\n❌ No person directories found!")
        print("Please create directories for each person and add their face images.")
        return False
    
    if total_images == 0:
        print("\n❌ No images found!")
        print("Please add .jpg, .jpeg, or .png face images to each person directory.")
        return False
    
    if valid_faces == 0:
        print("\n❌ No detectable faces found!")
        print("Please ensure images contain clear, front-facing faces.")
        return False
    
    print(f"\n✅ Database setup looks good!")
    return True

def create_sample_database():
    """Create a sample database structure"""
    database_path = Path(Config.DATABASE_PATH)
    
    print("Creating sample database structure...")
    
    # Create sample person directories
    sample_persons = ["john_doe", "jane_smith", "person3"]
    
    for person in sample_persons:
        person_dir = database_path / person
        person_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {person_dir}")
        
        # Create a placeholder text file with instructions
        instruction_file = person_dir / "README.txt"
        with open(instruction_file, 'w') as f:
            f.write(f"Add face images for {person} in this directory.\n")
            f.write("Supported formats: .jpg, .png\n")
            f.write("Requirements:\n")
            f.write("- Clear, front-facing face\n")
            f.write("- Good lighting\n")
            f.write("- Multiple angles/expressions recommended\n")
            f.write("- At least 1 image, recommended 3-5 images\n")
    
    print(f"\n✅ Sample database structure created at: {database_path}")
    print("Please add face images to each person directory and remove README.txt files.")

def test_face_recognition():
    """Test face recognition with current database"""
    try:
        from reid_tracker import EnhancedReIDTracker
        from model_manager import ModelManager
        from utils import Utils
        
        print("Testing face recognition with current database...")
        
        # Initialize components
        model_manager = ModelManager()
        utils = Utils()
        reid_tracker = EnhancedReIDTracker(model_manager, utils)
        
        print(f"Loaded {len(reid_tracker.known_face_names)} known faces:")
        for name in reid_tracker.known_face_names:
            encoding_count = len(reid_tracker.known_face_encodings.get(name, []))
            print(f"  {name}: {encoding_count} face encodings")
        
        if len(reid_tracker.known_face_names) > 0:
            print("✅ Face recognition system is ready!")
        else:
            print("❌ No faces loaded. Please add face images to the database.")
            
    except ImportError as e:
        print(f"❌ Could not import required modules: {e}")
    except Exception as e:
        print(f"❌ Error testing face recognition: {e}")

def main():
    """Main function"""
    print("Face Database Setup Utility")
    print("Choose an option:")
    print("1. Check current database")
    print("2. Create sample database structure") 
    print("3. Test face recognition")
    print("4. Show database path")
    
    while True:
        try:
            choice = input("\nEnter choice (1-4, or 'q' to quit): ").strip()
            
            if choice.lower() == 'q':
                break
            elif choice == '1':
                check_face_database()
            elif choice == '2':
                create_sample_database()
            elif choice == '3':
                test_face_recognition()
            elif choice == '4':
                print(f"Database path: {Config.DATABASE_PATH}")
                print(f"Path exists: {Path(Config.DATABASE_PATH).exists()}")
            else:
                print("Invalid choice. Please enter 1, 2, 3, 4, or 'q'.")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()