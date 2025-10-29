"""
Fixed Setup script to migrate to local directory structure (Unicode Safe)
Run this once to set up your project with the proper structure
"""
import os
import shutil
from pathlib import Path

def setup_local_structure():
    """Set up local directory structure and migrate existing faces"""
    
    # Get current directory (where this script is)
    project_root = Path.cwd()
    
    print(f"Setting up project in: {project_root}")
    
    # Create directories
    faces_dir = project_root / "faces"
    cache_dir = project_root / "encrypted_cache"
    temp_dir = project_root / "temp_faces"
    gallery_dir = project_root / "gallery"
    
    faces_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    temp_dir.mkdir(exist_ok=True)
    gallery_dir.mkdir(exist_ok=True)
    
    print(f"✅ Created directories:")
    print(f"   📁 {faces_dir}")
    print(f"   📁 {cache_dir}")
    print(f"   📁 {temp_dir}")
    print(f"   📁 {gallery_dir}")
    
    # Check if old face database exists
    old_db_path = Path(r"C:\Users\Saicharan\KARMIQ\Facial Recognition\dataset")
    
    if old_db_path.exists():
        print(f"\n🔄 Found existing face database at: {old_db_path}")
        print("Copying faces to local directory...")
        
        copied_people = 0
        copied_images = 0
        
        for person_dir in old_db_path.iterdir():
            if person_dir.is_dir() and not person_dir.name.startswith('.'):
                # Create person directory in new location
                new_person_dir = faces_dir / person_dir.name
                new_person_dir.mkdir(exist_ok=True)
                
                # Copy all image files
                image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
                for image_file in person_dir.iterdir():
                    if image_file.is_file() and image_file.suffix.lower() in image_extensions:
                        new_image_path = new_person_dir / image_file.name
                        shutil.copy2(image_file, new_image_path)
                        copied_images += 1
                
                if any(new_person_dir.iterdir()):
                    copied_people += 1
                    print(f"   ✅ Copied {person_dir.name}")
        
        print(f"\n📊 Migration complete:")
        print(f"   👥 People: {copied_people}")
        print(f"   📸 Images: {copied_images}")
        
    else:
        print(f"\n⚠️  Old database not found at: {old_db_path}")
        print("You can manually add face images to the faces/ directory")
    
    # Create README files with proper encoding
    main_readme = faces_dir / "README.txt"
    if not main_readme.exists():
        readme_content = """Face Database Directory Structure:

This directory contains face images organized by person:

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

The system will automatically create encrypted encodings in ../encrypted_cache/
"""
        # Write with UTF-8 encoding to avoid Unicode issues
        with open(main_readme, 'w', encoding='utf-8') as f:
            f.write(readme_content)
    
    cache_readme = cache_dir / "README.txt"
    if not cache_readme.exists():
        cache_content = """Encrypted Face Encodings Cache

This directory contains encrypted face encoding files:
- face_encodings.enc: Encrypted face encodings
- metadata.enc: Encrypted metadata
- file_hashes.enc: Encrypted file integrity hashes
- .encryption_key: Encryption key (do not delete!)
- .salt: Encryption salt (do not delete!)

These files are automatically generated and managed by the system.
Do not manually edit or delete these files.

For backups, use the system's backup functionality.
"""
        # Write with UTF-8 encoding
        with open(cache_readme, 'w', encoding='utf-8') as f:
            f.write(cache_content)
    
    print(f"\n✅ Setup complete!")
    print(f"📁 Your project structure:")
    print(f"   {project_root}/")
    print(f"   ├── faces/")
    
    # Show what's in faces directory
    if faces_dir.exists():
        for person_dir in sorted(faces_dir.iterdir()):
            if person_dir.is_dir() and not person_dir.name.startswith('.'):
                image_count = len([f for f in person_dir.iterdir() 
                                 if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}])
                print(f"   │   ├── {person_dir.name}/ ({image_count} images)")
    
    print(f"   ├── encrypted_cache/")
    print(f"   ├── temp_faces/")
    print(f"   ├── gallery/")
    print(f"   └── main_system.py")
    
    print(f"\n🚀 You can now run your main system!")
    print(f"   The system will automatically use the local faces/ directory")
    print(f"   Encrypted encodings will be saved in encrypted_cache/")

def verify_setup():
    """Verify that the setup was completed correctly"""
    project_root = Path.cwd()
    
    print(f"\n🔍 Verifying setup in: {project_root}")
    
    # Check required directories
    required_dirs = ["faces", "encrypted_cache", "temp_faces", "gallery"]
    
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"   ✅ {dir_name}/ directory exists")
        else:
            print(f"   ❌ {dir_name}/ directory missing")
    
    # Check faces directory contents
    faces_dir = project_root / "faces"
    if faces_dir.exists():
        people_dirs = [d for d in faces_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        if people_dirs:
            print(f"   👥 Found {len(people_dirs)} people in faces directory:")
            total_images = 0
            for person_dir in sorted(people_dirs):
                image_count = len([f for f in person_dir.iterdir() 
                                 if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}])
                total_images += image_count
                print(f"      - {person_dir.name}: {image_count} images")
            print(f"   📸 Total images: {total_images}")
        else:
            print(f"   ⚠️  No people directories found in faces/")
    
    # Check if config file exists
    config_file = project_root / "config.py"
    if config_file.exists():
        print(f"   ✅ config.py file exists")
    else:
        print(f"   ⚠️  config.py file not found - make sure to update it")
    
    print(f"\n✅ Setup verification complete!")

if __name__ == "__main__":
    print("="*60)
    print("🔧 LOCAL FACE RECOGNITION SETUP")
    print("="*60)
    
    setup_local_structure()
    verify_setup()
    
    print(f"\n📋 NEXT STEPS:")
    print(f"1. Replace your config.py with the updated version")
    print(f"2. Update face_recognition_manager.py with the local structure code")
    print(f"3. Run your main_system.py")
    print(f"4. The system will now use local directories:")
    print(f"   - Read faces from: ./faces/")
    print(f"   - Save encrypted cache to: ./encrypted_cache/")
    print("="*60)