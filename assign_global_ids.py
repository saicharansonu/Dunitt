"""
Assign Global IDs to Face Recognition Data
Creates global_id.txt files in each person's folder
Ensures consistency between face recognition and database
"""
import os
import json
from pathlib import Path
from config import Config
from database_manager import DatabaseManager

def assign_global_ids_to_faces():
    """
    Scan faces folder and assign global_ids
    Priority:
    1. Use existing global_id.txt if present
    2. Match with database by name/email
    3. Assign new sequential ID
    """
    print("=" * 70)
    print("ASSIGNING GLOBAL IDs TO FACE RECOGNITION DATA")
    print("=" * 70)
    
    faces_path = Path(Config.DATABASE_PATH)
    
    if not faces_path.exists():
        print(f"❌ Faces folder not found: {faces_path}")
        return
    
    db_manager = DatabaseManager()
    existing_users = db_manager.get_all_users()
    
    # Build lookup maps
    email_to_id = {u['email']: u['global_id'] for u in existing_users if u['email']}
    name_to_id = {}
    for u in existing_users:
        name = f"{u['first_name']} {u['last_name']}".strip().lower()
        name_to_id[name] = u['global_id']
    
    # Find max existing ID
    if existing_users:
        next_id = max(u['global_id'] for u in existing_users) + 1
    else:
        next_id = 1
    
    processed = []
    
    # Process each person folder
    for person_folder in sorted(faces_path.iterdir()):
        if not person_folder.is_dir():
            continue
        
        person_name = person_folder.name
        print(f"\n📁 Processing: {person_name}")
        
        id_file = person_folder / "global_id.txt"
        global_id = None
        
        # 1. Check if global_id.txt already exists
        if id_file.exists():
            try:
                with open(id_file, 'r') as f:
                    global_id = int(f.read().strip())
                print(f"  ✅ Found existing global_id: {global_id}")
            except:
                print(f"  ⚠️ Invalid global_id.txt, will reassign")
        
        # 2. Try to match with database
        if global_id is None:
            json_path = person_folder / "registration_info.json"
            
            if json_path.exists():
                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    
                    original_data = data.get('originalData', {})
                    email = original_data.get('email')
                    first_name = original_data.get('firstName', '').strip()
                    last_name = original_data.get('lastName', '').strip()
                    full_name = f"{first_name} {last_name}".strip().lower()
                    
                    # Try email match first
                    if email and email in email_to_id:
                        global_id = email_to_id[email]
                        print(f"  ✅ Matched by email: global_id={global_id}")
                    # Try name match
                    elif full_name and full_name in name_to_id:
                        global_id = name_to_id[full_name]
                        print(f"  ✅ Matched by name: global_id={global_id}")
                    
                except Exception as e:
                    print(f"  ⚠️ Error reading registration_info.json: {e}")
        
        # 3. Assign new ID if still not found
        if global_id is None:
            global_id = next_id
            next_id += 1
            print(f"  ✅ Assigned new global_id: {global_id}")
        
        # 4. Save global_id.txt
        try:
            with open(id_file, 'w') as f:
                f.write(str(global_id))
            print(f"  💾 Saved to: {id_file}")
            
            processed.append({
                'folder': person_name,
                'global_id': global_id
            })
            
        except Exception as e:
            print(f"  ❌ Error saving global_id.txt: {e}")
    
    print("\n" + "=" * 70)
    print("ASSIGNMENT COMPLETE")
    print("=" * 70)
    
    # Print summary
    print("\n📋 Global ID Assignments:")
    for item in sorted(processed, key=lambda x: x['global_id']):
        print(f"  {item['global_id']:3d}: {item['folder']}")
    
    db_manager.close_all_connections()
    
    return processed

def verify_consistency():
    """Verify consistency between faces folder and database"""
    print("\n" + "=" * 70)
    print("VERIFYING CONSISTENCY")
    print("=" * 70)
    
    faces_path = Path(Config.DATABASE_PATH)
    db_manager = DatabaseManager()
    db_users = {u['global_id']: u for u in db_manager.get_all_users()}
    
    issues = []
    
    for person_folder in faces_path.iterdir():
        if not person_folder.is_dir():
            continue
        
        id_file = person_folder / "global_id.txt"
        
        if not id_file.exists():
            issues.append(f"❌ Missing global_id.txt: {person_folder.name}")
            continue
        
        try:
            with open(id_file, 'r') as f:
                global_id = int(f.read().strip())
            
            if global_id not in db_users:
                issues.append(f"⚠️ global_id {global_id} in {person_folder.name} not in database")
            else:
                print(f"✅ {global_id}: {person_folder.name} ↔ {db_users[global_id]['first_name']} {db_users[global_id]['last_name']}")
        
        except Exception as e:
            issues.append(f"❌ Error reading {id_file}: {e}")
    
    if issues:
        print("\n⚠️ Issues Found:")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\n✅ All faces are consistent with database!")
    
    db_manager.close_all_connections()

def create_reid_global_id_mapping():
    """
    Create a mapping file for ReID to use
    Maps person_name -> global_id
    """
    faces_path = Path(Config.DATABASE_PATH)
    mapping = {}
    
    for person_folder in faces_path.iterdir():
        if not person_folder.is_dir():
            continue
        
        id_file = person_folder / "global_id.txt"
        
        if id_file.exists():
            try:
                with open(id_file, 'r') as f:
                    global_id = int(f.read().strip())
                
                # Get clean person name (without timestamp)
                person_name = person_folder.name.split('_')[0] if '_' in person_folder.name else person_folder.name
                mapping[person_name.lower()] = global_id
                
            except Exception as e:
                print(f"⚠️ Error processing {person_folder.name}: {e}")
    
    # Save mapping
    mapping_file = faces_path / "global_id_mapping.json"
    with open(mapping_file, 'w') as f:
        json.dump(mapping, f, indent=2)
    
    print(f"\n💾 Saved global_id mapping to: {mapping_file}")
    print(f"📊 Total mappings: {len(mapping)}")
    
    return mapping

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'verify':
        # Just verify
        verify_consistency()
    else:
        # Full process
        print("🚀 Starting Global ID Assignment Process...\n")
        
        # Step 1: Assign IDs
        processed = assign_global_ids_to_faces()
        
        # Step 2: Create mapping file
        create_reid_global_id_mapping()
        
        # Step 3: Verify
        verify_consistency()
        
        print("\n✅ Global ID assignment complete!")
        print("\nNext steps:")
        print("1. Run: python sync_users_from_faces.py")
        print("2. Restart your main system")
