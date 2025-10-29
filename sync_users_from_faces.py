"""
Sync Users from Faces Folder to Database
Reads registration_info.json files and populates users table
"""
import os
import json
from datetime import datetime
from pathlib import Path
from config import Config
from database_manager import DatabaseManager

def parse_registration_json(json_path):
    """Parse registration_info.json and extract user data"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        original_data = data.get('originalData', {})
        
        # Parse date of birth
        dob_str = original_data.get('dateOfBirth')
        date_of_birth = None
        if dob_str:
            try:
                date_of_birth = datetime.strptime(dob_str, '%Y-%m-%d').date()
            except:
                print(f"  ⚠️ Invalid date format: {dob_str}")
        
        user_data = {
            'first_name': original_data.get('firstName', '').strip(),
            'last_name': original_data.get('lastName', '').strip(),
            'email': original_data.get('email'),
            'phone': original_data.get('phone'),
            'date_of_birth': date_of_birth,
            'gender': original_data.get('gender'),
            'fitness_goal': original_data.get('fitnessGoals'),
            'fitness_stage': original_data.get('fitnessStage'),
            'medical_conditions': original_data.get('medicalConditions'),
            'gym_id': original_data.get('gymId', 'default'),
            'registration_id': data.get('registrationId'),
            'registration_date': data.get('registrationDate')
        }
        
        return user_data
        
    except Exception as e:
        print(f"  ❌ Error parsing JSON: {e}")
        return None

def get_global_id_from_folder_name(folder_name):
    """
    Extract global_id from folder name or face_encodings.npy
    Folder format: "personname_2025-09-03_2044" or just "personname"
    """
    # Try to read from face_encodings metadata if available
    # For now, we'll return None and let the system assign it
    return None

def sync_users_from_faces_folder():
    """Scan faces folder and sync all users to database"""
    print("=" * 70)
    print("SYNCING USERS FROM FACES FOLDER TO DATABASE")
    print("=" * 70)
    
    faces_path = Path(Config.DATABASE_PATH)
    
    if not faces_path.exists():
        print(f"❌ Faces folder not found: {faces_path}")
        return
    
    db_manager = DatabaseManager()
    
    synced_count = 0
    error_count = 0
    
    # Scan all subdirectories in faces folder
    for person_folder in faces_path.iterdir():
        if not person_folder.is_dir():
            continue
        
        person_name = person_folder.name
        print(f"\n📁 Processing: {person_name}")
        
        # Look for registration_info.json
        json_path = person_folder / "registration_info.json"
        
        if not json_path.exists():
            print(f"  ⚠️ No registration_info.json found")
            # Create basic user entry with just the name
            first_name = person_name.split('_')[0] if '_' in person_name else person_name
            
            # Check if user already exists by searching for this name
            existing_users = db_manager.get_all_users()
            found = False
            for user in existing_users:
                if user['first_name'].lower() == first_name.lower():
                    print(f"  ℹ️ User already exists with global_id: {user['global_id']}")
                    found = True
                    break
            
            if not found:
                # We can't create without a global_id, skip for now
                print(f"  ⚠️ Skipping - need registration_info.json or manual global_id assignment")
                error_count += 1
            continue
        
        # Parse registration JSON
        user_data = parse_registration_json(json_path)
        
        if not user_data:
            error_count += 1
            continue
        
        # Store face images directory path
        user_data['face_images_directory'] = str(person_folder)
        
        # Try to get global_id from existing database or assign new one
        full_name = f"{user_data['first_name']} {user_data['last_name']}".strip()
        
        # Search for existing user by email or name
        existing_users = db_manager.get_all_users()
        global_id = None
        
        for user in existing_users:
            if user['email'] and user['email'] == user_data['email']:
                global_id = user['global_id']
                print(f"  ℹ️ Found existing user by email: global_id={global_id}")
                break
            elif user['first_name'] == user_data['first_name'] and user['last_name'] == user_data['last_name']:
                global_id = user['global_id']
                print(f"  ℹ️ Found existing user by name: global_id={global_id}")
                break
        
        if global_id is None:
            # Assign new global_id (find max and add 1)
            if existing_users:
                global_id = max(u['global_id'] for u in existing_users) + 1
            else:
                global_id = 1
            print(f"  ✅ Assigning new global_id: {global_id}")
        
        # Upsert user
        try:
            db_manager.upsert_user(global_id, **user_data)
            print(f"  ✅ Synced: {full_name} (global_id={global_id})")
            synced_count += 1
            
            # Save global_id to a file in the person's folder for future reference
            id_file = person_folder / "global_id.txt"
            with open(id_file, 'w') as f:
                f.write(str(global_id))
            print(f"  💾 Saved global_id to: {id_file}")
            
        except Exception as e:
            print(f"  ❌ Error syncing user: {e}")
            error_count += 1
    
    print("\n" + "=" * 70)
    print(f"SYNC COMPLETE")
    print(f"✅ Synced: {synced_count} users")
    print(f"❌ Errors: {error_count}")
    print("=" * 70)
    
    db_manager.close_all_connections()

def get_user_global_id_mapping():
    """Get mapping of person_name -> global_id from database"""
    db_manager = DatabaseManager()
    users = db_manager.get_all_users()
    
    mapping = {}
    for user in users:
        name = f"{user['first_name']} {user['last_name']}".strip().lower()
        mapping[name] = user['global_id']
    
    db_manager.close_all_connections()
    return mapping

if __name__ == "__main__":
    # Run sync
    sync_users_from_faces_folder()
    
    # Print mapping
    print("\n📋 Current User Mapping:")
    mapping = get_user_global_id_mapping()
    for name, gid in sorted(mapping.items(), key=lambda x: x[1]):
        print(f"  {gid}: {name}")
