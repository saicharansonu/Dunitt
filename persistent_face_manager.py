"""
Complete Secure Persistent Face Encoding Storage System
File: secure_persistent_face_manager.py
"""

import os
import pickle
import json
import hashlib
import face_recognition
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple, Optional
import shutil
import base64
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

class SecurePersistentFaceEncodingManager:
    """
    Manages face encodings with secure persistent storage and encryption
    """
    
    def __init__(self, 
                 known_faces_dir: str,
                 encodings_cache_dir: str = "encrypted_cache",
                 encryption_password: str = None,
                 auto_update: bool = True,
                 cache_expiry_days: int = 30):
        
        self.known_faces_dir = Path(known_faces_dir)
        self.encodings_cache_dir = Path(encodings_cache_dir)
        self.auto_update = auto_update
        self.cache_expiry_days = cache_expiry_days
        
        # Create cache directory with secure permissions
        self._create_secure_directories()
        
        # File paths
        self.encodings_file = self.encodings_cache_dir / "face_encodings.enc"
        self.metadata_file = self.encodings_cache_dir / "metadata.enc"
        self.file_hashes_file = self.encodings_cache_dir / "file_hashes.enc"
        self.key_file = self.encodings_cache_dir / ".encryption_key"
        self.salt_file = self.encodings_cache_dir / ".salt"
        
        # In-memory storage
        self.known_face_encodings = []
        self.known_face_names = []
        self.file_hashes = {}
        self.metadata = {}
        
        # Setup logging first
        self.logger = self._setup_logging()
        
        # Setup encryption
        self.encryption_key = self._setup_encryption(encryption_password)
        self.cipher_suite = Fernet(self.encryption_key)
        
        # Load existing encodings or build new ones
        self.load_or_build_encodings()
    
    def _create_secure_directories(self):
        """Create all required directories with secure permissions"""
        try:
            # Create main cache directory
            self.encodings_cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            
            # Create backups subdirectory
            backup_dir = self.encodings_cache_dir / "backups"
            backup_dir.mkdir(exist_ok=True, mode=0o700)
            
            # Create known faces directory if it doesn't exist
            if not self.known_faces_dir.exists():
                self.known_faces_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
                
                # Create sample structure
                sample_person_dir = self.known_faces_dir / "sample_person"
                sample_person_dir.mkdir(exist_ok=True)
                
                # Create instructions file
                instructions = self.known_faces_dir / "README.txt"
                if not instructions.exists():
                    instructions.write_text("""
Face Images Structure:

Place your face images in subdirectories like this:

known_faces/
├── person1/
│   ├── image1.jpg
│   └── image2.jpg
├── person2/
│   └── image1.jpg
└── person3/
    ├── photo1.jpg
    └── photo2.jpg

Each person should have their own subdirectory with 1-3 clear face photos.
Supported formats: .jpg, .jpeg, .png, .bmp, .tiff
""")
            
            print(f"📁 Secure directories created:")
            print(f"   Cache: {self.encodings_cache_dir.absolute()}")
            print(f"   Source: {self.known_faces_dir.absolute()}")
            
        except Exception as e:
            print(f"❌ Error creating directories: {e}")
            raise
    
    def _setup_encryption(self, password: str = None) -> bytes:
        """Setup encryption key with password or device-specific key"""
        if self.key_file.exists() and self.salt_file.exists():
            # Load existing key
            try:
                with open(self.key_file, 'rb') as f:
                    return f.read()
            except Exception as e:
                print(f"⚠️ Error loading existing key: {e}")
                # Continue to generate new key
        
        # Generate new key
        if password is None:
            # Use device-specific information for key generation
            device_info = self._get_device_fingerprint()
            password = device_info.encode()
        else:
            password = password.encode()
        
        # Generate salt
        salt = os.urandom(16)
        
        # Derive encryption key from password
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(password))
        
        # Save key and salt securely
        try:
            with open(self.key_file, 'wb') as f:
                f.write(key)
            os.chmod(self.key_file, 0o600)  # Owner read/write only
            
            with open(self.salt_file, 'wb') as f:
                f.write(salt)
            os.chmod(self.salt_file, 0o600)
            
            print("🔐 Generated new encryption key")
        except Exception as e:
            print(f"❌ Error saving encryption key: {e}")
            raise
        
        return key
    
    def _get_device_fingerprint(self) -> str:
        """Generate device-specific fingerprint for encryption"""
        import platform
        import uuid
        
        system_info = {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'processor': platform.processor(),
        }
        
        try:
            # Get MAC address
            mac = ':'.join(['{:02x}'.format((uuid.getnode() >> elements) & 0xff) 
                           for elements in range(0,2*6,2)][::-1])
            system_info['mac'] = mac
        except:
            pass
        
        try:
            # Get CPU info (Linux)
            if os.path.exists('/proc/cpuinfo'):
                with open('/proc/cpuinfo', 'r') as f:
                    for line in f:
                        if 'Serial' in line:
                            system_info['cpu_serial'] = line.strip()
                            break
        except:
            pass
        
        # Create fingerprint hash
        fingerprint = json.dumps(system_info, sort_keys=True)
        return hashlib.sha256(fingerprint.encode()).hexdigest()
    
    def _encrypt_data(self, data: any) -> bytes:
        """Encrypt data using Fernet encryption"""
        serialized_data = pickle.dumps(data)
        return self.cipher_suite.encrypt(serialized_data)
    
    def _decrypt_data(self, encrypted_data: bytes) -> any:
        """Decrypt data using Fernet encryption"""
        decrypted_data = self.cipher_suite.decrypt(encrypted_data)
        return pickle.loads(decrypted_data)
    
    def _setup_logging(self):
        """Setup secure logging for face encoding operations"""
        log_file = self.encodings_cache_dir / "face_encoding.log"
        
        # Create logger
        logger = logging.getLogger('SecureFaceEncodingManager')
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Create file handler
        try:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            
            # Set secure permissions
            if log_file.exists():
                os.chmod(log_file, 0o600)
        except Exception as e:
            print(f"⚠️ Warning: Could not setup file logging: {e}")
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of a file to detect changes"""
        hash_sha256 = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            self.logger.error(f"Error calculating hash for {file_path}: {e}")
            return ""
    
    def _scan_known_faces_directory(self) -> Dict[str, List[Path]]:
        """Scan the known faces directory and organize by person"""
        person_images = {}
        
        if not self.known_faces_dir.exists():
            self.logger.warning(f"Known faces directory does not exist: {self.known_faces_dir}")
            return person_images
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for image_path in self.known_faces_dir.rglob('*'):
            if image_path.is_file() and image_path.suffix.lower() in image_extensions:
                # Skip files in root directory - must be in person subdirectories
                if image_path.parent == self.known_faces_dir:
                    continue
                    
                # Use parent directory name as person name
                person_name = image_path.parent.name
                
                # Skip sample directories
                if person_name.startswith('sample_'):
                    continue
                
                if person_name not in person_images:
                    person_images[person_name] = []
                
                person_images[person_name].append(image_path)
        
        self.logger.info(f"Found {len(person_images)} people with {sum(len(imgs) for imgs in person_images.values())} total images")
        return person_images
    
    def _load_cached_encodings(self) -> bool:
        """Load encrypted encodings from cache if available and valid"""
        try:
            # Check if cache files exist
            required_files = [self.encodings_file, self.metadata_file, self.file_hashes_file]
            if not all(f.exists() for f in required_files):
                self.logger.info("Encrypted cache files not found")
                return False
            
            # Load and decrypt metadata
            with open(self.metadata_file, 'rb') as f:
                encrypted_metadata = f.read()
            self.metadata = self._decrypt_data(encrypted_metadata)
            
            # Check cache expiry
            cache_date = datetime.fromisoformat(self.metadata.get('created_at', '1970-01-01'))
            if datetime.now() - cache_date > timedelta(days=self.cache_expiry_days):
                self.logger.info("Encrypted cache expired")
                return False
            
            # Load and decrypt file hashes
            with open(self.file_hashes_file, 'rb') as f:
                encrypted_hashes = f.read()
            self.file_hashes = self._decrypt_data(encrypted_hashes)
            
            # Check if any files have changed
            if self.auto_update and self._files_changed():
                self.logger.info("Source files have changed, rebuilding encrypted cache")
                return False
            
            # Load and decrypt encodings
            with open(self.encodings_file, 'rb') as f:
                encrypted_encodings = f.read()
            encoding_data = self._decrypt_data(encrypted_encodings)
            
            self.known_face_encodings = encoding_data['encodings']
            self.known_face_names = encoding_data['names']
            
            self.logger.info(f"Loaded {len(self.known_face_encodings)} face encodings from encrypted cache")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading encrypted cache: {e}")
            return False
    
    def _files_changed(self) -> bool:
        """Check if any source files have changed since last cache"""
        person_images = self._scan_known_faces_directory()
        
        for person_name, image_paths in person_images.items():
            for image_path in image_paths:
                try:
                    file_key = str(image_path.relative_to(self.known_faces_dir))
                    current_hash = self._calculate_file_hash(image_path)
                    
                    if file_key not in self.file_hashes:
                        self.logger.info(f"New file detected: {file_key}")
                        return True
                    
                    if self.file_hashes[file_key] != current_hash:
                        self.logger.info(f"File changed: {file_key}")
                        return True
                except Exception as e:
                    self.logger.error(f"Error checking file {image_path}: {e}")
                    return True
        
        # Check for deleted files
        current_files = set()
        for image_paths in person_images.values():
            for image_path in image_paths:
                try:
                    current_files.add(str(image_path.relative_to(self.known_faces_dir)))
                except:
                    pass
        
        cached_files = set(self.file_hashes.keys())
        deleted_files = cached_files - current_files
        
        if deleted_files:
            self.logger.info(f"Deleted files detected: {deleted_files}")
            return True
        
        return False
    
    def _build_encodings(self) -> bool:
        """Build face encodings from scratch"""
        self.logger.info("Building encrypted face encodings from scratch...")
        
        person_images = self._scan_known_faces_directory()
        
        if not person_images:
            self.logger.warning("No face images found")
            return False
        
        self.known_face_encodings = []
        self.known_face_names = []
        self.file_hashes = {}
        
        total_images = sum(len(imgs) for imgs in person_images.values())
        processed_images = 0
        
        for person_name, image_paths in person_images.items():
            self.logger.info(f"Processing {len(image_paths)} images for {person_name}")
            
            person_encodings = []
            
            for image_path in image_paths:
                try:
                    # Load image
                    image = face_recognition.load_image_file(str(image_path))
                    
                    # Get face encodings
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if len(face_encodings) == 0:
                        self.logger.warning(f"No face found in {image_path}")
                        continue
                    
                    if len(face_encodings) > 1:
                        self.logger.warning(f"Multiple faces found in {image_path}, using first one")
                    
                    # Use the first face encoding
                    encoding = face_encodings[0]
                    person_encodings.append(encoding)
                    
                    # Store file hash
                    file_key = str(image_path.relative_to(self.known_faces_dir))
                    self.file_hashes[file_key] = self._calculate_file_hash(image_path)
                    
                    processed_images += 1
                    if processed_images % 5 == 0:
                        self.logger.info(f"Processed {processed_images}/{total_images} images")
                    
                except Exception as e:
                    self.logger.error(f"Error processing {image_path}: {e}")
                    continue
            
            # Add all encodings for this person
            if person_encodings:
                self.known_face_encodings.extend(person_encodings)
                self.known_face_names.extend([person_name] * len(person_encodings))
                self.logger.info(f"Added {len(person_encodings)} encodings for {person_name}")
            else:
                self.logger.warning(f"No valid encodings found for {person_name}")
        
        self.logger.info(f"Built {len(self.known_face_encodings)} total face encodings")
        return len(self.known_face_encodings) > 0
    
    def _save_encodings_to_cache(self):
        """Save encodings to encrypted cache files"""
        try:
            # Prepare encoding data
            encoding_data = {
                'encodings': self.known_face_encodings,
                'names': self.known_face_names
            }
            
            # Encrypt and save encodings
            encrypted_encodings = self._encrypt_data(encoding_data)
            with open(self.encodings_file, 'wb') as f:
                f.write(encrypted_encodings)
            os.chmod(self.encodings_file, 0o600)
            
            # Prepare metadata
            self.metadata = {
                'created_at': datetime.now().isoformat(),
                'total_encodings': len(self.known_face_encodings),
                'unique_people': len(set(self.known_face_names)),
                'cache_version': '2.0',
                'encryption_enabled': True,
                'device_fingerprint': self._get_device_fingerprint()
            }
            
            # Encrypt and save metadata
            encrypted_metadata = self._encrypt_data(self.metadata)
            with open(self.metadata_file, 'wb') as f:
                f.write(encrypted_metadata)
            os.chmod(self.metadata_file, 0o600)
            
            # Encrypt and save file hashes
            encrypted_hashes = self._encrypt_data(self.file_hashes)
            with open(self.file_hashes_file, 'wb') as f:
                f.write(encrypted_hashes)
            os.chmod(self.file_hashes_file, 0o600)
            
            self.logger.info("Encrypted face encodings saved to cache successfully")
            
        except Exception as e:
            self.logger.error(f"Error saving encrypted encodings to cache: {e}")
    
    def load_or_build_encodings(self):
        """Main method to load existing encodings or build new ones"""
        start_time = datetime.now()
        
        # Try to load from encrypted cache first
        if self._load_cached_encodings():
            load_time = datetime.now() - start_time
            self.logger.info(f"Encrypted face encodings loaded from cache in {load_time.total_seconds():.2f} seconds")
            return
        
        # Build from scratch if cache loading failed
        if self._build_encodings():
            self._save_encodings_to_cache()
            build_time = datetime.now() - start_time
            self.logger.info(f"Face encodings built and saved to encrypted cache in {build_time.total_seconds():.2f} seconds")
        else:
            self.logger.error("Failed to build face encodings")
    
    def get_encodings(self) -> Tuple[List[np.ndarray], List[str]]:
        """Get the loaded face encodings and names"""
        return self.known_face_encodings, self.known_face_names
    
    def add_new_person(self, person_name: str, image_paths: List[str]) -> bool:
        """Add a new person to the encodings"""
        try:
            new_encodings = []
            
            for image_path in image_paths:
                image = face_recognition.load_image_file(image_path)
                face_encodings = face_recognition.face_encodings(image)
                
                if len(face_encodings) > 0:
                    encoding = face_encodings[0]
                    new_encodings.append(encoding)
                    
                    # Update file hash
                    if self.known_faces_dir in Path(image_path).parents:
                        file_key = str(Path(image_path).relative_to(self.known_faces_dir))
                        self.file_hashes[file_key] = self._calculate_file_hash(Path(image_path))
            
            if new_encodings:
                self.known_face_encodings.extend(new_encodings)
                self.known_face_names.extend([person_name] * len(new_encodings))
                
                # Update encrypted cache
                self._save_encodings_to_cache()
                
                self.logger.info(f"Added {len(new_encodings)} encodings for new person: {person_name}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Error adding new person {person_name}: {e}")
            return False
    
    def remove_person(self, person_name: str) -> bool:
        """Remove a person from the encodings"""
        try:
            # Find indices to remove
            indices_to_remove = [i for i, name in enumerate(self.known_face_names) if name == person_name]
            
            if not indices_to_remove:
                self.logger.warning(f"Person {person_name} not found in encodings")
                return False
            
            # Remove encodings and names (in reverse order to maintain indices)
            for i in reversed(indices_to_remove):
                del self.known_face_encodings[i]
                del self.known_face_names[i]
            
            # Update encrypted cache
            self._save_encodings_to_cache()
            
            self.logger.info(f"Removed {len(indices_to_remove)} encodings for person: {person_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error removing person {person_name}: {e}")
            return False
    
    def refresh_encodings(self):
        """Force refresh of all encodings"""
        self.logger.info("Force refreshing encrypted face encodings...")
        
        # Clear cache
        self.clear_cache()
        
        # Rebuild
        self.load_or_build_encodings()
    
    def clear_cache(self):
        """Clear the encrypted encoding cache"""
        try:
            cache_files = [self.encodings_file, self.metadata_file, self.file_hashes_file]
            for cache_file in cache_files:
                if cache_file.exists():
                    # Securely overwrite file before deletion
                    try:
                        file_size = cache_file.stat().st_size
                        with open(cache_file, 'r+b') as f:
                            f.write(os.urandom(file_size))
                            f.flush()
                            os.fsync(f.fileno())
                    except:
                        pass  # If secure overwrite fails, just delete
                    cache_file.unlink()
            
            self.logger.info("Encrypted cache cleared securely")
            
        except Exception as e:
            self.logger.error(f"Error clearing encrypted cache: {e}")
    
    def get_cache_info(self) -> Dict:
        """Get information about the current encrypted cache"""
        if not self.metadata_file.exists():
            return {"status": "no_cache"}
        
        try:
            # Load and decrypt metadata
            with open(self.metadata_file, 'rb') as f:
                encrypted_metadata = f.read()
            metadata = self._decrypt_data(encrypted_metadata)
            
            cache_date = datetime.fromisoformat(metadata.get('created_at', '1970-01-01'))
            age_days = (datetime.now() - cache_date).days
            
            return {
                "status": "cached",
                "created_at": metadata.get('created_at'),
                "age_days": age_days,
                "total_encodings": metadata.get('total_encodings'),
                "unique_people": metadata.get('unique_people'),
                "cache_size_mb": self._get_cache_size_mb(),
                "expires_in_days": max(0, self.cache_expiry_days - age_days),
                "encryption_enabled": True,
                "cache_version": metadata.get('cache_version', '2.0')
            }
            
        except Exception as e:
            self.logger.error(f"Error getting encrypted cache info: {e}")
            return {"status": "error", "error": str(e)}
    
    def _get_cache_size_mb(self) -> float:
        """Calculate total cache size in MB"""
        total_size = 0
        cache_files = [self.encodings_file, self.metadata_file, self.file_hashes_file]
        for cache_file in cache_files:
            if cache_file.exists():
                total_size += cache_file.stat().st_size
        return total_size / (1024 * 1024)
    
    def backup_cache(self, backup_dir: str = None) -> str:
        """Create a secure backup of the encrypted cache"""
        if backup_dir is None:
            backup_dir = self.encodings_cache_dir / "backups"
        
        backup_path = Path(backup_dir)
        backup_path.mkdir(parents=True, exist_ok=True, mode=0o700)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_folder = backup_path / f"face_encodings_backup_{timestamp}"
        backup_folder.mkdir(exist_ok=True, mode=0o700)
        
        try:
            # Backup encrypted cache files
            cache_files = [self.encodings_file, self.metadata_file, self.file_hashes_file]
            for cache_file in cache_files:
                if cache_file.exists():
                    shutil.copy2(cache_file, backup_folder)
                    backup_file = backup_folder / cache_file.name
                    os.chmod(backup_file, 0o600)
            
            # Backup encryption key and salt (for recovery)
            if self.key_file.exists():
                shutil.copy2(self.key_file, backup_folder)
                os.chmod(backup_folder / self.key_file.name, 0o600)
            
            if self.salt_file.exists():
                shutil.copy2(self.salt_file, backup_folder)
                os.chmod(backup_folder / self.salt_file.name, 0o600)
            
            # Create backup manifest
            manifest = {
                'timestamp': timestamp,
                'backup_type': 'encrypted_full',
                'files_backed_up': len(list(backup_folder.iterdir())),
                'device_fingerprint': self._get_device_fingerprint(),
                'total_encodings': len(self.known_face_encodings),
                'unique_people': len(set(self.known_face_names))
            }
            
            manifest_file = backup_folder / "manifest.json"
            with open(manifest_file, 'w') as f:
                json.dump(manifest, f, indent=2)
            os.chmod(manifest_file, 0o600)
            
            self.logger.info(f"Encrypted cache backed up to: {backup_folder}")
            return str(backup_folder)
            
        except Exception as e:
            self.logger.error(f"Error creating encrypted backup: {e}")
            return None