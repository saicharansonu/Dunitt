const fs = require('fs-extra');
const path = require('path');
const { v4: uuidv4 } = require('uuid');

class FileManager {
  constructor() {
    this.storagePath = process.env.STORAGE_PATH || path.join(__dirname, '../../storage/uploads');
    this.ensureStorageDirectory();
  }

  async ensureStorageDirectory() {
    try {
      await fs.ensureDir(this.storagePath);
    } catch (error) {
      console.error('Failed to create storage directory:', error);
    }
  }

  async savePhotos(registrationId, photos) {
    const registrationDir = path.join(this.storagePath, registrationId);
    await fs.ensureDir(registrationDir);

    const savedPhotos = [];

    for (const photo of photos) {
      try {
        const filename = photo.filename || `${uuidv4()}_photo.jpg`;
        const filePath = path.join(registrationDir, filename);
        
        // Convert base64 to buffer and save
        const buffer = Buffer.from(photo.buffer, 'base64');
        await fs.writeFile(filePath, buffer);
        
        savedPhotos.push({
          filename,
          originalName: photo.originalname || filename,
          mimetype: photo.mimetype,
          size: photo.size,
          path: `/api/files/download/${registrationId}/${filename}`
        });

      } catch (error) {
        console.error('Failed to save photo:', error);
      }
    }

    return savedPhotos;
  }

  async getFilePath(registrationId, filename) {
    const filePath = path.join(this.storagePath, registrationId, filename);
    
    try {
      await fs.access(filePath);
      return filePath;
    } catch (error) {
      return null;
    }
  }

  async deleteRegistrationFiles(registrationId) {
    const registrationDir = path.join(this.storagePath, registrationId);
    
    try {
      await fs.remove(registrationDir);
      return true;
    } catch (error) {
      console.error('Failed to delete files:', error);
      return false;
    }
  }

  async getOldDirectories(daysOld = 7) {
    try {
      const items = await fs.readdir(this.storagePath);
      const oldDirs = [];
      const cutoffDate = new Date();
      cutoffDate.setDate(cutoffDate.getDate() - daysOld);

      for (const item of items) {
        const itemPath = path.join(this.storagePath, item);
        const stats = await fs.stat(itemPath);
        
        if (stats.isDirectory() && stats.mtime < cutoffDate) {
          oldDirs.push({
            name: item,
            path: itemPath,
            mtime: stats.mtime
          });
        }
      }

      return oldDirs;
    } catch (error) {
      console.error('Failed to get old directories:', error);
      return [];
    }
  }
}

module.exports = new FileManager();
