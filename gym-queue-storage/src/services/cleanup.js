const fileManager = require('./file-manager');
const redisQueue = require('./redis-queue');

class CleanupService {
  async cleanupOldFiles() {
    console.log('Starting cleanup process...');
    
    try {
      // Get directories older than 7 days
      const oldDirs = await fileManager.getOldDirectories(7);
      
      let cleanedCount = 0;
      for (const dir of oldDirs) {
        // Check if registration was processed (optional safety check)
        const success = await fileManager.deleteRegistrationFiles(dir.name);
        if (success) {
          cleanedCount++;
        }
      }
      
      console.log(`Cleanup completed. Removed ${cleanedCount} old registration directories.`);
      
    } catch (error) {
      console.error('Cleanup process failed:', error);
    }
  }
}

module.exports = new CleanupService();