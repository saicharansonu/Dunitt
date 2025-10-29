const express = require('express');
const redisQueue = require('../services/redis-queue');
const fileManager = require('../services/file-manager');
const authMiddleware = require('../middleware/auth');
const router = express.Router();

router.post('/add', authMiddleware, async (req, res) => {
  try {
    const registration = req.body;
    
    // Validate required fields
    if (!registration.id || !registration.gymId) {
      return res.status(400).json({ error: 'Missing required fields' });
    }

    // Save photos to file system
    if (registration.photos && registration.photos.length > 0) {
      const savedPhotos = await fileManager.savePhotos(registration.id, registration.photos);
      registration.photos = savedPhotos;
    }

    // Add to Redis queue
    await redisQueue.addRegistration(registration);
    
    res.json({ 
      success: true, 
      message: 'Registration added to queue',
      id: registration.id 
    });

  } catch (error) {
    console.error('Queue add error:', error);
    res.status(500).json({ error: 'Failed to add to queue' });
  }
});

module.exports = router;
