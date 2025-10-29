const express = require('express');
const redisQueue = require('../services/redis-queue');
const authMiddleware = require('../middleware/auth');
const router = express.Router();

router.get('/poll/:gymId', authMiddleware, async (req, res) => {
  try {
    const { gymId } = req.params;
    const limit = parseInt(req.query.limit) || 10;
    
    // Get pending registrations for this gym
    const registrations = await redisQueue.getPendingRegistrations(gymId, limit);
    
    res.json({
      success: true,
      count: registrations.length,
      registrations
    });

  } catch (error) {
    console.error('Gym poll error:', error);
    res.status(500).json({ error: 'Failed to retrieve registrations' });
  }
});

router.post('/confirm/:gymId/:registrationId', authMiddleware, async (req, res) => {
  try {
    const { gymId, registrationId } = req.params;
    
    // Mark registration as processed
    await redisQueue.markAsProcessed(gymId, registrationId);
    
    res.json({ 
      success: true, 
      message: 'Registration marked as processed' 
    });

  } catch (error) {
    console.error('Confirm error:', error);
    res.status(500).json({ error: 'Failed to confirm registration' });
  }
});

module.exports = router;
