const express = require('express');
const redisQueue = require('../services/redis-queue');
const router = express.Router();

router.get('/', async (req, res) => {
  try {
    const redisStatus = await redisQueue.ping();
    res.json({ 
      status: 'healthy', 
      timestamp: new Date().toISOString(),
      service: 'queue-storage',
      redis: redisStatus ? 'connected' : 'disconnected'
    });
  } catch (error) {
    res.status(500).json({ 
      status: 'unhealthy', 
      error: error.message 
    });
  }
});

module.exports = router;