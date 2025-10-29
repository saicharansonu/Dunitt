const redis = require('redis');

class RedisQueue {
  constructor() {
    this.client = redis.createClient({
      url: process.env.REDIS_URL || 'redis://localhost:6379'
    });
    
    this.client.on('error', (err) => {
      console.error('Redis Client Error:', err);
    });
    
    this.client.connect();
  }

  async ping() {
    try {
      await this.client.ping();
      return true;
    } catch (error) {
      return false;
    }
  }

  async addRegistration(registration) {
    const key = `gym:${registration.gymId}:pending`;
    const value = JSON.stringify({
      ...registration,
      queuedAt: new Date().toISOString()
    });
    
    // Add to list and set expiration (7 days)
    await this.client.lPush(key, value);
    await this.client.expire(key, 7 * 24 * 60 * 60);
  }

  async getPendingRegistrations(gymId, limit = 10) {
    const key = `gym:${gymId}:pending`;
    const registrations = await this.client.lRange(key, 0, limit - 1);
    
    return registrations.map(r => JSON.parse(r));
  }

  async markAsProcessed(gymId, registrationId) {
    const pendingKey = `gym:${gymId}:pending`;
    const processedKey = `gym:${gymId}:processed`;
    
    // Get all pending registrations
    const pending = await this.client.lRange(pendingKey, 0, -1);
    
    // Find and remove the specific registration
    for (let i = 0; i < pending.length; i++) {
      const registration = JSON.parse(pending[i]);
      if (registration.id === registrationId) {
        // Remove from pending
        await this.client.lRem(pendingKey, 1, pending[i]);
        
        // Add to processed with timestamp
        const processedRegistration = {
          ...registration,
          processedAt: new Date().toISOString()
        };
        
        await this.client.lPush(processedKey, JSON.stringify(processedRegistration));
        await this.client.expire(processedKey, 30 * 24 * 60 * 60); // 30 days
        
        return true;
      }
    }
    
    return false;
  }

  async getProcessedRegistrations(gymId, limit = 100) {
    const key = `gym:${gymId}:processed`;
    const registrations = await this.client.lRange(key, 0, limit - 1);
    
    return registrations.map(r => JSON.parse(r));
  }
}

module.exports = new RedisQueue();