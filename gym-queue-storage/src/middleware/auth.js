const authMiddleware = (req, res, next) => {
  const authHeader = req.headers.authorization;
  const apiSecret = process.env.API_SECRET || 'default-secret';
  
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return res.status(401).json({ error: 'Missing or invalid authorization header' });
  }
  
  const token = authHeader.substring(7);
  
  if (token !== apiSecret) {
    return res.status(401).json({ error: 'Invalid API key' });
  }
  
  next();
};

module.exports = authMiddleware;