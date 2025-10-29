const express = require('express');
const fileManager = require('../services/file-manager');
const authMiddleware = require('../middleware/auth');
const router = express.Router();

router.get('/download/:registrationId/:filename', authMiddleware, async (req, res) => {
  try {
    const { registrationId, filename } = req.params;
    
    const filePath = await fileManager.getFilePath(registrationId, filename);
    
    if (!filePath) {
      return res.status(404).json({ error: 'File not found' });
    }

    res.download(filePath, filename, (err) => {
      if (err) {
        console.error('File download error:', err);
        res.status(500).json({ error: 'Failed to download file' });
      }
    });

  } catch (error) {
    console.error('File download error:', error);
    res.status(500).json({ error: 'Failed to download file' });
  }
});

module.exports = router;