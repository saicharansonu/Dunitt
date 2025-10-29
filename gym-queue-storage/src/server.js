const express = require('express');
const cors = require('cors');
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');
const { CronJob } = require('cron');
require('dotenv').config();

const queueRoutes = require('./routes/queue');
const gymPollRoutes = require('./routes/gym-poll');
const filesRoutes = require('./routes/files');
const healthRoutes = require('./routes/health');
const cleanupService = require('./services/cleanup');

const app = express();
const PORT = process.env.PORT || 3001;

// Security middleware
app.use(helmet());
// Update CORS configuration

// Replace the existing cors() configuration with this:
app.use(cors({
  origin: '*', // Allow all origins for development
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization'],
  credentials: false
}));

// Handle preflight requests
app.options('*', cors());

// Rate limiting
const limiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 1000 // Higher limit for gym polling
});
app.use(limiter);

// Body parsing
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Routes
app.use('/api/health', healthRoutes);
app.use('/api/queue', queueRoutes);
app.use('/api/gym', gymPollRoutes);
app.use('/api/files', filesRoutes);

// Error handling
app.use((err, req, res, next) => {
  console.error(err.stack);
  res.status(500).json({ error: 'Something went wrong!' });
});

// Setup cleanup cron job (runs every hour)
const cleanupJob = new CronJob('0 * * * *', () => {
  cleanupService.cleanupOldFiles();
}, null, true);

app.listen(PORT, () => {
  console.log(`Queue + Storage Server running on port ${PORT}`);
});
