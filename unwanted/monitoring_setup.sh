#!/bin/bash

# Exercise Tracking System - Monitoring Setup Script

echo "🏋️ Exercise Tracking System - Prometheus & Grafana Setup 📊"
echo "================================================================"

# Create monitoring directory structure
echo "📁 Creating monitoring directory structure..."
mkdir -p monitoring/grafana/provisioning/datasources
mkdir -p monitoring/grafana/provisioning/dashboards
mkdir -p monitoring/grafana/dashboards
mkdir -p monitoring/prometheus

# Create Prometheus configuration
echo "⚙️ Creating Prometheus configuration..."
cat > monitoring/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  # - "first_rules.yml"
  # - "second_rules.yml"

scrape_configs:
  # Exercise Tracking System Metrics
  - job_name: 'exercise-tracking'
    static_configs:
      - targets: ['host.docker.internal:8000']  # Windows/Mac Docker Desktop
        # For Linux, use: ['172.17.0.1:8000'] or your host IP
    scrape_interval: 5s
    metrics_path: '/metrics'
    scheme: 'http'

  # Prometheus itself
  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']

  # Node Exporter (System metrics)
  - job_name: 'node-exporter'
    static_configs:
      - targets: ['node-exporter:9100']

  # cAdvisor (Container metrics)
  - job_name: 'cadvisor'
    static_configs:
      - targets: ['cadvisor:8080']

# Alerting rules (optional)
alerting:
  alertmanagers:
    - static_configs:
        - targets:
          # - alertmanager:9093

# Storage configuration
storage:
  tsdb:
    retention.time: 15d
    retention.size: 10GB
EOF

# Create Grafana datasource provisioning
echo "📊 Creating Grafana datasource configuration..."
cat > monitoring/grafana/provisioning/datasources/prometheus.yml << 'EOF'
apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    editable: true
EOF

# Create Grafana dashboard provisioning
echo "📊 Creating Grafana dashboard provisioning..."
cat > monitoring/grafana/provisioning/dashboards/dashboard.yml << 'EOF'
apiVersion: 1

providers:
  - name: 'default'
    orgId: 1
    folder: ''
    type: file
    disableDeletion: false
    editable: true
    options:
      path: /var/lib/grafana/dashboards
EOF

# Create Docker Compose file
echo "🐳 Creating Docker Compose configuration..."
cat > docker-compose.monitoring.yml << 'EOF'
version: '3.8'

services:
  prometheus:
    image: prom/prometheus:latest
    container_name: exercise-prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.console.libraries=/etc/prometheus/console_libraries'
      - '--web.console.templates=/etc/prometheus/consoles'
      - '--storage.tsdb.retention.time=200h'
      - '--web.enable-lifecycle'
    restart: unless-stopped
    networks:
      - exercise-monitoring

  grafana:
    image: grafana/grafana:latest
    container_name: exercise-grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_USER=admin
      - GF_SECURITY_ADMIN_PASSWORD=admin123
      - GF_USERS_ALLOW_SIGN_UP=false
    volumes:
      - grafana_data:/var/lib/grafana
      - ./monitoring/grafana/provisioning:/etc/grafana/provisioning
      - ./monitoring/grafana/dashboards:/var/lib/grafana/dashboards
    restart: unless-stopped
    networks:
      - exercise-monitoring
    depends_on:
      - prometheus

  redis:
    image: redis:alpine
    container_name: exercise-redis
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    restart: unless-stopped
    networks:
      - exercise-monitoring
    command: redis-server --appendonly yes

  node-exporter:
    image: prom/node-exporter:latest
    container_name: exercise-node-exporter
    ports:
      - "9100:9100"
    volumes:
      - /proc:/host/proc:ro
      - /sys:/host/sys:ro
      - /:/rootfs:ro
    command:
      - '--path.procfs=/host/proc'
      - '--path.rootfs=/rootfs'
      - '--path.sysfs=/host/sys'
      - '--collector.filesystem.mount-points-exclude=^/(sys|proc|dev|host|etc)($$|/)'
    restart: unless-stopped
    networks:
      - exercise-monitoring

  cadvisor:
    image: gcr.io/cadvisor/cadvisor:latest
    container_name: exercise-cadvisor
    ports:
      - "8080:8080"
    volumes:
      - /:/rootfs:ro
      - /var/run:/var/run:rw
      - /sys:/sys:ro
      - /var/lib/docker/:/var/lib/docker:ro
      - /dev/disk/:/dev/disk:ro
    privileged: true
    restart: unless-stopped
    networks:
      - exercise-monitoring

volumes:
  prometheus_data:
  grafana_data:
  redis_data:

networks:
  exercise-monitoring:
    driver: bridge
EOF

# Create requirements update
echo "📦 Creating enhanced requirements..."
cat > enhanced_requirements_with_prometheus.txt << 'EOF'
# Enhanced Exercise Tracking System Requirements with Prometheus

# ====== COMPUTER VISION & AI ======
opencv-python==4.8.1.78
# MMDetection and MMPose for detection and pose estimation
mmdet==3.1.0
mmpose==1.1.0
mmengine==0.8.4
mmcv==2.0.1
torch==2.0.1
torchvision==0.15.2
numpy==1.24.3
scipy==1.11.1

# ====== DEEP LEARNING MODELS ======
timm==0.9.7
torchreid==1.4.0
supervision==0.12.0

# Face recognition
face-recognition==1.3.0
dlib==19.24.2
deepface==0.0.79
Pillow==10.0.0

# ====== DATABASE ======
psycopg2-binary==2.9.7
SQLAlchemy==2.0.19

# ====== REDIS CACHING ======
redis==4.6.0
redis-py-cluster==2.1.3
hiredis==2.2.3

# ====== CELERY TASK QUEUE ======
celery==5.3.1
kombu==5.3.1
billiard==4.1.0
vine==5.0.0
flower==2.0.1

# ====== NEW: PROMETHEUS MONITORING ======
prometheus-client==0.17.1
psutil==5.9.5

# ====== OPENAI INTEGRATION ======
openai==0.27.9
tiktoken==0.4.0
tenacity==8.2.2

# ====== WHATSAPP INTEGRATION ======
twilio==8.5.0
requests==2.31.0
httpx==0.24.1

# ====== DATA PROCESSING ======
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.15.0

# ====== UTILITIES ======
python-dotenv==1.0.0
click==8.1.6
rich==13.5.2
tqdm==4.65.0
colorama==0.4.6

# ====== MONITORING & LOGGING ======
structlog==23.1.0
python-json-logger==2.0.7

# ====== SECURITY ======
cryptography==41.0.3
keyring==24.2.0

# ====== CONFIGURATION ======
pydantic==2.1.1
python-decouple==3.8
PyYAML==6.0.1

# ====== ASYNC SUPPORT ======
aioredis==2.0.1
aiofiles==23.1.0

# ====== DEVELOPMENT & TESTING ======
pytest==7.4.0
pytest-asyncio==0.21.1
pytest-cov==4.1.0
black==23.7.0
flake8==6.0.0
isort==5.12.0

# ====== DEPLOYMENT ======
gunicorn==21.2.0
supervisor==4.2.5
docker==6.1.3

# ====== PERFORMANCE ======
memory-profiler==0.60.0
line-profiler==4.1.1
EOF

# Make script executable
chmod +x monitoring_setup.sh

echo ""
echo "✅ Monitoring setup completed!"
echo ""
echo "🚀 Next Steps:"
echo "==============="
echo ""
echo "1. Install enhanced requirements:"
echo "   pip install -r enhanced_requirements_with_prometheus.txt"
echo ""
echo "2. Start monitoring services:"
echo "   docker-compose -f docker-compose.monitoring.yml up -d"
echo ""
echo "3. Wait for services to start (30-60 seconds), then:"
echo "   - Prometheus: http://localhost:9090"
echo "   - Grafana: http://localhost:3000 (admin/admin123)"
echo "   - Redis: localhost:6379"
echo ""
echo "4. Import Grafana dashboard:"
echo "   - Go to Grafana > + > Import"
echo "   - Upload the generated dashboard JSON file"
echo ""
echo "5. Start your exercise tracking system:"
echo "   python enhanced_main_with_prometheus.py"
echo ""
echo "6. Watch real-time metrics in Grafana!"
echo ""
echo "📊 Available Metrics:"
echo "====================="
echo "- Person detection rates per camera"
echo "- Exercise metrics (steps, reps, calories)"
echo "- Face recognition performance"
echo "- System resources (CPU, memory, GPU)"
echo "- Redis cache statistics"
echo "- Database performance"
echo "- Camera FPS and processing latency"
echo ""
echo "🔧 Troubleshooting:"
echo "==================="
echo "- Check Docker containers: docker-compose -f docker-compose.monitoring.yml ps"
echo "- View logs: docker-compose -f docker-compose.monitoring.yml logs [service_name]"
echo "- Restart services: docker-compose -f docker-compose.monitoring.yml restart"
echo ""
echo "Happy monitoring! 📊🏋️"