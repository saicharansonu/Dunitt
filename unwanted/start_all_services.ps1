# ============================================================================
# Multi-Service Startup Script (PowerShell)
# Starts: Redis (Docker) -> Face Recognition -> RTSP Capture -> Main System
# ============================================================================

# Set error handling
$ErrorActionPreference = "Continue"

# Configuration
$WorkingDir = "C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working"
$CondaEnv = "posefast"
$RedisContainerName = "redis-pose"

Write-Host ""
Write-Host "========================================================================"
Write-Host "   STARTING ALL SERVICES"
Write-Host "========================================================================"
Write-Host ""

# Change to working directory
Set-Location $WorkingDir

# ============================================================================
# STEP 1: Start Redis in Docker
# ============================================================================
Write-Host "[1/4] Starting Redis Docker container..." -ForegroundColor Cyan
Write-Host ""

# Check if Docker is running
try {
    docker version | Out-Null
} catch {
    Write-Host "ERROR: Docker is not running!" -ForegroundColor Red
    Write-Host "Please start Docker Desktop and try again." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if Redis container already exists
$containerExists = docker ps -a --filter "name=$RedisContainerName" --format "{{.Names}}"

if ($containerExists -eq $RedisContainerName) {
    Write-Host "Redis container '$RedisContainerName' already exists." -ForegroundColor Yellow
    
    # Check if it's running
    $containerRunning = docker ps --filter "name=$RedisContainerName" --format "{{.Names}}"
    
    if ($containerRunning -eq $RedisContainerName) {
        Write-Host "Redis is already running." -ForegroundColor Green
    } else {
        Write-Host "Starting existing Redis container..." -ForegroundColor Yellow
        docker start $RedisContainerName
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: Failed to start Redis container!" -ForegroundColor Red
            Read-Host "Press Enter to exit"
            exit 1
        }
    }
} else {
    Write-Host "Creating new Redis container '$RedisContainerName'..." -ForegroundColor Green
    docker run --name $RedisContainerName `
        --hostname=78afd23cf263 `
        -p 6379:6379 `
        --restart=unless-stopped `
        -d redis:alpine
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to create Redis container!" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
}

Write-Host "Redis container started successfully." -ForegroundColor Green
Write-Host "Waiting 5 seconds for Redis to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 5
Write-Host ""

# ============================================================================
# STEP 2: Start Face Recognition Service
# ============================================================================
Write-Host "[2/4] Starting Face Recognition Service..." -ForegroundColor Cyan
Write-Host ""

# Get conda initialization script path
$condaPath = (Get-Command conda -ErrorAction SilentlyContinue).Source
if (-not $condaPath) {
    $condaPath = "$env:USERPROFILE\miniconda3\Scripts\conda.exe"
    if (-not (Test-Path $condaPath)) {
        $condaPath = "$env:USERPROFILE\anaconda3\Scripts\conda.exe"
    }
}

# Start Face Recognition Service in new window
$faceRecognitionCmd = "conda activate $CondaEnv; python face_recognition_service.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$WorkingDir'; $faceRecognitionCmd" -WindowStyle Normal

Write-Host "Face Recognition Service started." -ForegroundColor Green
Write-Host "Waiting 3 seconds..." -ForegroundColor Yellow
Start-Sleep -Seconds 3
Write-Host ""

# ============================================================================
# STEP 3: Start RTSP Capture Service
# ============================================================================
Write-Host "[3/4] Starting RTSP Capture Service..." -ForegroundColor Cyan
Write-Host ""

# Start RTSP Service in new window
$rtspCmd = "conda activate $CondaEnv; python rtsp_capture_service.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$WorkingDir'; $rtspCmd" -WindowStyle Normal

Write-Host "RTSP Capture Service started." -ForegroundColor Green
Write-Host "Waiting 5 seconds for frame capture to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 5
Write-Host ""

# ============================================================================
# STEP 4: Start Main System (Foreground)
# ============================================================================
Write-Host "[4/4] Starting Main System..." -ForegroundColor Cyan
Write-Host ""
Write-Host "========================================================================"
Write-Host "   ALL SERVICES STARTED SUCCESSFULLY"
Write-Host "========================================================================"
Write-Host ""
Write-Host "Services running:" -ForegroundColor Green
Write-Host "  - Redis:              localhost:6379"
Write-Host "  - Face Recognition:   Background process"
Write-Host "  - RTSP Capture:       Background process"
Write-Host "  - Main System:        Starting now..."
Write-Host ""
Write-Host "Press Ctrl+C to stop the Main System" -ForegroundColor Yellow
Write-Host "Use stop_all_services.ps1 to stop all services" -ForegroundColor Yellow
Write-Host "========================================================================"
Write-Host ""

# Activate conda and start main system (foreground)
& conda activate $CondaEnv
python main_system.py

# If main system exits, ask if user wants to stop other services
Write-Host ""
Write-Host "Main System has stopped." -ForegroundColor Yellow
Write-Host ""
$response = Read-Host "Do you want to stop other services? (Y/N)"
if ($response -eq 'Y' -or $response -eq 'y') {
    & "$WorkingDir\stop_all_services.ps1"
}

Read-Host "Press Enter to exit"
