# ============================================================================
# Multi-Service Stop Script (PowerShell)
# Stops: Main System -> RTSP Capture -> Face Recognition -> Redis
# ============================================================================

# Configuration
$RedisContainerName = "redis-pose"

Write-Host ""
Write-Host "========================================================================"
Write-Host "   STOPPING ALL SERVICES"
Write-Host "========================================================================"
Write-Host ""

# ============================================================================
# STEP 1: Stop Python processes
# ============================================================================
Write-Host "[1/2] Stopping Python services..." -ForegroundColor Cyan
Write-Host ""

# Function to kill processes by window title
function Stop-ServiceByWindowTitle {
    param (
        [string]$WindowTitle,
        [string]$ServiceName
    )
    
    Write-Host "Stopping $ServiceName..." -ForegroundColor Yellow
    
    $processes = Get-Process | Where-Object { $_.MainWindowTitle -like "*$WindowTitle*" }
    
    if ($processes) {
        $processes | ForEach-Object {
            try {
                Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
                Write-Host "  Stopped process ID: $($_.Id)" -ForegroundColor Green
            } catch {
                Write-Host "  Could not stop process ID: $($_.Id)" -ForegroundColor Red
            }
        }
    } else {
        Write-Host "  No $ServiceName process found (may already be stopped)" -ForegroundColor Gray
    }
}

# Stop all Python services
Stop-ServiceByWindowTitle -WindowTitle "face_recognition_service" -ServiceName "Face Recognition Service"
Stop-ServiceByWindowTitle -WindowTitle "rtsp_capture_service" -ServiceName "RTSP Capture Service"
Stop-ServiceByWindowTitle -WindowTitle "main_system" -ServiceName "Main System"

# Alternative: Kill by script name (more aggressive)
Write-Host ""
Write-Host "Checking for any remaining Python processes..." -ForegroundColor Yellow

$pythonProcesses = Get-Process python -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -like "*face_recognition_service*" -or
    $_.CommandLine -like "*rtsp_capture_service*" -or
    $_.CommandLine -like "*main_system*"
}

if ($pythonProcesses) {
    Write-Host "  Found $($pythonProcesses.Count) Python process(es) to stop" -ForegroundColor Yellow
    $pythonProcesses | ForEach-Object {
        try {
            Stop-Process -Id $_.Id -Force
            Write-Host "  Stopped Python process ID: $($_.Id)" -ForegroundColor Green
        } catch {
            Write-Host "  Could not stop process ID: $($_.Id)" -ForegroundColor Red
        }
    }
} else {
    Write-Host "  No Python processes found" -ForegroundColor Gray
}

Write-Host "Python services stopped." -ForegroundColor Green
Start-Sleep -Seconds 2
Write-Host ""

# ============================================================================
# STEP 2: Stop Redis Docker container
# ============================================================================
Write-Host "[2/2] Stopping Redis Docker container..." -ForegroundColor Cyan
Write-Host ""

try {
    # Check if container exists and is running
    $containerStatus = docker ps --filter "name=$RedisContainerName" --format "{{.Names}}"
    
    if ($containerStatus -eq $RedisContainerName) {
        Write-Host "Stopping Redis container..." -ForegroundColor Yellow
        docker stop $RedisContainerName | Out-Null
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Redis container stopped successfully." -ForegroundColor Green
        } else {
            Write-Host "Failed to stop Redis container." -ForegroundColor Red
        }
    } else {
        Write-Host "Redis container is not running." -ForegroundColor Gray
    }
} catch {
    Write-Host "Error checking/stopping Redis: $_" -ForegroundColor Red
}

Write-Host ""
Write-Host "========================================================================"
Write-Host "   ALL SERVICES STOPPED"
Write-Host "========================================================================"
Write-Host ""

# Optional: Remove Redis container (commented out by default)
# Uncomment the lines below if you want to also remove the container
# Write-Host "Do you want to remove the Redis container? (Y/N)"
# $response = Read-Host
# if ($response -eq 'Y' -or $response -eq 'y') {
#     docker rm $RedisContainerName
#     Write-Host "Redis container removed." -ForegroundColor Green
# }

Read-Host "Press Enter to exit"
