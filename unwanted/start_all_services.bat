@echo off
REM ============================================================================
REM Multi-Service Startup Script
REM Starts: Redis (Windows Service) -> Face Recognition -> RTSP Capture -> Main System
REM ============================================================================

echo.
echo ========================================================================
echo    STARTING ALL SERVICES
echo ========================================================================
echo.

REM Set working directory
set WORKING_DIR=C:\Users\Saicharan\KARMIQ\Pose estimation\deep_person_reid\live version working
cd /d "%WORKING_DIR%"

REM ============================================================================
REM STEP 1: Start Redis Windows Service
REM ============================================================================
echo [1/4] Starting Redis Windows Service...
echo.

REM Check if Redis service is already running
sc query Redis | findstr /C:"RUNNING" >nul
if %errorlevel% equ 0 (
    echo Redis service is already running.
) else (
    echo Starting Redis service...
    net start Redis
    
    if %errorlevel% neq 0 (
        echo ERROR: Failed to start Redis service!
        echo Please ensure Redis is installed as a Windows service.
        echo.
        echo To install Redis as a service, run:
        echo   redis-server --service-install
        echo   redis-server --service-start
        pause
        exit /b 1
    )
    echo Redis service started successfully.
)

echo Waiting 3 seconds for Redis to initialize...
timeout /t 3 /nobreak >nul
echo.

REM ============================================================================
REM STEP 2: Start Face Recognition Service
REM ============================================================================
echo [2/4] Starting Face Recognition Service...
echo.

REM Activate conda and start face recognition service in new window
start "Face Recognition Service" cmd /k "conda activate posefast && python face_recognition_service.py"

if %errorlevel% neq 0 (
    echo ERROR: Failed to start Face Recognition Service!
    pause
    exit /b 1
)

echo Face Recognition Service started.
echo Waiting 3 seconds...
timeout /t 10 /nobreak >nul
echo.

REM ============================================================================
REM STEP 3: Start RTSP Capture Service
REM ============================================================================
echo [3/4] Starting RTSP Capture Service...
echo.

REM Activate conda and start RTSP service in new window
start "RTSP Capture Service" cmd /k "conda activate posefast && python rtsp_capture_service.py"

if %errorlevel% neq 0 (
    echo ERROR: Failed to start RTSP Capture Service!
    pause
    exit /b 1
)

echo RTSP Capture Service started.
echo Waiting 5 seconds for frame capture to initialize...
timeout /t 10 /nobreak >nul
echo.

REM ============================================================================
REM STEP 4: Start Main System (Foreground)
REM ============================================================================
echo [4/4] Starting Main System...
echo.
echo ========================================================================
echo    ALL SERVICES STARTED SUCCESSFULLY
echo ========================================================================
echo.
echo Services running:
echo   - Redis Service:      localhost:6379
echo   - Face Recognition:   Background process
echo   - RTSP Capture:       Background process
echo   - Main System:        Starting now...
echo.
echo Press Ctrl+C to stop the Main System
echo Use stop_all_services.bat to stop all services
echo ========================================================================
echo.

REM Activate conda and start main system (foreground)
call conda activate posefast
python main_system.py

REM If main system exits, ask if user wants to stop other services
echo.
echo Main System has stopped.
echo.
choice /C YN /M "Do you want to stop other services (Face Recognition, RTSP, Redis Service)"
if %errorlevel% equ 1 (
    call stop_all_services.bat
)

pause