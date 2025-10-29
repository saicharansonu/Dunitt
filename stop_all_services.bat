@echo off
REM ============================================================================
REM Multi-Service Stop Script
REM Stops: Main System -> RTSP Capture -> Face Recognition -> Redis Service
REM ============================================================================

echo.
echo ========================================================================
echo    STOPPING ALL SERVICES
echo ========================================================================
echo.

REM ============================================================================
REM STEP 1: Stop Python processes
REM ============================================================================
echo [1/2] Stopping Python services...
echo.

REM Kill main_system.py
echo Stopping Main System...
taskkill /F /FI "WINDOWTITLE eq Main System*" /T >nul 2>&1
taskkill /F /FI "IMAGENAME eq python.exe" /FI "MEMUSAGE gt 100000" >nul 2>&1

REM Kill rtsp_capture_service.py
echo Stopping RTSP Capture Service...
taskkill /F /FI "WINDOWTITLE eq RTSP Capture Service*" /T >nul 2>&1

REM Kill face_recognition_service.py
echo Stopping Face Recognition Service...
taskkill /F /FI "WINDOWTITLE eq Face Recognition Service*" /T >nul 2>&1

echo Python services stopped.
timeout /t 2 /nobreak >nul
echo.

REM ============================================================================
REM STEP 2: Stop Redis Windows Service
REM ============================================================================
echo [2/2] Stopping Redis Windows Service...
echo.

REM Check if Redis service is running
sc query Redis | findstr /C:"RUNNING" >nul
if %errorlevel% equ 0 (
    echo Stopping Redis service...
    net stop Redis
    
    if %errorlevel% equ 0 (
        echo Redis service stopped successfully.
    ) else (
        echo Failed to stop Redis service.
    )
) else (
    echo Redis service is not running.
)

echo.
echo ========================================================================
echo    ALL SERVICES STOPPED
echo ========================================================================
echo.

pause