@echo off
REM ============================================================================
REM Service Health Check Script
REM Verifies all services are running correctly
REM ============================================================================

echo.
echo ========================================================================
echo    SERVICE HEALTH CHECK
echo ========================================================================
echo.

REM Check Redis
echo [1/4] Checking Redis...
docker ps --filter "name=redis-pose" --format "{{.Status}}" | findstr /C:"Up" >nul
if %errorlevel% equ 0 (
    echo   Redis: RUNNING
    docker exec redis-pose redis-cli ping >nul 2>&1
    if %errorlevel% equ 0 (
        echo   Redis connectivity: OK
    ) else (
        echo   Redis connectivity: FAILED
    )
) else (
    echo   Redis: NOT RUNNING
)
echo.

REM Check Face Recognition Service
echo [2/4] Checking Face Recognition Service...
tasklist /FI "WINDOWTITLE eq Face Recognition Service*" 2>NUL | findstr /I "python.exe" >nul
if %errorlevel% equ 0 (
    echo   Face Recognition Service: RUNNING
) else (
    echo   Face Recognition Service: NOT RUNNING
)
echo.

REM Check RTSP Capture Service
echo [3/4] Checking RTSP Capture Service...
tasklist /FI "WINDOWTITLE eq RTSP Capture Service*" 2>NUL | findstr /I "python.exe" >nul
if %errorlevel% equ 0 (
    echo   RTSP Capture Service: RUNNING
) else (
    echo   RTSP Capture Service: NOT RUNNING
)
echo.

REM Check Main System
echo [4/4] Checking Main System...
tasklist /FI "WINDOWTITLE eq Administrator:*main_system*" 2>NUL | findstr /I "python.exe" >nul
if %errorlevel% equ 0 (
    echo   Main System: RUNNING
) else (
    echo   Main System: NOT RUNNING
)
echo.

REM Check ports
echo ========================================================================
echo    PORT STATUS
echo ========================================================================
netstat -ano | findstr :6379 >nul
if %errorlevel% equ 0 (
    echo   Port 6379 (Redis): IN USE
) else (
    echo   Port 6379 (Redis): FREE
)
echo.

echo ========================================================================
echo    HEALTH CHECK COMPLETE
echo ========================================================================
echo.

pause
