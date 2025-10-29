#!/usr/bin/env python3
"""
Diagnostic script to identify Celery worker issues
"""
import os
import sys
import subprocess
import time
import json
from pathlib import Path

def check_celery_logs():
    """Check Celery log files for specific errors"""
    print("CELERY LOG ANALYSIS:")
    print("=" * 50)
    
    logs_dir = Path("celery_logs")
    if not logs_dir.exists():
        print("❌ No celery_logs directory found")
        return
    
    log_files = list(logs_dir.glob("*.log"))
    if not log_files:
        print("❌ No log files found in celery_logs/")
        return
    
    for log_file in log_files:
        print(f"\n📋 Checking {log_file.name}:")
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
                
            if not lines:
                print("   (empty log file)")
                continue
                
            # Show last 10 lines of each log
            print(f"   Last {min(10, len(lines))} lines:")
            for line in lines[-10:]:
                print(f"   {line.strip()}")
                
            # Look for specific error patterns
            error_patterns = [
                "ImportError",
                "ModuleNotFoundError", 
                "ConnectionError",
                "AttributeError",
                "SyntaxError",
                "ERROR",
                "CRITICAL"
            ]
            
            errors_found = []
            for line in lines:
                for pattern in error_patterns:
                    if pattern in line:
                        errors_found.append(line.strip())
            
            if errors_found:
                print(f"   🚨 ERRORS FOUND in {log_file.name}:")
                for error in errors_found[-3:]:  # Show last 3 errors
                    print(f"      {error}")
            else:
                print("   ✅ No obvious errors found")
                
        except Exception as e:
            print(f"   ❌ Error reading log file: {e}")

def test_import_enhanced_workers():
    """Test importing enhanced_celery_workers module"""
    print("\nIMPORT TEST:")
    print("=" * 50)
    
    try:
        print("Testing import of enhanced_celery_workers...")
        
        # Test basic import
        import enhanced_celery_workers
        print("✅ enhanced_celery_workers imported successfully")
        
        # Test Celery app
        celery_app = enhanced_celery_workers.celery_app
        print(f"✅ Celery app found: {celery_app}")
        
        # Test broker connection
        broker_url = celery_app.conf.broker_url
        print(f"✅ Broker URL: {broker_url}")
        
        # Test task imports
        tasks = [
            'trigger_openai_summary',
            'trigger_whatsapp_notification', 
            'trigger_face_onboarding_welcome'
        ]
        
        for task_name in tasks:
            if hasattr(enhanced_celery_workers, task_name):
                task_func = getattr(enhanced_celery_workers, task_name)
                print(f"✅ Task found: {task_name}")
            else:
                print(f"❌ Task missing: {task_name}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        
        # Check for specific missing dependencies
        missing_deps = []
        error_str = str(e).lower()
        
        if 'config' in error_str:
            missing_deps.append('config.py file')
        if 'twilio' in error_str:
            missing_deps.append('twilio package')
        if 'redis' in error_str:
            missing_deps.append('redis package')
        if 'celery' in error_str:
            missing_deps.append('celery package')
            
        if missing_deps:
            print("Likely missing dependencies:")
            for dep in missing_deps:
                print(f"  - {dep}")
                
        return False
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_celery_basic_command():
    """Test basic Celery command"""
    print("\nCELERY COMMAND TEST:")
    print("=" * 50)
    
    try:
        # Test celery help
        result = subprocess.run(
            ["celery", "--help"],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if result.returncode == 0:
            print("✅ Celery command works")
            
            # Test specific module inspection
            result = subprocess.run(
                ["celery", "-A", "enhanced_celery_workers", "inspect", "registered"],
                capture_output=True,
                text=True,
                timeout=15
            )
            
            if result.returncode == 0:
                print("✅ Enhanced workers module can be loaded by Celery")
                print("Registered tasks:")
                print(result.stdout[:500] + ("..." if len(result.stdout) > 500 else ""))
            else:
                print("❌ Enhanced workers module cannot be loaded by Celery")
                print("STDERR:", result.stderr[:300])
                print("STDOUT:", result.stdout[:300])
                
        else:
            print("❌ Celery command failed")
            print("STDERR:", result.stderr[:300])
            
    except FileNotFoundError:
        print("❌ Celery command not found - is Celery installed?")
    except subprocess.TimeoutExpired:
        print("❌ Celery command timed out")
    except Exception as e:
        print(f"❌ Error testing Celery command: {e}")

def test_simple_worker_start():
    """Test starting a single worker manually"""
    print("\nSIMPLE WORKER TEST:")
    print("=" * 50)
    
    try:
        print("Attempting to start a single test worker...")
        
        # Start a simple worker for 5 seconds
        process = subprocess.Popen([
            "celery", "-A", "enhanced_celery_workers", "worker",
            "--loglevel=debug",
            "--concurrency=1",
            "--time-limit=5"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        # Wait for 5 seconds
        try:
            stdout, stderr = process.communicate(timeout=5)
            
            print("Worker output (last 500 chars):")
            print(stdout[-500:] if len(stdout) > 500 else stdout)
            
            if stderr:
                print("Worker errors (last 500 chars):")
                print(stderr[-500:] if len(stderr) > 500 else stderr)
                
            if "ready" in stdout.lower():
                print("✅ Worker started successfully!")
            else:
                print("❌ Worker did not start properly")
                
        except subprocess.TimeoutExpired:
            print("❌ Worker start timed out - likely hanging on startup")
            process.kill()
            
    except Exception as e:
        print(f"❌ Error testing worker start: {e}")

def check_required_files():
    """Check if all required files exist"""
    print("\nREQUIRED FILES CHECK:")
    print("=" * 50)
    
    required_files = [
        "enhanced_celery_workers.py",
        "config.py",
        "start_celery_workers.py"
    ]
    
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists():
            print(f"✅ {file_name} exists ({file_path.stat().st_size} bytes)")
        else:
            print(f"❌ {file_name} missing")
            
            if file_name == "config.py":
                print("   → Create config.py with Redis and Twilio settings")
            elif file_name == "enhanced_celery_workers.py":
                print("   → Main workers file is missing!")

def suggest_fixes():
    """Suggest potential fixes based on the analysis"""
    print("\nSUGGESTED FIXES:")
    print("=" * 50)
    
    fixes = [
        {
            "issue": "Missing config.py",
            "fix": "Create config.py file with Redis and Twilio configuration",
            "command": "# Create the config.py file provided in the previous response"
        },
        {
            "issue": "Queue routing problems", 
            "fix": "Update task decorators to include queue names",
            "command": "# Use the fixed enhanced_celery_workers.py provided above"
        },
        {
            "issue": "Import errors",
            "fix": "Install missing Python packages",
            "command": "pip install celery redis twilio"
        },
        {
            "issue": "Worker startup hanging",
            "fix": "Start workers without specific queue routing first", 
            "command": "celery -A enhanced_celery_workers worker --loglevel=info"
        },
        {
            "issue": "Redis connection issues",
            "fix": "Verify Redis container is running and accessible",
            "command": "docker ps | grep redis && redis-cli ping"
        }
    ]
    
    for i, fix in enumerate(fixes, 1):
        print(f"{i}. {fix['issue']}")
        print(f"   Fix: {fix['fix']}")
        print(f"   Command: {fix['command']}")
        print()

def main():
    """Run all diagnostic checks"""
    print("CELERY WORKERS DIAGNOSTIC TOOL")
    print("=" * 60)
    print("This script will help identify why your Celery workers are failing")
    print("=" * 60)
    
    # Run all checks
    check_required_files()
    test_import_enhanced_workers()
    test_celery_basic_command()
    check_celery_logs()
    test_simple_worker_start()
    suggest_fixes()
    
    print("\n" + "=" * 60)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 60)
    print("Review the output above to identify the root cause.")
    print("Most likely issues:")
    print("1. Missing config.py file")
    print("2. Import errors in enhanced_celery_workers.py") 
    print("3. Missing Python packages")
    print("4. Queue routing configuration problems")

if __name__ == "__main__":
    main()