#!/usr/bin/env python3
"""
Celery System Runner for Dunitt ReID Integration
Comprehensive script to start, monitor, and manage Celery workers and tasks
"""

import os
import sys
import time
import signal
import subprocess
import threading
from datetime import datetime
import json

# Add the project directory to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def print_banner():
    """Print system banner"""
    print("=" * 70)
    print("       DUNITT REID CELERY TASK SYSTEM")
    print("=" * 70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Project Root: {project_root}")
    print("=" * 70)

def check_redis_connection():
    """Check if Redis is available and accessible"""
    try:
        import redis
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", "6379"))
        redis_db = int(os.getenv("REDIS_DB", "0"))
        redis_password = os.getenv("REDIS_PASSWORD")
        
        r = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            socket_timeout=5
        )
        
        # Test connection
        r.ping()
        print(f"✓ Redis connection successful: redis://{redis_host}:{redis_port}/{redis_db}")
        
        # Check existing queues
        queue_names = ['reid_welcome_queue', 'reid_onboarding_queue', 'reid_metrics_queue','reid_daily_metrics_queue']
        for queue_name in queue_names:
            queue_length = r.llen(queue_name)
            print(f"  Queue '{queue_name}': {queue_length} pending tasks")
        
        return True
        
    except ImportError:
        print("✗ Redis library not installed: pip install redis")
        return False
    except Exception as e:
        print(f"✗ Redis connection failed: {e}")
        return False

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("\nChecking dependencies...")
    
    dependencies = [
        ('celery', 'pip install celery'),
        ('redis', 'pip install redis'),
        ('twilio', 'pip install twilio (optional - for WhatsApp)'),
        ('openai', 'pip install openai (optional - for AI summaries)')
    ]
    
    all_good = True
    
    for dep, install_cmd in dependencies:
        try:
            __import__(dep)
            print(f"✓ {dep} is installed")
        except ImportError:
            if 'optional' in install_cmd:
                print(f"⚠ {dep} not installed (optional): {install_cmd}")
            else:
                print(f"✗ {dep} not installed: {install_cmd}")
                all_good = False
    
    return all_good

def start_celery_worker():
    """Start Celery worker process"""
    print("\nStarting Celery worker...")
    
    # Build the command
    cmd = [
        sys.executable, "-m", "celery", 
        "-A", "celery_tasks.celery_app",
        "worker",
        "--loglevel=info",
        "--queues=reid_welcome_queue,reid_onboarding_queue,reid_metrics_queue,reid_daily_metrics_queue,reid_reminders_queue",
        "--concurrency=3",
        "--pool=threads"  # Use threads for Windows compatibility
    ]
    
    print(f"Command: {' '.join(cmd)}")
    
    try:
        # Start the worker process
        worker_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        return worker_process
        
    except Exception as e:
        print(f"Failed to start Celery worker: {e}")
        return None

def test_workout_card_generation():
    """Test workout card generation with debugging"""
    print("\nTesting workout card generation...")
    
    try:
        # Import the debug function
        from celery_tasks import debug_image_generation
        
        test_metrics = {
            "total_steps": 6120,
            "total_exercise_reps": 126, 
            "total_duration_minutes": 45,
            "calories_burned": 520,
            "consistency_score": 0.85,
            "workout_types": ["strength_training"],
            "muscle_groups_worked": ["chest", "biceps", "triceps"],
            "arm_exercises": [
                {"muscle_group": "biceps", "total_reps": 40, "exercise_name": "bicep_curls"},
                {"muscle_group": "triceps", "total_reps": 35, "exercise_name": "tricep_extensions"}
            ],
            "leg_exercises": [
                {"muscle_group": "quadriceps", "total_reps": 51, "exercise_name": "squats"}
            ]
        }
        
        # Run debug first
        print("=== RUNNING DEBUG ANALYSIS ===")
        debug_image_generation("TestUser", test_metrics)
        print("=== DEBUG COMPLETE ===\n")
        
        # Then run the actual task
        from celery_tasks import send_daily_metrics_summary
        
        result = send_daily_metrics_summary.delay(
            user_name="TestUser",
            global_id=999,
            metrics_data=test_metrics
        )
        
        print(f"Workout card generation task queued: {result.id}")
        print("Check your WhatsApp and logs for the generated workout card!")
        
        # Check status for a few seconds
        for i in range(15):  # Increased time for image generation
            time.sleep(1)
            if result.ready():
                if result.successful():
                    print(f"Task completed successfully: {result.result}")
                    break
                else:
                    print(f"Task failed: {result.result}")
                    break
            else:
                print(f"Task status after {i+1}s: {result.status}")
        
    except Exception as e:
        print(f"Error testing workout card: {e}")
        import traceback
        traceback.print_exc()   

def start_flower_monitor():
    """Start Flower monitoring (optional)"""
    try:
        import flower
        print("\nStarting Flower monitoring dashboard...")
        
        cmd = [
            sys.executable, "-m", "celery", 
            "-A", "celery_tasks.celery_app",
            "flower",
            "--port=5555"
        ]
        
        flower_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        print("✓ Flower dashboard available at: http://localhost:5555")
        return flower_process
        
    except ImportError:
        print("⚠ Flower not installed (optional): pip install flower")
        return None
    except Exception as e:
        print(f"Failed to start Flower: {e}")
        return None

def monitor_worker_output(worker_process):
    """Monitor and display worker output"""
    print("\n" + "=" * 50)
    print("CELERY WORKER OUTPUT")
    print("=" * 50)
    
    try:
        for line in iter(worker_process.stdout.readline, ''):
            if line:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{timestamp}] {line.strip()}")
            
            # Check if process is still running
            if worker_process.poll() is not None:
                print("Worker process ended")
                break
                
    except KeyboardInterrupt:
        print("\nMonitoring interrupted by user")
    except Exception as e:
        print(f"Error monitoring worker: {e}")

def send_test_tasks():
    """Send test tasks to verify the system works"""
    print("\nSending test tasks...")
    
    try:
        from celery_tasks import send_welcome_message,process_onboarding, send_face_onboarding_message,send_daily_metrics_summary,send_shutdown_summary_batch, generate_metrics_summary
        
        # Test welcome message
        welcome_result = send_welcome_message.delay(
            user_name="SystemTestUser",
            global_id=9999,
            confidence=0.95,
            recognition_method="SYSTEM-TEST"
        )
        print(f"✓ Welcome task queued: {welcome_result.id}")
        
        daily_result = send_daily_metrics_summary.apply_async(
            args=[
                "SystemTestUser",
                9999,
                {'reps':20,"arm_reps":40,"steps":10,"calories":450}
            ],
            countdown=10  # Delay by 10 seconds
        )
        print(f'Daily metrics taks queued : {daily_result.id}')

        # Test onboarding (delayed by 10 seconds)
        onboarding_result = process_onboarding.apply_async(
            args=[
                "SystemTestUser",
                9999,
                {"fitness_level": "intermediate", "goals": ["strength", "endurance"]}
            ],
            countdown=10  # Delay by 10 seconds
        )
        print(f"✓ Onboarding task queued (10s delay): {onboarding_result.id}")
        
        # Test metrics (delayed by 20 seconds)
        metrics_result = generate_metrics_summary.apply_async(
            args=["SystemTestUser", 9999, 7],
            countdown=20  # Delay by 20 seconds
        )
        print(f"✓ Metrics task queued (20s delay): {metrics_result.id}")
        
        face_result = send_face_onboarding_message.delay(user_name="SystemTestUser")
        print(f"✓ Face onboarding task queued: {face_result.id}")

        return [welcome_result,face_result, onboarding_result, metrics_result]
        
    except Exception as e:
        print(f"Failed to send test tasks: {e}")
        return []

def check_task_status(task_results):
    """Check and display status of test tasks"""
    if not task_results:
        return
    
    print("\nTask Status Monitor:")
    print("-" * 30)
    
    task_names = ["Welcome", "Face Onboarding", "Onboarding", "Metrics"]

    
    for i, (name, result) in enumerate(zip(task_names, task_results)):
        try:
            status = result.status
            if result.ready():
                if result.successful():
                    result_data = result.result
                    if isinstance(result_data, dict):
                        user_name = result_data.get('user_name', 'unknown')
                        sent_at = result_data.get('sent_at', result_data.get('completed_at', 'unknown'))
                        print(f"✓ {name}: COMPLETED - {user_name} at {sent_at}")
                    else:
                        print(f"✓ {name}: COMPLETED - {result_data}")
                else:
                    print(f"✗ {name}: FAILED - {result.result}")
            else:
                print(f"⏳ {name}: {status.upper()}")
        except Exception as e:
            print(f"? {name}: Error checking status - {e}")

def interactive_menu():
    """Interactive menu for system management"""
    while True:
        print("\n" + "=" * 40)
        print("CELERY SYSTEM MANAGEMENT MENU")
        print("=" * 40)
        print("1. Check Redis connection")
        print("2. Send test tasks")
        print("3. Check task status")
        print("4. Clear all queues")
        print("5. Show queue statistics")
        print("6. Send custom welcome message")
        print("7. Check worker status")
        print("8. System health check") 
        print("8. System health check")
        print("9. Test workout card generation")  # NEW
        print("10. Exit")  # Update exit number

        print("11. Exit")
        
        try:
            choice = input("\nSelect option (1-9): ").strip()
            
            if choice == "1":
                check_redis_connection()
                
            elif choice == "2":
                test_results = send_test_tasks()
                if test_results:
                    print("\nWaiting 3 seconds to check initial status...")
                    time.sleep(3)
                    check_task_status(test_results)
                    
                    print("\nWaiting 15 more seconds for delayed tasks...")
                    time.sleep(15)
                    check_task_status(test_results)
                    
            elif choice == "3":
                # Check recent test results if available
                print("Checking worker and task status...")
                try:
                    from celery_tasks import celery_app
                    inspect = celery_app.control.inspect()
                    
                    # Get worker stats
                    stats = inspect.stats()
                    active_tasks = inspect.active()
                    scheduled_tasks = inspect.scheduled()
                    reserved_tasks = inspect.reserved()
                    
                    if stats:
                        print(f"Active workers: {len(stats)}")
                        for worker_name, worker_stats in stats.items():
                            print(f"  Worker: {worker_name}")
                            print(f"    Pool: {worker_stats.get('pool', {}).get('max-concurrency', 'unknown')} processes")
                            print(f"    Total tasks: {worker_stats.get('total', {})}")
                    else:
                        print("No active workers found")
                    
                    total_active = sum(len(tasks) for tasks in (active_tasks or {}).values())
                    total_scheduled = sum(len(tasks) for tasks in (scheduled_tasks or {}).values())
                    total_reserved = sum(len(tasks) for tasks in (reserved_tasks or {}).values())
                    
                    print(f"\nTask Summary:")
                    print(f"  Active tasks: {total_active}")
                    print(f"  Scheduled tasks: {total_scheduled}")
                    print(f"  Reserved tasks: {total_reserved}")
                    
                except Exception as e:
                    print(f"Error checking tasks: {e}")
                    
            elif choice == "4":
                confirm = input("Clear all queues? This will delete pending tasks! (y/N): ")
                if confirm.lower() == 'y':
                    clear_all_queues()
                else:
                    print("Queue clearing cancelled")
                    
            elif choice == "5":
                show_queue_statistics()
                
            elif choice == "6":
                username = input("Enter username: ").strip()
                if username:
                    send_custom_welcome(username)
                else:
                    print("Username cannot be empty")
                    
            elif choice == "7":
                check_worker_status()
                
            elif choice == "8":
                system_health_check()
                
            elif choice == "9":
                test_workout_card_generation()

            elif choice == "10":  # Update exit choice
                print("Exiting...")
                break
                
            else:
                print("Invalid option. Please select 1-10.")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

def clear_all_queues():
    """Clear all Redis queues"""
    try:
        import redis
        r = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            db=int(os.getenv("REDIS_DB", "0")),
            password=os.getenv("REDIS_PASSWORD"),
            decode_responses=True
        )
        
        queue_names = ['reid_welcome_queue', 'reid_onboarding_queue', 'reid_metrics_queue']
        cleared_total = 0
        
        for queue_name in queue_names:
            queue_length = r.llen(queue_name)
            if queue_length > 0:
                r.delete(queue_name)
                print(f"Cleared {queue_length} tasks from {queue_name}")
                cleared_total += queue_length
            else:
                print(f"Queue {queue_name} was already empty")
        
        print(f"Total tasks cleared: {cleared_total}")
        
    except Exception as e:
        print(f"Failed to clear queues: {e}")

def show_queue_statistics():
    """Show detailed queue statistics"""
    try:
        import redis
        r = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            db=int(os.getenv("REDIS_DB", "0")),
            password=os.getenv("REDIS_PASSWORD"),
            decode_responses=True
        )
        
        print("\nQueue Statistics:")
        print("-" * 40)
        
        queue_names = ['reid_welcome_queue', 'reid_onboarding_queue', 'reid_metrics_queue']
        total_pending = 0
        
        for queue_name in queue_names:
            queue_length = r.llen(queue_name)
            total_pending += queue_length
            print(f"{queue_name}: {queue_length} pending tasks")
            
            # Show first few tasks if any
            if queue_length > 0:
                sample_tasks = r.lrange(queue_name, 0, 2)  # Get first 3 tasks
                for i, task_data in enumerate(sample_tasks):
                    try:
                        # Try to parse as Celery task
                        task_json = json.loads(task_data)
                        
                        # Check if it's a Celery task format
                        if 'task' in task_json:
                            task_name = task_json.get('task', 'unknown')
                            task_args = task_json.get('args', [])
                            task_kwargs = task_json.get('kwargs', {})
                            user_name = 'unknown'
                            
                            # Extract user name from args or kwargs
                            if task_args and len(task_args) > 0:
                                user_name = task_args[0]
                            elif 'user_name' in task_kwargs:
                                user_name = task_kwargs['user_name']
                            
                            print(f"  Task {i+1}: {task_name.split('.')[-1]} for {user_name}")
                        else:
                            # Try old format for compatibility
                            task_info = task_json.get('data', {})
                            task_type = task_info.get('message_type', task_info.get('task_type', 'unknown'))
                            user_name = task_info.get('user_name', 'unknown')
                            print(f"  Task {i+1}: {task_type} for {user_name} (old format)")
                    except:
                        print(f"  Task {i+1}: [Cannot parse task data]")
        
        print(f"\nTotal pending tasks: {total_pending}")
        
        # Show Redis info
        redis_info = r.info()
        print(f"Redis memory usage: {redis_info.get('used_memory_human', 'unknown')}")
        print(f"Redis uptime: {redis_info.get('uptime_in_seconds', 0)} seconds")
        
    except Exception as e:
        print(f"Failed to get queue statistics: {e}")

def send_custom_welcome(username):
    """Send a custom welcome message"""
    try:
        from celery_tasks import send_welcome_message
        
        global_id = int(time.time()) % 10000  # Generate a test global ID
        
        result = send_welcome_message.delay(
            user_name=username,
            global_id=global_id,
            confidence=0.95,
            recognition_method="MANUAL-TEST"
        )
        
        print(f"Custom welcome message queued for {username}")
        print(f"Task ID: {result.id}")
        print(f"Test Global ID: {global_id}")
        
        # Wait a moment and check status
        print("Checking task status...")
        for i in range(5):
            time.sleep(1)
            try:
                status = result.status
                print(f"Status after {i+1}s: {status}")
                if result.ready():
                    if result.successful():
                        print(f"Task completed successfully: {result.result}")
                        break
                    else:
                        print(f"Task failed: {result.result}")
                        break
            except Exception as e:
                print(f"Error checking status: {e}")
                break
        
    except Exception as e:
        print(f"Failed to send custom welcome: {e}")

def check_worker_status():
    """Check Celery worker status"""
    try:
        from celery_tasks import celery_app
        inspect = celery_app.control.inspect()
        
        print("\nWorker Status:")
        print("-" * 30)
        
        # Check registered tasks
        registered = inspect.registered()
        if registered:
            print("Registered workers and tasks:")
            for worker_name, tasks in registered.items():
                print(f"  Worker: {worker_name}")
                print(f"  Registered tasks: {len(tasks)}")
                for task in tasks[:3]:  # Show first 3 tasks
                    print(f"    - {task}")
                if len(tasks) > 3:
                    print(f"    ... and {len(tasks) - 3} more")
        else:
            print("No workers found or workers not responding")
        
        # Check worker stats
        stats = inspect.stats()
        if stats:
            print(f"\nWorker Statistics:")
            for worker_name, worker_stats in stats.items():
                print(f"  {worker_name}:")
                pool_info = worker_stats.get('pool', {})
                print(f"    Concurrency: {pool_info.get('max-concurrency', 'unknown')}")
                print(f"    Pool type: {pool_info.get('implementation', 'unknown')}")
                
                total_info = worker_stats.get('total', {})
                for key, value in total_info.items():
                    if isinstance(value, (int, float)):
                        print(f"    Total {key}: {value}")
        
    except Exception as e:
        print(f"Failed to check worker status: {e}")

def system_health_check():
    """Comprehensive system health check"""
    print("\nSystem Health Check:")
    print("=" * 40)
    
    health_score = 0
    max_score = 5
    
    # Check Redis
    print("1. Redis Connection:")
    if check_redis_connection():
        health_score += 1
        print("   ✓ PASS")
    else:
        print("   ✗ FAIL")
    
    # Check dependencies
    print("\n2. Dependencies:")
    if check_dependencies():
        health_score += 1
        print("   ✓ PASS")
    else:
        print("   ✗ FAIL")
    
    # Check Celery import
    print("\n3. Celery Tasks Import:")
    try:
        from celery_tasks import celery_app, send_welcome_message
        health_score += 1
        print("   ✓ PASS - Celery tasks can be imported")
    except Exception as e:
        print(f"   ✗ FAIL - {e}")
    
    # Check worker connectivity
    print("\n4. Worker Connectivity:")
    try:
        from celery_tasks import celery_app
        inspect = celery_app.control.inspect()
        stats = inspect.stats()
        if stats:
            health_score += 1
            print(f"   ✓ PASS - {len(stats)} worker(s) responding")
        else:
            print("   ✗ FAIL - No workers responding")
    except Exception as e:
        print(f"   ✗ FAIL - {e}")
    
    # Check task queue functionality
    print("\n5. Task Queue Test:")
    try:
        from celery_tasks import health_check
        result = health_check.delay()
        time.sleep(2)  # Wait for task to complete
        if result.ready() and result.successful():
            health_score += 1
            print("   ✓ PASS - Test task completed successfully")
        else:
            print(f"   ✗ FAIL - Test task status: {result.status}")
    except Exception as e:
        print(f"   ✗ FAIL - {e}")
    
    # Final score
    print(f"\nHealth Score: {health_score}/{max_score}")
    if health_score == max_score:
        print("🎉 System is fully operational!")
    elif health_score >= 3:
        print("⚠️  System is partially operational")
    else:
        print("❌ System has significant issues")
    
    return health_score >= 3

def signal_handler(signum, frame):
    """Handle shutdown signals"""
    print(f"\nReceived signal {signum}, shutting down...")
    sys.exit(0)

def main():
    """Main function to run the Celery system"""
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    try:
        signal.signal(signal.SIGTERM, signal_handler)
    except AttributeError:
        pass  # SIGTERM not available on Windows
    
    print_banner()
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "worker":
            # Start worker mode
            print("\nStarting in WORKER mode...")
            
            # Pre-flight checks
            if not check_dependencies():
                print("\nPlease install missing dependencies before continuing.")
                return 1
            
            if not check_redis_connection():
                print("\nRedis connection failed. Please ensure Redis is running.")
                return 1
            
            worker_process = start_celery_worker()
            
            if worker_process:
                try:
                    # Start monitoring in a separate thread
                    monitor_thread = threading.Thread(
                        target=monitor_worker_output,
                        args=(worker_process,),
                        daemon=True
                    )
                    monitor_thread.start()
                    
                    # Start Flower dashboard (optional)
                    flower_process = start_flower_monitor()
                    
                    # Send initial test tasks after worker starts
                    print("\nWaiting 5 seconds for worker to initialize...")
                    time.sleep(5)
                    
                    test_results = send_test_tasks()
                    if test_results:
                        print("\nWaiting 10 seconds to check test results...")
                        time.sleep(10)
                        check_task_status(test_results)
                    
                    print(f"\nWorker started (PID: {worker_process.pid})")
                    print("Press Ctrl+C to stop the worker")
                    print("Monitor dashboard: http://localhost:5555 (if Flower is installed)")
                    
                    # Wait for worker to complete
                    worker_process.wait()
                    
                except KeyboardInterrupt:
                    print("\nShutting down worker...")
                    worker_process.terminate()
                    if 'flower_process' in locals() and flower_process:
                        flower_process.terminate()
                    
                return worker_process.returncode
            else:
                return 1
                
        elif command == "test":
            # Test mode - send test tasks and exit
            print("\nStarting in TEST mode...")
            
            if not check_redis_connection():
                return 1
            
            test_results = send_test_tasks()
            
            if test_results:
                print("Waiting 5 seconds for tasks to process...")
                time.sleep(5)
                check_task_status(test_results)
                
                print("\nWaiting 20 more seconds for delayed tasks...")
                time.sleep(20)
                check_task_status(test_results)
            
            return 0
            
        elif command == "monitor":
            # Monitor mode - show system status
            print("\nStarting in MONITOR mode...")
            
            if not check_redis_connection():
                return 1
            
            try:
                while True:
                    show_queue_statistics()
                    check_worker_status()
                    print("\nRefreshing in 10 seconds... (Ctrl+C to stop)")
                    time.sleep(10)
                    print("\n" + "="*50)
                    
            except KeyboardInterrupt:
                print("\nMonitoring stopped")
                
            return 0
            
        elif command == "clear":
            # Clear queues and exit
            print("\nClearing all queues...")
            if check_redis_connection():
                clear_all_queues()
                return 0
            else:
                return 1
            
        elif command == "interactive":
            # Interactive menu mode
            interactive_menu()
            return 0
            
        elif command == "health":
            # Health check mode
            if system_health_check():
                return 0
            else:
                return 1
            
        else:
            print(f"\nUnknown command: {command}")
            print("Available commands: worker, test, monitor, clear, interactive, health")
            return 1
    else:
        # No command provided - show usage and start interactive mode
        print("\nDunitt ReID Celery Task System")
        print("\nUsage: python run_celery_system.py [command]")
        print("\nCommands:")
        print("  worker      - Start Celery worker with monitoring")
        print("  test        - Send test tasks and check results")
        print("  monitor     - Monitor queue statistics (refreshes every 10s)")
        print("  clear       - Clear all queues")
        print("  interactive - Interactive management menu")
        print("  health      - Run comprehensive health check")
        print("\nNo command specified - starting interactive mode...")
        
        time.sleep(2)
        interactive_menu()
        return 0

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)