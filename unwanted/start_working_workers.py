#!/usr/bin/env python3
"""
Start Celery workers with thread pool (WORKING VERSION)
"""
import subprocess
import time
import sys
from pathlib import Path

def start_worker(queue_name, worker_name):
    """Start a single worker with thread pool"""
    try:
        print(f"Starting {worker_name} for {queue_name}...")
        
        # Create logs directory
        logs_dir = Path("celery_logs")
        logs_dir.mkdir(exist_ok=True)
        
        cmd = [
            "celery", "-A", "enhanced_celery_workers", "worker",
            "--pool=threads",
            "--concurrency=1", 
            f"--queues={queue_name}",
            f"--hostname={worker_name}@%h",
            "--loglevel=info",
            f"--logfile=celery_logs/{worker_name}.log"
        ]
        
        print(f"  Command: {' '.join(cmd)}")
        
        process = subprocess.Popen(cmd)
        time.sleep(2)
        
        if process.poll() is None:
            print(f"  SUCCESS: {worker_name} started (PID: {process.pid})")
            return process
        else:
            print(f"  FAILED: {worker_name} failed to start")
            return None
            
    except Exception as e:
        print(f"  ERROR: Failed to start {worker_name}: {e}")
        return None

def test_workers():
    """Test that workers are responding"""
    try:
        print("\nTesting workers...")
        from enhanced_celery_workers import send_whatsapp_message
        
        result = send_whatsapp_message.delay(
            message_type="test",
            user_name="StartupTest",
            data={"message": "Testing workers after startup"}
        )
        
        print(f"Test task queued: {result.id}")
        
        # Wait for result
        for i in range(10):
            if result.ready():
                try:
                    output = result.get(timeout=5)
                    print(f"Test result: {output.get('status', 'unknown')}")
                    return True
                except Exception as e:
                    print(f"Test failed: {e}")
                    return False
            print(f"Waiting for test result... ({i+1}/10)")
            time.sleep(2)
        
        print("Test timed out")
        return False
        
    except Exception as e:
        print(f"Test error: {e}")
        return False

def main():
    print("Starting Celery Workers with Thread Pool")
    print("=" * 45)
    
    # Worker configurations
    worker_configs = [
        ("whatsapp_queue", "whatsapp_worker"),
        ("openai_queue", "openai_worker"), 
        ("face_onboarding_queue", "face_onboarding_worker")
    ]
    
    # Start workers
    workers = {}
    for queue, worker_name in worker_configs:
        worker = start_worker(queue, worker_name)
        if worker:
            workers[worker_name] = worker
            time.sleep(1)
    
    if not workers:
        print("\nNo workers started successfully!")
        sys.exit(1)
    
    print(f"\nStarted {len(workers)} workers:")
    for name, proc in workers.items():
        print(f"  - {name}: PID {proc.pid}")
    
    # Test the workers
    time.sleep(3)
    test_success = test_workers()
    
    if test_success:
        print("\nSUCCESS! Workers are functioning correctly.")
        print("WhatsApp messages will now work with face recognition.")
    else:
        print("\nWorkers started but test failed. Check logs.")
    
    print(f"\nLogs available in: celery_logs/")
    print("Press Ctrl+C to stop all workers")
    
    # Monitor workers
    try:
        while True:
            time.sleep(10)
            
            # Check if workers are alive
            dead_workers = [name for name, proc in workers.items() if proc.poll() is not None]
            if dead_workers:
                print(f"\nDead workers detected: {', '.join(dead_workers)}")
                break
                
    except KeyboardInterrupt:
        print("\nShutting down workers...")
        for name, proc in workers.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("All workers stopped")

if __name__ == "__main__":
    main()
