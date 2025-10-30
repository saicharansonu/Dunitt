#!/usr/bin/env python3
"""
Clear Redis task queues on Windows
"""
import os
import sys

def clear_queues():
    try:
        import redis
        
        # Use your existing Redis configuration
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", "6379"))
        redis_db = int(os.getenv("REDIS_DB", "0"))
        redis_password = os.getenv("REDIS_PASSWORD")
        
        print(f"Connecting to Redis at {redis_host}:{redis_port}")
        
        r = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            socket_timeout=10
        )
        
        # Test connection
        r.ping()
        print("Redis connection successful!")
        
        # Queues to clear
        queues = [
            'reid_welcome_queue',
            'reid_onboarding_queue',
            'reid_metrics_queue', 
            'reid_daily_metrics_queue',
            'reid_reminders_queue',
            'celery',
            'default'
        ]
        
        total_cleared = 0
        
        print("\nChecking queue lengths...")
        for queue_name in queues:
            length = r.llen(queue_name)
            print(f"  {queue_name}: {length} tasks")
            total_cleared += length
        
        print(f"\nTotal pending tasks: {total_cleared}")
        
        if total_cleared > 0:
            confirm = input(f"\nClear all {total_cleared} pending tasks? (y/N): ")
            if confirm.lower() == 'y':
                cleared = 0
                for queue_name in queues:
                    length = r.llen(queue_name)
                    if length > 0:
                        r.delete(queue_name)
                        print(f"Cleared {length} tasks from {queue_name}")
                        cleared += length
                
                print(f"\nSuccessfully cleared {cleared} tasks!")
                
                # Verify
                print("\nVerifying queues are empty:")
                for queue_name in queues:
                    length = r.llen(queue_name)
                    print(f"  {queue_name}: {length} tasks")
            else:
                print("Queue clearing cancelled.")
        else:
            print("No tasks to clear.")
            
    except ImportError:
        print("Redis library not found. Install with: pip install redis")
    except redis.ConnectionError as e:
        print(f"Cannot connect to Redis: {e}")
        print("\nPossible solutions:")
        print("1. Make sure Redis is running")
        print("2. Check if Redis is installed")
        print("3. Check your Redis configuration in environment variables")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    clear_queues()