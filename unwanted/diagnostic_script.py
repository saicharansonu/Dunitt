#!/usr/bin/env python3
"""
Diagnostic script to identify exactly why Redis messages aren't being consumed
"""
import redis
import json
import time
import threading
from datetime import datetime

def diagnose_redis_issue():
    """Comprehensive diagnosis of Redis queue issue"""
    print("REDIS QUEUE DIAGNOSTIC")
    print("=" * 50)
    
    # Step 1: Test Redis connection
    try:
        r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
        r.ping()
        print("✓ Redis connection working")
    except Exception as e:
        print(f"✗ Redis connection failed: {e}")
        return False
    
    # Step 2: Check queue contents
    whatsapp_queue = "reid_whatsapp_queue"
    openai_queue = "reid_openai_queue"
    
    whatsapp_len = r.llen(whatsapp_queue)
    openai_len = r.llen(openai_queue)
    
    print(f"\nQueue Status:")
    print(f"  {whatsapp_queue}: {whatsapp_len} messages")
    print(f"  {openai_queue}: {openai_len} messages")
    
    # Step 3: Show recent messages
    if whatsapp_len > 0:
        print(f"\nRecent messages in {whatsapp_queue}:")
        messages = r.lrange(whatsapp_queue, 0, 2)  # Show first 3 messages
        for i, msg in enumerate(messages):
            try:
                parsed = json.loads(msg)
                data = parsed.get('data', {})
                user_name = data.get('user_name', 'Unknown')
                message_type = data.get('message_type', 'Unknown')
                timestamp = parsed.get('timestamp', 'Unknown')
                print(f"    {i+1}. {message_type} for {user_name} at {timestamp}")
            except:
                print(f"    {i+1}. {msg[:100]}...")
    
    # Step 4: Check if consumers are actually running
    print(f"\nChecking for running consumers...")
    
    # Try to import and check enhanced_celery_workers
    try:
        import enhanced_celery_workers
        
        # Check if consumers are supposed to be running
        consumers_running = enhanced_celery_workers.CONSUMERS_RUNNING
        consumer_threads = enhanced_celery_workers.CONSUMER_THREADS
        
        print(f"Consumer Status from module:")
        print(f"  CONSUMERS_RUNNING: {consumers_running}")
        print(f"  Number of threads: {len(consumer_threads)}")
        
        for thread in consumer_threads:
            alive = thread.is_alive()
            print(f"  Thread {thread.name}: {'ALIVE' if alive else 'DEAD'}")
        
        if not consumers_running or not consumer_threads:
            print("✗ No consumers running!")
            return False
        
        # Check if any threads are dead
        dead_threads = [t for t in consumer_threads if not t.is_alive()]
        if dead_threads:
            print(f"✗ {len(dead_threads)} dead consumer threads detected!")
            for thread in dead_threads:
                print(f"    Dead thread: {thread.name}")
            return False
            
    except Exception as e:
        print(f"✗ Cannot check consumer status: {e}")
        return False
    
    # Step 5: Test actual consumption
    print(f"\nTesting message consumption...")
    
    if whatsapp_len == 0:
        # Add a test message
        test_msg = {
            'id': f"diagnostic_{int(time.time()*1000)}",
            'timestamp': datetime.now().isoformat(),
            'data': {
                'message_type': 'test',
                'user_name': 'DiagnosticTest',
                'message': 'Diagnostic test message'
            }
        }
        
        print("Adding test message...")
        r.lpush(whatsapp_queue, json.dumps(test_msg))
        initial_len = r.llen(whatsapp_queue)
        print(f"Test message added. Queue length: {initial_len}")
    else:
        initial_len = whatsapp_len
    
    # Wait and check if message is consumed
    print("Waiting 10 seconds to see if message gets consumed...")
    
    for i in range(10):
        time.sleep(1)
        current_len = r.llen(whatsapp_queue)
        print(f"After {i+1}s: queue length = {current_len}")
        
        if current_len < initial_len:
            print("✓ Message was consumed! Consumers are working.")
            return True
    
    print("✗ Message was NOT consumed after 10 seconds")
    
    # Step 6: Final diagnosis
    final_len = r.llen(whatsapp_queue)
    if final_len >= initial_len:
        print(f"\nDIAGNOSIS: Messages are accumulating but not being consumed")
        print(f"LIKELY CAUSES:")
        print(f"  1. Consumer threads died silently")
        print(f"  2. Enhanced_celery_workers not actually running")
        print(f"  3. Consumer function has errors and exits")
        print(f"  4. Wrong Redis configuration in consumers")
        
        print(f"\nSOLUTIONS:")
        print(f"  1. Restart: python start_celery_workers.py")
        print(f"  2. Run consumers only: python enhanced_celery_workers.py consumers-only")
        print(f"  3. Check logs for consumer errors")
        
        return False
    
    return True

def manual_consumer_test():
    """Manually consume one message to test the process"""
    print("\nMANUAL CONSUMER TEST")
    print("-" * 30)
    
    try:
        r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
        queue_name = "reid_whatsapp_queue"
        
        print(f"Attempting to consume one message from {queue_name}...")
        
        result = r.brpop(queue_name, timeout=5)
        if result:
            queue_key, message_json = result
            print(f"✓ Got message: {message_json[:200]}...")
            
            try:
                message_data = json.loads(message_json)
                data = message_data.get('data', {})
                message_type = data.get('message_type', 'unknown')
                user_name = data.get('user_name', 'Unknown')
                
                print(f"✓ Parsed: {message_type} for {user_name}")
                print("✓ Manual consumption works - issue is with consumer threads")
                
                # Put message back for the real consumer
                r.rpush(queue_name, message_json)
                print("Message returned to queue")
                
                return True
                
            except Exception as e:
                print(f"✗ Error parsing message: {e}")
                return False
        else:
            print("✗ No message available (timeout)")
            return False
            
    except Exception as e:
        print(f"✗ Manual consumption failed: {e}")
        return False

def check_consumer_processes():
    """Check if consumer processes are actually running"""
    import psutil
    
    print(f"\nPROCESS CHECK")
    print("-" * 20)
    
    celery_processes = []
    python_processes = []
    
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['cmdline']:
                cmdline = ' '.join(proc.info['cmdline'])
                if 'enhanced_celery_workers' in cmdline:
                    if 'celery' in cmdline:
                        celery_processes.append((proc.info['pid'], cmdline))
                    else:
                        python_processes.append((proc.info['pid'], cmdline))
        except:
            pass
    
    print(f"Celery processes: {len(celery_processes)}")
    for pid, cmd in celery_processes:
        print(f"  PID {pid}: {cmd[:100]}...")
    
    print(f"Python processes with enhanced_celery_workers: {len(python_processes)}")
    for pid, cmd in python_processes:
        print(f"  PID {pid}: {cmd[:100]}...")
    
    if not python_processes:
        print("✗ No Python processes running enhanced_celery_workers!")
        print("Run: python start_celery_workers.py")
        return False
    
    return True

def main():
    """Main diagnostic function"""
    success = True
    
    # Run all diagnostics
    success &= diagnose_redis_issue()
    success &= check_consumer_processes()
    success &= manual_consumer_test()
    
    print(f"\n" + "="*50)
    if success:
        print("DIAGNOSIS: System should be working")
        print("If messages still aren't being consumed, restart the workers")
    else:
        print("DIAGNOSIS: Issues found - see details above")
        print("\nQuick fixes to try:")
        print("1. python start_celery_workers.py")
        print("2. python enhanced_celery_workers.py consumers-only")
        print("3. Check that Redis consumers are actually alive")
    
    print("="*50)

if __name__ == "__main__":
    main()
