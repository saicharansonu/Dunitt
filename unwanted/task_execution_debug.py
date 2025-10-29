#!/usr/bin/env python3
"""
Debug specific task execution issues
Check why some welcome messages are sent but others aren't
"""

import os
import sys
import redis
import json
import time
from datetime import datetime
from celery.result import AsyncResult

def check_specific_tasks():
    """Check the specific task IDs from your log"""
    task_ids = [
        ("Charan", 4, "68da24c2-5f12-4381-a0a6-e2556d86ca43"),
        ("adhil", 3, "2abcb42c-c299-404b-b723-829e208d1bd2")
    ]
    
    print("SPECIFIC TASK EXECUTION DEBUG")
    print("=" * 50)
    
    try:
        from celery_tasks import celery_app
        
        for user, global_id, task_id in task_ids:
            print(f"\nChecking task for {user} (Global ID: {global_id})")
            print(f"Task ID: {task_id}")
            
            try:
                # Get task result
                result = AsyncResult(task_id, app=celery_app)
                
                print(f"Status: {result.status}")
                print(f"Ready: {result.ready()}")
                
                if result.ready():
                    if result.successful():
                        task_result = result.result
                        print(f"Result: {task_result}")
                        
                        if isinstance(task_result, dict):
                            sent_at = task_result.get('sent_at', 'unknown')
                            status = task_result.get('status', 'unknown')
                            print(f"Task Status: {status}")
                            print(f"Sent At: {sent_at}")
                    else:
                        print(f"Task Failed: {result.result}")
                        print(f"Traceback: {result.traceback}")
                else:
                    print("Task still pending or processing")
                
                # Check task info
                task_info = result.info
                if task_info:
                    print(f"Task Info: {task_info}")
                    
            except Exception as e:
                print(f"Error checking task {task_id}: {e}")
    
    except Exception as e:
        print(f"Failed to initialize Celery app: {e}")

def check_reid_tracker_state():
    """Check if ReID tracker has duplicate prevention issues"""
    print("\nREID TRACKER DUPLICATE PREVENTION CHECK")
    print("=" * 50)
    
    # This would need to be integrated with your actual ReID tracker instance
    print("To check ReID tracker state, add this to your ReID tracker code:")
    print("""
# Add this method to your EnhancedReIDTracker class:
def debug_welcome_status(self):
    print("Welcome Messages Sent:", self.welcome_messages_sent)
    print("Welcome Task IDs:", self.welcome_task_ids)
    print("Global ID to Username:", dict(self.global_id_to_username))
    
# Then call it after each recognition:
tracker.debug_welcome_status()
""")

def check_redis_task_history():
    """Check Redis for task execution history"""
    print("\nREDIS TASK HISTORY CHECK")
    print("=" * 50)
    
    try:
        r = redis.Redis(
            host=os.getenv('REDIS_HOST', 'localhost'),
            port=int(os.getenv('REDIS_PORT', '6379')),
            db=int(os.getenv('REDIS_DB', '0')),
            password=os.getenv('REDIS_PASSWORD'),
            decode_responses=True
        )
        
        # Check for task result keys
        task_result_keys = r.keys('celery-task-meta-*')
        print(f"Found {len(task_result_keys)} task results in Redis")
        
        # Check specific task results
        specific_tasks = [
            "68da24c2-5f12-4381-a0a6-e2556d86ca43",
            "2abcb42c-c299-404b-b723-829e208d1bd2"
        ]
        
        for task_id in specific_tasks:
            result_key = f"celery-task-meta-{task_id}"
            if r.exists(result_key):
                result_data = r.get(result_key)
                try:
                    result_json = json.loads(result_data)
                    print(f"\nTask {task_id[:8]}...:")
                    print(f"  Status: {result_json.get('status', 'unknown')}")
                    print(f"  Result: {result_json.get('result', 'no result')}")
                    if 'traceback' in result_json:
                        print(f"  Error: {result_json['traceback']}")
                except:
                    print(f"Task {task_id[:8]}...: Raw data = {result_data}")
            else:
                print(f"No result found for task {task_id[:8]}...")
        
        # Check current queue status
        print(f"\nCurrent queue lengths:")
        for queue in ['reid_welcome_queue', 'celery', 'default']:
            length = r.llen(queue)
            print(f"  {queue}: {length} tasks")
        
    except Exception as e:
        print(f"Redis check failed: {e}")

def check_twilio_rate_limits():
    """Check if Twilio rate limiting might be an issue"""
    print("\nTWILIO RATE LIMITING CHECK")
    print("=" * 50)
    
    try:
        from twilio.rest import Client
        
        twilio_sid = os.getenv("TWILIO_SID")
        twilio_token = os.getenv("TWILIO_TOKEN")
        
        if not (twilio_sid and twilio_token):
            print("Twilio credentials not configured - this may be why only dry-run messages appear")
            return
        
        client = Client(twilio_sid, twilio_token)
        
        # Get recent messages
        print("Checking recent WhatsApp messages...")
        messages = client.messages.list(limit=10)
        
        recent_messages = []
        for msg in messages:
            if msg.date_created and msg.date_created.date() == datetime.now().date():
                recent_messages.append({
                    'sid': msg.sid,
                    'to': msg.to,
                    'status': msg.status,
                    'created': msg.date_created,
                    'body_preview': msg.body[:50] if msg.body else 'No body'
                })
        
        print(f"Found {len(recent_messages)} messages sent today:")
        for msg in recent_messages:
            print(f"  {msg['created'].strftime('%H:%M:%S')}: {msg['status']} - {msg['body_preview']}...")
        
        if len(recent_messages) >= 2:
            print("Multiple messages sent - rate limiting is unlikely")
        elif len(recent_messages) == 1:
            print("Only one message sent - this matches your observation")
        else:
            print("No messages sent today - all may be dry runs")
    
    except ImportError:
        print("Twilio library not available")
    except Exception as e:
        print(f"Twilio check failed: {e}")

def check_celery_worker_logs():
    """Check Celery worker execution logs"""
    print("\nCELERY WORKER EXECUTION CHECK")
    print("=" * 50)
    
    print("Check your Celery worker terminal for these log patterns:")
    print("1. Task received messages:")
    print("   [INFO] Received task: celery_tasks.send_welcome_message[task_id]")
    print("2. Task execution messages:")
    print("   [WELCOME-FIXED] Processing UserName (ID: GlobalID)")
    print("3. Task completion messages:")
    print("   [INFO] Task celery_tasks.send_welcome_message[task_id] succeeded")
    print("4. Any error messages or exceptions")
    
    print("\nIf you don't see 'Received task' messages for both users,")
    print("the tasks aren't reaching the worker (routing issue)")
    print("\nIf you see 'Received task' but no 'Processing' messages,")
    print("the tasks are failing before execution starts")

def suggest_debugging_steps():
    """Suggest next debugging steps"""
    print("\nDEBUGGING RECOMMENDATIONS")
    print("=" * 50)
    
    print("1. Check ReID tracker duplicate prevention:")
    print("   - Add debug logging to see welcome_messages_sent set")
    print("   - Verify Global IDs aren't being marked as already welcomed")
    
    print("\n2. Check Celery worker terminal:")
    print("   - Look for task received/processing messages")
    print("   - Check for any error messages or exceptions")
    
    print("\n3. Test manual task execution:")
    print("   - Run: python")
    print("   - from celery_tasks import send_welcome_message")
    print("   - result = send_welcome_message.delay('TestUser', 999, 0.95)")
    print("   - Check if this works")
    
    print("\n4. Check task ordering:")
    print("   - Tasks might execute in different order than queued")
    print("   - Later task might process first")
    
    print("\n5. Add detailed logging:")
    print("   - Modify welcome message task to log more details")
    print("   - Add timestamp logging")

def test_sequential_tasks():
    """Test sending multiple tasks to see execution pattern"""
    print("\nSEQUENTIAL TASK EXECUTION TEST")
    print("=" * 50)
    
    try:
        from celery_tasks import send_welcome_message
        
        print("Sending 3 test tasks in sequence...")
        
        users = [("TestUser1", 1001), ("TestUser2", 1002), ("TestUser3", 1003)]
        task_results = []
        
        for user, gid in users:
            result = send_welcome_message.delay(user, gid, 0.95, recognition_method="DEBUG-TEST")
            task_results.append((user, result))
            print(f"Queued {user}: {result.id}")
            time.sleep(1)  # Small delay between tasks
        
        # Monitor execution
        print("\nMonitoring execution...")
        for i in range(15):  # Monitor for 15 seconds
            all_done = True
            for user, result in task_results:
                if not result.ready():
                    all_done = False
                    print(f"{user}: {result.status}")
                else:
                    if result.successful():
                        print(f"{user}: SUCCESS - {result.result}")
                    else:
                        print(f"{user}: FAILED - {result.result}")
            
            if all_done:
                break
            time.sleep(1)
        
        print("\nTest completed. Check which users received messages.")
        
    except Exception as e:
        print(f"Sequential test failed: {e}")

def main():
    """Main debugging function"""
    print("WELCOME MESSAGE EXECUTION DEBUGGER")
    print("=" * 70)
    print(f"Time: {datetime.now()}")
    print()
    
    # Check specific tasks from your log
    check_specific_tasks()
    
    # Check Redis task history
    check_redis_task_history()
    
    # Check Twilio rate limits
    check_twilio_rate_limits()
    
    # Check worker logs info
    check_celery_worker_logs()
    
    # Suggest debugging steps
    suggest_debugging_steps()
    
    # Check ReID tracker state
    check_reid_tracker_state()
    
    # Offer to test sequential execution
    test_choice = input("\nRun sequential task test to see execution pattern? (y/N): ").strip().lower()
    if test_choice == 'y':
        test_sequential_tasks()

if __name__ == "__main__":
    main()
