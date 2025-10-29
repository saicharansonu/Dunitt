#!/usr/bin/env python3
"""
Queue Routing Diagnostic and Fix Script
Identifies and fixes Celery queue routing issues
"""

import os
import sys
import redis
import json
import time
from datetime import datetime

def check_redis_queues():
    """Check what's actually in Redis queues"""
    try:
        r = redis.Redis(
            host=os.getenv('REDIS_HOST', 'localhost'),
            port=int(os.getenv('REDIS_PORT', '6379')),
            db=int(os.getenv('REDIS_DB', '0')),
            password=os.getenv('REDIS_PASSWORD'),
            decode_responses=True
        )
        
        print("REDIS QUEUE INSPECTION")
        print("=" * 50)
        
        # Check all keys in Redis
        all_keys = r.keys('*')
        print(f"Total keys in Redis: {len(all_keys)}")
        
        # Look for Celery-related keys
        celery_keys = [key for key in all_keys if 'celery' in key.lower()]
        queue_keys = [key for key in all_keys if any(q in key for q in ['reid_welcome', 'reid_onboarding', 'reid_metrics'])]
        
        print(f"Celery-related keys: {celery_keys}")
        print(f"Queue-related keys: {queue_keys}")
        
        # Check specific queues
        queue_names = [
            'reid_welcome_queue',
            'reid_onboarding_queue', 
            'reid_metrics_queue',
            'celery',  # Default Celery queue
            'default'  # Another common default
        ]
        
        print("\nQUEUE CONTENTS:")
        print("-" * 30)
        
        tasks_found = 0
        for queue_name in queue_names:
            length = r.llen(queue_name)
            print(f"{queue_name}: {length} items")
            
            if length > 0:
                tasks_found += length
                # Show first few items
                items = r.lrange(queue_name, 0, min(2, length-1))
                for i, item in enumerate(items):
                    try:
                        data = json.loads(item)
                        task_name = data.get('task', 'unknown')
                        task_id = data.get('id', 'unknown')
                        print(f"  Item {i+1}: {task_name} (ID: {task_id[:8]}...)")
                    except:
                        print(f"  Item {i+1}: [Raw data: {item[:50]}...]")
        
        print(f"\nTotal tasks found in all queues: {tasks_found}")
        
        return r, tasks_found > 0
        
    except Exception as e:
        print(f"Redis inspection failed: {e}")
        return None, False

def check_celery_routing():
    """Check Celery routing configuration"""
    print("\nCELERY ROUTING INSPECTION")
    print("=" * 50)
    
    try:
        from celery_tasks import celery_app
        
        # Check broker URL
        print(f"Broker URL: {celery_app.conf.broker_url}")
        print(f"Result backend: {celery_app.conf.result_backend}")
        
        # Check task routes
        routes = celery_app.conf.task_routes
        print(f"Task routes: {routes}")
        
        # Check registered tasks
        registered = list(celery_app.tasks.keys())
        print(f"Registered tasks: {len(registered)}")
        for task in registered:
            if not task.startswith('celery.'):  # Skip built-in tasks
                print(f"  - {task}")
        
        return True
        
    except Exception as e:
        print(f"Celery routing inspection failed: {e}")
        return False

def test_direct_task_call():
    """Test calling task directly"""
    print("\nDIRECT TASK TEST")
    print("=" * 50)
    
    try:
        from celery_tasks import send_welcome_message, celery_app
        
        # Test with different routing approaches
        print("Testing direct task call...")
        
        # Method 1: Direct call with explicit routing
        result1 = send_welcome_message.apply_async(
            args=['TestUser1', 999, 0.95],
            queue='reid_welcome_queue',
            routing_key='reid_welcome_queue'
        )
        print(f"Method 1 (explicit queue): Task ID {result1.id}")
        
        # Method 2: Default routing
        result2 = send_welcome_message.delay('TestUser2', 998, 0.95)
        print(f"Method 2 (default routing): Task ID {result2.id}")
        
        # Method 3: Apply async with no specific routing
        result3 = send_welcome_message.apply_async(
            args=['TestUser3', 997, 0.95]
        )
        print(f"Method 3 (apply_async): Task ID {result3.id}")
        
        return [result1, result2, result3]
        
    except Exception as e:
        print(f"Direct task test failed: {e}")
        return []

def monitor_task_execution(task_results, timeout=30):
    """Monitor task execution"""
    if not task_results:
        return
    
    print(f"\nMONITORING TASKS ({timeout}s timeout)")
    print("=" * 50)
    
    start_time = time.time()
    completed = []
    
    while time.time() - start_time < timeout and len(completed) < len(task_results):
        for i, result in enumerate(task_results):
            if i in completed:
                continue
                
            try:
                status = result.status
                print(f"Task {i+1} ({result.id[:8]}...): {status}")
                
                if result.ready():
                    completed.append(i)
                    if result.successful():
                        print(f"  ✓ SUCCESS: {result.result}")
                    else:
                        print(f"  ✗ FAILED: {result.result}")
                
            except Exception as e:
                print(f"  ? ERROR checking status: {e}")
                completed.append(i)
        
        if len(completed) < len(task_results):
            time.sleep(2)
            print()  # Add spacing
    
    if len(completed) == len(task_results):
        print("All tasks completed!")
    else:
        print(f"Timeout reached. {len(completed)}/{len(task_results)} tasks completed.")

def fix_queue_routing():
    """Attempt to fix queue routing issues"""
    print("\nQUEUE ROUTING FIX")
    print("=" * 50)
    
    try:
        # Create a fixed version of the task routes
        fixed_routes = {
            'celery_tasks.send_welcome_message': {'queue': 'reid_welcome_queue'},
            'celery_tasks.process_onboarding': {'queue': 'reid_onboarding_queue'},
            'celery_tasks.generate_metrics_summary': {'queue': 'reid_metrics_queue'},
        }
        
        print("Creating fixed routing configuration...")
        
        # Update the celery configuration
        from celery_tasks import celery_app
        celery_app.conf.update(task_routes=fixed_routes)
        
        print("✓ Updated task routes:")
        for task, route in fixed_routes.items():
            print(f"  {task} → {route['queue']}")
        
        return True
        
    except Exception as e:
        print(f"Failed to fix routing: {e}")
        return False

def create_fixed_celery_config():
    """Create a fixed Celery configuration file"""
    config_content = '''#!/usr/bin/env python3
"""
FIXED Celery tasks configuration
This version ensures proper queue routing
"""

import os
import json
import time
from datetime import datetime
from celery import Celery

# Redis configuration
redis_host = os.getenv('REDIS_HOST', 'localhost')
redis_port = os.getenv('REDIS_PORT', '6379')
redis_db = os.getenv('REDIS_DB', '0')
redis_password = os.getenv('REDIS_PASSWORD')

if redis_password:
    redis_url = f"redis://:{redis_password}@{redis_host}:{redis_port}/{redis_db}"
else:
    redis_url = f"redis://{redis_host}:{redis_port}/{redis_db}"

print(f"[CELERY-FIXED] Using Redis: {redis_url}")

# Create Celery app
celery_app = Celery('dunitt_reid')

# FIXED CONFIGURATION - Explicit queue routing
celery_app.conf.update(
    broker_url=redis_url,
    result_backend=redis_url,
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_always_eager=False,
    
    # CRITICAL: Fixed task routing
    task_routes={
        'celery_tasks.send_welcome_message': {
            'queue': 'reid_welcome_queue',
            'routing_key': 'reid_welcome_queue'
        },
        'celery_tasks.process_onboarding': {
            'queue': 'reid_onboarding_queue', 
            'routing_key': 'reid_onboarding_queue'
        },
        'celery_tasks.generate_metrics_summary': {
            'queue': 'reid_metrics_queue',
            'routing_key': 'reid_metrics_queue'
        },
    },
    
    # Ensure task names include module name
    task_create_missing_queues=True,
    task_default_queue='celery',
    task_default_exchange='celery',
    task_default_exchange_type='direct',
    task_default_routing_key='celery'
)

# Import required libraries
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False

# Twilio configuration
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN") 
TWILIO_FROM = os.getenv("TWILIO_FROM", "whatsapp:+14155238886")
TWILIO_TO = os.getenv("TWILIO_TO", "whatsapp:+916281270645")

def get_twilio_client():
    if not TWILIO_AVAILABLE or not (TWILIO_SID and TWILIO_TOKEN):
        return None
    try:
        return Client(TWILIO_SID, TWILIO_TOKEN)
    except Exception:
        return None

# FIXED TASKS with explicit routing
@celery_app.task(bind=True, max_retries=3, name='celery_tasks.send_welcome_message')
def send_welcome_message(self, user_name, global_id, confidence, recognition_time=None, recognition_method="REID"):
    """FIXED: Send welcome message task with explicit routing"""
    try:
        print(f"[WELCOME-FIXED] Processing {user_name} (ID: {global_id})")
        
        message = f"""*Welcome to Dunitt!*

Hi {user_name}!

✅ Recognized by AI system
• Global ID: {global_id}
• Confidence: {confidence:.1%}
• Method: {recognition_method}
• Time: {recognition_time or datetime.now().strftime('%H:%M:%S')}

Your fitness journey starts now! 💪"""

        client = get_twilio_client()
        if client:
            try:
                msg = client.messages.create(
                    from_=TWILIO_FROM,
                    to=TWILIO_TO,
                    body=message
                )
                print(f"[WELCOME-FIXED] WhatsApp sent (SID: {msg.sid})")
            except Exception as e:
                print(f"[WELCOME-FIXED] Twilio error: {e}")
        else:
            print("[WELCOME-FIXED] Dry run (no Twilio):")
            print(message)

        return {
            "status": "success",
            "user_name": user_name,
            "global_id": global_id,
            "sent_at": datetime.now().isoformat(),
            "queue_used": "reid_welcome_queue"
        }
        
    except Exception as exc:
        print(f"[WELCOME-FIXED] Error: {exc}")
        if self.request.retries < self.max_retries:
            raise self.retry(countdown=60)
        return {"status": "failed", "error": str(exc)}

@celery_app.task(bind=True, max_retries=2, name='celery_tasks.process_onboarding')
def process_onboarding(self, user_name, global_id, onboarding_data):
    """FIXED: Process onboarding task with explicit routing"""
    try:
        print(f"[ONBOARDING-FIXED] Processing {user_name}")
        
        time.sleep(2)  # Simulate processing
        
        return {
            "status": "success",
            "user_name": user_name,
            "global_id": global_id,
            "completed_at": datetime.now().isoformat(),
            "queue_used": "reid_onboarding_queue"
        }
        
    except Exception as exc:
        print(f"[ONBOARDING-FIXED] Error: {exc}")
        if self.request.retries < self.max_retries:
            raise self.retry(countdown=120)
        return {"status": "failed", "error": str(exc)}

@celery_app.task(bind=True, max_retries=2, name='celery_tasks.generate_metrics_summary')
def generate_metrics_summary(self, user_name, global_id, period_days=7):
    """FIXED: Generate metrics summary with explicit routing"""
    try:
        print(f"[METRICS-FIXED] Generating summary for {user_name}")
        
        time.sleep(1)  # Simulate processing
        
        return {
            "status": "success",
            "user_name": user_name,
            "global_id": global_id,
            "period_days": period_days,
            "sent_at": datetime.now().isoformat(),
            "queue_used": "reid_metrics_queue"
        }
        
    except Exception as exc:
        print(f"[METRICS-FIXED] Error: {exc}")
        if self.request.retries < self.max_retries:
            raise self.retry(countdown=300)
        return {"status": "failed", "error": str(exc)}

@celery_app.task(name='celery_tasks.health_check')
def health_check():
    """Health check task"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "worker_id": "fixed_worker",
        "redis_url": redis_url
    }

@celery_app.task(name='celery_tasks.test_welcome_message')
def test_welcome_message():
    """Test task wrapper"""
    return send_welcome_message.delay("TestUser", 9999, 0.95, recognition_method="TEST")

if __name__ == '__main__':
    celery_app.start()
'''
    
    try:
        # Backup existing file
        if os.path.exists('celery_tasks.py'):
            backup_name = f'celery_tasks_backup_{int(time.time())}.py'
            os.rename('celery_tasks.py', backup_name)
            print(f"✓ Backed up original to {backup_name}")
        
        # Write fixed version
        with open('celery_tasks_fixed.py', 'w') as f:
            f.write(config_content)
        
        print("✓ Created celery_tasks_fixed.py with explicit queue routing")
        print("\nTo use the fixed version:")
        print("1. Stop current worker (Ctrl+C)")
        print("2. Copy fixed file: cp celery_tasks_fixed.py celery_tasks.py")
        print("3. Restart worker: python run_celery_system.py worker")
        
        return True
        
    except Exception as e:
        print(f"Failed to create fixed configuration: {e}")
        return False

def main():
    """Main diagnostic function"""
    print("CELERY QUEUE ROUTING DIAGNOSTIC")
    print("=" * 70)
    print(f"Time: {datetime.now()}")
    print()
    
    # Step 1: Check Redis queues
    redis_client, has_tasks = check_redis_queues()
    
    # Step 2: Check Celery routing
    routing_ok = check_celery_routing()
    
    # Step 3: Test direct task calls
    test_results = test_direct_task_call()
    
    # Step 4: Monitor task execution
    if test_results:
        monitor_task_execution(test_results, timeout=20)
    
    # Step 5: Check if we found the problem
    if has_tasks and test_results:
        print("\nDIAGNOSIS:")
        print("Tasks are being queued but not consumed.")
        print("This indicates a queue routing mismatch.")
        
        # Step 6: Offer fixes
        print("\nFIXES AVAILABLE:")
        print("1. Create fixed configuration file")
        print("2. Clear stuck tasks from wrong queues")
        
        choice = input("\nApply fixes? (y/N): ").strip().lower()
        if choice == 'y':
            create_fixed_celery_config()
            
            # Clear stuck tasks
            if redis_client:
                clear_choice = input("Clear stuck tasks from queues? (y/N): ").strip().lower()
                if clear_choice == 'y':
                    queues_to_clear = ['celery', 'default', 'reid_welcome_queue', 'reid_onboarding_queue', 'reid_metrics_queue']
                    for queue in queues_to_clear:
                        length = redis_client.llen(queue)
                        if length > 0:
                            redis_client.delete(queue)
                            print(f"Cleared {length} tasks from {queue}")
    
    print("\nDiagnostic complete!")

if __name__ == "__main__":
    main()
