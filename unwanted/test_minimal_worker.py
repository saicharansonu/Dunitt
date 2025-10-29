#!/usr/bin/env python3
"""
Test the minimal Celery worker to isolate the issue
"""
import time

def test_minimal_worker():
    """Test the minimal Celery setup"""
    try:
        from minimal_celery_test import simple_test, whatsapp_test
        
        print("Testing minimal Celery setup...")
        print("=" * 40)
        
        # Test 1: Simple task
        print("\n1. Testing simple task...")
        result1 = simple_test.delay("Hello from minimal test")
        print(f"Simple task queued: {result1.id}")
        
        # Wait for result
        for i in range(10):
            if result1.ready():
                try:
                    output = result1.get(timeout=5)
                    print(f"Simple task result: {output}")
                    break
                except Exception as e:
                    print(f"Simple task error: {e}")
                    break
            print(f"Waiting for simple task... ({i+1}/10)")
            time.sleep(1)
        
        # Test 2: WhatsApp task
        print("\n2. Testing WhatsApp task...")
        result2 = whatsapp_test.delay()
        print(f"WhatsApp task queued: {result2.id}")
        
        # Wait for result
        for i in range(15):
            if result2.ready():
                try:
                    output = result2.get(timeout=5)
                    print(f"WhatsApp task result: {output}")
                    if output.get('status') == 'success':
                        print(f"SUCCESS! Twilio SID: {output.get('sid')}")
                        return True
                    else:
                        print(f"WhatsApp task failed: {output.get('error')}")
                        return False
                except Exception as e:
                    print(f"WhatsApp task error: {e}")
                    return False
            print(f"Waiting for WhatsApp task... ({i+1}/15)")
            time.sleep(1)
        
        print("WhatsApp task timed out")
        return False
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

def check_celery_environment():
    """Check Celery environment and configuration"""
    try:
        import celery
        print(f"Celery version: {celery.__version__}")
        
        import billiard
        print(f"Billiard version: {billiard.__version__}")
        
        import kombu
        print(f"Kombu version: {kombu.__version__}")
        
        import redis
        r = redis.Redis(host='localhost', port=6379, db=0)
        info = r.info()
        print(f"Redis version: {info['redis_version']}")
        
        return True
    except Exception as e:
        print(f"Environment check failed: {e}")
        return False

if __name__ == "__main__":
    print("Minimal Celery Worker Test")
    print("==========================")
    
    # Check environment
    print("1. Checking environment...")
    env_ok = check_celery_environment()
    
    if not env_ok:
        print("Environment issues detected. Fix before continuing.")
        exit(1)
    
    # Run tests
    print("\n2. Testing minimal worker...")
    print("Make sure to start the worker first:")
    print("celery -A minimal_celery_test worker --loglevel=debug --concurrency=1")
    print("")
    
    input("Press Enter when worker is running...")
    
    success = test_minimal_worker()
    
    if success:
        print("\nMinimal setup works! The issue is with the complex worker configuration.")
    else:
        print("\nIssue persists even with minimal setup. This suggests:")
        print("- Celery/Billiard version compatibility issues")
        print("- Python environment problems") 
        print("- Redis configuration issues")
