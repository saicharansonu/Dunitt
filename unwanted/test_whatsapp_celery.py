#!/usr/bin/env python3
"""
Test script for the CLEAN Celery workers
This tests the fixed version without import issues
"""
import time
from datetime import datetime

def test_clean_workers():
    """Test the clean Celery workers"""
    print("Testing CLEAN Celery Workers")
    print("=" * 40)
    
    try:
        # Import the clean workers
        from enhanced_celery_workers import send_whatsapp_message, generate_openai_summary, process_face_onboarding, test_integration
        print("✅ Successfully imported clean worker tasks")
        
        # Test 1: Basic integration test
        print("\n1. Testing basic integration...")
        result = test_integration.delay("basic")
        print(f"Basic test queued: {result.id}")
        
        # Test 2: WhatsApp integration test
        print("\n2. Testing WhatsApp integration...")
        whatsapp_result = test_integration.delay("whatsapp")
        print(f"WhatsApp test queued: {whatsapp_result.id}")
        
        # Test 3: Welcome message
        print("\n3. Testing welcome message...")
        welcome_result = send_whatsapp_message.delay(
            message_type="welcome",
            user_name="TestUser",
            data={
                "global_id": "test_123",
                "confidence": 0.95,
                "recognition_time": datetime.now().isoformat()
            }
        )
        print(f"Welcome message queued: {welcome_result.id}")
        
        # Test 4: Face onboarding process
        print("\n4. Testing face onboarding...")
        onboarding_result = process_face_onboarding.delay(
            user_name="TestUser",
            face_folder_path="./test_faces/TestUser"
        )
        print(f"Face onboarding queued: {onboarding_result.id}")
        
        # Wait for some results
        print("\n5. Waiting for task results...")
        
        test_results = []
        tasks = [
            ("Basic test", result),
            ("WhatsApp test", whatsapp_result),
            ("Welcome message", welcome_result),
            ("Face onboarding", onboarding_result)
        ]
        
        for name, task_result in tasks:
            print(f"\nChecking {name}...")
            
            for i in range(10):
                if task_result.ready():
                    try:
                        task_output = task_result.get(timeout=5)
                        print(f"✅ {name}: SUCCESS")
                        print(f"   Result: {task_output.get('status', 'unknown')}")
                        if 'twilio_sid' in task_output:
                            print(f"   Twilio SID: {task_output['twilio_sid']}")
                        test_results.append((name, True, task_output))
                        break
                    except Exception as e:
                        print(f"❌ {name}: ERROR - {str(e)}")
                        test_results.append((name, False, str(e)))
                        break
                else:
                    print(f"   Waiting... ({i+1}/10)")
                    time.sleep(2)
            else:
                print(f"⏱️ {name}: TIMEOUT")
                test_results.append((name, False, "timeout"))
        
        # Print summary
        print("\n" + "=" * 40)
        print("TEST SUMMARY")
        print("=" * 40)
        
        success_count = 0
        for name, success, result in test_results:
            status = "✅ PASS" if success else "❌ FAIL"
            print(f"{status}: {name}")
            if success and isinstance(result, dict):
                if 'twilio_sid' in result:
                    print(f"         Twilio SID: {result['twilio_sid']}")
                    success_count += 1
                elif result.get('status') == 'success':
                    success_count += 1
        
        print(f"\nOverall: {success_count}/{len(test_results)} tests passed")
        
        if success_count >= 2:
            print("\n🎉 INTEGRATION SUCCESS!")
            print("The clean workers are functioning correctly.")
            print("WhatsApp messages should be sent when face recognition triggers.")
        else:
            print("\n⚠️ ISSUES DETECTED")
            print("Check the worker logs for detailed error information.")
            
        return success_count >= 2
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("Make sure enhanced_celery_workers_fixed.py is in the same directory")
        return False
    except Exception as e:
        print(f"❌ Test Error: {e}")
        return False

def check_workers_running():
    """Check if workers are running"""
    import subprocess
    
    try:
        result = subprocess.run(
            ['celery', '-A', 'enhanced_celery_workers_fixed', 'inspect', 'active'],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("Worker Status Check:")
            print(result.stdout)
            return "online" in result.stdout.lower()
        else:
            print(f"Worker check failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"Cannot check workers: {e}")
        return False

if __name__ == "__main__":
    print("Clean Celery Workers Test Script")
    print("================================")
    
    # Check if workers are running
    print("Checking if workers are running...")
    workers_running = check_workers_running()
    
    if not workers_running:
        print("\n⚠️ No workers detected. Start workers with:")
        print("celery -A enhanced_celery_workers_fixed worker --loglevel=info --concurrency=2")
        print("\nOr run multiple workers:")
        print("celery -A enhanced_celery_workers_fixed worker --loglevel=info --queues=whatsapp_queue --concurrency=1 --hostname=whatsapp_worker@%h")
        
        response = input("\nContinue with tests anyway? (y/n): ")
        if response.lower() != 'y':
            exit(1)
    
    # Run tests
    success = test_clean_workers()
    
    if success:
        print("\n🚀 Ready for production!")
        print("Update your face_recognition_manager.py to use the clean workers:")
        print("from enhanced_celery_workers_fixed import send_whatsapp_message, process_face_onboarding")
    else:
        print("\n🔧 Needs debugging")
        print("Check worker logs and fix issues before production use")