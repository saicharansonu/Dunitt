#!/usr/bin/env python3
"""
Simple worker test - run this to verify workers work
"""
try:
    print("Testing imports...")
    from config import Config
    print(f"Config OK: {Config.__name__}")
    
    import enhanced_celery_workers
    print("Enhanced workers OK")
    
    app = enhanced_celery_workers.celery_app
    print(f"Celery app OK: {app}")
    
    print("\nTesting task...")
    result = enhanced_celery_workers.trigger_openai_summary.delay(
        task_type="test",
        user_name="TestUser", 
        context={"simple_test": True}
    )
    print(f"Task queued: {result.id}")
    
    print("\nSUCCESS: All basic tests passed!")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
