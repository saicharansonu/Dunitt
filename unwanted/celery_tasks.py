#!/usr/bin/env python3
"""
Celery tasks for ReID system - Welcome messages, onboarding, and metrics
Replaces the simple Redis list consumers with proper Celery task execution
"""
import random
import os
import json
import time
from datetime import datetime, timedelta
from workout_card_system import send_whatsapp_with_image
from celery import Celery, Task
from celery.signals import worker_ready, worker_shutdown
from kombu import Queue
from welcome_template import welcome_template_manager
from workout_recommendation import extract_user_profile_from_metadata, generate_ai_workout_recommendation
import asyncio
from daily_metrics_template import daily_metrics_template_manager
# Add these imports for Selenium
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    SELENIUM_AVAILABLE = True
    print("[CELERY-IMPORT] Selenium imported successfully")
except ImportError as e:
    SELENIUM_AVAILABLE = False
    print(f"[CELERY-IMPORT] Selenium not available: {e}")

# Celery Configuration
redis_url = f"redis://{os.getenv('REDIS_HOST', 'localhost')}:{os.getenv('REDIS_PORT', '6379')}/{os.getenv('REDIS_DB', '0')}"
if os.getenv('REDIS_PASSWORD'):
    redis_url = f"redis://:{os.getenv('REDIS_PASSWORD')}@{os.getenv('REDIS_HOST', 'localhost')}:{os.getenv('REDIS_PORT', '6379')}/{os.getenv('REDIS_DB', '0')}"

# Create Celery app
celery_app = Celery('dunitt_reid_tasks')

# Celery configuration
celery_app.conf.update(
    broker_url=redis_url,
    result_backend=redis_url,
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    
    # Task routing
    task_routes={
        'celery_tasks.send_welcome_message': {'queue': 'reid_welcome_queue'},
        'celery_tasks.send_face_onboarding_message': {'queue': 'reid_onboarding_queue'},
        'celery_tasks.process_onboarding': {'queue': 'reid_onboarding_queue'},
        'celery_tasks.generate_metrics_summary': {'queue': 'reid_metrics_queue'},

        'celery_tasks.send_daily_metrics_summary': {'queue': 'reid_daily_metrics_queue'},
        'celery_tasks.send_inactivity_reminder': {'queue': 'reid_reminders_queue'},
        'celery_tasks.send_shutdown_summary_batch': {'queue': 'reid_daily_metrics_queue'},
        
        'celery_tasks.test_daily_metrics_message': {'queue': 'reid_daily_metrics_queue'},
        'celery_tasks.test_inactivity_reminder': {'queue': 'reid_reminders_queue'},

    },
    
    # Queue definitions
    task_default_queue='default',
    task_queues=(
        Queue('reid_welcome_queue', routing_key='reid_welcome'),
        Queue('reid_onboarding_queue', routing_key='reid_onboarding'),
        Queue('reid_metrics_queue', routing_key='reid_metrics'),

        Queue('reid_daily_metrics_queue', routing_key='reid_daily_metrics'),
        Queue('reid_reminders_queue', routing_key='reid_reminders'),
        
        # Default queue
        Queue('default', routing_key='default'),
    ),
    
    # Worker configuration
    worker_prefetch_multiplier=1,  # Process one task at a time
    task_acks_late=True,          # Acknowledge task after completion
    worker_disable_rate_limits=False,
    task_compression='gzip',
    
    # Retry configuration
    task_reject_on_worker_lost=True,
    task_always_eager=False,      # Set to True for testing without Redis
)

# Twilio Configuration (optional)
TWILIO_SID = os.getenv('TWILIO_ACCOUNT_SID', 'AC3456aa9710058e08d8dd484e8fd6e34e')
TWILIO_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '172808380df11588be4d1de71949f4f8')
TWILIO_FROM = os.getenv('TWILIO_FROM_WHATSAPP', 'whatsapp:+14155238886')
TWILIO_TO = os.getenv('TWILIO_TO_WHATSAPP', 'whatsapp:+916281270645')

# OpenAI Configuration (optional)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class LoggingTask(Task):
    """Base task class with logging"""
    def on_success(self, retval, task_id, args, kwargs):
        print(f"[CELERY-SUCCESS] Task {self.name} ({task_id}) completed successfully")
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        print(f"[CELERY-FAILURE] Task {self.name} ({task_id}) failed: {exc}")
    
    def on_retry(self, exc, task_id, args, kwargs, einfo):
        print(f"[CELERY-RETRY] Task {self.name} ({task_id}) retrying: {exc}")

# Helper functions
def get_twilio_client():
    """Get Twilio client if credentials available"""
    print(f"[TWILIO-DEBUG] TWILIO_SID: {TWILIO_SID}")
    print(f"[TWILIO-DEBUG] TWILIO_TOKEN: {TWILIO_TOKEN[:8]}..." if TWILIO_TOKEN else "[TWILIO-DEBUG] No token")
    
    if not (TWILIO_SID and TWILIO_TOKEN):
        print("[TWILIO-DEBUG] Missing credentials, returning None")
        return None
    try:
        from twilio.rest import Client
        client = Client(TWILIO_SID, TWILIO_TOKEN)
        print("[TWILIO-DEBUG] Client created successfully")
        return client
    except ImportError:
        print("[TWILIO] twilio library not installed: pip install twilio")
        return None
    except Exception as e:
        print(f"[TWILIO] Failed to initialize client: {e}")
        return None

def get_openai_client():
    """Get OpenAI client if API key available"""
    if not OPENAI_API_KEY:
        return None
    try:
        import openai
        openai.api_key = OPENAI_API_KEY
        return openai
    except ImportError:
        print("[OPENAI] openai library not installed: pip install openai")
        return None
    except Exception as e:
        print(f"[OPENAI] Failed to initialize client: {e}")
        return None

# ============= WELCOME MESSAGE TASKS =============
# ============= FACE ONBOARDING TASKS =============

# ============= FACE ONBOARDING TASKS =============

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=60)
def send_face_onboarding_message(self, user_name):
    """Face onboarding message task"""
    try:
        print(f"[FACE-ONBOARD-TASK] Sending onboarding message for {user_name}")
        
        # Import the corrected function from workout_recommendation.py
        from workout_recommendation import _render_face_onboarding_message
        message_body = _render_face_onboarding_message(user_name)
        
        # Send the message
        success = _send_whatsapp_message(message_body)
        
        if success:
            print(f"[FACE-ONBOARD-TASK] Successfully sent onboarding message to {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "sent_at": datetime.now().isoformat()
            }
        else:
            print(f"[FACE-ONBOARD-TASK] Failed to send message to {user_name}, retrying...")
            raise self.retry(countdown=60, max_retries=2)
            
    except Exception as exc:
        print(f"[FACE-ONBOARD-TASK] Error sending message for {user_name}: {exc}")
        raise self.retry(exc=exc, countdown=60, max_retries=2)
    

@celery_app.task(base=LoggingTask, bind=True, max_retries=3, default_retry_delay=60)
def send_welcome_message(self, user_name, global_id, confidence, recognition_time=None, recognition_method="REID-FACE"):
    """
    Celery task to send welcome message via WhatsApp
    
    Args:
        user_name (str): Recognized username
        global_id (int): Global ID from ReID system
        confidence (float): Recognition confidence
        recognition_time (str): ISO timestamp of recognition
        recognition_method (str): Method used for recognition
    """
    try:
        print(f"[WELCOME-TASK] Processing welcome for {user_name} (Global ID: {global_id})")
        
        # Prepare message
        recognition_time = recognition_time or datetime.now().isoformat()
        
        message_body = _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method)
        
        # Send via WhatsApp
        success = _send_whatsapp_message(message_body)
        
        if success:
            # Log successful welcome
            _log_welcome_event(user_name, global_id, confidence, recognition_time, "SUCCESS")
            print(f"[WELCOME-TASK] Successfully sent welcome to {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "sent_at": datetime.now().isoformat()
            }
        else:
            # Retry on failure
            print(f"[WELCOME-TASK] Failed to send welcome to {user_name}, retrying...")
            raise self.retry(countdown=60, max_retries=3)
            
    except Exception as exc:
        print(f"[WELCOME-TASK] Error processing welcome for {user_name}: {exc}")
        _log_welcome_event(user_name, global_id, confidence, recognition_time, f"FAILED: {exc}")
        raise self.retry(exc=exc, countdown=60, max_retries=3)

def _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method):
    """Render personalized welcome message with dynamic greeting style"""
    return welcome_template_manager.render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method)

def _send_whatsapp_message(message_body, image_path=None):
    """Send WhatsApp message via Twilio with optional image"""
    client = get_twilio_client()
    
    if client:
        try:
            message_params = {
                'from_': TWILIO_FROM,
                'to': TWILIO_TO,
                'body': message_body
            }
            
            # Add image if provided
            if image_path and os.path.exists(image_path):
                try:
                    # For Twilio, you need a publicly accessible URL
                    # For now, we'll include the image info in the message
                    message_params['body'] += f"\n\n📸 Workout card generated: {os.path.basename(image_path)}"
                    print(f"[WHATSAPP] Image noted in message: {image_path}")
                except Exception as e:
                    print(f"[WHATSAPP] Error handling image: {e}")
            
            message = client.messages.create(**message_params)
            print(f"[WHATSAPP] Message sent successfully (SID: {message.sid})")
            return True
        except Exception as e:
            print(f"[WHATSAPP] Failed to send message: {e}")
            return False
    else:
        # Dry run mode - just log
        print(f"[WHATSAPP-DRY-RUN] Would send message:")
        print("=" * 50)
        print(message_body)
        if image_path:
            print(f"With image: {image_path}")
        print("=" * 50)
        return True  # Return True for testing
    
@celery_app.task
def test_workout_card_generation():
    """Test task for workout card generation"""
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
    
    return send_daily_metrics_summary.delay(
        user_name="TestUser",
        global_id=999,
        metrics_data=test_metrics
    )

    
def _log_welcome_event(user_name, global_id, confidence, recognition_time, status):
    """Log welcome event for tracking"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "event_type": "welcome_message",
        "user_name": user_name,
        "global_id": global_id,
        "confidence": confidence,
        "recognition_time": recognition_time,
        "status": status
    }
    
    # Log to file (you can also send to database)
    try:
        log_file = "dunitt_welcome_events.log"
        with open(log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[WELCOME-LOG] Failed to write log: {e}")



def generate_image_with_selenium(html_content: str, output_path: str, padding: int = 80) -> bool:
    """Generate image of the workout card with proper cropping and padding."""
    
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.common.by import By
        import tempfile, os, time
        from PIL import Image

        print(f"[SELENIUM-IMAGE] Starting image generation to {output_path}")

        # Create temp HTML file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            f.write(html_content)
            temp_html_path = f.name

        print(f"[SELENIUM-IMAGE] Created temp HTML: {temp_html_path}")

        # Setup Chrome options
        chrome_options = Options()
        chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1200,2000')
        chrome_options.add_argument('--force-device-scale-factor=2')

        # Create driver
        try:
            driver = webdriver.Chrome(options=chrome_options)
        except Exception as e:
            print(f"[SELENIUM-IMAGE] ChromeDriver error: {e}")
            return False

        try:
            # Navigate to HTML file
            file_url = temp_html_path.replace("\\", "/")
            if not file_url.startswith('/'):
                file_url = '/' + file_url
            driver.get(f'file://{file_url}')
            print(f"[SELENIUM-IMAGE] Loaded URL: file://{file_url}")

            # Wait for content to load and JavaScript to execute
            time.sleep(3)
            
            # Wait for canvas elements to be drawn
            driver.execute_script("""
                return new Promise((resolve) => {
                    if (typeof drawMetricRings === 'function') {
                        setTimeout(() => {
                            resolve();
                        }, 2000);
                    } else {
                        resolve();
                    }
                });
            """)
            
            time.sleep(2)  # Additional wait for rendering

            # Method 1: Try to get the workout card element bounds
            try:
                card_element = driver.find_element(By.CSS_SELECTOR, ".workout-card")
                
                # Get the card's position and size
                card_rect = driver.execute_script("""
                    var element = arguments[0];
                    var rect = element.getBoundingClientRect();
                    return {
                        x: rect.left,
                        y: rect.top,
                        width: rect.width,
                        height: rect.height
                    };
                """, card_element)
                
                print(f"[SELENIUM-IMAGE] Card bounds: {card_rect}")
                
                # Take full screenshot first
                temp_full_screenshot = output_path.replace(".png", "_temp_full.png")
                driver.save_screenshot(temp_full_screenshot)
                
                # Now crop the image using PIL
                with Image.open(temp_full_screenshot) as img:
                    # Get device pixel ratio (since we used force-device-scale-factor=2)
                    pixel_ratio = driver.execute_script("return window.devicePixelRatio;")
                    
                    # Calculate crop coordinates with device pixel ratio
                    left = max(0, int((card_rect['x'] - padding) * pixel_ratio))
                    top = max(0, int((card_rect['y'] - padding) * pixel_ratio))
                    right = min(img.width, int((card_rect['x'] + card_rect['width'] + padding) * pixel_ratio))
                    bottom = min(img.height, int((card_rect['y'] + card_rect['height'] + padding) * pixel_ratio))
                    
                    print(f"[SELENIUM-IMAGE] Crop coordinates: left={left}, top={top}, right={right}, bottom={bottom}")
                    print(f"[SELENIUM-IMAGE] Original image size: {img.width}x{img.height}")
                    print(f"[SELENIUM-IMAGE] Pixel ratio: {pixel_ratio}")
                    
                    # Crop the image
                    cropped = img.crop((left, top, right, bottom))
                    
                    # Save the cropped image
                    cropped.save(output_path, "PNG", quality=95, optimize=True)
                    print(f"[SELENIUM-IMAGE] Cropped card saved with padding {padding}px")

                # Clean up temp screenshot
                if os.path.exists(temp_full_screenshot):
                    os.unlink(temp_full_screenshot)
                    
            except Exception as crop_error:
                print(f"[SELENIUM-IMAGE] Element-based cropping failed: {crop_error}")
                
                # Method 2: Fallback - take screenshot of the whole download-wrapper
                try:
                    wrapper_element = driver.find_element(By.CSS_SELECTOR, ".download-wrapper")
                    
                    # Scroll to the wrapper to ensure it's in view
                    driver.execute_script("arguments[0].scrollIntoView(true);", wrapper_element)
                    time.sleep(1)
                    
                    # Take screenshot of just the wrapper element
                    wrapper_element.screenshot(output_path)
                    print(f"[SELENIUM-IMAGE] Wrapper screenshot saved")
                    
                except Exception as wrapper_error:
                    print(f"[SELENIUM-IMAGE] Wrapper screenshot failed: {wrapper_error}")
                    
                    # Method 3: Final fallback - full page screenshot
                    driver.save_screenshot(output_path)
                    print(f"[SELENIUM-IMAGE] Full page screenshot saved as fallback")

            driver.quit()

        except Exception as e:
            print(f"[SELENIUM-IMAGE] Screenshot/crop error: {e}")
            driver.quit()
            return False
        finally:
            try:
                os.unlink(temp_html_path)
            except:
                pass

        # Verify the output file was created and has reasonable size
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"[SELENIUM-IMAGE] Final image size: {file_size} bytes")
            
            # Check if image is reasonable size (at least 10KB)
            if file_size > 10240:  
                return True
            else:
                print(f"[SELENIUM-IMAGE] Generated image too small, treating as failed")
                return False
        else:
            print("[SELENIUM-IMAGE] No image file created")
            return False

    except ImportError as e:
        if "PIL" in str(e):
            print("[SELENIUM-IMAGE] Pillow not available: pip install Pillow")
        elif "selenium" in str(e):
            print("[SELENIUM-IMAGE] Selenium not available: pip install selenium")
        return False
    except Exception as e:
        print(f"[SELENIUM-IMAGE] Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
# ============= ONBOARDING TASKS =============
def debug_image_generation(user_name, metrics_data):
    """Debug function to test image generation step by step"""
    try:
        from workout_card_system import WorkoutCardGenerator
        import os
        
        print(f"[DEBUG] Starting image generation debug for {user_name}")
        
        # Test 1: Check if user folder can be created
        generator = WorkoutCardGenerator()
        user_folder = generator.get_user_folder(user_name)
        print(f"[DEBUG] User folder created: {user_folder}")
        print(f"[DEBUG] User folder exists: {os.path.exists(user_folder)}")
        print(f"[DEBUG] User folder writable: {os.access(user_folder, os.W_OK)}")
        
        # Test 2: Check HTML generation
        html_content = generator.generate_html_with_metrics(user_name, metrics_data)
        print(f"[DEBUG] HTML content length: {len(html_content)}")
        
        # Test 3: Check image path
        from datetime import datetime
        today = datetime.now().strftime('%Y-%m-%d')
        image_path = user_folder / f"workout_card_{today}.png"
        print(f"[DEBUG] Target image path: {image_path}")
        
        # Test 4: Try creating a simple test file
        test_file = user_folder / "test.txt"
        with open(test_file, 'w') as f:
            f.write("test")
        print(f"[DEBUG] Test file created: {os.path.exists(test_file)}")
        os.remove(test_file)
        
        # Test 5: Check system dependencies
        import subprocess
        
        # Check Node.js
        try:
            result = subprocess.run(['node', '--version'], capture_output=True, text=True, timeout=5)
            print(f"[DEBUG] Node.js version: {result.stdout.strip()}")
        except Exception as e:
            print(f"[DEBUG] Node.js not available: {e}")

        # Test 7: Try Selenium image generation
        print(f"[DEBUG] Attempting Selenium image generation...")
        try:
            selenium_result = generate_image_with_selenium(html_content, str(image_path))
            print(f"[DEBUG] Selenium result: {selenium_result}")
            if os.path.exists(str(image_path)):
                size = os.path.getsize(str(image_path))
                print(f"[DEBUG] Selenium image size: {size} bytes")
                # Don't remove the image so you can check it
                print(f"[DEBUG] Image saved at: {image_path}")
        except Exception as e:
            print(f"[DEBUG] Selenium failed: {e}")
            
    except Exception as e:
        print(f"[DEBUG] Debug function failed: {e}")
        import traceback
        traceback.print_exc()

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=120)
def process_onboarding(self, user_name, global_id, onboarding_data):
    """
    Celery task for user onboarding process
    
    Args:
        user_name (str): Username
        global_id (int): Global ID
        onboarding_data (dict): User data collected during onboarding
    """
    try:
        print(f"[ONBOARDING-TASK] Processing onboarding for {user_name}")
        
        # Process onboarding data
        processed_data = _process_onboarding_data(user_name, global_id, onboarding_data)
        
        # Create personalized workout plan
        workout_plan = _generate_initial_workout_plan(user_name, processed_data)
        
        # Send onboarding completion message
        onboarding_message = _render_onboarding_message(user_name, workout_plan)
        success = _send_whatsapp_message(onboarding_message)
        
        if success:
            # Save user profile
            _save_user_profile(user_name, global_id, processed_data, workout_plan)
            
            print(f"[ONBOARDING-TASK] Completed onboarding for {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "completed_at": datetime.now().isoformat()
            }
        else:
            raise self.retry(countdown=120, max_retries=2)
            
    except Exception as exc:
        print(f"[ONBOARDING-TASK] Error processing onboarding for {user_name}: {exc}")
        raise self.retry(exc=exc, countdown=120, max_retries=2)

def _process_onboarding_data(user_name, global_id, onboarding_data):
    """Process and validate onboarding data"""
    processed = {
        "user_name": user_name,
        "global_id": global_id,
        "fitness_level": onboarding_data.get("fitness_level", "beginner"),
        "goals": onboarding_data.get("goals", ["general_fitness"]),
        "available_time": onboarding_data.get("available_time", 30),  # minutes
        "preferences": onboarding_data.get("preferences", {}),
        "processed_at": datetime.now().isoformat()
    }
    return processed

def _generate_initial_workout_plan(user_name, processed_data):
    """Generate initial workout plan based on user data"""
    fitness_level = processed_data.get("fitness_level", "beginner")
    goals = processed_data.get("goals", ["general_fitness"])
    
    # Simple workout plan generation logic
    workout_plan = {
        "plan_type": f"{fitness_level}_starter",
        "duration_weeks": 4,
        "workouts_per_week": 3 if fitness_level == "beginner" else 4,
        "focus_areas": goals,
        "created_for": user_name,
        "created_at": datetime.now().isoformat()
    }
    
    return workout_plan

def _render_onboarding_message(user_name, workout_plan):
    """Render onboarding completion message"""
    message = f"""*Onboarding Complete! 🎊*

Welcome aboard, {user_name}! 

Your personalized fitness plan is ready:
• Plan Type: {workout_plan['plan_type'].replace('_', ' ').title()}
• Duration: {workout_plan['duration_weeks']} weeks
• Frequency: {workout_plan['workouts_per_week']} workouts per week
• Focus: {', '.join(workout_plan['focus_areas'])}

Your first workout starts now! The system will guide you through each session. 🏋️‍♀️

Good luck on your fitness journey! 🌟"""

    return message

def _save_user_profile(user_name, global_id, processed_data, workout_plan):
    """Save user profile to file/database"""
    profile = {
        "user_name": user_name,
        "global_id": global_id,
        "onboarding_data": processed_data,
        "workout_plan": workout_plan,
        "created_at": datetime.now().isoformat()
    }
    
    try:
        profile_file = f"user_profiles/{user_name}_{global_id}.json"
        os.makedirs("user_profiles", exist_ok=True)
        with open(profile_file, "w") as f:
            json.dump(profile, f, indent=2)
        print(f"[PROFILE] Saved profile for {user_name}")
    except Exception as e:
        print(f"[PROFILE] Failed to save profile for {user_name}: {e}")

# ============= METRICS TASKS =============

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def generate_metrics_summary(self, user_name, global_id, period_days=7):
    """
    Celery task to generate and send workout metrics summary
    
    Args:
        user_name (str): Username
        global_id (int): Global ID
        period_days (int): Number of days to include in summary
    """
    try:
        print(f"[METRICS-TASK] Generating {period_days}-day summary for {user_name}")
        
        # Collect metrics data
        metrics_data = _collect_user_metrics(user_name, global_id, period_days)
        
        # Generate OpenAI summary if available
        ai_summary = _generate_ai_summary(user_name, metrics_data)
        
        # Create metrics message
        metrics_message = _render_metrics_message(user_name, metrics_data, ai_summary, period_days)
        
        # Send message
        success = _send_whatsapp_message(metrics_message)
        
        if success:
            # Log metrics sent
            _log_metrics_event(user_name, global_id, period_days, metrics_data, "SUCCESS")
            
            print(f"[METRICS-TASK] Sent metrics summary to {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "period_days": period_days,
                "sent_at": datetime.now().isoformat()
            }
        else:
            raise self.retry(countdown=300, max_retries=2)
            
    except Exception as exc:
        print(f"[METRICS-TASK] Error generating metrics for {user_name}: {exc}")
        _log_metrics_event(user_name, global_id, period_days, {}, f"FAILED: {exc}")
        raise self.retry(exc=exc, countdown=300, max_retries=2)

def _collect_user_metrics(user_name, global_id, period_days):
    """Collect user metrics for the specified period"""
    # Placeholder - integrate with your actual metrics collection
    end_date = datetime.now()
    start_date = end_date - timedelta(days=period_days)
    
    # Mock metrics data - replace with actual data collection
    metrics = {
        "period_start": start_date.isoformat(),
        "period_end": end_date.isoformat(),
        "period_days": period_days,
        "total_workouts": 4,  # Replace with actual count
        "total_duration_minutes": 180,  # Replace with actual duration
        "avg_workout_duration": 45,
        "workout_types": ["cardio", "strength", "flexibility"],
        "calories_burned": 850,  # Estimated
        "consistency_score": 0.85,  # 85% consistency
        "achievements": ["completed_week", "personal_best"]
    }
    
    return metrics

def _generate_ai_summary(user_name, metrics_data):
    """Generate AI-powered workout summary using OpenAI"""
    openai = get_openai_client()
    
    if not openai:
        return f"Great progress this week, {user_name}! Keep up the excellent work!"
    
    try:
        prompt = f"""Generate a motivational fitness summary for {user_name} based on these metrics:
        
        - Total workouts: {metrics_data['total_workouts']}
        - Total duration: {metrics_data['total_duration_minutes']} minutes
        - Consistency: {metrics_data['consistency_score']:.0%}
        - Workout types: {', '.join(metrics_data['workout_types'])}
        - Achievements: {', '.join(metrics_data['achievements'])}
        
        Write a brief, encouraging message (2-3 sentences) highlighting their progress and motivating continued effort."""
        
        response = openai.Completion.create(
            engine="text-davinci-003",
            prompt=prompt,
            max_tokens=150,
            temperature=0.7
        )
        
        return response.choices[0].text.strip()
        
    except Exception as e:
        print(f"[OPENAI] Failed to generate AI summary: {e}")
        return f"Excellent work this week, {user_name}! Your dedication is paying off. Keep pushing forward! 💪"

def _render_metrics_message(user_name, metrics_data, ai_summary, period_days):
    """Render metrics summary message"""
    message = f"""*Weekly Progress Report 📊*

Hi {user_name}! Here's your {period_days}-day fitness summary:

🏋️ *Workouts*
• Completed: {metrics_data['total_workouts']} sessions
• Total time: {metrics_data['total_duration_minutes']} minutes
• Average: {metrics_data['avg_workout_duration']} min/session

💪 *Performance*
• Consistency: {metrics_data['consistency_score']:.0%}
• Calories burned: ~{metrics_data['calories_burned']} kcal
• Workout variety: {len(metrics_data['workout_types'])} types

🏆 *Achievements*
{chr(10).join(f"• {achievement.replace('_', ' ').title()}" for achievement in metrics_data['achievements'])}

*AI Coach Says:*
{ai_summary}

Keep up the fantastic work! 🌟"""

    return message

def _log_metrics_event(user_name, global_id, period_days, metrics_data, status):
    """Log metrics event"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "event_type": "metrics_summary",
        "user_name": user_name,
        "global_id": global_id,
        "period_days": period_days,
        "metrics_data": metrics_data,
        "status": status
    }
    
    try:
        log_file = "dunitt_metrics_events.log"
        with open(log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[METRICS-LOG] Failed to write log: {e}")

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def send_daily_metrics_summary(self, user_name, global_id, metrics_data):
    """
    Enhanced daily metrics with actual image generation and WhatsApp attachment
    THIS IS THE MAIN FUNCTION THAT GETS CALLED FOR WORKOUT CARDS
    """
    try:
        print(f"[WORKOUT-CARD-TASK] Generating workout card for {user_name}")
        
        # Import from workout_card_system.py
        try:
            from workout_card_system import (
                WorkoutCardGenerator,
                SuspenseHookManager, 
                create_fallback_best_metric,
                create_suspense_message_with_metrics,
                send_whatsapp_with_image
            )
        except ImportError as e:
            print(f"[WORKOUT-CARD] Cannot import workout card system: {e}")
            return send_enhanced_text_message(user_name, global_id, metrics_data)
        
        # Initialize the generators
        workout_generator = WorkoutCardGenerator()
        suspense_manager = SuspenseHookManager()
        
        # Get best metric analysis
        best_metric_info = create_fallback_best_metric(metrics_data)
        
        # Generate suspense hook
        suspense_hook = suspense_manager.get_hook_by_performance(metrics_data, best_metric_info)
        
        # Generate HTML content
        html_content = workout_generator.generate_html_with_metrics(user_name, metrics_data)
        
        # Create user folder and image path
        user_folder = workout_generator.get_user_folder(user_name)
        today = datetime.now().strftime('%Y-%m-%d')
        image_path = user_folder / f"workout_card_{today}.png"
        
        # Generate image - try Puppeteer first, fallback to wkhtmltoimage

        image_generated = False
        try:
            image_generated = generate_image_with_selenium(html_content, str(image_path))
            if image_generated:
                print(f"[WORKOUT-CARD] Image generated with Selenium: {image_path}")
        except Exception as e:
            print(f"[WORKOUT-CARD] Selenium failed: {e}")
        
        if not image_generated:
        # Try Puppeteer first
            try:
                image_generated = asyncio.run(workout_generator.generate_image_with_puppeteer(
                    html_content, str(image_path)
                ))
                if image_generated:
                    print(f"[WORKOUT-CARD] Image generated with Puppeteer: {image_path}")
            except Exception as e:
                print(f"[WORKOUT-CARD] Puppeteer failed: {e}")
            
        # Fallback to wkhtmltoimage
        if not image_generated:
            try:
                image_generated = workout_generator.generate_image_with_wkhtmltoimage(
                    html_content, str(image_path)
                )
                if image_generated:
                    print(f"[WORKOUT-CARD] Image generated with wkhtmltoimage: {image_path}")
            except Exception as e:
                print(f"[WORKOUT-CARD] wkhtmltoimage failed: {e}")
        
        # Verify image was actually created and has content
        if image_generated and os.path.exists(str(image_path)):
            file_size = os.path.getsize(str(image_path))
            if file_size < 1024:  # Less than 1KB indicates a problem
                print(f"[WORKOUT-CARD] Generated image too small ({file_size} bytes), treating as failed")
                image_generated = False
                os.remove(str(image_path))  # Remove the bad file
        
        # Create enhanced message with suspense hook
        message_body = create_suspense_message_with_metrics(
            user_name, metrics_data, best_metric_info, suspense_hook
        )
        
        # Send message with or without image
        if image_generated and verify_image_before_sending(str(image_path)):
            success = send_whatsapp_with_image(message_body, str(image_path))
        else:
            print(f"[WORKOUT-CARD] Sending text-only message")
            success = _send_whatsapp_message(message_body)
        
        if success:
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "image_generated": image_generated,
                "image_path": str(image_path) if image_generated else None,
                "best_metric": best_metric_info.get('best_metric', 'workout completion'),
                "sent_at": datetime.now().isoformat()
            }
        else:
            raise Exception("Failed to send WhatsApp message")
            
    except Exception as exc:
        print(f"[WORKOUT-CARD] Error: {exc}")
        
        # Retry logic
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=300 * (2 ** self.request.retries))
        
        # Final fallback to original system
        return send_original_daily_metrics(user_name, global_id, metrics_data)
    

def upload_and_send_whatsapp_image(message_body, image_path):
    """Upload image to Twilio and send WhatsApp message with attachment"""
    client = get_twilio_client()
    print(f"[WHATSAPP-IMAGE-DEBUG] Client available: {client is not None}")
    
    if not client or not os.path.exists(image_path):
        print(f"[WHATSAPP-IMAGE] Client unavailable or image missing, sending text only")
        return _send_whatsapp_message(message_body)
    
    try:
        print(f"[WHATSAPP-IMAGE] Attempting to send image: {image_path}")
        
        # Method 1: Try direct media_url approach
        try:
            message = client.messages.create(
                from_=TWILIO_FROM,
                to=TWILIO_TO,
                body=message_body,
                media_url=[f'file://{os.path.abspath(image_path)}']
            )
            print(f"[WHATSAPP-IMAGE] Direct method successful (SID: {message.sid})")
            return True
            
        except Exception as e1:
            print(f"[WHATSAPP-IMAGE] Direct method failed: {e1}")
            
            # Method 2: Try without file:// prefix
            try:
                message = client.messages.create(
                    from_=TWILIO_FROM,
                    to=TWILIO_TO,
                    body=message_body,
                    media_url=[os.path.abspath(image_path)]
                )
                print(f"[WHATSAPP-IMAGE] Absolute path method successful (SID: {message.sid})")
                return True
                
            except Exception as e2:
                print(f"[WHATSAPP-IMAGE] Absolute path method failed: {e2}")
                
                # Method 3: Try uploading to Twilio media first
                try:
                    # Read image as base64
                    import base64
                    with open(image_path, 'rb') as f:
                        image_data = base64.b64encode(f.read()).decode()
                    
                    # Get MIME type
                    import mimetypes
                    content_type, _ = mimetypes.guess_type(image_path)
                    if not content_type:
                        content_type = 'image/png'
                    
                    print(f"[WHATSAPP-IMAGE] Trying base64 upload method...")
                    
                    # This approach depends on your Twilio setup
                    # For now, fall back to text with image info
                    raise Exception("Base64 upload not implemented")
                    
                except Exception as e3:
                    print(f"[WHATSAPP-IMAGE] All upload methods failed: {e3}")
                    
                    # Final fallback: text with image info
                    image_size = os.path.getsize(image_path) / 1024
                    fallback_message = f"{message_body}\n\n📸 Workout card generated ({image_size:.0f}KB)\n🎯 Saved locally: {os.path.basename(image_path)}"
                    
                    return _send_whatsapp_message(fallback_message)
        
    except Exception as e:
        print(f"[WHATSAPP-IMAGE] Critical error: {e}")
        return _send_whatsapp_message(message_body)


def verify_image_before_sending(image_path):
    """Verify image exists and is valid before sending"""
    try:
        if not os.path.exists(image_path):
            print(f"[IMAGE-VERIFY] Image does not exist: {image_path}")
            return False
        
        file_size = os.path.getsize(image_path)
        if file_size == 0:
            print(f"[IMAGE-VERIFY] Image file is empty: {image_path}")
            return False
        
        if file_size > 5 * 1024 * 1024:  # 5MB limit for WhatsApp
            print(f"[IMAGE-VERIFY] Image too large ({file_size} bytes): {image_path}")
            return False
        
        print(f"[IMAGE-VERIFY] Image valid: {os.path.basename(image_path)} ({file_size} bytes)")
        return True
        
    except Exception as e:
        print(f"[IMAGE-VERIFY] Error verifying image: {e}")
        return False


def send_enhanced_text_message(user_name, global_id, metrics_data):
    """Enhanced text message if workout card system fails"""
    try:
        calories = metrics_data.get('calories_burned', 0)
        reps = metrics_data.get('total_exercise_reps', 0)
        steps = metrics_data.get('total_steps', 0)
        
        if calories >= 400:
            best_metric = f"{calories} calories burned"
            hook = "Wait... did you just break a record? 🤨"
        elif reps >= 100:
            best_metric = f"{reps} total reps"  
            hook = "Someone's been busy at the gym... 🤨"
        else:
            best_metric = "showing up and doing it"
            hook = "We see you showing up... 👁️"
        
        message = f"""*{hook}*

Yes {user_name}, we caught every single rep! 🔥

*Amazing work today!*

📊 *Today's Victory Report:*
💪 Reps: {reps} total movements
🔥 Calories: {calories} kcal torched  
👟 Steps: {steps} total steps

*Your best metric today?*
✨ {best_metric}

That's exactly the energy that builds champions! 💎

Keep building that legacy, one workout at a time! 🚀

*#DunittDaily #ChampionMindset*"""

        success = _send_whatsapp_message(message)
        return {
            "status": "success_enhanced_text",
            "user_name": user_name,
            "sent_at": datetime.now().isoformat()
        }
    except Exception as e:
        return {"status": "failed", "error": str(e)}


def send_original_daily_metrics(user_name, global_id, metrics_data):
    """Ultimate fallback to original daily metrics system"""
    try:
        ai_summary = _generate_daily_ai_summary(user_name, metrics_data)
        daily_message = daily_metrics_template_manager.generate_daily_metrics_message(
            user_name, metrics_data, ai_summary
        )
        success = _send_whatsapp_message(daily_message)
        
        return {
            "status": "success_original_fallback",
            "user_name": user_name,
            "sent_at": datetime.now().isoformat()
        }
    except Exception as e:
        return {"status": "failed", "error": str(e)}
    

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def send_inactivity_reminder(self, user_name, global_id, inactive_minutes):
    """
    Celery task to send inactivity reminder (15+ minutes of no activity)
    
    Args:
        user_name (str): Username
        global_id (int): Global ID
        inactive_minutes (int): Minutes of inactivity
    """
    try:
        print(f"[INACTIVITY-TASK] Sending reminder for {user_name} ({inactive_minutes} min inactive)")
        
        # Create inactivity reminder message
        inactivity_message = f"""*Gentle Check-in 👋*

Hi {user_name}!

You've been away from your workout for {inactive_minutes} minutes. No pressure - just wanted to check if you're taking a planned break or if you're ready to get back to it!

*Remember:*
• Rest between sets is important 🛌
• Hydration breaks are essential 💧
• Listen to your body's needs 🎵

*When you're ready:*
Your workout is waiting for you! Every moment you return to training is a victory. 💪

_Take your time, we're here when you're ready!_ ✨"""
        
        # Send message
        success = _send_whatsapp_message(inactivity_message)
        
        if success:
            print(f"[INACTIVITY-TASK] Sent inactivity reminder to {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "reminder_type": "inactivity",
                "inactive_minutes": inactive_minutes,
                "sent_at": datetime.now().isoformat()
            }
        else:
            raise self.retry(countdown=300, max_retries=2)
            
    except Exception as exc:
        print(f"[INACTIVITY-TASK] Error sending reminder for {user_name}: {exc}")
        raise self.retry(exc=exc, countdown=300, max_retries=2)

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def send_shutdown_summary_batch(self, recognized_users_data):
    """
    Celery task to send daily summaries for all recognized users during shutdown
    
    Args:
        recognized_users_data (list): List of user data dictionaries
    """
    try:
        print(f"[SHUTDOWN-SUMMARY-TASK] Processing batch summary for {len(recognized_users_data)} users")
        
        results = []
        for user_data in recognized_users_data:
            user_name = user_data.get('username')
            global_id = user_data.get('global_id')
            metrics_data = user_data.get('metrics_data', {})
            
            try:
                # Generate AI summary for this user
                ai_summary = _generate_daily_ai_summary(user_name, metrics_data)
                
                # Create daily metrics message
                daily_message = daily_metrics_template_manager.generate_daily_metrics_message(
                    user_name, metrics_data, ai_summary
                )
                
                # Add shutdown context
                shutdown_message = daily_message + f"""

*Session Complete! 🎯*
Your workout session has ended. Great job showing up and putting in the work today!

See you next time, {user_name}! Keep building that momentum! 🚀"""
                
                # Send message
                success = _send_whatsapp_message(shutdown_message)
                
                if success:
                    results.append({
                        "user_name": user_name,
                        "status": "success"
                    })
                    print(f"[SHUTDOWN-SUMMARY] Sent shutdown summary to {user_name}")
                else:
                    results.append({
                        "user_name": user_name,
                        "status": "failed"
                    })
                
                # Small delay between messages
                time.sleep(1)
                
            except Exception as user_error:
                print(f"[SHUTDOWN-SUMMARY] Error processing {user_name}: {user_error}")
                results.append({
                    "user_name": user_name,
                    "status": "error",
                    "error": str(user_error)
                })
        
        successful_sends = len([r for r in results if r["status"] == "success"])
        
        print(f"[SHUTDOWN-SUMMARY-TASK] Completed: {successful_sends}/{len(recognized_users_data)} sent successfully")
        
        return {
            "status": "completed",
            "total_users": len(recognized_users_data),
            "successful_sends": successful_sends,
            "results": results,
            "sent_at": datetime.now().isoformat()
        }
        
    except Exception as exc:
        print(f"[SHUTDOWN-SUMMARY-TASK] Batch processing error: {exc}")
        raise self.retry(exc=exc, countdown=300, max_retries=2)

# ============= HELPER FUNCTIONS FOR DAILY METRICS =============

def _generate_daily_ai_summary(user_name, metrics_data):
    """Generate AI-powered daily workout summary using OpenAI (focused on daily activity)"""
    openai_client = get_openai_client()
    
    if not openai_client:
        return f"Great effort today, {user_name}! Your consistency is building something amazing. Keep it up!"
    
    try:
        # Extract daily metrics
        total_steps = metrics_data.get('total_steps', 0)
        total_reps = metrics_data.get('total_exercise_reps', 0)
        workout_duration = metrics_data.get('total_duration_minutes', 0)
        workout_sessions = metrics_data.get('total_workouts', 0)
        calories_burned = metrics_data.get('calories_burned', 0)
        
        prompt = f"""Generate a personalized daily fitness summary for {user_name} based on TODAY'S activity:

TODAY'S METRICS:
- Workout sessions: {workout_sessions}
- Total steps: {total_steps}
- Exercise reps: {total_reps}
- Training duration: {workout_duration} minutes
- Estimated calories: {calories_burned}

CONTEXT: This is a DAILY summary (not weekly). Focus on today's specific achievements and provide encouraging, specific feedback about their daily performance.

Write 2-3 sentences that:
1. Acknowledge their specific daily achievements (be specific about what they did)
2. Provide encouraging feedback about their daily progress
3. Give a positive, motivating message for tomorrow

Keep it personal, encouraging, and focused on TODAY'S efforts. Avoid generic statements."""
        
        response = openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a supportive fitness coach providing personalized daily workout feedback. Focus on daily achievements and provide specific, encouraging, and motivating feedback."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=150
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"[DAILY-AI] Failed to generate daily AI summary: {e}")
        # Provide activity-specific fallback
        if total_steps > 100 or total_reps > 10 or workout_sessions > 0:
            return f"Solid work today, {user_name}! You showed up and put in real effort. That consistency is going to pay off big time!"
        else:
            return f"Every day is different, {user_name}. Rest and recovery are just as important as active training. Tomorrow is a fresh start!"

def _collect_daily_user_metrics(user_name, global_id):
    """Collect user metrics for today only (not weekly)"""
    # This should integrate with your actual metrics collection system
    # For now, returning a structure that matches your exercise tracker
    
    from datetime import date
    today = date.today()
    
    # Mock daily metrics - replace with actual data collection from exercise_tracker
    metrics = {
        "date": today.isoformat(),
        "period_days": 1,  # Daily report
        "total_workouts": 1,  # Replace with actual count for today
        "total_duration_minutes": 45,  # Replace with actual duration for today
        "total_steps": 120,  # Replace with actual steps for today
        "total_exercise_reps": 25,  # Replace with actual reps for today
        "calories_burned": 180,  # Estimated for today
        "workout_types": ["strength"],  # Types of workouts today
        "consistency_score": 1.0,  # For today (did they work out? 1.0 : 0.0)
        "achievements": []  # Any daily achievements
    }
    
    return metrics

# ============= TESTING TASKS =============

@celery_app.task
def test_daily_metrics_message():
    """Test task for daily metrics message"""
    test_metrics = {
        "total_steps": 150,
        "total_exercise_reps": 32,
        "total_duration_minutes": 38,
        "total_workouts": 1,
        "calories_burned": 220,
        "consistency_score": 1.0
    }
    
    return send_daily_metrics_summary.delay(
        user_name="TestUser",
        global_id=999,
        metrics_data=test_metrics
    )

@celery_app.task
def test_inactivity_reminder():
    """Test task for inactivity reminder"""
    return send_inactivity_reminder.delay(
        user_name="TestUser",
        global_id=999,
        inactive_minutes=20
    )


# ============= WORKER LIFECYCLE =============

@worker_ready.connect
def worker_ready_handler(sender=None, **kwargs):
    """Called when Celery worker is ready"""
    print("[CELERY-WORKER] Dunitt ReID Celery worker is ready!")
    print(f"[CELERY-WORKER] Broker: {celery_app.conf.broker_url}")
    print(f"[CELERY-WORKER] Queues: reid_welcome_queue, reid_onboarding_queue, reid_metrics_queue")

@worker_shutdown.connect
def worker_shutdown_handler(sender=None, **kwargs):
    """Called when Celery worker is shutting down"""
    print("[CELERY-WORKER] Dunitt ReID Celery worker is shutting down...")

# ============= UTILITY TASKS =============

@celery_app.task
def health_check():
    """Health check task"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "worker_id": health_check.request.id,
        "queues": ["reid_welcome_queue", "reid_onboarding_queue", "reid_metrics_queue"]
    }

@celery_app.task
def test_welcome_message():
    """Test task for welcome message"""
    return send_welcome_message.delay(
        user_name="TestUser",
        global_id=999,
        confidence=0.95,
        recognition_method="TEST"
    )

# ============= CLI INTERFACE =============

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "worker":
            # Start Celery worker with ALL queues
            celery_app.worker_main([
                'worker', 
                '--loglevel=info',
                '--queues=reid_welcome_queue,reid_onboarding_queue,reid_metrics_queue,reid_daily_metrics_queue,reid_reminders_queue,default',
                '--concurrency=3'  # Increased concurrency for more queues
            ])
        
        elif command == "daily-worker":
            # Start worker focused on daily metrics only
            celery_app.worker_main([
                'worker', 
                '--loglevel=info',
                '--queues=reid_daily_metrics_queue,reid_reminders_queue',
                '--concurrency=2'
            ])
            
        elif command == "welcome-worker":
            # Start worker focused on welcome/onboarding only
            celery_app.worker_main([
                'worker', 
                '--loglevel=info',
                '--queues=reid_welcome_queue,reid_onboarding_queue',
                '--concurrency=2'
            ])
        
        elif command == "monitor":
            # Start Celery monitor
            celery_app.control.inspect().active()
            
        elif command == "test":
            # Send test message
            result = test_welcome_message()
            print(f"Test task queued: {result.id}")
            
        elif command == "test-daily":
            # Test daily metrics
            result = test_daily_metrics_message()
            print(f"Daily metrics test task queued: {result.id}")
            
        elif command == "test-inactivity":
            # Test inactivity reminder
            result = test_inactivity_reminder()
            print(f"Inactivity reminder test task queued: {result.id}")
            
        else:
            print("Usage: python celery_tasks.py [worker|daily-worker|welcome-worker|monitor|test|test-daily|test-inactivity]")
    else:
        print("Dunitt ReID Celery Tasks with Daily Metrics")
        print("Usage: python celery_tasks.py [command]")
        print("Commands:")
        print("  worker         - Start full Celery worker (all queues)")
        print("  daily-worker   - Start daily metrics worker only")
        print("  welcome-worker - Start welcome/onboarding worker only")
        print("  monitor        - Check worker status") 
        print("  test           - Send test welcome message")
        print("  test-daily     - Send test daily metrics")
        print("  test-inactivity- Send test inactivity reminder")