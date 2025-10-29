#!/usr/bin/env python3
"""
Celery tasks for ReID system - Welcome messages, onboarding, and metrics
Replaces the simple Redis list consumers with proper Celery task execution
"""

import os
import json
import time
from datetime import datetime, timedelta
from celery import Celery, Task
from celery.signals import worker_ready, worker_shutdown
from kombu import Queue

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
        'dunitt_reid_tasks.send_welcome_message': {'queue': 'reid_welcome_queue'},
        'dunitt_reid_tasks.process_onboarding': {'queue': 'reid_onboarding_queue'},
        'dunitt_reid_tasks.generate_metrics_summary': {'queue': 'reid_metrics_queue'},
    },
    
    # Queue definitions
    task_default_queue='default',
    task_queues=(
        Queue('reid_welcome_queue', routing_key='reid_welcome'),
        Queue('reid_onboarding_queue', routing_key='reid_onboarding'),
        Queue('reid_metrics_queue', routing_key='reid_metrics'),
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
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN") 
TWILIO_FROM = os.getenv("TWILIO_FROM", "whatsapp:+14155238886")
TWILIO_TO = os.getenv("TWILIO_TO", "whatsapp:+916281270645")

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
    if not (TWILIO_SID and TWILIO_TOKEN):
        return None
    try:
        from twilio.rest import Client
        return Client(TWILIO_SID, TWILIO_TOKEN)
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
@celery_app.task(base=LoggingTask, bind=True, max_retries=3, default_retry_delay=60)
def send_welcome_message(self, user_name, global_id, confidence, recognition_time=None, recognition_method="REID-FACE"):
    """Welcome message task - uses unified sender"""
    try:
        print(f"[WELCOME-TASK] Processing welcome for {user_name} (Global ID: {global_id})")
        
        recognition_time = recognition_time or datetime.now().isoformat()
        message_body = _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method)
        
        # Use unified sender
        success = _send_whatsapp_message(message_body, user_name, "welcome")
        
        if success:
            _log_welcome_event(user_name, global_id, confidence, recognition_time, "SUCCESS")
            print(f"[WELCOME-TASK] Successfully sent welcome to {user_name}")
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "sent_at": datetime.now().isoformat()
            }
        else:
            print(f"[WELCOME-TASK] Failed to send welcome to {user_name}, retrying...")
            raise self.retry(countdown=60, max_retries=3)
            
    except Exception as exc:
        print(f"[WELCOME-TASK] Error processing welcome for {user_name}: {exc}")
        _log_welcome_event(user_name, global_id, confidence, recognition_time, f"FAILED: {exc}")
        raise self.retry(exc=exc, countdown=60, max_retries=3)

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=60)
def send_face_onboarding_message(self, user_name):
    """Face onboarding message task - uses unified sender"""
    try:
        print(f"[FACE-ONBOARD-TASK] Sending onboarding message for {user_name}")
        
        message_body = _render_face_onboarding_message(user_name)
        
        # Use unified sender
        success = _send_whatsapp_message(message_body, user_name, "face_onboarding")
        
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
    
# @celery_app.task(base=LoggingTask, bind=True, max_retries=3, default_retry_delay=60)
# def send_welcome_message(self, user_name, global_id, confidence, recognition_time=None, recognition_method="REID-FACE"):
#     """
#     Celery task to send welcome message via WhatsApp
    
#     Args:
#         user_name (str): Recognized username
#         global_id (int): Global ID from ReID system
#         confidence (float): Recognition confidence
#         recognition_time (str): ISO timestamp of recognition
#         recognition_method (str): Method used for recognition
#     """
#     try:
#         print(f"[WELCOME-TASK] Processing welcome for {user_name} (Global ID: {global_id})")
        
#         # Prepare message
#         recognition_time = recognition_time or datetime.now().isoformat()
        
#         message_body = _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method)
        
#         # Send via WhatsApp
#         success = _send_whatsapp_message(message_body)
        
#         if success:
#             # Log successful welcome
#             _log_welcome_event(user_name, global_id, confidence, recognition_time, "SUCCESS")
#             print(f"[WELCOME-TASK] Successfully sent welcome to {user_name}")
#             return {
#                 "status": "success",
#                 "user_name": user_name,
#                 "global_id": global_id,
#                 "sent_at": datetime.now().isoformat()
#             }
#         else:
#             # Retry on failure
#             print(f"[WELCOME-TASK] Failed to send welcome to {user_name}, retrying...")
#             raise self.retry(countdown=60, max_retries=3)
            
#     except Exception as exc:
#         print(f"[WELCOME-TASK] Error processing welcome for {user_name}: {exc}")
#         _log_welcome_event(user_name, global_id, confidence, recognition_time, f"FAILED: {exc}")
#         raise self.retry(exc=exc, countdown=60, max_retries=3)
    

def _send_whatsapp_message(message_body, user_name=None, message_type="general"):
    """Unified WhatsApp message sender with metadata integration"""
    try:
        # Try to get personal info from metadata.json if user_name provided
        if user_name:
            from config import Config
            metadata_path = os.path.join(Config.DATABASE_PATH, user_name, "metadata.json")
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        
                    # Extract personal info
                    candidate_name = metadata.get('candidateName', user_name)
                    registration_id = metadata.get('registrationId', 'N/A')
                    phone = metadata.get('originalData', {}).get('phone', 'N/A')
                    email = metadata.get('originalData', {}).get('email', 'N/A')
                    
                    # Add personal header for testing
                    personal_header = f"""👤 User Details:
- Name: {candidate_name}
- Registration ID: {registration_id}
- Phone: {phone}
- Email: {email}

"""
                    message_body = personal_header + message_body
                    print(f"[WHATSAPP] Added personal info for {candidate_name}")
                    
                except Exception as e:
                    print(f"[WHATSAPP] Error reading metadata: {e}")
        
        # Send message via Twilio
        client = get_twilio_client()
        
        if client:
            try:
                message = client.messages.create(
                    from_=TWILIO_FROM,
                    to=TWILIO_TO,
                    body=message_body
                )
                print(f"[WHATSAPP] Message sent successfully (SID: {message.sid})")
                return True
            except Exception as e:
                print(f"[WHATSAPP] Twilio send failed: {e}")
                return False
        else:
            # Dry run mode
            print(f"[WHATSAPP-DRY-RUN] Message Type: {message_type}")
            print("=" * 50)
            print(message_body)
            print("=" * 50)
            return True
            
    except Exception as e:
        print(f"[WHATSAPP] Error: {e}")
        return False

def _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method):
    """Render welcome message - simplified"""
    try:
        dt = datetime.fromisoformat(recognition_time.replace('Z', '+00:00'))
        time_str = dt.strftime("%H:%M:%S")
        date_str = dt.strftime("%Y-%m-%d")
    except:
        time_str = datetime.now().strftime("%H:%M:%S")
        date_str = datetime.now().strftime("%Y-%m-%d")
    
    message = f"""*Welcome to KARMIQ Gym! 🎯*

Hi {user_name}! 👋

✅ You've been successfully recognized by our AI system
- Global ID: {global_id}
- Confidence: {confidence:.1%}
- Time: {time_str} on {date_str}
- Method: {recognition_method}

Your personalized fitness journey starts now! 💪

The system will track your workouts and provide insights. Let's get moving! 🏃‍♂️"""

    return message

def _render_face_onboarding_message(user_name):
    """Render face onboarding welcome message"""
    message = f"""*Face Registration Complete! 🎉*

Welcome to KARMIQ Gym, {user_name}!

✅ Your face has been successfully registered
🔐 Your data is securely stored and encrypted
📱 You'll receive personalized workout updates
💪 Your fitness journey begins now!

Step into the gym and let our AI track your progress automatically!

Ready to transform your fitness? Let's go! 🚀"""

    return message

# def _render_welcome_message(user_name, global_id, confidence, recognition_time, recognition_method):
#     """Render welcome message body"""
#     try:
#         # Parse recognition time for display
#         dt = datetime.fromisoformat(recognition_time.replace('Z', '+00:00'))
#         time_str = dt.strftime("%H:%M:%S")
#         date_str = dt.strftime("%Y-%m-%d")
#     except:
#         time_str = datetime.now().strftime("%H:%M:%S")
#         date_str = datetime.now().strftime("%Y-%m-%d")
    
#     message = f"""*Welcome to Dunitt! 🎯*

# Hi {user_name}! 👋

# ✅ You've been successfully recognized by our AI system
# • Global ID: {global_id}
# • Confidence: {confidence:.1%}
# • Time: {time_str} on {date_str}
# • Method: {recognition_method}

# Your personalized fitness journey starts now! 💪

# The system will track your workouts and provide insights. Let's get moving! 🏃‍♂️"""

#     return message


# In enhanced_celery_workers.py or whichever worker you're using, update:

# def _send_whatsapp_message(message_body):
#     """Send WhatsApp message via Twilio"""
#     client = get_twilio_client()
    
#     if client:
#         try:
#             message = client.messages.create(
#                 from_=TWILIO_FROM,
#                 to=TWILIO_TO,
#                 body=message_body
#             )
#             print(f"[WHATSAPP] Message sent successfully (SID: {message.sid})")
#             return True
#         except Exception as e:
#             print(f"[WHATSAPP] Failed to send message: {e}")
#             return False
#     else:
#         # Dry run mode - just log
#         print(f"[WHATSAPP-DRY-RUN] Would send message:")
#         print("=" * 50)
#         print(message_body)
#         print("=" * 50)
#         return True  # Return True for testing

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

# ============= ONBOARDING TASKS =============
@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=60)
def trigger_face_onboarding_welcome(self, user_name, face_folder_path):
    """
    Process face onboarding and create metadata.json after DB insertion
    """
    try:
        print(f"[FACE-ONBOARD-TASK] Processing: {user_name}")
        
        # Query DB to get user info (including primary key and phone)
        user_db_info = _get_user_info_from_db(user_name)
        
        if user_db_info:
            # Create metadata.json in face folder
            metadata = {
                "db_primary_key": user_db_info['id'],
                "global_id": user_db_info['global_id'], 
                "username": user_name,
                "phone": user_db_info.get('phone', ''),
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "face_encodings_count": 0,  # Will be updated when encodings are processed
                "onboarding_status": "completed"
            }
            
            metadata_path = os.path.join(face_folder_path, "metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"[FACE-ONBOARD-TASK] Created metadata.json for {user_name}")
            return {"status": "success", "metadata_created": True}
        else:
            print(f"[FACE-ONBOARD-TASK] User {user_name} not found in DB")
            return {"status": "error", "message": "User not found in database"}
            
    except Exception as e:
        print(f"[FACE-ONBOARD-TASK] Error: {e}")
        raise self.retry(countdown=60, max_retries=2)

def _get_user_info_from_db(username):
    """Get user info from database"""
    try:
        import psycopg2
        from config import Config
        
        conn = psycopg2.connect(**Config.DATABASE_CONFIG)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, global_id, username, phone, email, full_name 
            FROM users 
            WHERE username = %s
        """, (username,))
        
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if result:
            return {
                'id': result[0],
                'global_id': result[1], 
                'username': result[2],
                'phone': result[3],
                'email': result[4],
                'full_name': result[5]
            }
        return None
        
    except Exception as e:
        print(f"[DB-QUERY] Error getting user info: {e}")
        return None
    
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
            # Start Celery worker
            celery_app.worker_main([
                'worker', 
                '--loglevel=info',
                '--queues=reid_welcome_queue,reid_onboarding_queue,reid_metrics_queue',
                '--concurrency=2'
            ])
        
        elif command == "monitor":
            # Start Celery monitor
            celery_app.control.inspect().active()
            
        elif command == "test":
            # Send test message
            result = test_welcome_message()
            print(f"Test task queued: {result.id}")
            
        else:
            print("Usage: python celery_tasks.py [worker|monitor|test]")
    else:
        print("Dunitt ReID Celery Tasks")
        print("Usage: python celery_tasks.py [worker|monitor|test]")
        print("  worker  - Start Celery worker")
        print("  monitor - Check worker status") 
        print("  test    - Send test welcome message")