#!/usr/bin/env python3
"""
Integration functions to connect workout card system with existing Dunitt architecture
Replaces existing text-only daily metrics with image + suspense hook system
"""

import asyncio
from datetime import datetime
from typing import Dict, List, Optional

# Import your existing modules
from enhanced_celery_workers import celery_app, LoggingTask
from daily_metrics_template import daily_metrics_template_manager
from workout_card_system import send_daily_metrics_with_workout_card

class DunittWorkoutCardIntegration:
    """Integration layer for workout card system with existing Dunitt infrastructure"""
    
    def __init__(self):
        """Initialize integration layer"""
        self.daily_template_manager = daily_metrics_template_manager
        
    def replace_existing_daily_metrics_task(self):
        """
        Replace your existing daily metrics task with the new workout card system
        
        USAGE:
        Instead of calling: send_daily_metrics_summary.delay(user_name, global_id, metrics_data)
        Now call: send_daily_metrics_with_workout_card.delay(user_name, global_id, metrics_data)
        """
        pass  # Documentation function
    
    def convert_existing_metrics_data(self, existing_metrics: Dict) -> Dict:
        """
        Convert your existing metrics data format to workout card format
        
        Args:
            existing_metrics: Your current metrics data structure
            
        Returns:
            Dict: Formatted for workout card system
        """
        
        # Map your existing metrics structure to workout card format
        converted = {
            # Direct mappings from your existing system
            "total_steps": existing_metrics.get("total_steps", 0),
            "total_exercise_reps": existing_metrics.get("total_exercise_reps", 0), 
            "total_duration_minutes": existing_metrics.get("total_duration_minutes", 0),
            "calories_burned": existing_metrics.get("calories_burned", 0),
            "consistency_score": existing_metrics.get("consistency_score", 0.0),
            
            # Workout types from your system
            "workout_types": existing_metrics.get("workout_types", []),
            
            # Extract muscle groups from exercise data
            "muscle_groups_worked": self._extract_muscle_groups(existing_metrics),
            
            # Add exercise details for the card
            "arm_exercises": existing_metrics.get("arm_exercises", []),
            "leg_exercises": existing_metrics.get("leg_exercises", []),
            "pushup_exercises": existing_metrics.get("pushup_exercises", []),
        }
        
        return converted
    
    def _extract_muscle_groups(self, metrics: Dict) -> List[str]:
        """Extract muscle groups from exercise tracking data"""
        
        muscle_groups = set()
        
        # From arm exercises
        arm_exercises = metrics.get("arm_exercises", [])
        for exercise in arm_exercises:
            if "muscle_group" in exercise:
                muscle_groups.add(exercise["muscle_group"])
        
        # From leg exercises  
        leg_exercises = metrics.get("leg_exercises", [])
        for exercise in leg_exercises:
            if "muscle_group" in exercise:
                muscle_groups.add(exercise["muscle_group"])
                
        # From pushup exercises
        pushup_exercises = metrics.get("pushup_exercises", [])
        for exercise in pushup_exercises:
            if "muscle_group" in exercise:
                muscle_groups.add(exercise["muscle_group"])
        
        return list(muscle_groups)


# Integration functions for your existing Celery tasks

@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def enhanced_daily_metrics_with_image(self, user_name, global_id, metrics_data):
    """
    REPLACEMENT for your existing send_daily_metrics_summary task
    This is the main function to replace your current daily metrics task
    
    Args:
        user_name (str): Username
        global_id (int): Global ID  
        metrics_data (dict): Your existing metrics data structure
    """
    try:
        print(f"[ENHANCED-DAILY-METRICS] Processing enhanced daily metrics for {user_name}")
        
        # Convert existing metrics format to workout card format
        integration = DunittWorkoutCardIntegration()
        converted_metrics = integration.convert_existing_metrics_data(metrics_data)
        
        # Call the workout card generation task
        result =  send_daily_metrics_with_workout_card(
            user_name=user_name,
            global_id=global_id, 
            metrics_data=converted_metrics
        )
        
        print(f"[ENHANCED-DAILY-METRICS] Successfully sent enhanced metrics to {user_name}")
        return result
        
    except Exception as exc:
        print(f"[ENHANCED-DAILY-METRICS] Error for {user_name}: {exc}")
        
        # Fallback to your existing text-only system if image fails
        try:
            print(f"[ENHANCED-DAILY-METRICS] Attempting fallback to text-only for {user_name}")
            
            # Use your existing daily template system as fallback
            ai_summary = "Your dedication is building something amazing! 💪"
            daily_message = integration.daily_template_manager.generate_daily_metrics_message(
                user_name, metrics_data, ai_summary
            )
            
            # Send via your existing WhatsApp function
            from enhanced_celery_workers import _send_whatsapp_message
            fallback_success = _send_whatsapp_message(daily_message)
            
            if fallback_success:
                print(f"[ENHANCED-DAILY-METRICS] Fallback text message sent to {user_name}")
                return {
                    "status": "fallback_success",
                    "user_name": user_name,
                    "method": "text_only",
                    "sent_at": datetime.now().isoformat()
                }
                
        except Exception as fallback_error:
            print(f"[ENHANCED-DAILY-METRICS] Fallback also failed for {user_name}: {fallback_error}")
        
        # Retry the task
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=300)
        
        return {
            "status": "failed", 
            "user_name": user_name,
            "error": str(exc)
        }


def migrate_existing_daily_metrics_calls():
    """
    MIGRATION GUIDE: How to update your existing code
    
    BEFORE (your current system):
    ```python
    # In your existing code where you call daily metrics
    send_daily_metrics_summary.delay(
        user_name="john_doe",
        global_id=123, 
        metrics_data=daily_metrics
    )
    ```
    
    AFTER (new enhanced system):
    ```python  
    # Replace with this new enhanced call
    enhanced_daily_metrics_with_image.delay(
        user_name="john_doe",
        global_id=123,
        metrics_data=daily_metrics  # Same data structure
    )
    ```
    
    The new system:
    1. ✅ Generates suspense hook messages
    2. ✅ Creates workout card images
    3. ✅ Sends via WhatsApp with image
    4. INSTALL dependencies on your Linux system:
    ```bash
    # Run the installation script
    python3 workout_card_system.py  # This will install Node.js, Puppeteer, etc.
    
    # Or manually:
    sudo apt-get update
    sudo apt-get install -y nodejs npm wkhtmltopdf xvfb fonts-liberation
    sudo npm install -g puppeteer
    ```
    
    5. CREATE user data directory:
    ```bash
    sudo mkdir -p /opt/dunitt/user_data
    sudo chown -R $(whoami):$(whoami) /opt/dunitt/user_data
    ```
    
    6. TEST the integration:
    ```python
    # Test with your existing metrics data
    test_metrics = {
        "total_steps": 5000,
        "total_exercise_reps": 80,
        "total_duration_minutes": 35,
        "calories_burned": 320,
        "consistency_score": 0.75,
        "workout_types": ["strength_training"],
        "arm_exercises": [
            {"muscle_group": "biceps", "total_reps": 30, "exercise_name": "bicep_curls"},
            {"muscle_group": "triceps", "total_reps": 25, "exercise_name": "tricep_extensions"}
        ],
        "leg_exercises": [
            {"muscle_group": "quadriceps", "total_reps": 25, "exercise_name": "squats"}
        ]
    }
    
    enhanced_daily_metrics_with_image.delay("TestUser", 999, test_metrics)
    ```
    
    That's it! Your existing metrics data will now generate workout cards with images! 🎉
    """
    pass


# Specific integration for your existing database structure

class DatabaseMetricsConverter:
    """Convert database query results to workout card format"""
    
    def __init__(self):
        """Initialize converter for your existing database structure"""
        pass
    
    def convert_database_results_to_workout_card_format(self, db_results: Dict) -> Dict:
        """
        Convert your existing database query results to workout card format
        
        This handles the conversion from your PostgreSQL database structure
        to the format needed by the workout card system
        
        Args:
            db_results: Results from your existing database queries
        
        Returns:
            Dict: Formatted for workout card generation
        """
        
        # Based on your existing database schema from the project knowledge
        converted = {
            # Step tracking data
            "total_steps": db_results.get("total_steps", 0),
            
            # Exercise tracking data  
            "total_exercise_reps": self._calculate_total_reps(db_results),
            "total_duration_minutes": db_results.get("total_duration_minutes", 0),
            "calories_burned": db_results.get("total_calories", 0),
            "consistency_score": db_results.get("consistency_score", 0.0),
            
            # Workout classification
            "workout_types": self._extract_workout_types(db_results),
            "muscle_groups_worked": self._extract_muscle_groups_from_db(db_results),
            
            # Detailed exercise breakdown
            "arm_exercises": self._format_arm_exercises(db_results),
            "leg_exercises": self._format_leg_exercises(db_results), 
            "pushup_exercises": self._format_pushup_exercises(db_results),
        }
        
        return converted
    
    def _calculate_total_reps(self, db_results: Dict) -> int:
        """Calculate total reps from all exercise types"""
        total = 0
        
        # From arm exercises
        arm_data = db_results.get("arm_exercise_data", [])
        for exercise in arm_data:
            total += exercise.get("total_reps", 0)
            
        # From leg exercises
        leg_data = db_results.get("leg_exercise_data", [])
        for exercise in leg_data:
            total += exercise.get("total_reps", 0)
            
        # From pushup exercises
        pushup_data = db_results.get("pushup_exercise_data", [])
        for exercise in pushup_data:
            total += exercise.get("total_reps", 0)
            
        return total
    
    def _extract_workout_types(self, db_results: Dict) -> List[str]:
        """Extract workout types from database results"""
        workout_types = []
        
        if db_results.get("arm_exercise_data"):
            workout_types.append("strength_training")
        if db_results.get("leg_exercise_data"):
            workout_types.append("lower_body")
        if db_results.get("pushup_exercise_data"):
            workout_types.append("upper_body")
        if db_results.get("total_steps", 0) > 1000:
            workout_types.append("cardio")
            
        return list(set(workout_types))  # Remove duplicates
    
    def _extract_muscle_groups_from_db(self, db_results: Dict) -> List[str]:
        """Extract muscle groups from database exercise data"""
        muscle_groups = set()
        
        # From arm exercises
        arm_data = db_results.get("arm_exercise_data", [])
        for exercise in arm_data:
            muscle_groups.add(exercise.get("muscle_group", "arms"))
            
        # From leg exercises  
        leg_data = db_results.get("leg_exercise_data", [])
        for exercise in leg_data:
            muscle_groups.add(exercise.get("muscle_group", "legs"))
            
        # From pushup exercises
        pushup_data = db_results.get("pushup_exercise_data", [])
        for exercise in pushup_data:
            muscle_groups.add(exercise.get("muscle_group", "chest"))
            
        return list(muscle_groups)
    
    def _format_arm_exercises(self, db_results: Dict) -> List[Dict]:
        """Format arm exercise data for workout card"""
        arm_data = db_results.get("arm_exercise_data", [])
        
        formatted = []
        for exercise in arm_data:
            formatted.append({
                "muscle_group": exercise.get("muscle_group", "arms"),
                "total_reps": exercise.get("total_reps", 0),
                "exercise_name": exercise.get("exercise_type", "arm_exercise"),
                "calories": exercise.get("calories_burned", 0)
            })
            
        return formatted
    
    def _format_leg_exercises(self, db_results: Dict) -> List[Dict]:
        """Format leg exercise data for workout card"""
        leg_data = db_results.get("leg_exercise_data", [])
        
        formatted = []
        for exercise in leg_data:
            formatted.append({
                "muscle_group": exercise.get("muscle_group", "legs"),
                "total_reps": exercise.get("total_reps", 0),
                "exercise_name": exercise.get("exercise_type", "leg_exercise"),
                "calories": exercise.get("calories_burned", 0)
            })
            
        return formatted
        
    def _format_pushup_exercises(self, db_results: Dict) -> List[Dict]:
        """Format pushup exercise data for workout card"""
        pushup_data = db_results.get("pushup_exercise_data", [])
        
        formatted = []
        for exercise in pushup_data:
            formatted.append({
                "muscle_group": exercise.get("muscle_group", "chest"),
                "total_reps": exercise.get("total_reps", 0),
                "exercise_name": exercise.get("exercise_type", "pushup"),
                "calories": exercise.get("calories_burned", 0)
            })
            
        return formatted


# Integration with your existing main system

def integrate_with_main_system():
    """
    Integration guide for your main_system.py file
    
    STEP 1: Update your existing daily metrics generation
    
    FIND this in your existing code (likely in main_system.py or similar):
    ```python
    # Your current daily metrics generation
    daily_metrics = generate_daily_metrics(user_name, date)
    send_daily_metrics_summary.delay(user_name, global_id, daily_metrics)
    ```
    
    REPLACE with:
    ```python
    # Enhanced daily metrics with workout cards
    daily_metrics = generate_daily_metrics(user_name, date)
    
    # Convert database format to workout card format
    db_converter = DatabaseMetricsConverter()
    workout_card_metrics = db_converter.convert_database_results_to_workout_card_format(daily_metrics)
    
    # Send enhanced metrics with image
    enhanced_daily_metrics_with_image.delay(user_name, global_id, workout_card_metrics)
    ```
    
    STEP 2: Update your database query functions
    
    If you have database query functions, make sure they return the exercise data:
    ```python
    def get_daily_metrics_from_database(user_name: str, date: str) -> Dict:
        # Your existing database queries
        
        # Make sure to include exercise data in the results
        results = {
            "total_steps": ...,
            "total_duration_minutes": ...,
            "total_calories": ...,
            
            # Add these exercise data queries
            "arm_exercise_data": get_arm_exercises_for_date(user_name, date),
            "leg_exercise_data": get_leg_exercises_for_date(user_name, date),
            "pushup_exercise_data": get_pushup_exercises_for_date(user_name, date),
        }
        
        return results
    ```
    
    STEP 3: Update your Celery worker startup
    
    Make sure your Celery worker can find the new tasks:
    ```python
    # In your enhanced_celery_workers.py or wherever you start Celery
    from dunitt_integration_functions import enhanced_daily_metrics_with_image
    from workout_card_system import send_daily_metrics_with_workout_card
    
    # Your existing Celery app setup...
    ```
    """
    pass


# Testing and validation functions

def validate_integration():
    """Validate that the integration is working correctly"""
    
    print("🔍 Validating Dunitt Workout Card Integration...")
    
    # Test 1: Check dependencies
    try:
        import subprocess
        result = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Node.js is installed")
        else:
            print("❌ Node.js not found - run installation script")
    except:
        print("❌ Node.js not available")
    
    # Test 2: Check Puppeteer
    try:
        result = subprocess.run(['npm', 'list', '-g', 'puppeteer'], capture_output=True, text=True)
        if 'puppeteer' in result.stdout:
            print("✅ Puppeteer is installed")
        else:
            print("❌ Puppeteer not found - run: sudo npm install -g puppeteer")
    except:
        print("❌ Cannot check Puppeteer installation")
    
    # Test 3: Check user data directory
    import os
    user_data_dir = "/opt/dunitt/user_data"
    if os.path.exists(user_data_dir) and os.access(user_data_dir, os.W_OK):
        print("✅ User data directory exists and is writable")
    else:
        print(f"❌ User data directory not found or not writable: {user_data_dir}")
        print("   Run: sudo mkdir -p /opt/dunitt/user_data && sudo chown $(whoami):$(whoami) /opt/dunitt/user_data")
    
    # Test 4: Check imports
    try:
        from workout_card_system import WorkoutCardGenerator, SuspenseHookManager
        print("✅ Workout card system imports successful")
    except ImportError as e:
        print(f"❌ Import error: {e}")
    
    # Test 5: Test HTML generation
    try:
        from workout_card_system import WorkoutCardGenerator
        generator = WorkoutCardGenerator()
        test_metrics = {
            "total_steps": 1000,
            "total_exercise_reps": 50,
            "calories_burned": 200,
            "muscle_groups_worked": ["arms", "chest"]
        }
        html = generator.generate_html_with_metrics("TestUser", test_metrics)
        if len(html) > 1000:  # Basic check that HTML was generated
            print("✅ HTML generation test passed")
        else:
            print("❌ HTML generation test failed")
    except Exception as e:
        print(f"❌ HTML generation error: {e}")
    
    print("\n🎯 Integration Validation Complete!")
    print("\nIf all checks passed, your system is ready!")
    print("If any checks failed, follow the instructions above to fix them.")


# Main entry point for testing
if __name__ == "__main__":
    print("Dunitt Workout Card Integration System")
    print("=====================================")
    
    validate_integration()
    
    print("\n📋 SUMMARY - What This Integration Does:")
    print("========================================")
    print("1. ✅ Replaces text-only daily metrics with visual workout cards")
    print("2. ✅ Generates suspense hook messages for better engagement")
    print("3. ✅ Uses ChatGPT to analyze best metrics dynamically")
    print("4. ✅ Creates personalized workout card images")
    print("5. ✅ Saves images in individual user folders")
    print("6. ✅ Sends via WhatsApp with fallback to text-only")
    print("7. ✅ Maintains compatibility with your existing data structure")
    print("8. ✅ Works with your Linux gym system deployment")
    
    print("\n🚀 NEXT STEPS:")
    print("==============")
    print("1. Run: python3 workout_card_system.py  # Install dependencies")
    print("2. Update your main system to use: enhanced_daily_metrics_with_image.delay()")
    print("3. Test with a real user: enhanced_daily_metrics_with_image.delay('TestUser', 999, test_metrics)")
    print("4. Monitor logs: tail -f dunitt_workout_cards.log")
    
    print("\n💡 Integration is complete and ready to deploy!")
