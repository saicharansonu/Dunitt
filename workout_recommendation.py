from pydantic import BaseModel, Field
from typing import List, Optional
import openai
import os
import json
from pathlib import Path
from datetime import datetime

# Pydantic model for OpenAI workout recommendation response
class WorkoutRecommendation(BaseModel):
    focus_areas: List[str] = Field(description="2-3 main focus areas like 'Strength building', 'Cardio endurance'")
    session_length: str = Field(description="Recommended session duration like '45-60 minutes'")
    frequency: str = Field(description="Weekly frequency like '4-5 days per week'")
    pro_tip: str = Field(description="One key tip for this user's situation")
    week_1_2: str = Field(description="What to focus on in weeks 1-2")
    week_3_4: str = Field(description="What to focus on in weeks 3-4") 
    week_5_plus: str = Field(description="Long-term progression plan")

def extract_user_profile_from_metadata(user_name):
    """Extract user profile from metadata.json stored with face images"""
    try:
        from config import Config
        from datetime import datetime, date
        
        metadata_path = os.path.join(Config.DATABASE_PATH, user_name, "registration_info.json")
        
        if not os.path.exists(metadata_path):
            print(f"[PROFILE-EXTRACT] No metadata found for {user_name}, using defaults")
            return _get_default_user_profile(user_name)
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        original_data = metadata.get('originalData', {})
        
        # Calculate age from date of birth
        age = 25  # Default
        try:
            dob_str = original_data.get('dateOfBirth', '')
            if dob_str:
                # Parse DOB (format: "2000-11-17")
                dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
                today = date.today()
                age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
                print(f"[PROFILE-EXTRACT] Calculated age: {age} from DOB: {dob_str}")
        except Exception as e:
            print(f"[PROFILE-EXTRACT] Error calculating age: {e}, using default")
        
        # Map fitness stage to experience level
        fitness_stage = original_data.get('fitnessStage', 'less_than_1_month')
        experience_mapping = {
            'less_than_1_month': 'complete_beginner',
            '1_to_6_months': 'beginner', 
            '6_months_to_1_year': 'intermediate',
            '1_to_3_years': 'intermediate',
            'more_than_3_years': 'advanced'
        }
        experience = experience_mapping.get(fitness_stage, 'beginner')
        
        # Process fitness goals (convert from string to list if needed)
        fitness_goals = original_data.get('fitnessGoals', 'general_fitness')
        if isinstance(fitness_goals, str):
            # Convert single goal string to descriptive list
            goal_mapping = {
                'weight_loss': ['weight loss', 'fat burning', 'cardio endurance'],
                'muscle_gain': ['muscle building', 'strength training', 'hypertrophy'],
                'general_fitness': ['general fitness', 'overall health', 'functional movement'],
                'strength': ['strength building', 'powerlifting', 'functional strength'],
                'endurance': ['cardiovascular endurance', 'stamina building', 'aerobic fitness'],
                'flexibility': ['flexibility improvement', 'mobility work', 'injury prevention']
            }
            goals = goal_mapping.get(fitness_goals, ['general fitness', 'strength building'])
        else:
            goals = fitness_goals if isinstance(fitness_goals, list) else [fitness_goals]
        
        # Handle medical conditions
        medical_conditions = original_data.get('medicalConditions', 'None')
        if medical_conditions == 'None' or medical_conditions == 'none':
            medical_conditions = []
        elif isinstance(medical_conditions, str):
            medical_conditions = [medical_conditions] if medical_conditions else []
        
        # Build profile
        profile = {
            'name': metadata.get('candidateName', f"{original_data.get('firstName', '')} {original_data.get('lastName', '')}").strip() or user_name,
            'age': age,
            'experience': experience,
            'fitness_stage': fitness_stage,
            'goals': goals,
            'notes': '',  # No additional notes field in your JSON
            'phone': original_data.get('phone', ''),
            'email': original_data.get('email', ''),
            'emergency_contact': original_data.get('emergencyContact', ''),
            'emergency_phone': original_data.get('emergencyPhone', ''),
            'medical_conditions': medical_conditions,
            'registration_id': metadata.get('registrationId', ''),
            'registration_date': metadata.get('registrationDate', ''),
            'photo_count': metadata.get('photoCount', 0),
            'weight': original_data.get('weight', 70),
            'height': original_data.get('height', 170)
        }
        
        print(f"[PROFILE-EXTRACT] Extracted profile for {profile['name']}: Age {profile['age']}, Experience: {profile['experience']}, Goals: {goals}")
        
        # SAVE PROFILE TO FACES FOLDER
        save_user_profile_to_faces_folder(user_name, profile)
        
        return profile
        
    except Exception as e:
        print(f"[PROFILE-EXTRACT] Error extracting profile for {user_name}: {e}")
        import traceback
        traceback.print_exc()
        return _get_default_user_profile(user_name)

def save_user_profile_to_faces_folder(user_name, profile):
    """Save the processed user profile to the faces folder as user_profile.json"""
    try:
        from config import Config
        
        # Create profile file path
        profile_path = os.path.join(Config.DATABASE_PATH, user_name, "user_profile.json")
        
        # Add processing metadata
        profile_data = {
            'profile_generated_at': datetime.now().isoformat(),
            'profile_version': '1.0',
            'user_data': profile
        }
        
        # Save to file
        with open(profile_path, 'w') as f:
            json.dump(profile_data, f, indent=2)
        
        print(f"[PROFILE-SAVE] Saved user profile to: {profile_path}")
        
    except Exception as e:
        print(f"[PROFILE-SAVE] Error saving profile for {user_name}: {e}")

def load_user_profile_from_faces_folder(user_name):
    """Load existing user profile from faces folder if it exists"""
    try:
        from config import Config
        
        profile_path = os.path.join(Config.DATABASE_PATH, user_name, "user_profile.json")
        
        if os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                profile_data = json.load(f)
            
            print(f"[PROFILE-LOAD] Loaded existing profile for {user_name}")
            return profile_data.get('user_data', {})
        else:
            print(f"[PROFILE-LOAD] No existing profile found for {user_name}")
            return None
            
    except Exception as e:
        print(f"[PROFILE-LOAD] Error loading profile for {user_name}: {e}")
        return None

def _get_default_user_profile(user_name):
    """Default user profile when metadata is unavailable"""
    profile = {
        'name': user_name,
        'age': 25,
        'experience': 'beginner',
        'fitness_stage': 'less_than_1_month',
        'goals': ['general fitness', 'strength building'],
        'notes': '',
        'phone': '',
        'email': '',
        'weight': 70,
        'height': 170,
        'medical_conditions': []
    }
    
    # Save default profile to faces folder
    save_user_profile_to_faces_folder(user_name, profile)
    
    return profile

def is_beginner_user(user_profile):
    """Check if user qualifies for workout recommendations (beginners only)"""
    fitness_stage = user_profile.get('fitness_stage', 'less_than_1_month')
    
    # Only provide recommendations for users with less than 6 months experience
    beginner_stages = ['less_than_1_month', '1_to_6_months']
    
    is_beginner = fitness_stage in beginner_stages
    
    print(f"[BEGINNER-CHECK] User fitness stage: {fitness_stage}, Is beginner: {is_beginner}")
    
    return is_beginner

def generate_ai_workout_recommendation(user_profile):
    """Generate personalized workout recommendation using OpenAI (BEGINNERS ONLY)"""
    
    # Check if user qualifies for workout recommendations
    if not is_beginner_user(user_profile):
        print(f"[WORKOUT-SKIP] User {user_profile.get('name')} has experience level '{user_profile.get('fitness_stage')}' - skipping workout recommendations")
        return None
    
    try:
        # Initialize OpenAI client
        openai_api_key = os.getenv("OPENAI_API_KEY",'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')
        if not openai_api_key:
            print("[OPENAI-WORKOUT] API key not found, using default recommendation")
            return _get_default_beginner_recommendation()
        
        client = openai.OpenAI(api_key=openai_api_key)
        
        # Extract user info
        name = user_profile.get('name', 'User')
        age = user_profile.get('age', 25)
        experience = user_profile.get('experience', 'beginner')
        fitness_stage = user_profile.get('fitness_stage', 'less_than_1_month')
        goals = user_profile.get('goals', ['general fitness'])
        notes = user_profile.get('notes', '')
        weight = user_profile.get('weight', 70)
        height = user_profile.get('height', 170)
        medical_conditions = user_profile.get('medical_conditions', [])
        
        # Create beginner-focused prompt
        prompt = f"""You are a certified fitness expert creating a personalized workout recommendation for a BEGINNER gym member.

User Profile:
- Name: {name}
- Age: {age} years
- Fitness Experience: {experience} ({fitness_stage})
- Primary Goals: {', '.join(goals)}
- Weight: {weight} kg
- Height: {height} cm
- Medical Considerations: {', '.join(medical_conditions) if medical_conditions else 'None'}
- Additional Notes: {notes if notes else 'None provided'}

IMPORTANT: This user is a BEGINNER with {fitness_stage} experience. Focus on:
- Safety and proper form over intensity
- Building foundational movement patterns
- Gradual progression to avoid injury
- Simple, easy-to-follow routines
- Building confidence and habit formation

Create a structured BEGINNER workout recommendation that includes:

1. Focus Areas: 2-3 basic training areas appropriate for beginners
2. Session Length: Conservative duration for new gym members
3. Frequency: Sustainable frequency that allows proper recovery
4. Pro Tip: Essential safety/form advice for beginners
5. Week 1-2 Plan: Very basic foundation with bodyweight/light weights
6. Week 3-4 Plan: Gentle progression with proper form emphasis
7. Week 5+ Plan: Gradual advancement while maintaining safety

CRITICAL Guidelines for BEGINNERS:
- Prioritize movement quality over quantity
- Include rest days for recovery
- Start with bodyweight or very light weights
- Focus on full-body routines rather than splits
- Emphasize basic compound movements
- Include mobility and flexibility work
- Set realistic expectations

Respond ONLY with valid JSON in this exact format:
{
  "focus_areas": ["Area 1", "Area 2"],
  "session_length": "X-Y minutes",
  "frequency": "X-Y days per week", 
  "pro_tip": "Specific beginner advice here",
  "week_1_2": "Foundation phase for beginners",
  "week_3_4": "Progressive phase for beginners",
  "week_5_plus": "Long-term beginner development"
}"""

        # Call OpenAI API
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a certified fitness expert specializing in beginner training. Provide safe, conservative, and progressive workout recommendations for new gym members. Respond ONLY with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        # Parse response
        response_text = response.choices[0].message.content.strip()
        
        # Clean and extract JSON
        import json
        try:
            # Remove markdown formatting if present
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            elif '```' in response_text:
                response_text = response_text.split('```')[1].split('```')[0].strip()
            
            recommendation_data = json.loads(response_text)
            
            # Validate with Pydantic
            recommendation = WorkoutRecommendation(**recommendation_data)
            
            print(f"[OPENAI-WORKOUT] Generated BEGINNER recommendation for {name}")
            return recommendation
            
        except json.JSONDecodeError as e:
            print(f"[OPENAI-WORKOUT] JSON parsing error: {e}")
            print(f"[OPENAI-WORKOUT] Raw response: {response_text[:200]}...")
            return _get_default_beginner_recommendation()
        except Exception as e:
            print(f"[OPENAI-WORKOUT] Pydantic validation error: {e}")
            return _get_default_beginner_recommendation()
        
    except Exception as e:
        print(f"[OPENAI-WORKOUT] API call failed: {e}")
        return _get_default_beginner_recommendation()

def _get_default_beginner_recommendation():
    """Fallback recommendation specifically for beginners"""
    return WorkoutRecommendation(
        focus_areas=["Basic movement patterns", "Building exercise habits"],
        session_length="30-45 minutes",
        frequency="2-3 days per week",
        pro_tip="Master bodyweight movements before adding any weights - form is everything for beginners",
        week_1_2="Learn basic movements: squats, push-ups, planks. Focus purely on proper form with bodyweight exercises",
        week_3_4="Add light dumbbells to basic movements. Introduce simple machines. Practice breathing techniques",
        week_5_plus="Gradual weight increases only when form is perfect. Add variety with different exercise angles"
    )

def _render_face_onboarding_message(user_name):
    """Render face onboarding message with conditional workout recommendations for beginners only - WITH EMOJIS"""
    
    # Load existing profile or extract from metadata
    user_profile = load_user_profile_from_faces_folder(user_name)
    if not user_profile:
        user_profile = extract_user_profile_from_metadata(user_name)
    
    # Base welcome message (single asterisks for WhatsApp bold formatting) - WITH EMOJIS
    base_message = f"""*Welcome to Dunitt, {user_profile['name']}!* 🎉

*Who We Are:* 🤖
Dunitt is your AI-powered fitness partner that tracks every rep, step, and milestone automatically. We believe in celebrating progress, not just performance! 💪

*What You Can Expect:* ✨
*🎯 Instant Recognition* - We'll greet you every time you enter
*📊 Daily Summaries* - Your workout stats delivered fresh each day  
*📈 Progress Reports* - Weekly insights when we have meaningful data to share
*🧠 Smart Tracking* - No apps, no wearables, just pure AI watching your back"""
    
    # Check if user qualifies for workout recommendations
    if is_beginner_user(user_profile):
        # Get AI-generated workout recommendation for beginners
        workout_plan = generate_ai_workout_recommendation(user_profile)
        
        if workout_plan:
            # Format focus areas for display
            focus_areas_text = " + ".join(workout_plan.focus_areas)
            
            workout_section = f"""

*Your Personalized Beginner Journey:* 🚀

Based on your experience level ({user_profile.get('fitness_stage', 'new to fitness')}), here's your recommended approach:

*🎯 Focus Areas:* {focus_areas_text}
*⏰ Session Length:* {workout_plan.session_length}
*📅 Frequency:* {workout_plan.frequency}
*💡 Pro Tip:* {workout_plan.pro_tip}

*📝 Week 1-2:* {workout_plan.week_1_2}
*📝 Week 3-4:* {workout_plan.week_3_4}
*📝 Week 5+:* {workout_plan.week_5_plus}"""
        else:
            workout_section = """

*Starting Your Fitness Journey:* 🌟
As a beginner, focus on consistency over intensity. We'll track your progress and help you build sustainable habits! 💪"""
    else:
        # For experienced users (6+ months), no detailed workout recommendations
        experience_level = user_profile.get('fitness_stage', 'experienced')
        workout_section = f"""

*Welcome Back to Training:* 🔥
With your {experience_level} experience, you know what works for your body. We'll focus on tracking your progress and celebrating your consistency! 💯"""
    
    # Closing message - WITH EMOJIS
    closing_message = """

*Need Help?* 🤝
Just show up and train - we'll handle the rest. Your journey, your pace, our support.

*Ready to transform your fitness game?* 🏋️‍♂️
Step into the gym and let's make every rep count! 🔥

_Welcome to the Dunitt family - where effort meets intelligence and results follow!_ 🚀✨"""
    
    # Combine all sections
    full_message = base_message + workout_section + closing_message
    
    return full_message