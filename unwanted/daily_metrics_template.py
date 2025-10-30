#!/usr/bin/env python3
"""
Daily Metrics Template Manager for Dunitt Fitness System
Generates dynamic daily workout summaries with motivational messaging
"""

import random
from typing import Dict, List, Optional
from datetime import datetime, timedelta

class DailyMetricsTemplateManager:
    """Manages daily metrics report templates with motivational messaging"""
    
    def __init__(self):
        """Initialize with varied daily report templates"""
        self.greeting_templates = [
            "Daily Progress Check-in! 📊",
            "Your Fitness Journey Update 🌟",
            "Today's Achievement Summary 💪",
            "Daily Performance Report 📈",
            "Your Dunitt Daily Digest 🔥",
            "Fitness Progress Snapshot 📸",
            "Today's Training Insights 💡",
            "Daily Workout Wrap-up 🎯",
            "Your Performance Pulse Check ⚡",
            "Daily Achievement Highlights 🏆"
        ]
        
        self.workout_celebration_phrases = [
            "You showed up and that's what counts!",
            "Every rep brings you closer to your goals!",
            "Your consistency is building something amazing!",
            "Progress over perfection - you nailed it!",
            "Your dedication is your superpower!",
            "Small steps, big results - keep going!",
            "You're building strength one session at a time!",
            "Your effort today matters tomorrow!",
            "Consistency is your secret weapon!",
            "You're proving to yourself what you're capable of!"
        ]
        
        self.motivation_boosters = [
            "Tomorrow is another opportunity to level up! 🚀",
            "Your future self will thank you for today's effort! ✨",
            "Keep building that momentum - you're unstoppable! 💫",
            "Every workout is an investment in yourself! 💎",
            "Your progress story is being written one rep at a time! 📖",
            "Stay consistent, stay strong, stay amazing! 🌟",
            "You're not just working out, you're building character! 💪",
            "The best project you'll ever work on is YOU! 🎨",
            "Your dedication today shapes your transformation tomorrow! 🦋",
            "Remember: champions are made in moments like these! 👑"
        ]
        
        self.rest_day_messages = [
            "Rest is part of the process - your body is rebuilding stronger! 🛡️",
            "Recovery days are growth days in disguise! 🌱",
            "Smart athletes know when to rest - that's you! 🧠",
            "Your muscles are thanking you for this recovery time! 🙏",
            "Rest today, dominate tomorrow! ⚡"
        ]
        
        self.low_activity_encouragement = [
            "Every journey has different paces - what matters is moving forward! 🐌➡️🏃",
            "Small steps count just as much as big leaps! 👣",
            "Listen to your body, honor your pace! 🎵",
            "Progress isn't always about intensity - consistency wins! 🔄",
            "You showed up, and that's the hardest part! 🚪"
        ]

    def generate_daily_metrics_message(self, 
                                     user_name: str, 
                                     metrics_data: Dict,
                                     ai_summary: Optional[str] = None) -> str:
        """Generate complete daily metrics message with dynamic content"""
        
        # Extract metrics
        total_steps = metrics_data.get('total_steps', 0)
        total_reps = metrics_data.get('total_exercise_reps', 0)
        workout_duration = metrics_data.get('total_duration_minutes', 0)
        calories_burned = metrics_data.get('calories_burned', 0)
        workout_sessions = metrics_data.get('total_workouts', 0)
        consistency_score = metrics_data.get('consistency_score', 0.0)
        
        # Dynamic greeting
        greeting = random.choice(self.greeting_templates)
        
        # Build the message based on activity level
        if workout_sessions == 0 and total_steps == 0 and total_reps == 0:
            return self._generate_rest_day_message(user_name, greeting)
        elif workout_sessions + total_steps + total_reps < 10:  # Low activity
            return self._generate_low_activity_message(user_name, greeting, metrics_data, ai_summary)
        else:
            return self._generate_active_day_message(user_name, greeting, metrics_data, ai_summary)

    def _generate_rest_day_message(self, user_name: str, greeting: str) -> str:
        """Generate message for rest/inactive days"""
        rest_message = random.choice(self.rest_day_messages)
        motivation = random.choice(self.motivation_boosters)
        
        return f"""*{greeting}*

Hi {user_name}! 👋

*Today's Summary:*
Looks like you took a well-deserved rest day!

*Recovery Wisdom:*
{rest_message}

*Tomorrow's Opportunity:*
{motivation}

_Rest well, train smart, stay consistent!_ 🌙✨"""

    def _generate_low_activity_message(self, 
                                     user_name: str, 
                                     greeting: str, 
                                     metrics_data: Dict,
                                     ai_summary: Optional[str]) -> str:
        """Generate encouraging message for low activity days"""
        encouragement = random.choice(self.low_activity_encouragement)
        motivation = random.choice(self.motivation_boosters)
        celebration = random.choice(self.workout_celebration_phrases)
        
        total_steps = metrics_data.get('total_steps', 0)
        total_reps = metrics_data.get('total_exercise_reps', 0)
        
        activity_summary = []
        if total_steps > 0:
            activity_summary.append(f"🚶 {total_steps} steps taken")
        if total_reps > 0:
            activity_summary.append(f"💪 {total_reps} exercise reps completed")
        
        activity_text = " • ".join(activity_summary) if activity_summary else "Some movement detected"
        
        message = f"""*{greeting}*

Hi {user_name}! 👋

*Today's Activity:*
{activity_text}

*Encouragement:*
{celebration}

*Gentle Reminder:*
{encouragement}"""

        # Add AI summary if available
        if ai_summary:
            message += f"""

*AI Coach Says:*
{ai_summary}"""

        message += f"""

*Tomorrow's Potential:*
{motivation}

_Every day is a new chance to move forward!_ 🌅"""

        return message

    def _generate_active_day_message(self, 
                                   user_name: str, 
                                   greeting: str, 
                                   metrics_data: Dict,
                                   ai_summary: Optional[str]) -> str:
        """Generate celebration message for active days"""
        celebration = random.choice(self.workout_celebration_phrases)
        motivation = random.choice(self.motivation_boosters)
        
        # Extract metrics
        total_steps = metrics_data.get('total_steps', 0)
        total_reps = metrics_data.get('total_exercise_reps', 0)
        workout_duration = metrics_data.get('total_duration_minutes', 0)
        calories_burned = metrics_data.get('calories_burned', 0)
        workout_sessions = metrics_data.get('total_workouts', 0)
        
        message = f"""*{greeting}*

Hi {user_name}! 👋

*Today's Achievements:*"""

        # Add activity metrics
        if workout_sessions > 0:
            message += f"\n🏋️ {workout_sessions} workout session{'s' if workout_sessions != 1 else ''} completed"
        if total_steps > 0:
            message += f"\n🚶 {total_steps} steps taken"
        if total_reps > 0:
            message += f"\n💪 {total_reps} exercise reps completed"
        if workout_duration > 0:
            message += f"\n⏱️ {workout_duration} minutes of training"
        if calories_burned > 0:
            message += f"\n🔥 ~{calories_burned} calories burned"

        message += f"""

*Celebration Time:*
{celebration}"""

        # Add AI summary if available
        if ai_summary:
            message += f"""

*AI Coach Analysis:*
{ai_summary}"""

        message += f"""

*Keep the Momentum:*
{motivation}

_Great job today - your consistency is building something incredible!_ 🎯✨"""

        return message

    def generate_weekly_transition_message(self, user_name: str) -> str:
        """Generate message for weekly summary transition"""
        return f"""*Week Complete! 🎊*

{user_name}, you've finished another week of your fitness journey!

Your weekly detailed report is being prepared and will be delivered shortly with deeper insights and progress analysis.

Keep up the incredible work! 💪✨"""

    def generate_error_fallback_message(self, user_name: str) -> str:
        """Fallback message when metrics data is unavailable"""
        motivation = random.choice(self.motivation_boosters)
        
        return f"""*Daily Check-in 📊*

Hi {user_name}! 👋

We're having trouble accessing your detailed metrics right now, but we wanted to check in anyway!

*Remember:*
Your fitness journey is about consistency, not perfection. Every step forward counts, no matter how small.

*Tomorrow's Opportunity:*
{motivation}

_Keep showing up - we're here to support you every step of the way!_ 🌟"""

# Create global instance for easy import
daily_metrics_template_manager = DailyMetricsTemplateManager()

# Convenience functions for backward compatibility
def generate_daily_metrics_message(user_name: str, metrics_data: Dict, ai_summary: Optional[str] = None) -> str:
    """Generate daily metrics message - convenience function"""
    return daily_metrics_template_manager.generate_daily_metrics_message(user_name, metrics_data, ai_summary)

def generate_weekly_transition_message(user_name: str) -> str:
    """Generate weekly transition message - convenience function"""
    return daily_metrics_template_manager.generate_weekly_transition_message(user_name)