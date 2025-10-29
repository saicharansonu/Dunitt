#!/usr/bin/env python3
"""
Welcome message templates with class-based management for Dunitt gym system
"""

import random
from typing import Dict, List

class WelcomeTemplateManager:
    """Manages welcome message templates with dynamic branding"""
    
    def __init__(self):
        """Initialize with 50 welcome message templates"""
        self.templates = [
            # Energy & Action Focus
            {
                "greeting": "let's bring the energy!",
                "quote": "Consistency builds champions.",
                "cta": "Let's Dun it already"
            },
            {
                "greeting": "the floor is yours!",
                "quote": "One rep closer to your goals.",
                "cta": "Your journey, your reps, your win"
            },
            {
                "greeting": "today's the perfect day to move!",
                "quote": "Don't count the days, make the days count.",
                "cta": "Dunitt's got your back"
            },
            {
                "greeting": "ready to dominate?",
                "quote": "Champions train when others rest.",
                "cta": "Time to show what you're made of"
            },
            {
                "greeting": "the gym is calling your name!",
                "quote": "Every expert was once a beginner.",
                "cta": "Let's build that expertise"
            },
            
            # Achievement & Progress
            {
                "greeting": "let's make magic happen!",
                "quote": "Small wins lead to big victories.",
                "cta": "Victory mode activated"
            },
            {
                "greeting": "your moment is now!",
                "quote": "Strength grows in the struggle.",
                "cta": "Embrace the grind"
            },
            {
                "greeting": "let's turn up the heat!",
                "quote": "Comfort zones are overrated.",
                "cta": "Break through today"
            },
            {
                "greeting": "time to level up!",
                "quote": "Progress beats perfection every time.",
                "cta": "Level up mode: ON"
            },
            {
                "greeting": "the stage is set for greatness!",
                "quote": "Greatness is earned, not given.",
                "cta": "Start earning it now"
            },
            
            # Motivation & Drive
            {
                "greeting": "let's crush some goals!",
                "quote": "Goals are dreams with deadlines.",
                "cta": "Deadline is now"
            },
            {
                "greeting": "ready to unleash the beast?",
                "quote": "Your potential is unlimited.",
                "cta": "Unleash it today"
            },
            {
                "greeting": "let's make today legendary!",
                "quote": "Legends are made in moments like this.",
                "cta": "Create your legend"
            },
            {
                "greeting": "fire up those engines!",
                "quote": "Momentum builds with motion.",
                "cta": "Get moving, get Dunitt"
            },
            {
                "greeting": "let's paint the gym with effort!",
                "quote": "Effort is the artist of achievement.",
                "cta": "Paint your masterpiece"
            },
            
            # Personal Power
            {
                "greeting": "you're exactly where you need to be!",
                "quote": "The right time is right now.",
                "cta": "Seize this moment"
            },
            {
                "greeting": "let's unlock your superhuman!",
                "quote": "Every rep reveals your power.",
                "cta": "Power up time"
            },
            {
                "greeting": "the iron is waiting for you!",
                "quote": "Iron sharpens iron.",
                "cta": "Get sharp, stay sharp"
            },
            {
                "greeting": "let's write your success story!",
                "quote": "Stories are written one page at a time.",
                "cta": "Today's your best chapter yet"
            },
            {
                "greeting": "your transformation starts here!",
                "quote": "Change is the only constant.",
                "cta": "Change the game"
            },
            
            # Competitive Spirit
            {
                "greeting": "game face on!",
                "quote": "Winners train, losers complain.",
                "cta": "Choose your side"
            },
            {
                "greeting": "let's separate the strong from the stronger!",
                "quote": "Strength is built in silence.",
                "cta": "Build in silence, shock with results"
            },
            {
                "greeting": "championship mode activated!",
                "quote": "Champions are made in training.",
                "cta": "Train like a champion"
            },
            {
                "greeting": "let's outwork yesterday's you!",
                "quote": "Your only competition is yourself.",
                "cta": "Beat yesterday's best"
            },
            {
                "greeting": "beast mode loading...",
                "quote": "Beasts are born in the grind.",
                "cta": "Grind time is now"
            },
            
            # Journey & Process
            {
                "greeting": "your fitness adventure begins!",
                "quote": "Adventures require courage.",
                "cta": "Courage in action"
            },
            {
                "greeting": "let's build something incredible!",
                "quote": "Incredible is built daily.",
                "cta": "Daily greatness starts now"
            },
            {
                "greeting": "your personal revolution starts now!",
                "quote": "Revolutions begin with single steps.",
                "cta": "Take that revolutionary step"
            },
            {
                "greeting": "let's sculpt the future you!",
                "quote": "Sculpture requires patience and persistence.",
                "cta": "Sculpt with purpose"
            },
            {
                "greeting": "the path to glory is open!",
                "quote": "Glory belongs to those who dare.",
                "cta": "Dare to be great"
            },
            
            # Energy & Vibe
            {
                "greeting": "let's turn sweat into gold!",
                "quote": "Gold is refined under pressure.",
                "cta": "Pressure makes diamonds"
            },
            {
                "greeting": "electric energy incoming!",
                "quote": "Energy attracts energy.",
                "cta": "Radiate that power"
            },
            {
                "greeting": "let's light up this session!",
                "quote": "Bright lights come from inner fire.",
                "cta": "Ignite your fire"
            },
            {
                "greeting": "thunder mode activated!",
                "quote": "Thunder follows lightning.",
                "cta": "Be the lightning"
            },
            {
                "greeting": "let's create some momentum!",
                "quote": "Momentum is magic in motion.",
                "cta": "Magic happens here"
            },
            
            # Accomplishment Focus
            {
                "greeting": "achievement unlocked!",
                "quote": "Every session is an achievement.",
                "cta": "Unlock the next level"
            },
            {
                "greeting": "let's stack some wins!",
                "quote": "Wins stack into success.",
                "cta": "Stack 'em high"
            },
            {
                "greeting": "victory vibes only!",
                "quote": "Victory starts in the mind.",
                "cta": "Mind over everything"
            },
            {
                "greeting": "let's conquer this workout!",
                "quote": "Conquerors never quit.",
                "cta": "Conquer your limits"
            },
            {
                "greeting": "triumph is in your hands!",
                "quote": "Hands build what minds conceive.",
                "cta": "Build your triumph"
            },
            
            # Smart Gym Integration
            {
                "greeting": "the smart gym recognizes greatness!",
                "quote": "Greatness recognizes greatness.",
                "cta": "Show your greatness"
            },
            {
                "greeting": "AI meets athlete!",
                "quote": "Technology amplifies effort.",
                "cta": "Amplify your impact"
            },
            {
                "greeting": "let's sync effort with intelligence!",
                "quote": "Smart training beats hard training.",
                "cta": "Train smart, train hard"
            },
            {
                "greeting": "data meets determination!",
                "quote": "Determination drives the data.",
                "cta": "Drive your numbers up"
            },
            {
                "greeting": "precision meets passion!",
                "quote": "Passion fuels precision.",
                "cta": "Fuel your workout"
            },
            
            # Personal Touch
            {
                "greeting": "your dedication speaks volumes!",
                "quote": "Actions speak louder than words.",
                "cta": "Let your actions roar"
            },
            {
                "greeting": "the grind recognizes the grind!",
                "quote": "Grinders never stop grinding.",
                "cta": "Keep grinding"
            },
            {
                "greeting": "let's honor your commitment!",
                "quote": "Commitment separates good from great.",
                "cta": "Choose greatness"
            },
            {
                "greeting": "resilience in action!",
                "quote": "Resilience builds unbreakable spirits.",
                "cta": "Be unbreakable"
            },
            {
                "greeting": "let's celebrate your presence!",
                "quote": "Presence is the first step to progress.",
                "cta": "Progress starts now"
            },
            
            # Dynamic Branding Variations
            {
                "greeting": "let's finish what you started!",
                "quote": "Finishers become winners.",
                "cta": "Finish strong, Get Dunitt"
            },
            {
                "greeting": "excellence is calling!",
                "quote": "Excellence never settles.",
                "cta": "Answer the call, Make it Dunitt"
            },
            {
                "greeting": "let's make every second count!",
                "quote": "Seconds turn into success.",
                "cta": "Success is waiting, You can Dunitt"
            },
            {
                "greeting": "your breakthrough moment is here!",
                "quote": "Breakthroughs happen when you least expect them.",
                "cta": "Expect the extraordinary, Go Dunitt"
            },
            {
                "greeting": "let's make Dunitt happen!",
                "quote": "Happening is a choice.",
                "cta": "Choose to make it happen"
            }
        ]
    
    def get_random_template(self) -> Dict[str, str]:
        """Get a random welcome message template"""
        return random.choice(self.templates)
    
    def render_welcome_message(self, user_name: str, global_id: int = None, 
                             confidence: float = None, recognition_time: str = None, 
                             recognition_method: str = None) -> str:
        """Render personalized welcome message with dynamic greeting style"""
        template = self.get_random_template()
        
        message = f"""*Hi {user_name}, {template['greeting']}* \n"{template['quote']}" \n{template['cta']} 🚀"""
        
        return message
    
    def get_template_count(self) -> int:
        """Get total number of templates available"""
        return len(self.templates)
    
    def get_templates_by_category(self, category: str) -> List[Dict[str, str]]:
        """Get templates containing specific keywords (for testing/debugging)"""
        category_lower = category.lower()
        return [
            template for template in self.templates 
            if category_lower in template['greeting'].lower() or 
               category_lower in template['quote'].lower() or 
               category_lower in template['cta'].lower()
        ]

# Create global instance for easy import
welcome_template_manager = WelcomeTemplateManager()

# Convenience function for backward compatibility
def get_random_welcome_template():
    """Get random welcome template - convenience function"""
    return welcome_template_manager.get_random_template()

def render_welcome_message(user_name, global_id=None, confidence=None, 
                         recognition_time=None, recognition_method=None):
    """Render welcome message - convenience function"""
    return welcome_template_manager.render_welcome_message(
        user_name, global_id, confidence, recognition_time, recognition_method
    )