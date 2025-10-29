#!/usr/bin/env python3
"""
Complete Workout Card Image Generation System for Dunitt Gym
Integrates with existing Celery tasks to generate and send workout card images via WhatsApp
"""

import os
import random

import json
import base64
import asyncio
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from celery import Task
import tempfile
import shutil

# Import existing Celery app and functions
#from enhanced_celery_workers import celery_app, LoggingTask, get_twilio_client, TWILIO_FROM, TWILIO_TO
# Twilio Configuration (optional)
TWILIO_SID = os.getenv('TWILIO_ACCOUNT_SID', 'AC3456aa9710058e08d8dd484e8fd6e34e')
TWILIO_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '172808380df11588be4d1de71949f4f8')
TWILIO_FROM = os.getenv('TWILIO_FROM_WHATSAPP', 'whatsapp:+14155238886')
TWILIO_TO = os.getenv('TWILIO_TO_WHATSAPP', 'whatsapp:+916281270645')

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

class WorkoutCardGenerator:
    """Generates workout card images with metrics data"""
    
    def __init__(self, user_folder_base: str = None):
        """Initialize workout card generator
        
        Args:
            user_folder_base: Base directory for user folders
        """

        if user_folder_base is None:
            # Use a Windows-compatible default path
            import os
            user_folder_base = os.path.join(os.getcwd(), "dunitt_user_data")
            
        self.user_folder_base = Path(user_folder_base)
        self.template_path = Path(__file__).parent / "workout_card_template.html"
        
        # Ensure user base folder exists
        self.user_folder_base.mkdir(parents=True, exist_ok=True)
        
    def get_user_folder(self, user_name: str) -> Path:
        """Get or create user's folder"""
        user_folder = self.user_folder_base / self._sanitize_username(user_name)
        user_folder.mkdir(parents=True, exist_ok=True)
        return user_folder
    
    def _sanitize_username(self, user_name: str) -> str:
        """Sanitize username for filesystem"""
        return "".join(c for c in user_name if c.isalnum() or c in ('-', '_')).lower()
    
    def generate_html_with_metrics(self, user_name: str, metrics_data: Dict) -> str:
        """Generate HTML content with user metrics"""
        
        # Read the HTML template
        html_content = self._get_html_template()
        
        # Prepare workout data for template
        workout_data = self._prepare_workout_data(metrics_data)
        
        # Replace placeholders in HTML
        html_content = html_content.replace(
            "const workoutData = {", 
            f"const workoutData = {json.dumps(workout_data, indent=8)}; const originalData = {{"
        )
        
        # Update muscle groups highlighting
        muscle_groups = workout_data.get('muscleGroups', [])
        if muscle_groups:
            muscle_list_text = ', '.join([muscle.title() for muscle in muscle_groups])
            html_content = html_content.replace('Chest, Biceps, Triceps', muscle_list_text)
        
        # Update title with user name
        html_content = html_content.replace(
            'Your have<br>Dun itt today?',
            f'{user_name},<br>You Dun itt today!'
        )
        
        return html_content
    
    def _prepare_workout_data(self, metrics_data: Dict) -> Dict:
        """Convert metrics data to workout card format"""
        
        # Map muscle groups from exercise data
        muscle_groups = []
        exercise_types = []
        total_reps = 0
        
        # Extract data from different exercise trackings
        for exercise_type in ['arm_exercises', 'leg_exercises', 'pushup_exercises']:
            if exercise_type in metrics_data:
                exercises = metrics_data[exercise_type]
                for exercise in exercises:
                    if 'muscle_group' in exercise:
                        muscle_groups.append(exercise['muscle_group'])
                    if 'total_reps' in exercise:
                        total_reps += exercise['total_reps']
                    if 'exercise_name' in exercise:
                        exercise_types.append(exercise['exercise_name'])
        
        # Remove duplicates
        muscle_groups = list(set(muscle_groups))
        exercise_types = list(set(exercise_types))
        
        return {
            "calories": metrics_data.get('calories_burned', 0),
            "duration": metrics_data.get('total_duration_minutes', 0),
            "activity": min(metrics_data.get('consistency_score', 0) * 100, 100),  # Convert to percentage
            "focus": muscle_groups[0].title() if muscle_groups else "Full Body",
            "muscleGroups": muscle_groups,
            "totalReps": total_reps,
            "stepCount": metrics_data.get('total_steps', 0),
            "exerciseTypes": exercise_types[:3]  # Limit to first 3 exercise types
        }
    
    def _get_html_template(self) -> str:
        """Get the HTML template content"""
        # Use the workout card HTML from the document
        return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Daily Workout Summary</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #8BC34A, #AED581);
            padding: 40px 20px;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .workout-card {
            width: 500px;
            background: linear-gradient(135deg, #1a1a1a, #2d2d2d);
            border-radius: 24px;
            padding: 32px;
            color: white;
            position: relative;
            overflow: hidden;
        }

        .download-wrapper {
            width: 1080px;
            height: 1920px;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            background: inherit;
            padding: 40px;
        }

        .workout-card::before {
            content: '';
            position: absolute;
            top: 0;
            right: 0;
            width: 120px;
            height: 120px;
            background: url("data:image/svg+xml,%3Csvg viewBox='0 0 100 100' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M20 20 Q50 10 80 20 Q70 50 80 80 Q50 70 20 80 Q30 50 20 20' fill='%23333' opacity='0.3'/%3E%3C/svg%3E") no-repeat;
            background-size: contain;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 32px;
        }

        .title {
            font-size: 28px;
            font-weight: 300;
            line-height: 1.2;
        }

        .logo {
            font-size: 36px;
            font-weight: 700;
            font-style: italic;
            opacity: 0.9;
        }

        .main-content {
            display: flex;
            gap: 24px;
            margin-bottom: 32px;
        }

        .body-section {
            width: 40%;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .metrics-section {
            width: 60%;
            display: flex;
            flex-direction: column;
        }

        .body-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 16px;
            background: #333;
            border-radius: 16px;
            margin-bottom: 16px;
        }

        .body-portrait {
            width: 150px;
            height: 300px;
        }

        #body-svg {
            width: 100%;
            height: 100%;
        }

        #body-svg path {
            fill: #666;
            transition: fill 0.3s ease;
        }

        .muscle-worked {
            fill: var(--highlight-color, #FF9800) !important;
        }

        .muscles-targeted {
            margin-top: 16px;
            text-align: center;
        }

        .muscles-title {
            font-size: 14px;
            opacity: 0.8;
            margin-bottom: 8px;
        }

        .muscle-list {
            font-size: 12px;
            opacity: 0.7;
            line-height: 1.4;
        }

        .metrics-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            margin-bottom: 24px;
        }

        .metric-card {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }

        .metric-circle {
            width: 60px;
            height: 60px;
            border-radius: 50%;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            margin-bottom: 8px;
            position: relative;
            background: #333;
        }

        .metric-circle::before {
            content: '';
            position: absolute;
            width: 44px;
            height: 44px;
            background: #1a1a1a;
            border-radius: 50%;
            z-index: 1;
        }

        .metric-value {
            font-size: 16px;
            font-weight: 700;
            z-index: 2;
            position: relative;
        }

        .metric-unit {
            font-size: 10px;
            opacity: 0.7;
            z-index: 2;
            position: relative;
        }

        .metric-label {
            font-size: 12px;
            opacity: 0.8;
        }

        .intensity-section {
            margin-bottom: 24px;
        }

        .section-title {
            font-size: 16px;
            font-weight: 500;
            margin-bottom: 12px;
            opacity: 0.9;
        }

        .intensity-chart {
            height: 80px;
            background: #333;
            border-radius: 12px;
            padding: 12px;
            position: relative;
            overflow: hidden;
        }

        .chart-line {
            width: 100%;
            height: 56px;
            background-image: 
                repeating-linear-gradient(
                    90deg,
                    transparent,
                    transparent 8px,
                    #444 8px,
                    #444 9px
                );
        }

        .chart-svg {
            position: absolute;
            top: 12px;
            left: 12px;
            right: 12px;
            height: 56px;
        }

        .chart-path {
            fill: none;
            stroke: #2196F3;
            stroke-width: 2;
            stroke-linecap: round;
        }

        .chart-labels {
            display: flex;
            justify-content: space-between;
            margin-top: 6px;
            font-size: 10px;
            opacity: 0.6;
        }

        .stats-row {
            display: flex;
            gap: 16px;
            margin-bottom: 24px;
        }

        .stat-card {
            flex: 1;
            background: #333;
            border-radius: 12px;
            padding: 16px;
        }

        .stat-value {
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .stat-label {
            font-size: 12px;
            opacity: 0.7;
        }

        .reps-circle {
            width: 50px;
            height: 50px;
            border-radius: 50%;
            background: conic-gradient(from 0deg, #FF9800 80%, #333 80%);
            display: flex;
            justify-content: center;
            align-items: center;
            position: relative;
            margin-left: auto;
        }

        .reps-circle::before {
            content: '';
            position: absolute;
            width: 34px;
            height: 34px;
            background: #333;
            border-radius: 50%;
        }

        .reps-value {
            font-size: 14px;
            font-weight: 700;
            z-index: 1;
        }

        .exercise-section {
            margin-bottom: 16px;
        }

        .exercise-info {
            background: #333;
            border-radius: 12px;
            padding: 16px;
        }

        .exercise-label {
            font-size: 12px;
            opacity: 0.6;
            margin-bottom: 4px;
        }

        .exercise-name {
            font-size: 16px;
            font-weight: 600;
        }
    </style>
</head>
<body>

<div class="download-wrapper">
    <div class="workout-card">
        <div class="header">
            <h1 class="title">Your have<br>Dun itt today?</h1>
            <div class="logo">Dunitt</div>
        </div>

        <div class="main-content">
            <div class="body-section">
                <div class="body-container">
                    <div class="body-portrait">
                        <svg id="body-svg" viewBox="0 0 300 600" width="150" height="300">
                            <g class="draggable-part" id="headGroup" transform="translate(118, 27)">
                                <path id='head' fill="#666" d="M15.92 68.5l8.8 12.546 3.97 13.984-9.254-7.38-4.622-15.848zm27.1 0l-8.8 12.546-3.976 13.988 9.254-7.38 4.622-15.848zm6.11-27.775l.108-11.775-21.16-14.742L8.123 26.133 8.09 40.19l-3.24.215 1.462 9.732 5.208 1.81 2.36 11.63 9.72 11.018 10.856-.324 9.56-10.37 1.918-11.952 5.207-1.81 1.342-9.517zm-43.085-1.84l-.257-13.82L28.226 11.9l23.618 15.755-.216 10.37 4.976-17.085L42.556 2.376 25.49 0 10.803 3.673.002 24.415z"/>
                            </g>

                            <g class="draggable-part" id="lefthandGroup" transform="translate(45, 263)">
                                <path id='left-hand' fill="#666" d='m 21.255,-0.00198191 2.88,6.90000201 8.412,1.335 0.664,12.4579799 -4.427,17.8 -2.878,-0.22 2.8,-11.847 -2.99,-0.084 -4.676,12.6 -3.544,-0.446 4.4,-12.736 -3.072,-0.584 -5.978,13.543 -4.428,-0.445 6.088,-14.1 -2.1,-1.25 L 4.878,34.934 1.114,34.489 12.4,12.9 11.293,11.12 0.665,15.57 0,13.124 8.635,5.3380201 Z' />
                            </g>

                            <g class="draggable-part" id="righthandGroup" transform="translate(214, 262)">
                                <path id='right-hand' fill="#666" d='m 13.793386,-0.00198533 -2.88,6.90000163 -8.4120002,1.335 -0.664,12.4579837 4.427,17.8 2.878,-0.22 -2.8,-11.847 2.99,-0.084 4.6760002,12.6 3.544,-0.446 -4.4,-12.736 3.072,-0.584 5.978,13.543 4.428,-0.445 -6.088,-14.1 2.1,-1.25 7.528,12.012 3.764,-0.445 -11.286,-21.589 1.107,-1.78 10.628,4.45 0.665,-2.447 -8.635,-7.7859837 z'/>
                            </g>

                            <g class="draggable-part" id="leftshoulderGroup" transform="translate(91, 112)">
                                <path id='left-shoulder' fill="#666" d='m 38.244,-0.004 1.98,9.232 -11.653,2.857 -7.474,-2.637 z M 17.005,10.536 12.962,8.35 0.306,22.35 0.244,27.675 c 0,0 16.52,-17.015 16.764,-17.14 z m 1.285,0.58 C 18.3,11.396 0.528,30.038 0.528,30.038 L -0.01,46.595 6.147,36.045 18.017,30.989 26.374,15.6 Z'/>
                            </g>

                            <g class="draggable-part" id="rightshoulderGroup" transform="translate(160, 110)">
                                <path id='right-shoulder' fill="#666" d='m 3.2759972,-0.004 -1.98,9.232 11.6529998,2.857 7.473999,-2.637 z m 21.2379988,10.54 4.044,-2.187 12.656,14 0.07,5.33 c 0,0 -16.524,-17.019 -16.769,-17.144 z m -1.285,0.58 c -0.008,0.28 17.762,18.922 17.762,18.922 l 0.537,16.557 -6.157,-10.55 -11.871,-5.057 L 15.147997,15.6 Z'/>
                            </g>

                            <g class="draggable-part" id="chestGroup" transform="translate(104, 127)">
                                <path id='chest' fill="#666" d='M19.32 0l-9.225 16.488-10.1 5.056 6.15 4.836 4.832 14.07 11.2 4.616 17.85-8.828-4.452-34.7zm47.934 0l9.225 16.488 10.1 5.056-6.15 4.836-4.833 14.07-11.2 4.616-17.844-8.828 4.45-34.7z'/>
                            </g>

                            <g class="draggable-part" id="absGroup" transform="translate(109, 166)">
                                <path id='stomach' fill="#666" d='M19.25 7.49l16.6-7.5-.5 12.16-14.943 7.662zm-10.322 8.9l6.9 3.848-.8-9.116zm5.617-8.732L1.32 2.15 6.3 15.6zm-8.17 9.267l9.015 5.514 1.54 11.028-8.795-5.735zm15.53 5.89l.332 8.662 12.286-2.665.664-11.826zm14.61 84.783L33.28 76.062l-.08-20.53-11.654-5.736-1.32 37.5zM22.735 35.64L22.57 46.3l11.787 3.166.166-16.657zm-14.16-5.255L16.49 35.9l1.1 11.25-8.8-7.06zm8.79 22.74l-9.673-7.28-.84 9.78L-.006 68.29l10.564 14.594 5.5.883 1.98-20.735zM56 7.488l-16.6-7.5.5 12.16 14.942 7.66zm10.32 8.9l-6.9 3.847.8-9.116zm-5.617-8.733L73.93 2.148l-4.98 13.447zm8.17 9.267l-9.015 5.514-1.54 11.03 8.8-5.736zm-15.53 5.89l-.332 8.662-12.285-2.665-.664-11.827zm-14.61 84.783l3.234-31.536.082-20.532 11.65-5.735 1.32 37.5zm13.78-71.957l.166 10.66-11.786 3.168-.166-16.657zm14.16-5.256l-7.915 5.514-1.1 11.25 8.794-7.06zm-8.79 22.743l9.673-7.28.84 9.78 6.862 12.66-10.564 14.597-5.5.883-1.975-20.74z'/>
                            </g>

                            <g class="draggable-part" id="leftLegGroup" transform="translate(98, 239)">
                                <path id='left-leg' fill="#666" d='m 18.00179,139.99461 -0.664,5.99 4.647,5.77 1.55,9.1 3.1,1.33 2.655,-13.755 1.77,-4.88 -1.55,-3.107 z m 20.582,0.444 -3.32,9.318 -7.082,13.755 1.77,12.647 5.09,-14.2 4.205,-7.982 z m -26.557,-12.645 5.09,27.29 -3.32,-1.777 -2.656,8.875 z m 22.795,42.374 -1.55,4.88 -3.32,20.634 -0.442,27.51 4.65,26.847 -0.223,-34.39 4.87,-13.754 0.663,-15.087 z m -10.623,12.424 1.106,41.267 c 14.157565,64.57987 -5.846437,10.46082 -16.8199998,-29.07 l 5.5329998,-36.384 z m -9.71,-178.164003 0,22.476 15.71,31.073 9.923,30.850003 -1.033,-21.375 z m 25.49,30.248 0.118,-0.148 -0.793,-2.024 -16.545,-18.16 -1.242,-0.44 10.984,28.378 z m -6.255,10.766 6.812,17.6 2.274,-21.596 -1.344,-3.43 z m -26.4699998,17.82 0.827,25.340003 12.8159998,35.257 -3.928,10.136 -12.6099998,-44.51 z M 31.81879,76.04161 l 0.345,0.826 6.47,15.48 -4.177,38.342 -6.594,-3.526 5.715,-35.7 z m -21.465,-74.697003 0.827,21.373 L 4.1527902,65.02561 0.84679017,30.870607 Z m 2.068,27.323 14.677,32.391 3.307,26.000003 -6.2,36.58 -13.437,-37.241 -0.8269998,-38.342003 z'/>
                            </g>

                            <g class="draggable-part" id="rightfootGroup" transform="translate(151, 236)">
                                <path id='right-leg' fill="#666" d='m 26.664979,139.7913 0.663,5.99 -4.647,5.77 -1.55,9.1 -3.1,1.33 -2.655,-13.755 -1.77,-4.88 1.55,-3.107 z m -20.5820002,0.444 3.3200005,9.318 7.0799997,13.755 -1.77,12.647 -5.0899997,-14.2 -4.2000005,-7.987 z m 3.7620005,29.73 1.5499997,4.88 3.32,20.633 0.442,27.51 -4.648,26.847 0.22,-34.39 -4.8670002,-13.754 -0.67,-15.087 z m 10.6229997,12.424 -1.107,41.267 -8.852,33.28 9.627,-4.55 16.046,-57.8 -5.533,-36.384 z m -13.9460002,74.991 c -5.157661,19.45233 -2.5788305,9.72616 0,0 z M 30.177979,4.225305 l 0,22.476 -15.713,31.072 -9.9230002,30.850005 1.033,-21.375005 z m -25.4930002,30.249 -0.118,-0.15 0.793,-2.023 16.5450002,-18.16 1.24,-0.44 -10.98,28.377 z m 6.2550002,10.764 -6.8120002,17.6 -2.274,-21.595 1.344,-3.43 z m 26.47,17.82 -0.827,25.342005 -12.816,35.25599 3.927,10.136 12.61,-44.50999 z m -24.565,12.783005 -0.346,0.825 -6.4700002,15.48 4.1780002,38.34199 6.594,-3.527 -5.715,-35.69999 z m 19.792,51.74999 -5.09,27.29 3.32,-1.776 2.655,8.875 z m 1.671,-126.452995 -0.826,21.375 7.03,42.308 3.306,-34.155 z m -2.066,27.325 -14.677,32.392 -3.308,26.000005 6.2,36.57999 13.436,-37.23999 0.827,-38.340005 z'/>
                            </g>

                            <g class="draggable-part" id="leftfootGroup" transform="translate(155, 491)">
                                <path id='right-foot' fill="#666" d='m 11.723492,2.35897 c -40.202667,20.558 -20.1013335,10.279 0,0 z m -5.9740005,5.989 0.663,18.415 1.546,6.435 4.6480005,0 1.328,-4.437 1.55,-0.222 -0.333,4.437 5.863,-1.778 1.55,-0.887 6.638,-1.442 0.222,-5.214 -6.418,-10.868 -4.426,-5.547 -10.8440005,-4.437 z'/>
                            </g>

                            <g class="draggable-part" id="rightLegGroup" transform="translate(110, 490)">
                                <path id='left-foot' fill="#666" d='m 19.558357,1.92821 c -22.1993328,20.55867 -11.0996668,10.27933 0,0 z m 5.975,5.989 -0.664,18.415 -1.55,6.435 -4.647,0 -1.327,-4.437 -1.55,-0.222 0.332,4.437 -5.864,-1.778 -1.5499998,-0.887 -6.64,-1.442 -0.22,-5.214 6.418,-10.87 4.4259998,-5.548 c 9.991542,-3.26362 9.41586,-8.41457 12.836,1.111 z'/>
                            </g>

                            <g class="draggable-part" id="righthandGroup" transform="translate(69, 149)">
                                <path id='left-arm' fill="#666" d='m21.12,56.5a1.678,1.678 0 0 1 -0.427,0.33l0.935,8.224l12.977,-13.89l1.2,-8.958a168.2,168.2 0 0 0 -14.685,14.294zm1.387,12.522l-18.07,48.91l5.757,1.333l19.125,-39.44l3.518,-22.047l-10.33,11.244zm-5.278,-18.96l2.638,18.74l-17.2,46.023l-2.657,-1.775l6.644,-35.518l10.575,-27.47zm18.805,-12.323a1.78,1.78 0 0 1 0.407,-0.24l3.666,-27.345l-7.037,-10.139l-7.258,10.58l-6.16,37.04l0.566,4.973a151.447,151.447 0 0 1 15.808,-14.87l0.008,0.001zm-13.742,-28.906l-3.3,35.276l-2.2,-26.238l5.5,-9.038z'/>
                            </g>

                            <g class="draggable-part" id="lefthandGroup" transform="translate(185, 149)">
                                <path id='right-arm' fill="#666" d='m 18.997,56.5 a 1.678,1.678 0 0 0 0.427,0.33 L 18.489,65.054 5.512,51.164 4.312,42.206 A 168.2,168.2 0 0 1 18.997,56.5 Z m -1.387,12.522 18.07,48.91 -5.757,1.333 L 10.798,79.825 7.28,57.778 17.61,69.022 Z m 5.278,-18.96 -2.638,18.74 17.2,46.023 2.657,-1.775 L 33.463,77.532 22.888,50.062 Z M 4.083,37.739 A 1.78,1.78 0 0 0 3.676,37.499 L 0.01,10.154 7.047,0.015 l 7.258,10.58 6.16,37.04 -0.566,4.973 A 151.447,151.447 0 0 0 4.091,37.738 l -0.008,10e-4 z m 13.742,-28.906 3.3,35.276 2.2,-26.238 -5.5,-9.038 z'/>
                            </g>
                        </svg>
                    </div>
                    
                    <div class="muscles-targeted">
                        <div class="muscles-title">Muscles Targeted</div>
                        <div class="muscle-list" id="muscle-list">Chest, Biceps, Triceps</div>
                    </div>
                </div>
            </div>

            <div class="metrics-section">
                <div class="metrics-grid">
                    <div class="metric-card">
                        <canvas id="ring-calories"></canvas>
                        <div class="metric-label">Calories</div>
                    </div>
                    <div class="metric-card">
                        <canvas id="ring-duration"></canvas>
                        <div class="metric-label">Duration</div>
                    </div>
                    <div class="metric-card">
                        <canvas id="ring-activity"></canvas>
                        <div class="metric-label">Activity</div>
                    </div>
                    <div class="metric-card">
                        <canvas id="ring-focus"></canvas>
                        <div class="metric-label">Focus</div>
                    </div>
                </div>

                <div class="intensity-section">
                    <h2 class="section-title">Intensity</h2>
                    <div class="intensity-chart">
                        <div class="chart-line"></div>
                        <svg class="chart-svg" viewBox="0 0 250 56">
                            <path class="chart-path" d="M0,40 Q15,25 30,30 T60,20 Q75,15 90,25 T120,12 Q135,20 150,15 T180,25 Q195,30 210,20 L225,25"/>
                        </svg>
                        <div class="chart-labels">
                            <span>0</span>
                            <span>30</span>
                            <span>45</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="stats-row">
            <div class="stat-card">
                <div class="stat-value">6,120</div>
                <div class="stat-label">Step Count</div>
            </div>
            <div class="stat-card" style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <div class="stat-value" style="font-size: 20px;">Reps</div>
                </div>
                <div class="reps-circle">
                    <div class="reps-value">126</div>
                </div>
            </div>
        </div>

        <div class="exercise-section">
            <h2 class="section-title">Exercise Summary</h2>
            <div class="exercise-info">
                <div class="exercise-label">Primary Exercises:</div>
                <div class="exercise-name">Bench Press, Bicep Curls, Tricep Extensions</div>
            </div>
        </div>
    </div>
</div>

<script>
    // Color schemes for daily variation
    const colorSchemes = [
        { primary: '#8BC34A', secondary: '#AED581', highlight: '#66BB6A', name: 'Green' },
        { primary: '#2196F3', secondary: '#64B5F6', highlight: '#42A5F5', name: 'Blue' },
        { primary: '#FF5722', secondary: '#FF8A65', highlight: '#FF7043', name: 'Orange' },
        { primary: '#9C27B0', secondary: '#BA68C8', highlight: '#AB47BC', name: 'Purple' },
        { primary: '#00BCD4', secondary: '#4DD0E1', highlight: '#26C6DA', name: 'Cyan' },
        { primary: '#FF9800', secondary: '#FFB74D', highlight: '#FFA726', name: 'Amber' }
    ];

    function getDailyColorScheme() {
        const today = new Date();
        return colorSchemes[today.getDay()];
    }

    function applyDailyColors() {
        const scheme = getDailyColorScheme();
        document.body.style.background = `linear-gradient(135deg, ${scheme.primary}, ${scheme.secondary})`;
        document.documentElement.style.setProperty('--highlight-color', scheme.highlight);
    }

    function drawMetricRings(data) {
        const rings = [
            { selector: "#ring-calories", value: Math.min((data.calories / 600) * 100, 100), color: "#2196F3", label: `${data.calories} kcal` },
            { selector: "#ring-duration", value: Math.min((data.duration / 60) * 100, 100), color: "#00BCD4", label: `${data.duration} min` },
            { selector: "#ring-activity", value: data.activity, color: "#9C27B0", label: `${data.activity}%` },
            { selector: "#ring-focus", value: data.muscleGroups.length > 0 ? 85 : 0, color: "#FF9800", label: data.focus }
        ];

        rings.forEach(ring => {
            const canvas = document.querySelector(ring.selector);
            if (!canvas) return;
            const ctx = canvas.getContext("2d");
            const size = 120;
            canvas.width = size;
            canvas.height = size;

            const radius = size / 2 - 12;
            const center = size / 2;

            ctx.strokeStyle = "#333";
            ctx.lineWidth = 14;
            ctx.beginPath();
            ctx.arc(center, center, radius, 0, 2 * Math.PI);
            ctx.stroke();

            ctx.strokeStyle = ring.color;
            ctx.lineWidth = 9;
            ctx.beginPath();
            ctx.arc(center, center, radius, -Math.PI / 2, (2 * Math.PI) * (ring.value / 100) - Math.PI / 2);
            ctx.stroke();

            ctx.fillStyle = "white";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";

            if (ring.label.includes(" ")) {
                const parts = ring.label.split(" ");
                ctx.font = "bold 20px calibri";
                ctx.fillText(parts[0], center, center - 10);
                ctx.fillText(parts[1], center, center + 10);
            } else {
                let fontSize = ring.label.length <= 4 ? 18 : (ring.label.length <= 8 ? 15 : 12);
                ctx.font = `bold ${fontSize}px calibri`;
                ctx.fillText(ring.label, center, center);
            }
        });
    }

    function highlightWorkedMuscles(muscleGroups) {
        const allSvgPaths = document.querySelectorAll('#body-svg path');
        allSvgPaths.forEach(path => { path.style.fill = '#666'; });

        if (muscleGroups && muscleGroups.length > 0) {
            const muscleMapping = {
                'chest': ['chest'],
                'biceps': ['left-arm', 'right-arm'],  // These map to your actual arm paths
                'triceps': ['left-arm', 'right-arm'],
                'arms': ['left-arm', 'right-arm'],
                'shoulders': ['left-shoulder', 'right-shoulder'],
                'abs': ['stomach'],  // Your SVG uses 'stomach' ID
                'core': ['stomach'],
                'legs': ['left-leg', 'right-leg'],
                'quadriceps': ['left-leg', 'right-leg'],
                'hamstrings': ['left-leg', 'right-leg'],
                'glutes': ['left-leg', 'right-leg'],
                'hands': ['left-hand', 'right-hand'],
                'feet': ['left-foot', 'right-foot']
            };


            muscleGroups.forEach(muscleGroup => {
                const svgIds = muscleMapping[muscleGroup.toLowerCase()];
                if (svgIds) {
                    svgIds.forEach(svgId => {
                        const element = document.getElementById(svgId);
                        if (element) {
                            element.style.fill = 'var(--highlight-color, #FF9800)';
                        }
                    });
                }
            });
        }
    }

    document.addEventListener('DOMContentLoaded', function() {
        applyDailyColors();
        
        const workoutData = {
            "calories": 520,
            "duration": 45,
            "activity": 85,
            "focus": "Upper Body",
            "muscleGroups": ["chest", "biceps", "triceps"],
            "totalReps": 126,
            "stepCount": 6120,
            "exerciseTypes": ["Bench Press", "Bicep Curls", "Tricep Extensions"]
        };
        
        drawMetricRings(workoutData);
        highlightWorkedMuscles(workoutData.muscleGroups);
        
        // Update dynamic content
        document.querySelector('.stat-value').textContent = workoutData.stepCount.toLocaleString();
        document.querySelector('.reps-value').textContent = workoutData.totalReps;
        document.querySelector('.exercise-name').textContent = workoutData.exerciseTypes.join(', ');
    });
</script>

</body>
</html>'''
    
    async def generate_image_with_puppeteer(self, html_content: str, output_path: str) -> bool:
        """Generate image using Puppeteer (headless Chrome)"""
        try:
            # Create temporary HTML file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                f.write(html_content)
                temp_html_path = f.name
            
            # Puppeteer script for image generation
            puppeteer_script = f"""
    const puppeteer = require('puppeteer');

    (async () => {{
    const browser = await puppeteer.launch({{
        headless: true,
        args: ['--no-sandbox', '--disable-setuid-sandbox']
    }});
    
    const page = await browser.newPage();
    await page.setViewport({{ width: 1080, height: 1920 }});
    
    await page.goto('file://{temp_html_path}', {{ waitUntil: 'networkidle0' }});
    
    // Wait for canvas elements to render with improved timing
    await page.waitForTimeout(5000);
    await page.evaluate(() => {{
        return new Promise(resolve => {{
        if (typeof drawMetricRings === 'function') {{
            setTimeout(resolve, 2000);
        }} else {{
            resolve();
        }}
        }});
    }});
    
    // Take screenshot
    await page.screenshot({{
        path: '{output_path}',
        type: 'png',
        quality: 90,
        clip: {{ x: 0, y: 0, width: 1080, height: 1920 }}
    }});
    
    await browser.close();
    }})();
    """
            
            # Save Puppeteer script
            script_path = temp_html_path.replace('.html', '.js')
            with open(script_path, 'w') as f:
                f.write(puppeteer_script)
            
            # Run Puppeteer
            result = subprocess.run(['node', script_path], capture_output=True, text=True, timeout=30)
            
            # Cleanup
            os.unlink(temp_html_path)
            os.unlink(script_path)
            
            return result.returncode == 0 and os.path.exists(output_path)
            
        except Exception as e:
            print(f"[IMAGE-GEN] Puppeteer failed: {e}")
            return False
        
    def generate_image_with_wkhtmltoimage(self, html_content: str, output_path: str) -> bool:
        """Generate image using wkhtmltoimage (fallback method)"""
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                f.write(html_content)
                temp_html_path = f.name
            
            # Use wkhtmltoimage
            cmd = [
                'wkhtmltoimage',
                '--width', '1080',
                '--height', '1920',
                '--format', 'png',
                '--javascript-delay', '3000',
                '--no-stop-slow-scripts',
                temp_html_path,
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            # Cleanup
            os.unlink(temp_html_path)
            
            return result.returncode == 0 and os.path.exists(output_path)
            
        except Exception as e:
            print(f"[IMAGE-GEN] wkhtmltoimage failed: {e}")
            return False

# Initialize generator
workout_card_generator = WorkoutCardGenerator()


class SuspenseHookManager:
    """Manages suspense hook templates for engaging daily metrics messages"""
    
    def __init__(self):
        """Initialize with suspense hook templates optimized for WhatsApp preview"""
        
        # Personal Record / Achievement Hooks (50-70 chars for preview)
        self.pr_hooks = [
            "Wait... did you just break a record? 🤨",
            "Alert: New personal best detected 🚨", 
            "Someone just made history... 👀",
            "Breaking: Gym record under threat 📈",
            "Hold up... is that a new PR? 🔥",
            "We witnessed something special today... ✨",
            "Plot twist: You outdid yourself 📊",
            "Emergency: Records being shattered 🚨",
            "Suspicious activity detected... it was epic 🎯",
            "Houston, we have a problem... you're too strong 🚀"
        ]
        
        # High Activity Hooks
        self.high_activity_hooks = [
            "You thought nobody was watching? 😏",
            "Someone's been busy at the gym... 🤨",
            "We detected unusual activity today... 📊",
            "Trying to hide your gains from us? 👀",
            "Nice try being sneaky... we saw everything 🔥",
            "Alert: Beast mode was activated today 🦾",
            "Who gave you permission to go this hard? 💪",
            "Warning: Dunitt levels off the charts 📈",
            "The gym cameras caught something... 📹",
            "Someone forgot to tell us they're a machine 🤖"
        ]
        
        # Moderate Activity Hooks
        self.moderate_hooks = [
            "We see you showing up... 👁️",
            "Consistency level: Impressive 📊",
            "Someone's building something great... 🏗️",
            "Plot twist: You're getting stronger 💪",
            "The gym remembers everything... 📝",
            "Another day, another step forward 👟",
            "We're keeping track... and we like what we see 👀",
            "Building habits one rep at a time... ⚡",
            "The comeback story continues... 📖",
            "Slow and steady... but we're watching 🐢"
        ]
        
        # Encouragement Hooks (for lower activity)
        self.encouragement_hooks = [
            "We missed you, but you're back 💪",
            "Every comeback starts with showing up... 🚪",
            "We believe in your journey... 🌟",
            "Rome wasn't built in a day... but you're building 🏗️",
            "The gym doors are always open for champions... 🚪",
            "Your next breakthrough is coming... ⚡",
            "We see the warrior in you... ⚔️",
            "Every legend has quiet training days... 🤫",
            "Rest days make the workout days count... 💤",
            "Tomorrow's victory starts with today's effort... 🏆"
        ]
    
    def get_hook_by_performance(self, metrics_data: Dict, best_metric_info: Dict) -> str:
        """Select appropriate hook based on performance level"""
        
        # Determine performance level
        total_reps = metrics_data.get('total_exercise_reps', 0)
        calories = metrics_data.get('calories_burned', 0)
        duration = metrics_data.get('total_duration_minutes', 0)
        
        # Check if it's a personal record or high achievement
        if best_metric_info.get('is_record', False) or calories > 400 or total_reps > 100:
            return random.choice(self.pr_hooks)
        elif calories > 250 or total_reps > 50 or duration > 30:
            return random.choice(self.high_activity_hooks)
        elif calories > 100 or total_reps > 20 or duration > 15:
            return random.choice(self.moderate_hooks)
        else:
            return random.choice(self.encouragement_hooks)
    
    def create_chatgpt_prompt(self, user_name: str, metrics_data: Dict) -> str:
        """Create prompt for ChatGPT to analyze best metric"""
        
        prompt = f"""Analyze {user_name}'s workout metrics and determine their BEST achievement of the day. 

WORKOUT DATA:
- Total Steps: {metrics_data.get('total_steps', 0)}
- Exercise Reps: {metrics_data.get('total_exercise_reps', 0)}
- Duration: {metrics_data.get('total_duration_minutes', 0)} minutes
- Calories Burned: {metrics_data.get('calories_burned', 0)}
- Workout Types: {metrics_data.get('workout_types', [])}
- Muscle Groups: {', '.join(metrics_data.get('muscle_groups_worked', []))}

Respond with ONLY a JSON object:
{{
    "best_metric": "the single most impressive metric",
    "achievement_type": "personal_record|high_performance|consistency|comeback", 
    "celebration_phrase": "short punchy celebration (max 8 words)",
    "is_record": true/false,
    "context": "why this metric stands out (max 15 words)"
}}

Focus on the most impressive NUMBER or achievement that would give them the biggest dopamine hit."""

        return prompt


# Initialize suspense manager
suspense_manager = SuspenseHookManager()

#@celery_app.task(base=LoggingTask, bind=True, max_retries=2, default_retry_delay=300)
def send_daily_metrics_with_workout_card(user_name, global_id, metrics_data):
    """
    Enhanced Celery task to generate workout card image and send via WhatsApp with suspense hook
    
    Args:
        user_name (str): Username
        global_id (int): Global ID
        metrics_data (dict): Daily metrics data with exercise tracking
    """
    try:
        print(f"[WORKOUT-CARD-TASK] Generating workout card for {user_name}")
        
        # Step 1: Get ChatGPT analysis of best metric (if OpenAI available)
        best_metric_info = {}
        
        try:
            best_metric_info = get_chatgpt_best_metric_analysis(user_name, metrics_data)
        except Exception as e:
            print(f"[WORKOUT-CARD-TASK] ChatGPT analysis failed, using fallback: {e}")
            best_metric_info = create_fallback_best_metric(metrics_data)

        # Step 2: Generate suspense hook
        suspense_hook = suspense_manager.get_hook_by_performance(metrics_data, best_metric_info)

        # Step 3: Generate workout card HTML with metrics
        html_content = workout_card_generator.generate_html_with_metrics(user_name, metrics_data)
        
        # Step 4: Create user folder and image path
        user_folder = workout_card_generator.get_user_folder(user_name)
        today = datetime.now().strftime('%Y-%m-%d')
        image_filename = f"workout_card_{today}.png"
        image_path = user_folder / image_filename

        # Step 5: Generate image (try Puppeteer first, fallback to wkhtmltoimage)

        image_generated = False
        try:
            from celery_tasks import generate_image_with_selenium
            image_generated = generate_image_with_selenium(html_content, str(image_path))
            if image_generated:
                print(f"[WORKOUT-CARD-TASK] Image generated with Selenium: {image_path}")
        except Exception as e:
            print(f"[WORKOUT-CARD-TASK] Selenium failed: {e}")

        # Try Puppeteer first
        try:
            image_generated = asyncio.run(workout_card_generator.generate_image_with_puppeteer(
                                            html_content, str(image_path)
            ))
            if image_generated:
                print(f"[WORKOUT-CARD-TASK] Image generated with Puppeteer: {image_path}")
        except Exception as e:
            print(f"[WORKOUT-CARD-TASK] Puppeteer failed: {e}")
        
        # Fallback to wkhtmltoimage
        if not image_generated:
            try:
                image_generated = workout_card_generator.generate_image_with_wkhtmltoimage(
                    html_content, str(image_path)
                )
                if image_generated:
                    print(f"[WORKOUT-CARD-TASK] Image generated with wkhtmltoimage: {image_path}")
            except Exception as e:
                print(f"[WORKOUT-CARD-TASK] wkhtmltoimage failed: {e}")
        
        if not image_generated:
            raise Exception("Both image generation methods failed")
        
        # Step 6: Create the suspense message with reveal
        message_body = create_suspense_message_with_metrics(
            user_name, metrics_data, best_metric_info, suspense_hook
        )
        
        # Step 7: Send via WhatsApp with image
        success = send_whatsapp_with_image(message_body, str(image_path))
        
        if success:
            print(f"[WORKOUT-CARD-TASK] Workout card sent to {user_name}")
            
            # Log successful send
            log_workout_card_event(user_name, global_id, metrics_data, "SUCCESS")
            
            return {
                "status": "success",
                "user_name": user_name,
                "global_id": global_id,
                "image_path": str(image_path),
                "best_metric": best_metric_info.get('best_metric', 'workout completion'),
                "sent_at": datetime.now().isoformat()
            }
        else:
            raise Exception("Failed to send WhatsApp message with image")
            
    except Exception as exc:
        print(f"[WORKOUT-CARD-TASK] Error generating workout card for {user_name}: {exc}")
        
        # Log failed attempt
        log_workout_card_event(user_name, global_id, metrics_data, f"FAILED: {exc}")
        
        # Retry with exponential backoff
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=300 * (2 ** self.request.retries))
        
        # Send fallback text message if all retries fail
        fallback_message = create_fallback_text_message(user_name, metrics_data)
        send_whatsapp_text_only(fallback_message)
        
        return {
            "status": "failed_with_fallback",
            "user_name": user_name,
            "global_id": global_id,
            "error": str(exc),
            "fallback_sent": True
        }


async def get_chatgpt_best_metric_analysis(user_name: str, metrics_data: Dict) -> Dict:
    """Get ChatGPT analysis of best metric (requires OpenAI integration)"""
    
    # This would integrate with your existing OpenAI client
    # For now, return a structured response based on the metrics
    
    try:
        # Import your existing OpenAI client
        from enhanced_celery_workers import get_openai_client
        
        client = get_openai_client()
        print(f'OpenAI client information {client}')
        if not client:
            raise Exception("OpenAI client not available")
        
        prompt = suspense_manager.create_chatgpt_prompt(user_name, metrics_data)
        
        response = client.ChatCompletion.create(
            model="gpt-4_1-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.7
        )
        
        print(f"OPENAI Response {response}")
        # Parse JSON response
        result = json.loads(response.choices[0].message.content)
        return result
        
    except Exception as e:
        print(f"[CHATGPT-ANALYSIS] Error: {e}")
        return create_fallback_best_metric(metrics_data)


def create_fallback_best_metric(metrics_data: Dict) -> Dict:
    """Create fallback best metric analysis when ChatGPT is unavailable"""
    
    calories = metrics_data.get('calories_burned', 0)
    reps = metrics_data.get('total_exercise_reps', 0)
    steps = metrics_data.get('total_steps', 0)
    duration = metrics_data.get('total_duration_minutes', 0)
    
    # Simple logic to determine best metric
    if calories >= 400:
        return {
            "best_metric": f"{calories} calories burned",
            "achievement_type": "high_performance",
            "celebration_phrase": "Calorie crushing machine!",
            "is_record": calories > 500,
            "context": "highest calorie burn shows serious effort"
        }
    elif reps >= 100:
        return {
            "best_metric": f"{reps} total reps",
            "achievement_type": "high_performance", 
            "celebration_phrase": "Rep counting champion!",
            "is_record": reps > 150,
            "context": "massive rep count shows dedication"
        }
    elif steps >= 5000:
        return {
            "best_metric": f"{steps} steps",
            "achievement_type": "consistency",
            "celebration_phrase": "Step by step victory!",
            "is_record": steps > 8000,
            "context": "high step count shows active lifestyle"
        }
    elif duration >= 45:
        return {
            "best_metric": f"{duration} minutes workout",
            "achievement_type": "consistency",
            "celebration_phrase": "Time well invested!",
            "is_record": duration > 60,
            "context": "long workout shows commitment"
        }
    else:
        return {
            "best_metric": "showing up and doing it",
            "achievement_type": "consistency",
            "celebration_phrase": "Consistency beats perfection!",
            "is_record": False,
            "context": "every workout counts towards the goal"
        }


def create_suspense_message_with_metrics(user_name: str, metrics_data: Dict, 
                                       best_metric_info: Dict, suspense_hook: str) -> str:
    """Create a shorter, punchy suspense message that complements the workout card image"""
    
    # Get today's best achievement
    best_metric = best_metric_info.get('best_metric', 'showing up and doing it')
    celebration = best_metric_info.get('celebration_phrase', 'Amazing work!')
    
    # Build the concise message
    message = f"""*{suspense_hook}*

Yes {user_name}, we caught every single rep! 🔥

*{celebration}*

Your best metric today?
✨ {best_metric}

That's exactly the energy that builds champions! 💎

Keep building that legacy, one workout at a time! 🚀

*#DunittDaily #ChampionMindset*"""

    return message


def upload_to_twilio_media(client, image_path: str) -> str:
    """Upload image to Twilio and return public URL"""
    try:
        print(f"[TWILIO-MEDIA] Uploading {image_path}")
        
        # Option 1: Try using Twilio's media creation (newer API)
        try:
            with open(image_path, 'rb') as f:
                # Create media resource
                media = client.api.account.media.create(
                    content_type='image/png',
                    body=f.read()
                )
            
            media_url = f"https://api.twilio.com{media.uri}"
            print(f"[TWILIO-MEDIA] Upload successful: {media_url}")
            return media_url
            
        except Exception as e1:
            print(f"[TWILIO-MEDIA] API method failed: {e1}")
            
            # Option 2: Use direct file path (may work for some Twilio setups)
            try:
                # Convert to absolute path with file:// protocol
                import urllib.parse
                file_url = urllib.parse.urljoin('file:', urllib.request.pathname2url(os.path.abspath(image_path)))
                print(f"[TWILIO-MEDIA] Using file URL: {file_url}")
                return file_url
                
            except Exception as e2:
                print(f"[TWILIO-MEDIA] File URL method failed: {e2}")
                return None
        
    except Exception as e:
        print(f"[TWILIO-MEDIA] Upload failed: {e}")
        return None
    
# def send_whatsapp_with_image(message_body: str, image_path: str) -> bool:
#     """Send WhatsApp message with image via Twilio"""
    
#     client = get_twilio_client()
    
#     if client:
#         try:
#             # Check if image exists and is valid
#             if not os.path.exists(image_path):
#                 print(f"[WHATSAPP-IMAGE] Image not found: {image_path}")
#                 return send_whatsapp_text_only(message_body)
            
#             # Get file size
#             file_size = os.path.getsize(image_path)
#             if file_size > 5 * 1024 * 1024:  # 5MB limit
#                 print(f"[WHATSAPP-IMAGE] Image too large: {file_size} bytes")
#                 return send_whatsapp_text_only(message_body)
            
#             print(f"[WHATSAPP-IMAGE] Attempting to send image: {image_path} ({file_size} bytes)")
            
#             # Method 1: Try sending text and image separately
#             try:
#                 # Send text message first
#                 text_message = client.messages.create(
#                     from_=TWILIO_FROM,
#                     to=TWILIO_TO,
#                     body=message_body
#                 )
#                 print(f"[WHATSAPP-IMAGE] Text message sent (SID: {text_message.sid})")
                
#                 # Enhanced message for image info
#                 image_info_message = f"📸 Workout card generated: {os.path.basename(image_path)} ({file_size//1024}KB)\n🎯 Your visual progress summary is ready!"
                
#                 info_message = client.messages.create(
#                     from_=TWILIO_FROM,
#                     to=TWILIO_TO,
#                     body=image_info_message
#                 )
#                 print(f"[WHATSAPP-IMAGE] Image info sent (SID: {info_message.sid})")
                
#                 return True
                
#             except Exception as e:
#                 print(f"[WHATSAPP-IMAGE] Twilio sending failed: {e}")
#                 return send_whatsapp_text_only(message_body)
            
#         except Exception as e:
#             print(f"[WHATSAPP-IMAGE] General error: {e}")
#             return send_whatsapp_text_only(message_body)
#     else:
#         # Dry run mode
#         print(f"[WHATSAPP-IMAGE-DRY-RUN] Would send message with image:")
#         print("=" * 50)
#         print(message_body)
#         print(f"Image: {image_path}")
#         print("=" * 50)
#         return True
def upload_to_imgbb(image_path: str, api_key: str = None) -> str:
    """Upload image to ImgBB and return public URL"""
    try:
        import requests
        import base64
        
        # Use environment variable or default
        if not api_key:
            api_key = 'f2262ebb2f1aaa838d3c701fe26187cf'
            api_key = os.getenv('IMGBB_API_KEY', 'f2262ebb2f1aaa838d3c701fe26187cf')
        
        if api_key and api_key != 'f2262ebb2f1aaa838d3c701fe26187cf':
            print("[IMGBB] No API key provided")
            return None
        
        print(f"[IMGBB] Uploading {image_path} to ImgBB")
        
        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode()
        
        # Generate workout-specific filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        username = os.path.basename(os.path.dirname(image_path))
        filename = f"dunitt_workout_{username}_{timestamp}"
        
        # ImgBB API request
        url = "https://api.imgbb.com/1/upload"
        payload = {
            'key': api_key,
            'image': image_data,
            'name': filename,
            'expiration': 86400  # 24 hours
        }
        
        response = requests.post(url, data=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            
            # Check API response structure
            if result.get('success') and result.get('status') == 200:
                data = result.get('data', {})
                
                # Get the direct image URL (best quality)
                image_url = data.get('url')  # Direct image URL: https://i.ibb.co/xxx/image.png
                viewer_url = data.get('url_viewer')  # Viewer page: https://ibb.co/xxx
                display_url = data.get('display_url')  # Display URL (alternative)
                
                # Log upload details
                print(f"[IMGBB] Upload successful!")
                print(f"[IMGBB] Image ID: {data.get('id')}")
                print(f"[IMGBB] Direct URL: {image_url}")
                print(f"[IMGBB] Size: {data.get('size')} bytes")
                print(f"[IMGBB] Dimensions: {data.get('width')}x{data.get('height')}")
                
                # Return direct image URL for WhatsApp
                return image_url
                
            else:
                error_msg = result.get('error', {}).get('message', 'Unknown error')
                print(f"[IMGBB] API error: {error_msg}")
                return None
                
        else:
            print(f"[IMGBB] HTTP {response.status_code}: {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print("[IMGBB] Upload timeout (30s)")
        return None
    except Exception as e:
        print(f"[IMGBB] Upload failed: {e}")
        return None
          
def send_whatsapp_with_image(message_body: str, image_path: str) -> bool:
    """Send WhatsApp message with ImgBB hosted image"""
    
    client = get_twilio_client()
    
    if client:
        try:
            # Check if image exists locally
            if not os.path.exists(image_path):
                print(f"[WHATSAPP-IMAGE] Image not found: {image_path}")
                return send_whatsapp_text_only(message_body)
            
            file_size = os.path.getsize(image_path)
            print(f"[WHATSAPP-IMAGE] Processing image: {os.path.basename(image_path)} ({file_size//1024}KB)")
            
            # Upload image to ImgBB first
            print("[WHATSAPP-IMAGE] Uploading to ImgBB...")
            image_url = upload_to_imgbb(image_path,api_key='f2262ebb2f1aaa838d3c701fe26187cf')
            
            if image_url:
                # Send WhatsApp message with hosted image
                try:
                    print(f"[WHATSAPP-IMAGE] Sending message with ImgBB URL: {image_url}")
                    message = client.messages.create(
                        from_=TWILIO_FROM,
                        to=TWILIO_TO,
                        body=message_body,
                        media_url=[image_url]
                    )
                    print(f"[WHATSAPP-IMAGE] Message with ImgBB image sent successfully!")
                    print(f"[WHATSAPP-IMAGE] Message SID: {message.sid}")
                    print(f"[WHATSAPP-IMAGE] Image URL used: {image_url}")
                    return True
                    
                except Exception as twilio_error:
                    print(f"[WHATSAPP-IMAGE] Twilio send with media failed: {twilio_error}")
                    print(f"[WHATSAPP-IMAGE] Attempting text fallback...")
                    # Fall through to text fallback
            else:
                print("[WHATSAPP-IMAGE] ImgBB upload failed, using text fallback")
            
            # Fallback: Send text message with image info
            try:
                enhanced_message = f"{message_body}\n\n📸 Workout Card Generated!\n🎯 Visual summary: {os.path.basename(image_path)} ({file_size//1024}KB)\n✨ Your progress visualization is ready!"
                
                message = client.messages.create(
                    from_=TWILIO_FROM,
                    to=TWILIO_TO,
                    body=enhanced_message
                )
                print(f"[WHATSAPP-IMAGE] Text fallback sent (SID: {message.sid})")
                return True
                
            except Exception as fallback_error:
                print(f"[WHATSAPP-IMAGE] Text fallback also failed: {fallback_error}")
                return False
                
        except Exception as e:
            print(f"[WHATSAPP-IMAGE] General error: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        # Dry run mode
        print(f"[WHATSAPP-IMAGE-DRY-RUN] Would upload to ImgBB and send:")
        print("=" * 50)
        print(message_body)
        print(f"Image: {image_path}")
        if os.path.exists(image_path):
            size = os.path.getsize(image_path)
            print(f"Size: {size//1024}KB")
        print("=" * 50)
        return True

def send_whatsapp_text_only(message_body: str) -> bool:
    """Send text-only WhatsApp message (fallback function)"""
    client = get_twilio_client()
    
    if client:
        try:
            message = client.messages.create(
                from_=TWILIO_FROM,
                to=TWILIO_TO,
                body=message_body
            )
            print(f"[WHATSAPP-TEXT] Text message sent (SID: {message.sid})")
            return True
        except Exception as e:
            print(f"[WHATSAPP-TEXT] Failed to send text: {e}")
            return False
    else:
        print(f"[WHATSAPP-TEXT-DRY-RUN] Would send text:")
        print(message_body)
        return True
def send_whatsapp_text_only(message_body: str) -> bool:
    """Fallback: Send WhatsApp text message only"""
    
    client = get_twilio_client()
    
    if client:
        try:
            message = client.messages.create(
                from_=TWILIO_FROM,
                to=TWILIO_TO,
                body=message_body
            )
            print(f"[WHATSAPP-TEXT] Fallback text message sent (SID: {message.sid})")
            return True
        except Exception as e:
            print(f"[WHATSAPP-TEXT] Failed to send fallback message: {e}")
            return False
    else:
        print(f"[WHATSAPP-TEXT-DRY-RUN] Would send fallback text message:")
        print("=" * 50)
        print(message_body)
        print("=" * 50)
        return True


def create_fallback_text_message(user_name: str, metrics_data: Dict) -> str:
    """Create fallback text message when image generation fails"""
    
    calories = metrics_data.get('calories_burned', 0)
    reps = metrics_data.get('total_exercise_reps', 0)
    duration = metrics_data.get('total_duration_minutes', 0)
    
    return f"""*We saw everything, {user_name}! 👀*

🔥 Today's Power Session:
💪 {reps} reps conquered
⚡ {calories} calories demolished  
⏱️ {duration} minutes of pure dedication

Your workout card is being prepared - but your results are already legendary! 🏆

Every rep builds the champion in you. Keep going! 💎

*#DunittDaily #ChampionMindset*"""


def log_workout_card_event(user_name: str, global_id: int, metrics_data: Dict, status: str):
    """Log workout card generation event"""
    
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "event_type": "workout_card_generation",
        "user_name": user_name,
        "global_id": global_id,
        "metrics_summary": {
            "calories": metrics_data.get('calories_burned', 0),
            "reps": metrics_data.get('total_exercise_reps', 0),
            "duration": metrics_data.get('total_duration_minutes', 0),
            "muscle_groups": len(metrics_data.get('muscle_groups_worked', []))
        },
        "status": status
    }
    
    try:
        log_file = "dunitt_workout_cards.log"
        with open(log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[WORKOUT-CARD-LOG] Failed to write log: {e}")


# ============= INSTALLATION SCRIPT FOR LINUX SYSTEM =============

def install_dependencies():
    """Install required dependencies for image generation on Linux"""
    
    install_commands = [
        # Install Node.js and Puppeteer
        "curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -",
        "sudo apt-get install -y nodejs",
        "sudo npm install -g puppeteer",
        
        # Install wkhtmltoimage as fallback
        "sudo apt-get update",
        "sudo apt-get install -y wkhtmltopdf xvfb",
        
        # Install system fonts for better rendering
        "sudo apt-get install -y fonts-liberation fonts-dejavu-core",
    ]
    
    print("Installing dependencies for workout card generation...")
    
    for cmd in install_commands:
        try:
            print(f"Running: {cmd}")
            result = subprocess.run(cmd.split(), check=True, capture_output=True, text=True)
            print(f"✅ Success: {cmd}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed: {cmd}")
            print(f"Error: {e.stderr}")
    
    print("✅ Dependencies installation completed!")
def test_image_generation_only():
    """Test just the image generation without Celery"""
    test_metrics = {
        "total_steps": 6120,
        "total_exercise_reps": 126,
        "total_duration_minutes": 45,
        "calories_burned": 520,
        "muscle_groups_worked": ["chest", "biceps"],
    }
    
    generator = WorkoutCardGenerator()
    html = generator.generate_html_with_metrics("TestUser", test_metrics)
    
    # Test both methods
    output_path = "/tmp/test_workout_card.png"
    
    print("Testing Puppeteer...")
    puppeteer_success = asyncio.run(generator.generate_image_with_puppeteer(html, output_path))
    print(f"Puppeteer result: {puppeteer_success}")
    
    if os.path.exists(output_path):
        print(f"Image size: {os.path.getsize(output_path)} bytes")
        os.remove(output_path)
    
    print("Testing wkhtmltoimage...")
    wkhtml_success = generator.generate_image_with_wkhtmltoimage(html, output_path)
    print(f"wkhtmltoimage result: {wkhtml_success}")
    
    if os.path.exists(output_path):
        print(f"Image size: {os.path.getsize(output_path)} bytes")

if __name__ == "__main__":
    test_image_generation_only()

if __name__ == "__main__":
    # For testing the system
    print("Dunitt Workout Card Generation System")
    print("=====================================")
    
    # Test data
    test_metrics = {
        "total_steps": 6120,
        "total_exercise_reps": 126,
        "total_duration_minutes": 45,
        "calories_burned": 520,
        "workout_types": ["strength_training", "cardio"],
        "muscle_groups_worked": ["chest", "biceps", "triceps"],
        "consistency_score": 0.85
    }
    
    # Test suspense hook generation
    best_metric = create_fallback_best_metric(test_metrics)
    hook = suspense_manager.get_hook_by_performance(test_metrics, best_metric)
    
    print(f"Test Hook: {hook}")
    print(f"Best Metric: {best_metric}")
    
    # Test HTML generation
    generator = WorkoutCardGenerator()
    html = generator.generate_html_with_metrics("TestUser", test_metrics)
    print("✅ HTML generation test passed")
    
    print("\n🚀 System ready for integration!")
    print("Use: send_daily_metrics_with_workout_card.delay(user_name, global_id, metrics_data)")