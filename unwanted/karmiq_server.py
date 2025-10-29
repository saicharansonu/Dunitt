import os
import json
import socket
import ssl
import ipaddress
from datetime import datetime
import logging
import subprocess
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import qrcode
import io
import base64

# =======================
# ====== CONFIG =========
# =======================
DATA_DIR = "karmiq_data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

GYM_ID = "karmiq_gym_001"
DEVICE_ID = "onboarding_station_1"
SERVER_PORT = 8080
HTTPS_PORT = 8443
USE_HTTPS = True  # must be True for mobile camera!

# =======================
# ====== FLASK ==========
# =======================
app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =======================
# === HTML TEMPLATES ====
# =======================

ONBOARDING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KarmiQ - User Onboarding</title>
    <style>
    * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }

            .container {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                padding: 40px;
                box-shadow: 0 25px 50px rgba(0, 0, 0, 0.15);
                width: 100%;
                max-width: 500px;
                text-align: center;
            }

            .logo {
                font-size: 2.5rem;
                font-weight: bold;
                background: linear-gradient(135deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 10px;
            }

            .subtitle {
                color: #666;
                margin-bottom: 30px;
                font-size: 1.1rem;
            }

            .step {
                display: none;
                animation: fadeIn 0.5s ease-in;
            }

            .step.active {
                display: block;
            }

            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .form-group {
                margin-bottom: 20px;
                text-align: left;
            }

            label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                color: #333;
            }

            input, select {
                width: 100%;
                padding: 12px 16px;
                border: 2px solid #e1e5e9;
                border-radius: 10px;
                font-size: 16px;
                transition: border-color 0.3s;
            }

            input:focus, select:focus {
                outline: none;
                border-color: #667eea;
            }

            .btn {
                background: linear-gradient(135deg, #667eea, #764ba2);
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 10px;
                font-size: 16px;
                cursor: pointer;
                transition: transform 0.2s, box-shadow 0.2s;
                margin: 10px;
            }

            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 25px rgba(102, 126, 234, 0.3);
            }

            .btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }

            .video-container {
                position: relative;
                margin: 20px 0;
                border-radius: 15px;
                overflow: hidden;
                background: #000;
            }

            #video {
                width: 100%;
                height: 300px;
                object-fit: cover;
            }

            .video-overlay {
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                display: flex;
                align-items: center;
                justify-content: center;
                background: rgba(0, 0, 0, 0.7);
                color: white;
                font-size: 18px;
                z-index: 10;
            }

            .face-guide {
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                width: 200px;
                height: 250px;
                border: 3px solid #667eea;
                border-radius: 50%;
                z-index: 5;
            }

            .instruction {
                background: rgba(102, 126, 234, 0.1);
                padding: 15px;
                border-radius: 10px;
                margin: 15px 0;
                border-left: 4px solid #667eea;
            }

            .progress-bar {
                width: 100%;
                height: 8px;
                background: #e1e5e9;
                border-radius: 4px;
                margin: 20px 0;
                overflow: hidden;
            }

            .progress-fill {
                height: 100%;
                background: linear-gradient(135deg, #667eea, #764ba2);
                transition: width 0.3s ease;
            }

            .status {
                padding: 10px;
                border-radius: 8px;
                margin: 15px 0;
                font-weight: 600;
            }

            .status.success {
                background: #d4edda;
                color: #155724;
                border: 1px solid #c3e6cb;
            }

            .status.error {
                background: #f8d7da;
                color: #721c24;
                border: 1px solid #f5c6cb;
            }

            .status.info {
                background: #d1ecf1;
                color: #0c5460;
                border: 1px solid #bee5eb;
            }

            .pose-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 10px;
                margin: 20px 0;
            }

            .pose-item {
                padding: 10px;
                background: #f8f9fa;
                border-radius: 8px;
                font-size: 14px;
                transition: all 0.3s;
            }

            .pose-item.completed {
                background: #d4edda;
                color: #155724;
            }

            .pose-item.current {
                background: #fff3cd;
                color: #856404;
                border: 2px solid #ffc107;
            }

            @media (max-width: 600px) {
                .container {
                    padding: 20px;
                    margin: 10px;
                }
                
                .logo {
                    font-size: 2rem;
                }
            }
        </style>
</head>
<body>
    <div class="container">
        <div class="logo">KarmiQ</div>
        <div class="subtitle">Smart Gym Performance Tracking</div>

        <!-- Step 1: User Details -->
        <div class="step active" id="step1">
            <!-- ... unchanged form code ... -->
            <!-- paste your form from your message -->
        </div>

        <!-- Step 2: Camera Setup -->
        <div class="step" id="step2">
            <h2>Face Registration Setup</h2>
            <div class="progress-bar"><div class="progress-fill" style="width: 50%"></div></div>
            <div class="instruction">
                <strong>Privacy Notice:</strong> Your face data will be used only for workout tracking and will be securely stored on the gym's local system.
            </div>
            <div class="video-container">
                <video id="video" autoplay muted playsinline style="display:block;"></video>
                <canvas id="canvas" style="display:none"></canvas>
                <div class="face-guide" id="faceGuide" style="display:none;"></div>
            </div>
            <button type="button" class="btn" onclick="startCamera()">Enable Camera</button>
            <button type="button" class="btn" onclick="prevStep()">Back</button>
        </div>

        <!-- Step 3: Face Capture -->
        <div class="step" id="step3">
            <h2>Face Registration Process</h2>
            <div class="progress-bar"><div class="progress-fill" style="width: 75%"></div></div>
            <div class="instruction">
                <strong>Instructions:</strong> Please follow the prompts and move your head to different positions. Keep your face within the oval guide.
            </div>
            <div class="video-container">
                <video id="captureVideo" autoplay muted playsinline></video>
                <canvas id="photoCanvas" style="display:none"></canvas>
                <div class="face-guide"></div>
            </div>
            <div class="pose-grid" id="poseGrid">
                <div class="pose-item current" id="pose-center">Center</div>
                <div class="pose-item" id="pose-left">Look Left</div>
                <div class="pose-item" id="pose-right">Look Right</div>
                <div class="pose-item" id="pose-up">Look Up</div>
                <div class="pose-item" id="pose-down">Look Down</div>
                <div class="pose-item" id="pose-tilt-left">Tilt Left</div>
                <div class="pose-item" id="pose-tilt-right">Tilt Right</div>
                <div class="pose-item" id="pose-slight-left">Slight Left</div>
                <div class="pose-item" id="pose-slight-right">Slight Right</div>
            </div>
            <div class="status info" id="captureStatus">
                Position your face in the center and click "Start Capture"
            </div>
            <button type="button" class="btn" id="captureBtn" onclick="startCapture()">Start Capture</button>
            <button type="button" class="btn" onclick="prevStep()">Back</button>
        </div>

        <!-- Step 4: Completion -->
        <div class="step" id="step4">
            <h2>Registration Complete!</h2>
            <div class="progress-bar"><div class="progress-fill" style="width: 100%"></div></div>
            <div class="status success" id="finalStatus">
                🎉 Welcome to KarmiQ! Your profile has been created successfully.
            </div>
            <div class="instruction">
                <p><strong>What's Next?</strong></p>
                <p>• Your face profile has been registered with the gym's system</p>
                <p>• Start your workout and KarmiQ will automatically track your performance</p>
                <p>• Check the gym's leaderboard and earn badges as you progress</p>
                <p>• Receive personalized workout recommendations</p>
            </div>
            <button type="button" class="btn" onclick="completeRegistration()">Get Started!</button>
        </div>
    </div>

<script>
let currentStep = 1;
let stream = null;
let captureData = [];
let currentPose = 0;
let userData = {};
let isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) && !window.MSStream;

const poses = [
    'center', 'left', 'right', 'up', 'down',
    'tilt-left', 'tilt-right', 'slight-left', 'slight-right'
];

// Navigation/validation: as before
function nextStep() {
    if (currentStep === 1) {
        if (!validateUserForm()) return;
        collectUserData();
    }
    if (currentStep < 4) {
        document.getElementById(`step${currentStep}`).classList.remove('active');
        currentStep++;
        document.getElementById(`step${currentStep}`).classList.add('active');
    }
}
function prevStep() {
    if (currentStep > 1) {
        document.getElementById(`step${currentStep}`).classList.remove('active');
        currentStep--;
        document.getElementById(`step${currentStep}`).classList.add('active');
    }
}
function validateUserForm() {
    const form = document.getElementById('userForm');
    const inputs = form.querySelectorAll('input[required], select[required]');
    for (let input of inputs) {
        if (!input.value.trim()) {
            input.focus();
            alert(`Please fill in the ${input.previousElementSibling.textContent}`);
            return false;
        }
    }
    return true;
}
function collectUserData() {
    userData = {
        fullName: document.getElementById('fullName').value,
        email: document.getElementById('email').value,
        phone: document.getElementById('phone').value,
        age: document.getElementById('age').value,
        fitnessLevel: document.getElementById('fitnessLevel').value,
        goals: document.getElementById('goals').value,
        registrationTime: new Date().toISOString(),
        gymId: getGymId(),
        deviceId: getDeviceId()
    };
}

// CAMERA SETUP
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
        });
        document.getElementById('video').srcObject = stream;
        document.getElementById('captureVideo').srcObject = stream;
        document.getElementById('faceGuide').style.display = 'block';
        setTimeout(() => { nextStep(); }, 1000);
    } catch (error) {
        alert('Camera access is required. Please allow camera access and try again.');
    }
}

// --- CAPTURE LOGIC (Photo on iOS, Video/Frame on others) ---
function startCapture() {
    if (isIOS) {
        startPhotoSequence();
    } else {
        startFrameSequence();
    }
}

// PHOTO SEQUENCE (for iOS)
function startPhotoSequence() {
    captureData = [];
    currentPose = 0;
    document.getElementById('captureBtn').disabled = true;
    doPhotoPose();
}

function doPhotoPose() {
    if (currentPose >= poses.length) {
        completeFaceCapture();
        return;
    }
    updatePoseUI();
    setTimeout(() => {
        takePhoto(poses[currentPose]);
        currentPose++;
        setTimeout(doPhotoPose, 1000); // Give user time to change pose
    }, 1200);
}
function takePhoto(pose) {
    const video = document.getElementById('captureVideo');
    const canvas = document.getElementById('photoCanvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    let imageData = canvas.toDataURL('image/jpeg', 0.85);
    captureData.push({ pose: pose, image: imageData, timestamp: Date.now() });
}

// FRAME SEQUENCE (for others)
function startFrameSequence() {
    captureData = [];
    currentPose = 0;
    document.getElementById('captureBtn').disabled = true;
    doFramePose();
}
function doFramePose() {
    if (currentPose >= poses.length) {
        completeFaceCapture();
        return;
    }
    updatePoseUI();
    setTimeout(() => {
        captureFrame(poses[currentPose]);
        currentPose++;
        setTimeout(doFramePose, 900); // Time to change pose
    }, 1100);
}
function captureFrame(pose) {
    const video = document.getElementById('captureVideo');
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    let imageData = canvas.toDataURL('image/jpeg', 0.85);
    captureData.push({ pose: pose, image: imageData, timestamp: Date.now() });
}

function updatePoseUI() {
    const pose = poses[currentPose];
    const statusEl = document.getElementById('captureStatus');
    document.querySelectorAll('.pose-item').forEach(item => {
        item.classList.remove('current', 'completed');
    });
    for (let i = 0; i < currentPose; i++) {
        document.getElementById('pose-' + poses[i]).classList.add('completed');
    }
    let cur = document.getElementById('pose-' + pose);
    if (cur) cur.classList.add('current');
    statusEl.textContent = `Hold your head in position: ${pose.replace('-', ' ').replace(/\b\w/g, l => l.toUpperCase())}`;
}

function completeFaceCapture() {
    document.getElementById('captureStatus').textContent = 'Processing face data...';
    setTimeout(() => {
        sendDataToDevice();
        nextStep();
    }, 1500);
}

async function sendDataToDevice() {
    const payload = {
        userData: userData,
        faceData: captureData,
        timestamp: new Date().toISOString()
    };
    try {
        const response = await fetch('/api/register-user', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (response.ok) {
            // OK!
        }
    } catch (e) {
        // fallback (store locally)
        localStorage.setItem('karmiq_registration_backup', JSON.stringify(payload));
    }
}

function completeRegistration() {
    if (stream) stream.getTracks().forEach(track => track.stop());
    alert('Registration complete! You can now start your workout.');
    setTimeout(() => { location.reload(); }, 2000);
}

function getGymId() {
    const urlParams = new URLSearchParams(window.location.search);
    return urlParams.get('gym_id') || 'default_gym';
}
function getDeviceId() {
    return localStorage.getItem('device_id') || generateDeviceId();
}
function generateDeviceId() {
    const deviceId = 'device_' + Math.random().toString(36).substr(2, 9);
    localStorage.setItem('device_id', deviceId);
    return deviceId;
}
window.addEventListener('beforeunload', () => {
    if (stream) stream.getTracks().forEach(track => track.stop());
});
</script>
</body>
</html>

"""

ADMIN_DASHBOARD = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KarmiQ Admin</title>
<style>
body{font-family:sans-serif;background:linear-gradient(135deg,#667eea,#764ba2);min-height:100vh;padding:20px;}
.container{max-width:600px;margin:0 auto;background:white;border-radius:15px;padding:25px;box-shadow:0 20px 40px rgba(0,0,0,0.1);}
.logo{font-size:2rem;font-weight:bold;background:linear-gradient(135deg,#667eea,#764ba2);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.qr-code{background:white;padding:18px;border-radius:10px;display:inline-block;box-shadow:0 2px 12px rgba(0,0,0,0.07);}
.stat{margin:20px 0 5px 0;}
.btn{background:linear-gradient(135deg,#667eea,#764ba2);color:white;border:none;padding:10px 20px;border-radius:8px;cursor:pointer;margin:8px;}
</style>
</head>
<body>
<div class="container">
    <div class="logo">KarmiQ Admin</div>
    <p>Scan QR below with your phone to open onboarding.<br>
    <b>HTTPS required for camera. Accept browser warning.</b></p>
    <div class="qr-code"><img src="data:image/png;base64,{{ qr_code }}" alt="QR" width="170"></div>
    <p>Or open: <br><code>{{ registration_url }}</code></p>
    <hr>
    <div class="stat">Total Registrations: <b>{{ total_registrations }}</b></div>
    <div class="stat">Data Size: <b>{{ data_size_mb }} MB</b></div>
    <button class="btn" onclick="window.location.href='/download-data'">Download All Data</button>
    <button class="btn" onclick="if(confirm('Clear all registrations?'))fetch('/api/clear-data',{method:'POST'}).then(()=>location.reload())" style="background:#c0392b;">Clear All Data</button>
</div>
</body></html>
"""

# =======================
# ===== SERVER CODE =====
# =======================

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

def generate_qr_code(url):
    qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_L, box_size=10, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()

@app.route('/')
def admin_dashboard():
    protocol = "https" if USE_HTTPS else "http"
    port = HTTPS_PORT if USE_HTTPS else SERVER_PORT
    server_ip = get_local_ip()
    registration_url = f"{protocol}://{server_ip}:{port}/register?gym_id={GYM_ID}&device_id={DEVICE_ID}"
    qr_base64 = generate_qr_code(registration_url)
    # Count registrations
    total, total_bytes = 0, 0
    for f in os.listdir(DATA_DIR):
        if f.endswith('.json'): total += 1; total_bytes += os.path.getsize(os.path.join(DATA_DIR, f))
    return render_template_string(ADMIN_DASHBOARD,
        qr_code=qr_base64,
        registration_url=registration_url,
        total_registrations=total,
        data_size_mb=round(total_bytes/(1024*1024),2))

@app.route('/register')
def registration_page():
    return ONBOARDING_HTML

@app.route('/api/register-user', methods=['POST'])
def register_user():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data received'}), 400

        user_data = data.get('userData', {})
        face_data = data.get('faceData', [])   # <<---- change from 'videoData' to 'faceData'

        # Create unique user ID
        user_id = f"user_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{user_data.get('fullName', 'unknown').replace(' ', '_')}"

        # Save JSON metadata as before
        registration_data = {
            'user_id': user_id,
            'user_data': user_data,
            'face_data': face_data,
            'total_poses': len(face_data),
            'registration_timestamp': datetime.now().isoformat()
        }
        filename = os.path.join(DATA_DIR, f"{user_id}.json")
        with open(filename, 'w') as f:
            json.dump(registration_data, f, indent=2)

        # Optionally: Save each photo as an image file for debugging
        for idx, pose in enumerate(face_data):
            if 'photo' in pose:
                import base64
                photo_data = pose['photo'].split(',')[1]  # Remove "data:image/jpeg;base64,"
                with open(os.path.join(DATA_DIR, f"{user_id}_pose{idx+1}.jpg"), "wb") as imgf:
                    imgf.write(base64.b64decode(photo_data))
            if 'video' in pose:
                video_data = pose['video'].split(',')[1]  # Remove "data:video/webm;base64,"
                with open(os.path.join(DATA_DIR, f"{user_id}_pose{idx+1}.webm"), "wb") as vidf:
                    vidf.write(base64.b64decode(video_data))

        return jsonify({'success': True, 'message': 'User registered successfully', 'user_id': user_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download-data')
def download_data():
    import zipfile
    from flask import send_file
    zip_name = "karmiq_registrations.zip"
    zip_path = os.path.join(DATA_DIR, zip_name)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in os.listdir(DATA_DIR):
            if f.endswith('.json'):
                zf.write(os.path.join(DATA_DIR, f), arcname=f)
    return send_file(zip_path, as_attachment=True)

@app.route('/api/clear-data', methods=['POST'])
def clear_data():
    for f in os.listdir(DATA_DIR):
        if f.endswith('.json'): os.remove(os.path.join(DATA_DIR, f))
    return jsonify({'cleared': True})

# =======================
# SSL CERT AUTO-GEN
# =======================
def create_self_signed_cert(cert_dir=".", cert_file="cert.pem", key_file="key.pem"):
    if not os.path.exists(os.path.join(cert_dir, cert_file)) or not os.path.exists(os.path.join(cert_dir, key_file)):
        print("Generating self-signed certificate...")
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:4096",
            "-keyout", key_file, "-out", cert_file,
            "-days", "365", "-nodes",
            "-subj", "/CN=localhost"
        ], check=True)
    else:
        print("Found existing certificate.")
    return os.path.join(cert_dir, cert_file), os.path.join(cert_dir, key_file)

if __name__ == "__main__":
    ip = get_local_ip()
    print(f"\n[ KarmiQ Onboarding Server ]")
    print(f"Open admin dashboard: https://{ip}:{HTTPS_PORT}/ (accept HTTPS warning!)")
    print(f"Scan QR code with phone for onboarding form.\n")

    cert, key = create_self_signed_cert()
    app.run(host="0.0.0.0", port=HTTPS_PORT, ssl_context=(cert, key), threaded=True)
