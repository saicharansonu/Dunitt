"""
Quick Performance Check - Analyze Current System Speed
Run this alongside your main system to measure performance
"""
import cv2
import time
import psutil
import GPUtil
from config import Config
from pathlib import Path

class QuickPerformanceCheck:
    """Quick performance analysis without code modification"""
    
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self.last_report_time = time.time()
        
    def check_video_properties(self):
        """Check video properties to determine real-time target"""
        print("=" * 80)
        print("📹 VIDEO PROPERTIES CHECK")
        print("=" * 80)
        
        for cam_name, video_path in Config.VIDEO_PATHS.items():
            if Path(video_path).exists():
                cap = cv2.VideoCapture(video_path)
                
                if cap.isOpened():
                    original_fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    duration = frame_count / original_fps if original_fps > 0 else 0
                    
                    print(f"\n{cam_name}: {Path(video_path).name}")
                    print(f"  Original FPS: {original_fps:.2f}")
                    print(f"  Resolution: {width}x{height}")
                    print(f"  Total Frames: {frame_count}")
                    print(f"  Duration: {duration:.1f} seconds")
                    print(f"  Target Processing FPS: {Config.TARGET_FPS}")
                    print(f"  Output FPS: {Config.OUTPUT_FPS}")
                    
                    cap.release()
                else:
                    print(f"\n❌ {cam_name}: Cannot open video")
            else:
                print(f"\n❌ {cam_name}: File not found - {video_path}")
    
    def check_system_resources(self):
        """Check CPU, GPU, and memory usage"""
        print("\n" + "=" * 80)
        print("💻 SYSTEM RESOURCES")
        print("=" * 80)
        
        # CPU
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()
        print(f"\n🔷 CPU:")
        print(f"  Cores: {cpu_count}")
        print(f"  Usage: {cpu_percent}%")
        
        if cpu_percent > 90:
            print(f"  ⚠️ CPU is maxed out - this will slow processing!")
        elif cpu_percent > 70:
            print(f"  ⚠️ CPU usage is high")
        else:
            print(f"  ✅ CPU usage is good")
        
        # Memory
        mem = psutil.virtual_memory()
        print(f"\n🔷 Memory:")
        print(f"  Total: {mem.total / (1024**3):.1f} GB")
        print(f"  Used: {mem.used / (1024**3):.1f} GB ({mem.percent}%)")
        print(f"  Available: {mem.available / (1024**3):.1f} GB")
        
        if mem.percent > 90:
            print(f"  ⚠️ Memory is almost full - system may swap!")
        elif mem.percent > 70:
            print(f"  ⚠️ Memory usage is high")
        else:
            print(f"  ✅ Memory usage is good")
        
        # GPU
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                print(f"\n🔷 GPU:")
                for i, gpu in enumerate(gpus):
                    print(f"  GPU {i}: {gpu.name}")
                    print(f"    Load: {gpu.load * 100:.1f}%")
                    print(f"    Memory: {gpu.memoryUsed:.0f}/{gpu.memoryTotal:.0f} MB ({gpu.memoryUtil * 100:.1f}%)")
                    print(f"    Temperature: {gpu.temperature}°C")
                    
                    if gpu.load > 0.9:
                        print(f"    ⚠️ GPU is maxed out!")
                    elif gpu.load > 0.7:
                        print(f"    ⚠️ GPU load is high")
                    else:
                        print(f"    ✅ GPU load is good")
            else:
                print(f"\n⚠️ No GPU detected - using CPU (will be much slower)")
        except:
            print(f"\n⚠️ Cannot read GPU info (GPUtil not available)")
    
    def estimate_processing_speed(self):
        """Estimate processing speed by timing a sample"""
        print("\n" + "=" * 80)
        print("⚡ PROCESSING SPEED TEST")
        print("=" * 80)
        print("\nRunning quick speed test (10 seconds)...")
        
        # Get first available video
        video_path = None
        for cam_name, path in Config.VIDEO_PATHS.items():
            if Path(path).exists():
                video_path = path
                break
        
        if not video_path:
            print("❌ No video files found!")
            return
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Cannot open video!")
            return
        
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Process for 10 seconds
        test_duration = 10
        start_time = time.time()
        frames_processed = 0
        
        print("Processing frames...")
        
        while time.time() - start_time < test_duration:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop back
                ret, frame = cap.read()
            
            if ret:
                # Simple operation to simulate some processing
                frame = cv2.resize(frame, (640, 480))
                frames_processed += 1
        
        elapsed = time.time() - start_time
        cap.release()
        
        # Calculate metrics
        processing_fps = frames_processed / elapsed
        realtime_ratio = processing_fps / original_fps
        
        print(f"\n📊 Results:")
        print(f"  Test Duration: {elapsed:.1f}s")
        print(f"  Frames Processed: {frames_processed}")
        print(f"  Processing FPS: {processing_fps:.2f}")
        print(f"  Video Original FPS: {original_fps:.2f}")
        print(f"  Real-time Ratio: {realtime_ratio:.2f}x")
        
        if realtime_ratio >= 1.0:
            print(f"\n  ✅ Can process FASTER than real-time!")
            print(f"  Speed: {realtime_ratio:.2f}x faster")
        else:
            slowdown = 1.0 / realtime_ratio
            print(f"\n  ❌ Processing SLOWER than real-time!")
            print(f"  Speed: {slowdown:.2f}x slower")
            print(f"  For 1 minute of video: takes {slowdown:.1f} minutes to process")
        
        # Estimate with full system
        print(f"\n⚠️ NOTE: This is just video reading speed.")
        print(f"   With full system (detection, pose, tracking, etc.),")
        print(f"   actual speed will be MUCH slower.")
        print(f"   Estimate: {realtime_ratio * 0.1:.2f}x - {realtime_ratio * 0.3:.2f}x real-time")
    
    def check_config_settings(self):
        """Check configuration that affects performance"""
        print("\n" + "=" * 80)
        print("⚙️ CONFIGURATION ANALYSIS")
        print("=" * 80)
        
        print(f"\n🔧 Performance Settings:")
        print(f"  TARGET_FPS: {Config.TARGET_FPS}")
        print(f"  OUTPUT_FPS: {Config.OUTPUT_FPS}")
        print(f"  DEVICE: {Config.DEVICE}")
        
        # Camera count
        active_cameras = len([p for p in Config.VIDEO_PATHS.values() if Path(p).exists()])
        print(f"  Active Cameras: {active_cameras}")
        
        if active_cameras > 6:
            print(f"  ⚠️ Many cameras - will significantly slow processing!")
        elif active_cameras > 3:
            print(f"  ⚠️ Multiple cameras - expect slower processing")
        else:
            print(f"  ✅ Camera count is reasonable")
        
        # ReID settings
        print(f"\n🔧 ReID Settings:")
        print(f"  MAX_GALLERY_EMB_PER_CAMERA: {Config.MAX_GALLERY_EMB_PER_CAMERA}")
        print(f"  REID_SIM_THRESHOLD: {Config.REID_SIM_THRESHOLD}")
        
        if Config.MAX_GALLERY_EMB_PER_CAMERA > 50:
            print(f"  ⚠️ Large gallery size - will slow ReID matching")
        
        # Database settings
        print(f"\n🔧 Database Settings:")
        if hasattr(Config, 'DB_ENABLE_UPDATES'):
            print(f"  DB_ENABLE_UPDATES: {Config.DB_ENABLE_UPDATES}")
            if Config.DB_ENABLE_UPDATES:
                interval = getattr(Config, 'DB_UPDATE_INTERVAL', 30)
                print(f"  DB_UPDATE_INTERVAL: {interval}s")
                if interval < 10:
                    print(f"  ⚠️ Frequent DB updates may slow processing")
    
    def run_full_analysis(self):
        """Run complete performance analysis"""
        print("\n" + "=" * 80)
        print("🔍 QUICK PERFORMANCE CHECK")
        print("=" * 80)
        print(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run all checks
        self.check_video_properties()
        self.check_system_resources()
        self.check_config_settings()
        self.estimate_processing_speed()
        
        # Final recommendations
        print("\n" + "=" * 80)
        print("💡 RECOMMENDATIONS")
        print("=" * 80)
        
        print("\n📌 To improve speed:")
        print("  1. Reduce TARGET_FPS (e.g., from 5 to 3)")
        print("  2. Reduce number of cameras")
        print("  3. Use GPU if available")
        print("  4. Increase DB_UPDATE_INTERVAL (e.g., to 60s)")
        print("  5. Reduce MAX_GALLERY_EMB_PER_CAMERA")
        
        print("\n📌 To monitor performance during runtime:")
        print("  • Add performance_monitor.py to main_system.py")
        print("  • Press 'p' during runtime to see detailed breakdown")
        print("  • Check console for FPS numbers")
        
        print("\n" + "=" * 80)

if __name__ == "__main__":
    checker = QuickPerformanceCheck()
    checker.run_full_analysis()
