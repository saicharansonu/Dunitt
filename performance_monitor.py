"""
Performance Monitor - Analyze System Speed and Bottlenecks
Measures processing speed vs real-time and identifies slow components
"""
import time
import cv2
from collections import deque, defaultdict
from datetime import datetime
import threading
from config import Config

class PerformanceMonitor:
    """Monitor system performance and identify bottlenecks"""
    
    def __init__(self):
        # Timing measurements
        self.frame_times = deque(maxlen=100)  # Last 100 frame times
        self.component_times = defaultdict(lambda: deque(maxlen=100))
        
        # FPS tracking
        self.fps_history = deque(maxlen=300)  # Last 5 minutes at 1 fps
        self.last_fps_calc = time.time()
        
        # Real-time comparison
        self.video_fps = Config.TARGET_FPS
        self.target_frame_time = 1.0 / self.video_fps
        
        # Component breakdown
        self.components = [
            'detection',
            'pose_estimation', 
            'reid_tracking',
            'face_recognition',
            'exercise_tracking',
            'database_update',
            'visualization',
            'total_frame'
        ]
        
        # Statistics
        self.total_frames_processed = 0
        self.start_time = time.time()
        
        # Lock for thread safety
        self.lock = threading.Lock()
    
    def start_frame(self):
        """Mark the start of frame processing"""
        return time.time()
    
    def end_frame(self, start_time):
        """Mark the end of frame processing"""
        frame_time = time.time() - start_time
        
        with self.lock:
            self.frame_times.append(frame_time)
            self.component_times['total_frame'].append(frame_time)
            self.total_frames_processed += 1
    
    def record_component(self, component_name, duration):
        """Record time for a specific component"""
        with self.lock:
            self.component_times[component_name].append(duration)
    
    def get_current_fps(self):
        """Calculate current FPS"""
        with self.lock:
            if len(self.frame_times) < 2:
                return 0.0
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
    
    def get_realtime_ratio(self):
        """Get ratio of processing speed to real-time (1.0 = real-time)"""
        current_fps = self.get_current_fps()
        if current_fps == 0:
            return 0.0
        return current_fps / self.video_fps
    
    def get_component_stats(self, component_name):
        """Get statistics for a specific component"""
        times = list(self.component_times[component_name])
        if not times:
            return {'avg': 0, 'min': 0, 'max': 0, 'total_time': 0, 'percentage': 0}
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        total_time = sum(times)
        
        # Calculate percentage of total frame time
        total_frame_times = list(self.component_times['total_frame'])
        if total_frame_times:
            total_frame_avg = sum(total_frame_times) / len(total_frame_times)
            percentage = (avg_time / total_frame_avg * 100) if total_frame_avg > 0 else 0
        else:
            percentage = 0
        
        return {
            'avg': avg_time * 1000,  # Convert to ms
            'min': min_time * 1000,
            'max': max_time * 1000,
            'total_time': total_time,
            'percentage': percentage
        }
    
    def print_performance_report(self):
        """Print comprehensive performance report"""
        print("\n" + "=" * 80)
        print("📊 PERFORMANCE ANALYSIS REPORT")
        print("=" * 80)
        
        # Overall stats
        current_fps = self.get_current_fps()
        realtime_ratio = self.get_realtime_ratio()
        elapsed_time = time.time() - self.start_time
        
        print(f"\n🎯 OVERALL PERFORMANCE:")
        print(f"  Total Frames Processed: {self.total_frames_processed}")
        print(f"  Running Time: {elapsed_time:.1f}s")
        print(f"  Target FPS (Real-time): {self.video_fps}")
        print(f"  Current FPS: {current_fps:.2f}")
        print(f"  Target Frame Time: {self.target_frame_time*1000:.1f}ms")
        
        avg_frame_time = sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0
        print(f"  Actual Frame Time: {avg_frame_time*1000:.1f}ms")
        
        print(f"\n⚡ SPEED COMPARISON:")
        if realtime_ratio >= 1.0:
            print(f"  ✅ Running at {realtime_ratio:.2f}x real-time speed")
            print(f"  Status: FASTER than real-time! 🚀")
        else:
            slowdown = 1.0 / realtime_ratio if realtime_ratio > 0 else 0
            print(f"  ❌ Running at {realtime_ratio:.2f}x real-time speed")
            print(f"  Status: {slowdown:.2f}x SLOWER than real-time 🐌")
            print(f"  Delay: {(1 - realtime_ratio) * 100:.1f}% behind real-time")
        
        # Component breakdown
        print(f"\n🔍 COMPONENT BREAKDOWN (Average Time):")
        print(f"  {'Component':<25} {'Avg (ms)':<12} {'Min (ms)':<12} {'Max (ms)':<12} {'% of Frame':<12}")
        print(f"  {'-'*73}")
        
        component_stats = []
        for component in self.components:
            stats = self.get_component_stats(component)
            if stats['avg'] > 0:
                component_stats.append((component, stats))
        
        # Sort by average time (descending)
        component_stats.sort(key=lambda x: x[1]['avg'], reverse=True)
        
        for component, stats in component_stats:
            print(f"  {component:<25} {stats['avg']:<12.2f} {stats['min']:<12.2f} {stats['max']:<12.2f} {stats['percentage']:<12.1f}%")
        
        # Identify bottlenecks
        print(f"\n🚨 BOTTLENECK ANALYSIS:")
        total_frame_avg = self.get_component_stats('total_frame')['avg']
        
        bottlenecks = [(comp, stats) for comp, stats in component_stats 
                      if stats['percentage'] > 15 and comp != 'total_frame']
        
        if bottlenecks:
            print(f"  Found {len(bottlenecks)} major bottleneck(s):")
            for component, stats in bottlenecks:
                print(f"    ❌ {component}: {stats['avg']:.1f}ms ({stats['percentage']:.1f}% of frame)")
        else:
            print(f"  ✅ No major bottlenecks detected (all components < 15% of frame time)")
        
        # Recommendations
        print(f"\n💡 OPTIMIZATION RECOMMENDATIONS:")
        
        if realtime_ratio < 0.5:
            print(f"  🔴 CRITICAL: System is 2x+ slower than real-time!")
            print(f"     • Consider reducing camera count")
            print(f"     • Reduce TARGET_FPS in config")
            print(f"     • Use faster GPU/hardware")
        elif realtime_ratio < 0.8:
            print(f"  🟡 WARNING: System is slightly slower than real-time")
            print(f"     • Optimize detected bottlenecks")
            print(f"     • Consider skipping frames")
        else:
            print(f"  🟢 GOOD: System is running near/above real-time")
        
        # Component-specific recommendations
        for component, stats in bottlenecks:
            if component == 'detection':
                print(f"  • Detection slow: Use lighter model or reduce resolution")
            elif component == 'pose_estimation':
                print(f"  • Pose estimation slow: Use lighter pose model or process fewer persons")
            elif component == 'reid_tracking':
                print(f"  • ReID slow: Reduce gallery size or similarity threshold")
            elif component == 'face_recognition':
                print(f"  • Face recognition slow: Process faces less frequently or reduce database size")
            elif component == 'database_update':
                print(f"  • Database slow: Increase batch interval or use async updates")
        
        print("\n" + "=" * 80)
    
    def get_live_stats(self):
        """Get real-time stats for display"""
        current_fps = self.get_current_fps()
        realtime_ratio = self.get_realtime_ratio()
        avg_frame_time = sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0
        
        return {
            'fps': current_fps,
            'realtime_ratio': realtime_ratio,
            'frame_time_ms': avg_frame_time * 1000,
            'target_fps': self.video_fps,
            'status': 'FAST' if realtime_ratio >= 1.0 else 'SLOW'
        }

# Global performance monitor instance
perf_monitor = None

def init_performance_monitor():
    """Initialize global performance monitor"""
    global perf_monitor
    perf_monitor = PerformanceMonitor()
    return perf_monitor

def get_performance_monitor():
    """Get global performance monitor"""
    global perf_monitor
    if perf_monitor is None:
        perf_monitor = PerformanceMonitor()
    return perf_monitor

# Example usage in main_system.py:
"""
# In __init__:
from performance_monitor import init_performance_monitor, get_performance_monitor
self.perf_monitor = init_performance_monitor()

# In process loop:
frame_start = self.perf_monitor.start_frame()

# Around detection:
det_start = time.time()
results = detector.detect(frame)
self.perf_monitor.record_component('detection', time.time() - det_start)

# Around pose:
pose_start = time.time()
keypoints = pose_estimator.estimate(frame, results)
self.perf_monitor.record_component('pose_estimation', time.time() - pose_start)

# ... similar for other components ...

# End of frame:
self.perf_monitor.end_frame(frame_start)

# Press 'p' to show report:
if key == ord('p'):
    self.perf_monitor.print_performance_report()
"""
