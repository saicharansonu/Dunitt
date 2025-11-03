"""
RTSP + Video File Capture (Compatible with VideoManager)
---------------------------------------------------------
✅ Writes frames to disk at 3 FPS under frames/{cam_id}/
✅ Pushes filenames (not frame bytes) into Redis: frames:queue:{cam_id}
✅ Auto-detects RTSP or video file input
✅ Auto reconnect on failure
✅ Optimized for low memory and CPU
"""

import os
import cv2
import time
import sys
import gc
import signal
from pathlib import Path
from datetime import datetime
from multiprocessing import Process, Event

# ========================== CONFIG ==========================
TARGET_FPS = 3
FRAME_QUALITY = 75
FRAME_RESIZE = (640, 360)         # None for full size
BASE_OUTPUT_DIR = "frames"        # Must match VideoManager expectation
USE_REDIS = True                  # Push filenames only (not bytes)
RECONNECT_MAX_BACKOFF = 32
# ============================================================


class CameraCapture:
    """Captures frames and stores in disk-compatible format."""

    def __init__(self, cam_id, source, stop_event):
        self.cam_id = cam_id
        self.source = source
        self.stop_event = stop_event
        self.output_dir = Path(BASE_OUTPUT_DIR) / cam_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cap = None
        self.redis_client = None
        self.total_saved = 0
        self.total_errors = 0
        self.start_time = time.time()
        self.target_interval = 1.0 / TARGET_FPS

    # ---------------------------------------------------------
    def _log(self, msg):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [{self.cam_id}] {msg}")

    def _init_redis(self):
        if not USE_REDIS:
            return None
        try:
            import redis
            client = redis.Redis(host="localhost", port=6379, decode_responses=True)
            client.ping()
            self._log("✓ Redis connected")
            return client
        except Exception as e:
            self._log(f"⚠ Redis unavailable: {e}")
            return None

    def _create_capture(self):
        """Create OpenCV VideoCapture with RTSP optimizations"""
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "max_delay;500000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer|"
            "probesize;32|"
            "analyzeduration;0"
        )
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return None
        return cap

    def _reconnect(self, attempt):
        delay = min(2 ** attempt, RECONNECT_MAX_BACKOFF)
        self._log(f"Reconnecting in {delay}s...")
        for _ in range(delay):
            if self.stop_event.is_set():
                return False
            time.sleep(1)
        self.cap = self._create_capture()
        return self.cap is not None

    def _save_frame(self, frame):
        """Save frame and push filename to Redis"""
        filename = f"{int(time.time() * 1000)}.jpg"
        tmpfile = self.output_dir / f"_tmp_{filename}"
        finalfile = self.output_dir / filename

        try:
            cv2.imwrite(str(tmpfile), frame, [cv2.IMWRITE_JPEG_QUALITY, FRAME_QUALITY])
            tmpfile.rename(finalfile)
            self.total_saved += 1

            # Push filename (not bytes) to Redis
            if self.redis_client:
                queue_key = f"frames:queue:{self.cam_id}"
                self.redis_client.lpush(queue_key, finalfile.name)

        except Exception as e:
            self.total_errors += 1
            self._log(f"❌ Error saving frame: {e}")

    # ---------------------------------------------------------
    def run(self):
        self.redis_client = self._init_redis()
        self.cap = self._create_capture()
        if not self.cap:
            self._log("❌ Unable to open source.")
            return

        is_video_file = not self.source.startswith("rtsp://")
        self._log(f"🎥 Source type: {'Video File' if is_video_file else 'RTSP Stream'}")

        reconnect_attempts = 0
        next_stats_time = time.time() + 60

        if is_video_file:
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            frame_interval = max(1, int(fps / TARGET_FPS))
            frame_idx = 0
            self._log(f"🎞 File FPS: {fps:.1f}, saving every {frame_interval}th frame")

            while not self.stop_event.is_set():
                ret, frame = self.cap.read()
                if not ret:
                    self._log("📹 End of video file reached.")
                    break

                frame_idx += 1
                if frame_idx % frame_interval != 0:
                    continue

                if FRAME_RESIZE:
                    frame = cv2.resize(frame, FRAME_RESIZE)
                self._save_frame(frame)
                del frame

                if time.time() >= next_stats_time:
                    self._print_stats()
                    next_stats_time = time.time() + 60
                    gc.collect()

            self.cap.release()
            self._log("🛑 File processing complete.")
            return

        # ----------- RTSP Mode -----------
        last_capture = 0
        while not self.stop_event.is_set():
            now = time.time()
            if now - last_capture < self.target_interval:
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()
            if not ret:
                self.total_errors += 1
                reconnect_attempts += 1
                self._log("⚠ Frame read failed")
                if reconnect_attempts >= 5:
                    self._log("🔌 Reconnecting stream...")
                    self.cap.release()
                    if not self._reconnect(reconnect_attempts):
                        self._log("❌ Reconnect failed. Exiting.")
                        break
                    reconnect_attempts = 0
                time.sleep(0.3)
                continue

            reconnect_attempts = 0
            last_capture = now
            if FRAME_RESIZE:
                frame = cv2.resize(frame, FRAME_RESIZE)
            self._save_frame(frame)
            del frame

            if time.time() >= next_stats_time:
                self._print_stats()
                next_stats_time = time.time() + 60
                gc.collect()

        if self.cap:
            self.cap.release()
        self._log("🛑 Stream stopped.")

    # ---------------------------------------------------------
    def _print_stats(self):
        elapsed = time.time() - self.start_time
        fps_out = self.total_saved / elapsed if elapsed > 0 else 0
        self._log(f"📊 {self.total_saved} frames saved | {fps_out:.2f} FPS | Errors: {self.total_errors}")


# ============================================================

class MultiCameraService:
    def __init__(self, sources):
        self.sources = sources
        self.stop_event = Event()
        self.processes = []
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

    def _shutdown(self, *args):
        print("\n🛑 Shutdown signal received.")
        self.stop()
        sys.exit(0)

    def start(self):
        print("=" * 70)
        print("🎬 RTSP + Video Capture (Disk-Compatible Mode)")
        print("=" * 70)
        print(f"Target FPS: {TARGET_FPS}")
        print(f"Total Sources: {len(self.sources)}")
        print("=" * 70)

        for cam_id, src in self.sources.items():
            print(f"🚀 Starting {cam_id}: {src}")
            proc = Process(
                target=CameraCapture(cam_id, src, self.stop_event).run,
                name=f"Capture-{cam_id}",
            )
            proc.start()
            self.processes.append(proc)

    def wait(self):
        try:
            for p in self.processes:
                p.join()
        except KeyboardInterrupt:
            self._shutdown()

    def stop(self):
        print("\n🛑 Stopping all capture processes...")
        self.stop_event.set()
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        print("✅ All cameras stopped.")


# ============================================================

def main():
    CAMERAS = {
        "cam1": "rtsp://your_stream_1",
        "cam9": r"D:\GYM 2 data\sets.mov",
    }

    service = MultiCameraService(CAMERAS)
    service.start()
    service.wait()


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
