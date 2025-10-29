"""
Frame Buffer Manager - High-performance frame buffering using shared memory
Handles continuous RTSP capture with optional disk persistence
"""

import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
import cv2
import time
import os
from pathlib import Path
from collections import deque
from datetime import datetime
import threading
import pickle

class SharedMemoryFrameBuffer:
    """
    Efficient frame buffer using shared memory for inter-process communication
    Much faster than disk I/O for temporary buffering
    """
    
    def __init__(self, cam_id, buffer_size=30, frame_shape=(1080, 1920, 3),
                 enable_disk_backup=False, disk_path=None):
        """
        Args:
            cam_id: Camera identifier
            buffer_size: Number of frames to keep in buffer
            frame_shape: Shape of frames (H, W, C)
            enable_disk_backup: If True, also write frames to disk
            disk_path: Directory for disk backup
        """
        self.cam_id = cam_id
        self.buffer_size = buffer_size
        self.frame_shape = frame_shape
        self.enable_disk_backup = enable_disk_backup
        self.disk_path = disk_path
        
        # Calculate buffer size in bytes
        frame_bytes = np.prod(frame_shape) * np.dtype(np.uint8).itemsize
        total_bytes = frame_bytes * buffer_size
        
        # Create shared memory for frame buffer
        self.shm_name = f"frame_buffer_{cam_id}"
        try:
            # Try to unlink existing shared memory
            shm_existing = shared_memory.SharedMemory(name=self.shm_name)
            shm_existing.close()
            shm_existing.unlink()
        except:
            pass
        
        self.shm = shared_memory.SharedMemory(
            name=self.shm_name,
            create=True,
            size=int(total_bytes)
        )
        
        # Create numpy array backed by shared memory
        self.buffer = np.ndarray(
            shape=(buffer_size, *frame_shape),
            dtype=np.uint8,
            buffer=self.shm.buf
        )
        
        # Metadata (use separate shared memory for synchronization)
        self.meta_shm_name = f"frame_meta_{cam_id}"
        try:
            meta_existing = shared_memory.SharedMemory(name=self.meta_shm_name)
            meta_existing.close()
            meta_existing.unlink()
        except:
            pass
        
        # Metadata: [write_idx, frame_count, timestamps[buffer_size]]
        meta_size = (2 + buffer_size) * 8  # 8 bytes per int64
        self.meta_shm = shared_memory.SharedMemory(
            name=self.meta_shm_name,
            create=True,
            size=int(meta_size)
        )
        
        self.metadata = np.ndarray(
            shape=(2 + buffer_size,),
            dtype=np.int64,
            buffer=self.meta_shm.buf
        )
        self.metadata[:] = 0  # Initialize
        
        # Setup disk backup if enabled
        if enable_disk_backup and disk_path:
            self.disk_path = Path(disk_path) / cam_id
            self.disk_path.mkdir(parents=True, exist_ok=True)
            self.disk_writer_active = True
            self.disk_write_queue = mp.Queue(maxsize=100)
        else:
            self.disk_writer_active = False
        
        print(f"[BUFFER-{cam_id}] Shared memory buffer created: {total_bytes/1024/1024:.1f} MB")
    
    def write_frame(self, frame, frame_id, timestamp=None):
        """Write frame to buffer (called by capture process)"""
        if timestamp is None:
            timestamp = int(time.time() * 1000)  # milliseconds
        
        # Get current write position
        write_idx = int(self.metadata[0])
        
        # Write frame to shared memory
        self.buffer[write_idx] = frame
        
        # Update metadata
        self.metadata[0] = (write_idx + 1) % self.buffer_size  # Next write position
        self.metadata[1] += 1  # Total frame count
        self.metadata[2 + write_idx] = timestamp
        
        # Optional: Write to disk in background
        if self.disk_writer_active:
            try:
                self.disk_write_queue.put_nowait((frame_id, frame.copy(), timestamp))
            except:
                pass  # Queue full, skip disk write
        
        return write_idx
    
    def read_latest_frame(self):
        """Read most recent frame from buffer"""
        write_idx = int(self.metadata[0])
        frame_count = int(self.metadata[1])
        
        if frame_count == 0:
            return None, None, None
        
        # Most recent frame is at (write_idx - 1)
        read_idx = (write_idx - 1) % self.buffer_size
        frame = self.buffer[read_idx].copy()
        timestamp = int(self.metadata[2 + read_idx])
        
        return frame, frame_count, timestamp
    
    def read_frame_at_index(self, index):
        """Read specific frame from buffer"""
        if index < 0 or index >= self.buffer_size:
            return None
        
        return self.buffer[index].copy()
    
    def get_buffer_info(self):
        """Get current buffer state"""
        return {
            'write_idx': int(self.metadata[0]),
            'frame_count': int(self.metadata[1]),
            'buffer_size': self.buffer_size,
            'frames_available': min(int(self.metadata[1]), self.buffer_size)
        }
    
    def cleanup(self):
        """Cleanup shared memory"""
        try:
            self.shm.close()
            self.shm.unlink()
            self.meta_shm.close()
            self.meta_shm.unlink()
            print(f"[BUFFER-{self.cam_id}] Cleaned up shared memory")
        except:
            pass


class RTSPContinuousCaptureManager:
    """
    Manages continuous RTSP capture for multiple cameras with buffering
    Implements your proposed pipeline architecture
    """
    
    def __init__(self, rtsp_configs, buffer_size=30, 
                 enable_disk_backup=False, disk_path="./frame_buffer"):
        """
        Args:
            rtsp_configs: Dict {cam_id: rtsp_url}
            buffer_size: Frames to buffer per camera (30 = 1 sec at 30 FPS)
            enable_disk_backup: Write frames to disk for long-term storage
            disk_path: Root directory for disk backup
        """
        self.rtsp_configs = rtsp_configs
        self.buffer_size = buffer_size
        self.enable_disk_backup = enable_disk_backup
        self.disk_path = Path(disk_path)
        
        # Create frame buffers for each camera
        self.buffers = {}
        self.capture_processes = {}
        self.disk_writer_processes = {}
        
        # Statistics
        self.stats = mp.Manager().dict()
        for cam_id in rtsp_configs:
            self.stats[cam_id] = {
                'frames_captured': 0,
                'frames_written': 0,
                'capture_fps': 0.0,
                'write_fps': 0.0,
                'last_update': time.time()
            }
        
        print(f"[CAPTURE-MANAGER] Initialized for {len(rtsp_configs)} cameras")
        print(f"[CAPTURE-MANAGER] Buffer size: {buffer_size} frames per camera")
        print(f"[CAPTURE-MANAGER] Disk backup: {'ENABLED' if enable_disk_backup else 'DISABLED'}")
    
    def _capture_worker(self, cam_id, rtsp_url, buffer, stats_dict, warmup_seconds=30):
        """
        Continuous capture worker for one camera
        Runs in separate process
        """
        print(f"[CAPTURE-{cam_id}] Starting worker for {rtsp_url}")
        
        # Open RTSP stream
        cap = cv2.VideoCapture(rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)  # Small buffer to get latest frames
        
        if not cap.isOpened():
            print(f"[CAPTURE-{cam_id}] ERROR: Failed to open stream")
            return
        
        # Get frame properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"[CAPTURE-{cam_id}] Stream opened: {width}×{height} @ {fps} FPS")
        
        # Warmup period (accumulate frames before processing starts)
        if warmup_seconds > 0:
            print(f"[CAPTURE-{cam_id}] Warmup: accumulating {warmup_seconds}s of frames...")
            warmup_start = time.time()
            warmup_frame_count = 0
            
            while time.time() - warmup_start < warmup_seconds:
                ret, frame = cap.read()
                if ret:
                    buffer.write_frame(frame, warmup_frame_count, int(time.time() * 1000))
                    warmup_frame_count += 1
            
            print(f"[CAPTURE-{cam_id}] Warmup complete: {warmup_frame_count} frames buffered")
        
        # Main capture loop
        frame_id = 0
        fps_counter = 0
        fps_start = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print(f"[CAPTURE-{cam_id}] Frame read failed, retrying...")
                time.sleep(0.1)
                continue
            
            # Write to shared memory buffer
            buffer.write_frame(frame, frame_id, int(time.time() * 1000))
            
            frame_id += 1
            fps_counter += 1
            
            # Update statistics every second
            if fps_counter >= 30:  # Assume ~30 FPS
                elapsed = time.time() - fps_start
                current_fps = fps_counter / elapsed
                
                stats_dict[cam_id] = {
                    'frames_captured': frame_id,
                    'capture_fps': current_fps,
                    'last_update': time.time()
                }
                
                fps_counter = 0
                fps_start = time.time()
        
        cap.release()
        print(f"[CAPTURE-{cam_id}] Worker stopped")
    
    def _disk_writer_worker(self, cam_id, buffer, disk_path):
        """
        Disk writer worker - writes frames from queue to disk
        Runs in separate process
        """
        print(f"[DISK-{cam_id}] Writer started")
        
        cam_disk_path = disk_path / cam_id
        cam_disk_path.mkdir(parents=True, exist_ok=True)
        
        while True:
            try:
                frame_id, frame, timestamp = buffer.disk_write_queue.get(timeout=1.0)
                
                # Write as JPEG
                filename = cam_disk_path / f"frame_{frame_id:08d}_{timestamp}.jpg"
                cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                
            except:
                continue
    
    def start(self):
        """Start all capture workers"""
        print(f"[CAPTURE-MANAGER] Starting capture workers...")
        
        for cam_id, rtsp_url in self.rtsp_configs.items():
            # Create buffer for this camera
            buffer = SharedMemoryFrameBuffer(
                cam_id=cam_id,
                buffer_size=self.buffer_size,
                enable_disk_backup=self.enable_disk_backup,
                disk_path=self.disk_path if self.enable_disk_backup else None
            )
            self.buffers[cam_id] = buffer
            
            # Start capture process
            p = mp.Process(
                target=self._capture_worker,
                args=(cam_id, rtsp_url, buffer, self.stats, 30)  # 30s warmup
            )
            p.daemon = True
            p.start()
            self.capture_processes[cam_id] = p
            
            # Start disk writer if enabled
            if self.enable_disk_backup:
                writer_p = mp.Process(
                    target=self._disk_writer_worker,
                    args=(cam_id, buffer, self.disk_path)
                )
                writer_p.daemon = True
                writer_p.start()
                self.disk_writer_processes[cam_id] = writer_p
            
            print(f"[CAPTURE-MANAGER] Started capture for {cam_id}")
        
        print(f"[CAPTURE-MANAGER] All capture workers started")
    
    def get_latest_frames(self):
        """Get latest frame from each camera"""
        frames = {}
        
        for cam_id, buffer in self.buffers.items():
            frame, frame_count, timestamp = buffer.read_latest_frame()
            if frame is not None:
                frames[cam_id] = {
                    'frame': frame,
                    'frame_count': frame_count,
                    'timestamp': timestamp
                }
        
        return frames
    
    def get_statistics(self):
        """Get capture statistics for all cameras"""
        stats = dict(self.stats)
        
        for cam_id, buffer in self.buffers.items():
            buffer_info = buffer.get_buffer_info()
            if cam_id in stats:
                stats[cam_id].update(buffer_info)
        
        return stats
    
    def stop(self):
        """Stop all capture workers and cleanup"""
        print(f"[CAPTURE-MANAGER] Stopping all workers...")
        
        # Terminate processes
        for cam_id, process in self.capture_processes.items():
            process.terminate()
            process.join(timeout=2)
        
        for cam_id, process in self.disk_writer_processes.items():
            process.terminate()
            process.join(timeout=2)
        
        # Cleanup buffers
        for cam_id, buffer in self.buffers.items():
            buffer.cleanup()
        
        print(f"[CAPTURE-MANAGER] All workers stopped")