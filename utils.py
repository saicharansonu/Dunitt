"""
Utility functions for image processing and geometry
"""
import cv2
import numpy as np

class Utils:
    """Collection of utility functions"""

    # --- persistent caches to prevent flicker ---
    _tile_cache = {}   # cam_id -> last valid tile (np.ndarray)

    @staticmethod
    def is_beyond_entry_line(point, line_start, line_end):
        px, py = point
        x1, y1 = line_start
        x2, y2 = line_end
        dx, dy = x2 - x1, y2 - y1
        normal = (-dy, dx)
        vec = (px - x1, py - y1)
        return (vec[0] * normal[0] + vec[1] * normal[1]) > 0

    @staticmethod
    def rotate_if_needed(cam_id, frame):
        # cam1 only; grid shows cam2..cam8
        if cam_id == "cam1":
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        return frame

    @staticmethod
    def resize_to_height(frame, height):
        h, w = frame.shape[:2]
        return cv2.resize(frame, (int(w * (height / h)), height))

    @staticmethod
    def _letterbox_to_size(img, target_w, target_h, pad_value=(0, 0, 0)):
        """
        Resize (keep aspect) and pad to exact target size.
        Fixed output size per tile -> no width/height jitter -> no flicker.
        """
        ih, iw = img.shape[:2]
        if ih <= 0 or iw <= 0:
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)

        # Use INTER_AREA for downscale, INTER_LINEAR for upscaling
        scale = min(target_w / iw, target_h / ih)
        new_w = max(1, int(round(iw * scale)))
        new_h = max(1, int(round(ih * scale)))
        interp = cv2.INTER_AREA if (new_w < iw or new_h < ih) else cv2.INTER_LINEAR
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

        pad_w = target_w - new_w
        pad_h = target_h - new_h
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top

        return cv2.copyMakeBorder(resized, top, bottom, left, right,
                                  cv2.BORDER_CONSTANT, value=pad_value)

    @staticmethod
    def make_grid(
        frames,
        grid_shape=(2, 4),
        max_grid_width=1600,         # Larger maximum width 
        max_grid_height=900,         # Larger maximum height
        tile_aspect_ratio=16/9,
        gap=3,                       # Small gap between tiles
        bg_color=(0, 0, 0),          # Background / gap color
    ):
        """
        Improved 2x4 grid for cam2..cam8 that automatically sizes to fit screen.
        - Automatically calculates optimal tile size to fit within screen constraints
        - Fixed tile size per frame (letterboxed) -> no flicker
        - Stable order: cam2..cam8; 8th slot stays black
        - Ensures all 8 streams are visible on screen
        """
        from config import Config
    
        # Get all available cameras except cam1 (cam1 is special tracking camera)
        available_cams = Config.get_non_cam1_ids()
        num_cameras = len(available_cams)
        
        # Dynamically determine grid shape if not specified
        if grid_shape is None:
            # Auto-calculate optimal grid shape
            if num_cameras <= 2:
                grid_shape = (1, 2)
            elif num_cameras <= 4:
                grid_shape = (2, 2)
            elif num_cameras <= 6:
                grid_shape = (2, 3)
            elif num_cameras <= 9:
                grid_shape = (3, 3)
            else:
                grid_shape = (3, 4)
        
        rows_count, cols_count = grid_shape
        
        # --- Auto-calculate optimal tile size to fit screen ---
        # Calculate available space for tiles (minus gaps)
        available_width = max_grid_width - (cols_count - 1) * gap
        available_height = max_grid_height - (rows_count - 1) * gap
        
        # Calculate tile size based on width constraint
        tile_w_from_width = available_width // cols_count
        tile_h_from_width = int(tile_w_from_width / tile_aspect_ratio)
        
        # Calculate tile size based on height constraint  
        tile_h_from_height = available_height // rows_count
        tile_w_from_height = int(tile_h_from_height * tile_aspect_ratio)
        
        # Choose the smaller size that fits both constraints
        if tile_h_from_width <= available_height // rows_count:
            # Width constraint is limiting
            tile_w = tile_w_from_width
            tile_h = tile_h_from_width
        else:
            # Height constraint is limiting
            tile_w = tile_w_from_height
            tile_h = tile_h_from_height
        
        # Ensure better minimum tile size for visibility
        tile_w = max(200, tile_w)  # Minimum 200px wide (increased from 160)
        tile_h = max(112, tile_h)  # Minimum 112px tall (increased from 90)

        print(f"[GRID] Optimized tile size: {tile_w}x{tile_h} for {cols_count}x{rows_count} grid")
        print(f"[GRID] Final grid size will be: {cols_count * tile_w + (cols_count-1) * gap}x{rows_count * tile_h + (rows_count-1) * gap}")

        # prebuild gap strips
        vgap = np.full((tile_h, gap, 3), bg_color, dtype=np.uint8) if gap > 0 else None
        # grid row width with gaps (for horizontal gap rows)
        row_width = cols_count * tile_w + (cols_count - 1) * gap
        hgap = np.full((gap, row_width, 3), bg_color, dtype=np.uint8) if gap > 0 else None

        tiles = []
        for cid in available_cams:
            f = frames.get(cid, None)

            # reuse last tile if missing/invalid to avoid flashes
            if f is None or not hasattr(f, "shape") or f.shape is None or len(f.shape) < 2:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            h, w = f.shape[:2]
            if h <= 0 or w <= 0:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            # mild pre-padding for very tall portrait to reduce scale jumps
            if h > w * 1.1:
                aspect_ratio = tile_aspect_ratio
                target_width_like = int(h * aspect_ratio)
                pad = max((target_width_like - w) // 2, 0)
                if pad > 0:
                    f = cv2.copyMakeBorder(f, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=bg_color)

            f = Utils.rotate_if_needed(cid, f)
            # final fixed-size letterbox to tile_w x tile_h
            tile = Utils._letterbox_to_size(f, tile_w, tile_h, pad_value=bg_color)
            Utils._tile_cache[cid] = tile
            tiles.append(tile)

        # pad to 8 slots (fill empty slots with black tiles)
        total_slots = rows_count * cols_count
        if len(tiles) < total_slots:
            tiles += [np.zeros((tile_h, tile_w, 3), dtype=np.uint8) for _ in range(total_slots - len(tiles))]
        else:
            tiles = tiles[:total_slots]

        # assemble rows with vertical gaps
        rows = []
        for i in range(rows_count):
            start = i * cols_count
            end = start + cols_count
            row_tiles = []
            for j, t in enumerate(tiles[start:end]):
                row_tiles.append(t)
                if vgap is not None and j < cols_count - 1:
                    row_tiles.append(vgap)
            row = np.hstack(row_tiles)
            rows.append(row)
            if hgap is not None and i < rows_count - 1:
                rows.append(hgap)

        grid = np.vstack(rows)
    @staticmethod
    def make_large_grid(
        frames,
        screen_width=1920,           # Full screen width
        screen_height=1080,          # Full screen height
        margin=50,                   # Small margin around edges
        tile_aspect_ratio=16/9,
        gap=4,
        bg_color=(0, 0, 0),
    ):
        """
        Large grid that uses most of the screen space for maximum visibility.
        Perfect for seeing all camera details clearly.
        """
        from config import Config
        
        # Get all available cameras except cam1
        available_cams = Config.get_non_cam1_ids()
        num_cameras = len(available_cams)
        
        if num_cameras == 0:
            return np.zeros((100, 200, 3), dtype=np.uint8)  # Return empty frame
        
        # Use nearly full screen (minus small margin)
        usable_width = screen_width - (2 * margin)
        usable_height = screen_height - (2 * margin)
        
        # Dynamically determine possible layouts based on camera count
        layouts = []
        
        # Generate possible layouts
        for rows in range(1, min(4, num_cameras + 1)):
            cols = (num_cameras + rows - 1) // rows  # Ceiling division
            if cols <= 4:  # Limit columns to 4 for visibility
                layouts.append((rows, cols))
        
        # Add a single row layout if reasonable
        if num_cameras <= 8:
            layouts.append((1, num_cameras))
            
        
        best_layout = None
        best_tile_area = 0
        
        for rows, cols in layouts:
            if rows * cols < 7:  # Need at least 7 slots
                continue
                
            # Calculate tile size for this layout
            available_w = usable_width - (cols - 1) * gap
            available_h = usable_height - (rows - 1) * gap
            
            # Size limited by width
            tile_w_by_width = available_w // cols
            tile_h_by_width = int(tile_w_by_width / tile_aspect_ratio)
            
            # Size limited by height
            tile_h_by_height = available_h // rows
            tile_w_by_height = int(tile_h_by_height * tile_aspect_ratio)
            
            # Choose constraining dimension
            if tile_h_by_width <= available_h // rows:
                tile_w, tile_h = tile_w_by_width, tile_h_by_width
            else:
                tile_w, tile_h = tile_w_by_height, tile_h_by_height
                
            tile_area = tile_w * tile_h
            if tile_area > best_tile_area:
                best_tile_area = tile_area
                best_layout = (rows, cols, tile_w, tile_h)
        
        if best_layout is None:
            # Fallback
            best_layout = (2, 4, 300, 169)
            
        rows_count, cols_count, tile_w, tile_h = best_layout
        
        # print(f"[LARGE GRID] Using {rows_count}x{cols_count} layout")
        # print(f"[LARGE GRID] Tile size: {tile_w}x{tile_h} (area: {tile_w*tile_h})")
        # print(f"[LARGE GRID] Total grid size: {cols_count * tile_w + (cols_count-1) * gap}x{rows_count * tile_h + (rows_count-1) * gap}")

        # Build the grid using same logic as make_grid
        vgap = np.full((tile_h, gap, 3), bg_color, dtype=np.uint8) if gap > 0 else None
        row_width = cols_count * tile_w + (cols_count - 1) * gap
        hgap = np.full((gap, row_width, 3), bg_color, dtype=np.uint8) if gap > 0 else None

        tiles = []
        for cid in available_cams:
            f = frames.get(cid, None)

            if f is None or not hasattr(f, "shape") or f.shape is None or len(f.shape) < 2:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            h, w = f.shape[:2]
            if h <= 0 or w <= 0:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            # Handle portrait cameras
            if h > w * 1.1:
                target_width_like = int(h * tile_aspect_ratio)
                pad = max((target_width_like - w) // 2, 0)
                if pad > 0:
                    f = cv2.copyMakeBorder(f, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=bg_color)

            f = Utils.rotate_if_needed(cid, f)
            tile = Utils._letterbox_to_size(f, tile_w, tile_h, pad_value=bg_color)
            Utils._tile_cache[cid] = tile
            tiles.append(tile)

        # Fill remaining slots with black tiles
        total_slots = rows_count * cols_count
        while len(tiles) < total_slots:
            tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

        # Assemble grid
        rows = []
        for i in range(rows_count):
            start = i * cols_count
            end = start + cols_count
            row_tiles = []
            for j, t in enumerate(tiles[start:end]):
                row_tiles.append(t)
                if vgap is not None and j < cols_count - 1:
                    row_tiles.append(vgap)
            row = np.hstack(row_tiles)
            rows.append(row)
            if hgap is not None and i < rows_count - 1:
                rows.append(hgap)

        grid = np.vstack(rows)
        return grid

    @staticmethod
    def make_adaptive_grid(
        frames,
        screen_width=1920,           # Your screen width
        screen_height=1080,          # Your screen height 
        margin_percent=0.1,          # 10% margin around grid
        tile_aspect_ratio=16/9,
        gap=3,
        bg_color=(0, 0, 0),
    ):
        """
        Adaptive grid that automatically determines best layout for all streams.
        Tries different grid configurations to find the one that maximizes tile size.
        """
        available_cams = [f"cam{i}" for i in range(2, 9)]  # cam2..cam8 (7 cams)
        num_cams = len([cid for cid in available_cams if cid in frames])
        
        # Apply margin to screen size
        max_width = int(screen_width * (1 - margin_percent))
        max_height = int(screen_height * (1 - margin_percent))
        
        # Try different grid configurations
        possible_grids = [
            (2, 4),  # 2 rows, 4 cols = 8 slots
            (3, 3),  # 3 rows, 3 cols = 9 slots  
            (1, 8),  # 1 row, 8 cols = 8 slots
            (4, 2),  # 4 rows, 2 cols = 8 slots
        ]
        
        best_config = None
        best_tile_area = 0
        
        for rows, cols in possible_grids:
            if rows * cols < max(7, num_cams):  # Need at least 7 slots for cam2-cam8
                continue
                
            # Calculate tile size for this configuration
            available_width = max_width - (cols - 1) * gap
            available_height = max_height - (rows - 1) * gap
            
            tile_w_from_width = available_width // cols
            tile_h_from_width = int(tile_w_from_width / tile_aspect_ratio)
            
            tile_h_from_height = available_height // rows
            tile_w_from_height = int(tile_h_from_height * tile_aspect_ratio)
            
            # Choose size that fits both constraints
            if tile_h_from_width <= available_height // rows:
                tile_w, tile_h = tile_w_from_width, tile_h_from_width
            else:
                tile_w, tile_h = tile_w_from_height, tile_h_from_height
            
            tile_area = tile_w * tile_h
            if tile_area > best_tile_area and tile_w >= 100 and tile_h >= 56:  # Minimum readable size
                best_tile_area = tile_area
                best_config = (rows, cols, tile_w, tile_h)
        
        if best_config is None:
            # Fallback to small tiles if nothing fits
            best_config = (2, 4, 160, 90)
        
        rows_count, cols_count, tile_w, tile_h = best_config
        
        print(f"[ADAPTIVE GRID] Selected {rows_count}x{cols_count} layout with {tile_w}x{tile_h} tiles")
        print(f"[ADAPTIVE GRID] Final grid size: {cols_count * tile_w + (cols_count-1) * gap}x{rows_count * tile_h + (rows_count-1) * gap}")

        # Use the same tile assembly logic as make_grid
        vgap = np.full((tile_h, gap, 3), bg_color, dtype=np.uint8) if gap > 0 else None
        row_width = cols_count * tile_w + (cols_count - 1) * gap
        hgap = np.full((gap, row_width, 3), bg_color, dtype=np.uint8) if gap > 0 else None

        tiles = []
        for cid in available_cams:
            f = frames.get(cid, None)

            if f is None or not hasattr(f, "shape") or f.shape is None or len(f.shape) < 2:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            h, w = f.shape[:2]
            if h <= 0 or w <= 0:
                tile = Utils._tile_cache.get(cid, np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
                tiles.append(tile)
                continue

            # Handle portrait orientation cameras
            if h > w * 1.1:
                aspect_ratio = tile_aspect_ratio
                target_width_like = int(h * aspect_ratio)
                pad = max((target_width_like - w) // 2, 0)
                if pad > 0:
                    f = cv2.copyMakeBorder(f, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=bg_color)

            f = Utils.rotate_if_needed(cid, f)
            tile = Utils._letterbox_to_size(f, tile_w, tile_h, pad_value=bg_color)
            Utils._tile_cache[cid] = tile
            tiles.append(tile)

        # Pad to fill all grid slots
        total_slots = rows_count * cols_count
        if len(tiles) < total_slots:
            tiles += [np.zeros((tile_h, tile_w, 3), dtype=np.uint8) for _ in range(total_slots - len(tiles))]
        else:
            tiles = tiles[:total_slots]

        # Assemble grid with gaps
        rows = []
        for i in range(rows_count):
            start = i * cols_count
            end = start + cols_count
            row_tiles = []
            for j, t in enumerate(tiles[start:end]):
                row_tiles.append(t)
                if vgap is not None and j < cols_count - 1:
                    row_tiles.append(vgap)
            row = np.hstack(row_tiles)
            rows.append(row)
            if hgap is not None and i < rows_count - 1:
                rows.append(hgap)

        grid = np.vstack(rows)
        return grid

    @staticmethod
    def draw_exercise_info(frame, bbox, step_result, metrics, display_name):
        text_x, text_y = bbox[0], bbox[1]
        cv2.putText(frame, display_name, (text_x, text_y - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, f"Steps: {step_result['steps']}", (text_x, text_y - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if metrics["is_in_exercise_set"]:
            cv2.putText(frame, f"Exercise Reps: {metrics['total_exercise_reps']}", (text_x, text_y - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(frame, f"Current Set: {metrics['current_set_reps']}", (text_x, text_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 100, 0), 1)
        else:
            progress_text = f"Progress: {metrics['current_set_reps']}/5"
            cv2.putText(frame, progress_text, (text_x, text_y - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

        if metrics["total_exercise_reps"] > 0:
            cv2.putText(frame, f"Total: {metrics['total_exercise_reps']} reps, {metrics['total_sets']} sets",
                        (text_x, text_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        if metrics["casual_movements"] > 0:
            cv2.putText(frame, f"Casual: {metrics['casual_movements']}", (text_x, text_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)

    @staticmethod
    def draw_face_recognition_info(frame, bbox, global_id, face_recognition_manager, cam_id):
        x1, y1, x2, y2 = bbox
        display_name = face_recognition_manager.get_display_name(global_id)

        if cam_id == "cam1":
            cv2.putText(frame, f"Grid: {display_name}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        else:
            cv2.putText(frame, display_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            face_results = face_recognition_manager.get_face_recognition_results()
            if global_id in face_results:
                confidence = face_results[global_id]["confidence"]
                cv2.putText(frame, f"Face: {confidence:.2f}", (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)