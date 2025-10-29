"""
Standalone Color Analysis Test Script for ReID Gallery
Tests clothing color extraction and matching on existing gallery data
"""
import os
import cv2
import numpy as np
from collections import defaultdict
import colorsys
from datetime   import datetime
import json
from pathlib import Path

class ClothingColorAnalyzer:
    """Analyzes clothing colors from person crops for ReID enhancement"""
    
    def __init__(self, gallery_dir="gallery"):
        self.gallery_dir = gallery_dir
        self.color_profiles = {}  # {global_id: {cam_id: [color_info, ...]}}
        self.dominant_colors = {}  # {global_id: dominant_hex_colors}
        
        # Color analysis settings
        self.torso_region_ratio = 0.6  # Focus on middle 60% of crop (torso area)
        self.min_color_percentage = 5  # Minimum 5% of area for a color to be considered
        self.color_clusters = 5  # Number of dominant colors to extract
        
    def extract_torso_region(self, crop):
        """Extract torso region from person crop (where clothing is most visible)"""
        h, w = crop.shape[:2]
        
        # Define torso region (middle part of the person)
        torso_top = int(h * 0.2)     # Start from 20% down (below head/shoulders)
        torso_bottom = int(h * 0.8)   # End at 80% (above legs)
        torso_left = int(w * 0.1)     # 10% margin from sides
        torso_right = int(w * 0.9)    # 10% margin from sides
        
        # Extract torso region
        torso = crop[torso_top:torso_bottom, torso_left:torso_right]
        
        return torso

    def get_dominant_colors_kmeans(self, image, k=5):
        """Extract dominant colors using K-means clustering"""
        try:
            # Reshape image to list of pixels
            data = image.reshape((-1, 3))
            data = np.float32(data)
            
            # Apply K-means clustering
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Calculate percentages of each color
            unique_labels, counts = np.unique(labels, return_counts=True)
            total_pixels = len(labels)
            
            color_info = []
            for i, (label, count) in enumerate(zip(unique_labels, counts)):
                percentage = (count / total_pixels) * 100
                if percentage >= self.min_color_percentage:  # Only include significant colors
                    color_bgr = centers[label].astype(int)
                    color_hex = self.bgr_to_hex(color_bgr)
                    color_info.append({
                        'hex': color_hex,
                        'bgr': color_bgr.tolist(),
                        'percentage': percentage,
                        'cluster_id': int(label)
                    })
            
            # Sort by percentage (most dominant first)
            color_info.sort(key=lambda x: x['percentage'], reverse=True)
            return color_info
            
        except Exception as e:
            print(f"[COLOR-EXTRACT] Error extracting colors: {e}")
            return []

    def bgr_to_hex(self, bgr_color):
        """Convert BGR color to hex string"""
        b, g, r = bgr_color
        return f"#{r:02x}{g:02x}{b:02x}"

    def hex_to_rgb(self, hex_color):
        """Convert hex color to RGB"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    def calculate_color_similarity(self, hex1, hex2):
        """Calculate similarity between two hex colors (0.0 to 1.0)"""
        try:
            rgb1 = self.hex_to_rgb(hex1)
            rgb2 = self.hex_to_rgb(hex2)
            
            # Convert to HSV for better perceptual similarity
            hsv1 = colorsys.rgb_to_hsv(rgb1[0]/255, rgb1[1]/255, rgb1[2]/255)
            hsv2 = colorsys.rgb_to_hsv(rgb2[0]/255, rgb2[1]/255, rgb2[2]/255)
            
            # Calculate differences in each channel
            h_diff = min(abs(hsv1[0] - hsv2[0]), 1 - abs(hsv1[0] - hsv2[0]))  # Hue is circular
            s_diff = abs(hsv1[1] - hsv2[1])
            v_diff = abs(hsv1[2] - hsv2[2])
            
            # Weighted similarity (hue is most important for clothing)
            similarity = 1.0 - (h_diff * 0.6 + s_diff * 0.3 + v_diff * 0.1)
            return max(0.0, similarity)
            
        except Exception as e:
            print(f"[COLOR-SIM] Error calculating similarity: {e}")
            return 0.0

    def analyze_global_id_colors(self, global_id):
        """Analyze clothing colors for a specific Global ID across all cameras"""
        global_id_colors = {}
        
        global_id_dir = os.path.join(self.gallery_dir, f"id_{global_id}")
        if not os.path.exists(global_id_dir):
            print(f"[COLOR-ANALYSIS] No directory found for Global ID {global_id}")
            return {}
        
        print(f"\n[COLOR-ANALYSIS] Analyzing Global ID {global_id}")
        
        # Process each camera
        for cam_dir in os.listdir(global_id_dir):
            cam_path = os.path.join(global_id_dir, cam_dir)
            if not os.path.isdir(cam_path) or not cam_dir.startswith('cam'):
                continue
            
            cam_id = cam_dir
            crop_files = [f for f in os.listdir(cam_path) if f.endswith('.jpg')]
            
            if not crop_files:
                continue
                
            print(f"  {cam_id}: Processing {len(crop_files)} crops")
            
            cam_colors = []
            for crop_file in sorted(crop_files):
                crop_path = os.path.join(cam_path, crop_file)
                crop = cv2.imread(crop_path)
                
                if crop is None:
                    continue
                
                # Extract torso region for clothing analysis
                torso = self.extract_torso_region(crop)
                
                if torso.size == 0:
                    continue
                
                # Get dominant colors from torso
                colors = self.get_dominant_colors_kmeans(torso, k=3)
                
                if colors:
                    crop_info = {
                        'crop_file': crop_file,
                        'colors': colors,
                        'primary_color': colors[0]['hex'] if colors else None,
                        'crop_path': crop_path
                    }
                    cam_colors.append(crop_info)
                    
                    print(f"    {crop_file}: Primary color {colors[0]['hex']} ({colors[0]['percentage']:.1f}%)")
            
            if cam_colors:
                global_id_colors[cam_id] = cam_colors
        
        return global_id_colors

    def find_dominant_colors_for_global_id(self, global_id_colors):
        """Find the most consistent colors across all cameras for a Global ID"""
        all_colors = []
        
        # Collect all primary colors from all cameras
        for cam_id, cam_colors in global_id_colors.items():
            for crop_info in cam_colors:
                primary_color = crop_info['primary_color']
                if primary_color:
                    all_colors.append({
                        'hex': primary_color,
                        'cam_id': cam_id,
                        'crop_file': crop_info['crop_file']
                    })
        
        if not all_colors:
            return []
        
        # Group similar colors together
        color_groups = {}
        similarity_threshold = 0.8
        
        for color_info in all_colors:
            hex_color = color_info['hex']
            matched_group = None
            
            # Find existing group with similar color
            for group_color, group_items in color_groups.items():
                if self.calculate_color_similarity(hex_color, group_color) > similarity_threshold:
                    matched_group = group_color
                    break
            
            if matched_group:
                color_groups[matched_group].append(color_info)
            else:
                color_groups[hex_color] = [color_info]
        
        # Find most frequent color groups
        dominant_colors = []
        for group_color, group_items in color_groups.items():
            count = len(group_items)
            cameras = set(item['cam_id'] for item in group_items)
            
            dominant_colors.append({
                'hex': group_color,
                'count': count,
                'cameras': list(cameras),
                'camera_count': len(cameras),
                'percentage': (count / len(all_colors)) * 100
            })
        
        # Sort by frequency and camera diversity
        dominant_colors.sort(key=lambda x: (x['camera_count'], x['count']), reverse=True)
        
        return dominant_colors

    def compare_global_id_colors(self, id1_colors, id2_colors):
        """Compare clothing colors between two Global IDs"""
        if not id1_colors or not id2_colors:
            return 0.0
        
        # Get dominant colors for each ID
        id1_dominant = id1_colors[:2]  # Top 2 colors
        id2_dominant = id2_colors[:2]  # Top 2 colors
        
        max_similarity = 0.0
        
        # Compare each color from ID1 with colors from ID2
        for color1 in id1_dominant:
            for color2 in id2_dominant:
                similarity = self.calculate_color_similarity(color1['hex'], color2['hex'])
                
                # Weight by frequency and camera diversity
                weight1 = color1['camera_count'] / 6.0  # Normalize by max cameras
                weight2 = color2['camera_count'] / 6.0
                weighted_similarity = similarity * weight1 * weight2
                
                max_similarity = max(max_similarity, weighted_similarity)
        
        return max_similarity

    def analyze_all_global_ids(self):
        """Analyze clothing colors for all Global IDs in gallery"""
        print("="*60)
        print("      CLOTHING COLOR ANALYSIS FOR ALL GLOBAL IDS")
        print("="*60)
        
        if not os.path.exists(self.gallery_dir):
            print(f"Gallery directory not found: {self.gallery_dir}")
            return
        
        global_id_dirs = [d for d in os.listdir(self.gallery_dir) if d.startswith('id_')]
        
        if not global_id_dirs:
            print("No Global ID directories found in gallery")
            return
        
        print(f"Found {len(global_id_dirs)} Global IDs to analyze")
        
        # Analyze each Global ID
        for global_id_dir in sorted(global_id_dirs, key=lambda x: int(x.split('_')[1])):
            global_id = int(global_id_dir.split('_')[1])
            
            # Analyze colors for this Global ID
            global_id_colors = self.analyze_global_id_colors(global_id)
            
            if global_id_colors:
                # Find dominant colors
                dominant_colors = self.find_dominant_colors_for_global_id(global_id_colors)
                self.dominant_colors[global_id] = dominant_colors
                
                print(f"\n  Global ID {global_id} - Dominant Colors:")
                for i, color_info in enumerate(dominant_colors[:3]):  # Show top 3
                    print(f"    #{i+1}: {color_info['hex']} ({color_info['percentage']:.1f}% across {color_info['camera_count']} cameras)")
            else:
                print(f"\n  Global ID {global_id}: No valid crops found")
        
        return self.dominant_colors

    def find_color_similar_ids(self, target_global_id, similarity_threshold=0.7):
        """Find Global IDs with similar clothing colors to target ID"""
        if target_global_id not in self.dominant_colors:
            print(f"No color data for Global ID {target_global_id}")
            return []
        
        target_colors = self.dominant_colors[target_global_id]
        similar_ids = []
        
        print(f"\n[COLOR-MATCHING] Finding IDs similar to Global ID {target_global_id}")
        print(f"Target colors: {[c['hex'] for c in target_colors[:2]]}")
        
        for global_id, colors in self.dominant_colors.items():
            if global_id == target_global_id:
                continue
            
            similarity = self.compare_global_id_colors(target_colors, colors)
            
            if similarity > similarity_threshold:
                similar_ids.append({
                    'global_id': global_id,
                    'similarity': similarity,
                    'colors': [c['hex'] for c in colors[:2]]
                })
                print(f"  Similar ID {global_id}: {similarity:.3f} similarity, colors: {[c['hex'] for c in colors[:2]]}")
        
        # Sort by similarity
        similar_ids.sort(key=lambda x: x['similarity'], reverse=True)
        
        return similar_ids

    def generate_color_similarity_matrix(self):
        """Generate similarity matrix between all Global IDs based on clothing colors"""
        global_ids = list(self.dominant_colors.keys())
        similarity_matrix = {}
        
        print(f"\n[COLOR-MATRIX] Generating similarity matrix for {len(global_ids)} Global IDs")
        
        for i, id1 in enumerate(global_ids):
            similarity_matrix[id1] = {}
            for j, id2 in enumerate(global_ids):
                if i == j:
                    similarity_matrix[id1][id2] = 1.0
                elif id2 in similarity_matrix and id1 in similarity_matrix[id2]:
                    # Use already calculated similarity (symmetric)
                    similarity_matrix[id1][id2] = similarity_matrix[id2][id1]
                else:
                    # Calculate new similarity
                    colors1 = self.dominant_colors[id1]
                    colors2 = self.dominant_colors[id2]
                    similarity = self.compare_global_id_colors(colors1, colors2)
                    similarity_matrix[id1][id2] = similarity
        
        return similarity_matrix

    def find_potential_duplicate_ids(self, color_similarity_threshold=0.8):
        """Find Global IDs that might be the same person based on clothing colors"""
        similarity_matrix = self.generate_color_similarity_matrix()
        potential_duplicates = []
        
        print(f"\n[DUPLICATE-DETECTION] Finding potential duplicates (threshold: {color_similarity_threshold})")
        
        for id1, similarities in similarity_matrix.items():
            for id2, similarity in similarities.items():
                if id1 < id2 and similarity > color_similarity_threshold:  # Avoid duplicate pairs
                    potential_duplicates.append({
                        'id1': id1,
                        'id2': id2,
                        'color_similarity': similarity,
                        'id1_colors': [c['hex'] for c in self.dominant_colors[id1][:2]],
                        'id2_colors': [c['hex'] for c in self.dominant_colors[id2][:2]]
                    })
        
        # Sort by similarity
        potential_duplicates.sort(key=lambda x: x['color_similarity'], reverse=True)
        
        print(f"Found {len(potential_duplicates)} potential duplicate pairs:")
        for dup in potential_duplicates:
            print(f"  Global ID {dup['id1']} vs {dup['id2']}: {dup['color_similarity']:.3f} similarity")
            print(f"    ID {dup['id1']} colors: {dup['id1_colors']}")
            print(f"    ID {dup['id2']} colors: {dup['id2_colors']}")
        
        return potential_duplicates

    def save_color_analysis_results(self, output_file="color_analysis_results.json"):
        """Save color analysis results to JSON file"""
        results = {
            'analysis_timestamp': str(datetime.now()),
            'total_global_ids': len(self.dominant_colors),
            'color_profiles': {}
        }
        
        for global_id, colors in self.dominant_colors.items():
            results['color_profiles'][str(global_id)] = {
                'dominant_colors': colors,
                'primary_hex': colors[0]['hex'] if colors else None,
                'color_diversity': len(colors)
            }
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"[SAVE] Color analysis results saved to {output_file}")

    def create_color_visualization(self, global_id, output_dir="color_analysis_output"):
        """Create visual representation of colors for a Global ID"""
        if global_id not in self.dominant_colors:
            print(f"No color data for Global ID {global_id}")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        colors = self.dominant_colors[global_id]
        
        if not colors:
            print(f"No color data available for Global ID {global_id}")
            return
        
        # Create color palette image
        palette_height = 100
        palette_width = 500
        palette = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)
        
        x_start = 0
        for color_info in colors[:5]:  # Show top 5 colors
            # Convert hex to BGR for OpenCV
            hex_color = color_info['hex']
            rgb = self.hex_to_rgb(hex_color)
            color_bgr = [rgb[2], rgb[1], rgb[0]]  # RGB to BGR
            
            width = int(palette_width * (color_info['percentage'] / 100))
            if width > 0:
                palette[:, x_start:x_start+width] = color_bgr
                x_start += width
        
        # Add text labels
        y_pos = 20
        for i, color_info in enumerate(colors[:3]):
            text = f"{color_info['hex']} ({color_info['percentage']:.1f}%)"
            cv2.putText(palette, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
        
        output_path = os.path.join(output_dir, f"global_id_{global_id}_colors.jpg")
        cv2.imwrite(output_path, palette)
        print(f"[VISUALIZATION] Color palette saved: {output_path}")

def main():
    """Main function to test color analysis on existing gallery"""
    print("="*60)
    print("     CLOTHING COLOR ANALYSIS TEST")
    print("="*60)
    
    # Initialize analyzer
    analyzer = ClothingColorAnalyzer(gallery_dir="gallery")  # Update path if needed
    
    # Analyze all Global IDs
    dominant_colors = analyzer.analyze_all_global_ids()
    
    if not dominant_colors:
        print("No color data extracted. Check gallery path and image files.")
        return
    
    print(f"\n[SUMMARY] Analyzed {len(dominant_colors)} Global IDs")
    
    # Find potential duplicates based on color similarity
    duplicates = analyzer.find_potential_duplicate_ids(color_similarity_threshold=0.75)
    
    # Test specific comparisons (adjust IDs based on your data)
    print(f"\n[SPECIFIC-TEST] Testing Global ID comparisons")
    
    # Test your known split identity case (IDs 1 and 2)
    if 1 in dominant_colors and 2 in dominant_colors:
        similarity_1_2 = analyzer.compare_global_id_colors(
            dominant_colors[1], 
            dominant_colors[2]
        )
        print(f"Color similarity between Global ID 1 and 2: {similarity_1_2:.3f}")
        
        if similarity_1_2 > 0.7:
            print("  -> HIGH color similarity detected! Likely same person.")
        else:
            print("  -> LOW color similarity. May be different people or different clothes.")
    
    # Create visualizations for first few IDs
    for global_id in list(dominant_colors.keys())[:5]:  # First 5 IDs
        analyzer.create_color_visualization(global_id)
    
    # Save results
    analyzer.save_color_analysis_results()
    
    print(f"\n[COMPLETE] Color analysis complete. Check 'color_analysis_output' folder for visualizations.")

if __name__ == "__main__":
    main()