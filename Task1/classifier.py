"""
Automatic Sketch/Photo Detection
Uses image processing techniques to classify if an input is a sketch or real photo
"""

import cv2
import numpy as np
from PIL import Image


class SketchPhotoClassifier:
    """
    Classifier to detect whether an image is a sketch or a real photo.
    Sketches typically have: white/light backgrounds, black line art, low color count.
    Photos have: varied colors, texture, gradients, natural lighting.
    """
    
    @staticmethod
    def analyze_image(image):
        """Analyze image features to determine if it's a sketch or photo."""
        # Convert to numpy array if needed
        if isinstance(image, str):
            img = cv2.imread(image)
        elif isinstance(image, Image.Image):
            img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            img = image.copy() if isinstance(image, np.ndarray) else image
        
        if img is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # 1. Background color analysis - sketches have white/very light backgrounds
        # Check corners and edges for background
        corner_size = min(h, w) // 8
        corners = [
            gray[:corner_size, :corner_size],  # top-left
            gray[:corner_size, -corner_size:],  # top-right
            gray[-corner_size:, :corner_size],  # bottom-left
            gray[-corner_size:, -corner_size:]  # bottom-right
        ]
        corner_means = [c.mean() for c in corners]
        avg_corner_brightness = np.mean(corner_means)
        
        # 2. Check how much of image is near-white (background) vs dark (lines)
        white_pixels = np.sum(gray > 230) / gray.size
        black_pixels = np.sum(gray < 50) / gray.size
        mid_pixels = np.sum((gray > 80) & (gray < 180)) / gray.size
        
        # 3. Color saturation
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].mean() / 255.0
        
        # 4. Color channels variance - sketches are often grayscale or near-grayscale
        b, g, r = cv2.split(img)
        channel_diff = np.mean([np.abs(r.astype(float) - g).mean(), 
                                np.abs(g.astype(float) - b).mean(),
                                np.abs(r.astype(float) - b).mean()])
        
        # 5. Bimodal histogram check - sketches have peaks at white and black
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist = hist / hist.sum()
        
        # Check for bimodal distribution (peaks at ends)
        low_quarter = hist[:64].sum()
        high_quarter = hist[192:].sum()
        middle_half = hist[64:192].sum()
        bimodal_score = (low_quarter + high_quarter) / (middle_half + 0.01)
        
        # 6. Line detection - sketches have clear lines
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size
        
        # 7. Texture complexity using Laplacian
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        return {
            'corner_brightness': avg_corner_brightness,
            'white_ratio': white_pixels,
            'black_ratio': black_pixels,
            'mid_ratio': mid_pixels,
            'saturation': saturation,
            'channel_diff': channel_diff,
            'bimodal_score': bimodal_score,
            'edge_ratio': edge_ratio,
            'laplacian_var': laplacian_var
        }
    
    @staticmethod
    def is_sketch(image):
        """Determine if the image is a sketch or a real photo."""
        analysis = SketchPhotoClassifier.analyze_image(image)
        
        if analysis is None:
            return False
        
        sketch_score = 0.0
        
        # Bright corners/background = likely sketch
        if analysis['corner_brightness'] > 220:
            sketch_score += 0.25
        elif analysis['corner_brightness'] > 200:
            sketch_score += 0.15
        
        # High white ratio = sketch (white paper)
        if analysis['white_ratio'] > 0.5:
            sketch_score += 0.25
        elif analysis['white_ratio'] > 0.3:
            sketch_score += 0.15
        
        # Some black (lines) but not too much
        if 0.01 < analysis['black_ratio'] < 0.3:
            sketch_score += 0.1
        
        # Low mid-tones = sketch (mostly black and white)
        if analysis['mid_ratio'] < 0.3:
            sketch_score += 0.15
        
        # Very low saturation = grayscale sketch
        if analysis['saturation'] < 0.05:
            sketch_score += 0.2
        elif analysis['saturation'] < 0.1:
            sketch_score += 0.1
        
        # Low channel difference = grayscale
        if analysis['channel_diff'] < 5:
            sketch_score += 0.15
        
        # Bimodal distribution = sketch
        if analysis['bimodal_score'] > 2:
            sketch_score += 0.15
        
        # Photos typically have high laplacian variance (texture)
        if analysis['laplacian_var'] < 300:
            sketch_score += 0.1
        elif analysis['laplacian_var'] > 1500:
            sketch_score -= 0.2
        
        return sketch_score >= 0.45
    
    @staticmethod
    def get_image_type(image):
        """Get the image type as a string."""
        return 'sketch' if SketchPhotoClassifier.is_sketch(image) else 'photo'
    
    @staticmethod
    def get_confidence(image):
        """Get confidence score for the classification."""
        analysis = SketchPhotoClassifier.analyze_image(image)
        
        if analysis is None:
            return 'unknown', 0.0
        
        sketch_score = 0.0
        
        if analysis['corner_brightness'] > 220:
            sketch_score += 0.25
        elif analysis['corner_brightness'] > 200:
            sketch_score += 0.15
        
        if analysis['white_ratio'] > 0.5:
            sketch_score += 0.25
        elif analysis['white_ratio'] > 0.3:
            sketch_score += 0.15
        
        if 0.01 < analysis['black_ratio'] < 0.3:
            sketch_score += 0.1
        
        if analysis['mid_ratio'] < 0.3:
            sketch_score += 0.15
        
        if analysis['saturation'] < 0.05:
            sketch_score += 0.2
        elif analysis['saturation'] < 0.1:
            sketch_score += 0.1
        
        if analysis['channel_diff'] < 5:
            sketch_score += 0.15
        
        if analysis['bimodal_score'] > 2:
            sketch_score += 0.15
        
        if analysis['laplacian_var'] < 300:
            sketch_score += 0.1
        elif analysis['laplacian_var'] > 1500:
            sketch_score -= 0.2
        
        # Normalize to confidence
        confidence = min(0.99, 0.5 + abs(sketch_score - 0.45) * 1.5)
        
        if sketch_score >= 0.45:
            return 'sketch', confidence
        else:
            return 'photo', confidence
