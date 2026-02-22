#!/opt/dogdetector/pyenv/bin/python3
"""
Motion Detector - Compares images to detect movement
Uses frame differencing and threshold-based detection
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import argparse
import os
from datetime import datetime


class MotionDetector:
    """
    A motion detector that compares consecutive frames to identify moving objects.
    """
    
    def __init__(self, threshold: int = 30, min_area: int = 100, sensitivity: float = 0.1):
        """
        Initialize the motion detector.
        
        Args:
            threshold: Pixel difference threshold (0-255)
            min_area: Minimum area of motion to detect (in pixels)
            sensitivity: Motion sensitivity multiplier (0-1)
        """
        self.threshold = threshold
        self.min_area = min_area
        self.sensitivity = sensitivity
        self.previous_frame = None
        self.is_initialized = False
        
    def initialize(self, frame: np.ndarray) -> None:
        """
        Initialize the detector with a reference frame.
        
        Args:
            frame: The initial reference frame (grayscale)
        """
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.previous_frame = frame.copy()
        self.is_initialized = True
        
    def detect_motion(self, current_frame: np.ndarray) -> Dict:
        """
        Detect motion by comparing current frame with previous frame.
        
        Args:
            current_frame: Current frame to analyze
            
        Returns:
            Dictionary containing motion detection results
        """
        if not self.is_initialized:
            self.initialize(current_frame)
            return {
                'motion': False,
                'confidence': 0.0,
                'regions': [],
                'total_motion_pixels': 0,
                'frame_width': current_frame.shape[1],
                'frame_height': current_frame.shape[0]
            }
        
        # Convert to grayscale if needed
        if len(current_frame.shape) == 3:
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            current_gray = current_frame.copy()
            
        # Calculate frame difference
        frame_diff = cv2.absdiff(self.previous_frame, current_gray)
        
        # Apply threshold to create motion mask
        _, motion_mask = cv2.threshold(frame_diff, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours (connected regions)
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by minimum area
        significant_regions = []
        total_motion_pixels = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.min_area:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate center point
                center_x = x + w // 2
                center_y = y + h // 2
                
                region = {
                    'area': int(area),
                    'bounding_box': {
                        'x': x,
                        'y': y,
                        'width': w,
                        'height': h
                    },
                    'center': {
                        'x': center_x,
                        'y': center_y
                    },
                    'contour': contour
                }
                
                significant_regions.append(region)
                total_motion_pixels += area
        
        # Calculate motion confidence
        total_pixels = current_gray.shape[0] * current_gray.shape[1]
        confidence = min(1.0, (total_motion_pixels / total_pixels) / self.sensitivity)
        
        # Update previous frame
        self.previous_frame = current_gray.copy()
        
        return {
            'motion': len(significant_regions) > 0,
            'confidence': confidence,
            'regions': significant_regions,
            'total_motion_pixels': int(total_motion_pixels),
            'frame_width': current_gray.shape[1],
            'frame_height': current_gray.shape[0],
            'motion_mask': motion_mask
        }
    
    def reset(self) -> None:
        """Reset the detector (clear previous frame)."""
        self.previous_frame = None
        self.is_initialized = False
        
    def update_parameters(self, threshold: Optional[int] = None, 
                         min_area: Optional[int] = None, 
                         sensitivity: Optional[float] = None) -> None:
        """
        Update detection parameters.
        
        Args:
            threshold: New threshold value
            min_area: New minimum area value
            sensitivity: New sensitivity value
        """
        if threshold is not None:
            self.threshold = threshold
        if min_area is not None:
            self.min_area = min_area
        if sensitivity is not None:
            self.sensitivity = sensitivity


def compare_images(image1_path: str, image2_path: str, 
                  threshold: int = 30, min_area: int = 100, 
                  sensitivity: float = 0.1) -> Dict:
    """
    Compare two images and detect motion.
    
    Args:
        image1_path: Path to first image
        image2_path: Path to second image
        threshold: Pixel difference threshold
        min_area: Minimum area of motion to detect
        sensitivity: Motion sensitivity
        
    Returns:
        Motion detection result
    """
    # Load images
    frame1 = cv2.imread(image1_path)
    frame2 = cv2.imread(image2_path)
    
    if frame1 is None or frame2 is None:
        raise ValueError("Could not load one or both images")
    
    # Initialize detector
    detector = MotionDetector(threshold, min_area, sensitivity)
    detector.initialize(frame1)
    
    # Detect motion
    return detector.detect_motion(frame2)


def process_image_sequence(image_paths: List[str], 
                          threshold: int = 30, min_area: int = 100, 
                          sensitivity: float = 0.1) -> List[Dict]:
    """
    Process a sequence of images for motion detection.
    
    Args:
        image_paths: List of image file paths
        threshold: Pixel difference threshold
        min_area: Minimum area of motion to detect
        sensitivity: Motion sensitivity
        
    Returns:
        List of motion detection results
    """
    if not image_paths:
        return []
    
    detector = MotionDetector(threshold, min_area, sensitivity)
    results = []
    
    # Load and process first image
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        raise ValueError(f"Could not load image: {image_paths[0]}")
    
    detector.initialize(first_frame)
    
    # Process remaining images
    for i, image_path in enumerate(image_paths[1:], 1):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Warning: Could not load image {image_path}")
            continue
            
        result = detector.detect_motion(frame)
        result['frame_index'] = i
        result['timestamp'] = datetime.now().isoformat()
        result['image_path'] = image_path
        results.append(result)
    
    return results


def visualize_motion(frame: np.ndarray, result: Dict, 
                    show_regions: bool = True, 
                    show_mask: bool = False) -> np.ndarray:
    """
    Visualize motion detection results on the frame.
    
    Args:
        frame: Input frame
        result: Motion detection result
        show_regions: Whether to draw bounding boxes around motion regions
        show_mask: Whether to overlay motion mask
        
    Returns:
        Frame with motion visualization
    """
    output_frame = frame.copy()
    
    if show_mask and 'motion_mask' in result:
        # Create colored motion mask
        mask_colored = cv2.cvtColor(result['motion_mask'], cv2.COLOR_GRAY2BGR)
        mask_colored[result['motion_mask'] > 0] = [0, 0, 255]  # Red for motion
        output_frame = cv2.addWeighted(output_frame, 0.7, mask_colored, 0.3, 0)
    
    if show_regions:
        for region in result['regions']:
            bbox = region['bounding_box']
            center = region['center']
            
            # Draw bounding box
            cv2.rectangle(output_frame, 
                         (bbox['x'], bbox['y']), 
                         (bbox['x'] + bbox['width'], bbox['y'] + bbox['height']), 
                         (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(output_frame, (center['x'], center['y']), 3, (255, 0, 0), -1)
            
            # Add area label
            cv2.putText(output_frame, f"{region['area']}", 
                       (bbox['x'], bbox['y'] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Add motion status
    status = "MOTION DETECTED" if result['motion'] else "NO MOTION"
    color = (0, 255, 0) if result['motion'] else (0, 0, 255)
    cv2.putText(output_frame, status, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Add confidence
    confidence_text = f"Confidence: {result['confidence']:.2f}"
    cv2.putText(output_frame, confidence_text, (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return output_frame


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description='Motion Detection Tool')
    parser.add_argument('--image1', required=True, help='Path to first image')
    parser.add_argument('--image2', required=True, help='Path to second image')
    parser.add_argument('--threshold', type=int, default=30, help='Pixel difference threshold')
    parser.add_argument('--min-area', type=int, default=100, help='Minimum motion area')
    parser.add_argument('--sensitivity', type=float, default=0.1, help='Motion sensitivity')
    parser.add_argument('--output', help='Output image path for visualization')
    parser.add_argument('--show-mask', action='store_true', help='Show motion mask overlay')
    
    args = parser.parse_args()
    
    try:
        # Compare images
        result = compare_images(args.image1, args.image2, 
                              args.threshold, args.min_area, args.sensitivity)
        
        # Print results
        print("Motion Detection Results:")
        print(f"Motion detected: {result['motion']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Total motion pixels: {result['total_motion_pixels']}")
        print(f"Number of regions: {len(result['regions'])}")
        
        if result['regions']:
            print("\nMotion Regions:")
            for i, region in enumerate(result['regions']):
                print(f"  Region {i+1}:")
                print(f"    Area: {region['area']} pixels")
                print(f"    Center: ({region['center']['x']}, {region['center']['y']})")
                print(f"    Bounding box: {region['bounding_box']}")
        
        # Create visualization if output is specified
        if args.output:
            frame2 = cv2.imread(args.image2)
            if frame2 is not None:
                output_frame = visualize_motion(frame2, result, show_mask=args.show_mask)
                cv2.imwrite(args.output, output_frame)
                print(f"\nVisualization saved to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
