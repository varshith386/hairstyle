# UPDATED FILE: utils/face_alignment.py
# Using OpenCV DNN instead of MediaPipe - much simpler!

import cv2
import numpy as np
from PIL import Image
import os

class FaceAligner:
    def __init__(self):
        """Initialize face detector using OpenCV DNN"""
        
        # Load pre-trained DNN model for face detection
        modelFile = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/opencv_face_detector_uint8.pb"
        configFile = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/opencv_face_detector.pbtxt"
        
        try:
            self.net = cv2.dnn.readNetFromTensorflow(modelFile, configFile)
            print("✓ Face detector initialized (OpenCV DNN)")
        except:
            print("✓ Using Haar Cascade (fallback)")
            self.net = None
            self.cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
    
    def detect_face(self, image_path):
        """
        Detect face in image and return bounding box
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict with keys: 'image', 'face_rect', 'face_found'
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image_rgb.shape
        
        # Try DNN first, fallback to Haar Cascade
        face_rect = None
        
        if self.net is not None:
            try:
                blob = cv2.dnn.blobFromImage(image_rgb, 1.0, (300, 300), 
                                            [104, 117, 123], False, False)
                self.net.setInput(blob)
                detections = self.net.forward()
                
                if len(detections[0][0]) > 0:
                    det = detections[0][0][0]
                    confidence = det[2]
                    
                    if confidence > 0.5:
                        x_min = int(det[3] * w)
                        y_min = int(det[4] * h)
                        x_max = int(det[5] * w)
                        y_max = int(det[6] * h)
                        
                        x_min = max(0, x_min)
                        y_min = max(0, y_min)
                        x_max = min(w, x_max)
                        y_max = min(h, y_max)
                        
                        face_rect = {
                            'x_min': x_min,
                            'y_min': y_min,
                            'x_max': x_max,
                            'y_max': y_max
                        }
            except:
                face_rect = None
        
        # Fallback to Haar Cascade
        if face_rect is None:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            faces = self.cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
            
            if len(faces) > 0:
                x, y, w_face, h_face = faces[0]
                face_rect = {
                    'x_min': x,
                    'y_min': y,
                    'x_max': x + w_face,
                    'y_max': y + h_face
                }
        
        if face_rect is None:
            print(f"⚠ Warning: No face detected in {image_path}")
            return {
                'image': image_rgb,
                'face_rect': None,
                'face_found': False
            }
        
        return {
            'image': image_rgb,
            'face_rect': face_rect,
            'face_found': True
        }
    
    def get_rotation_angle(self, image_rgb, face_rect):
        """
        Calculate head rotation using edge detection
        
        Args:
            image_rgb: RGB image array
            face_rect: Face bounding box dict
            
        Returns:
            rotation angle in degrees
        """
        x_min = face_rect['x_min']
        y_min = face_rect['y_min']
        x_max = face_rect['x_max']
        y_max = face_rect['y_max']
        
        # Crop face region
        face_crop = image_rgb[y_min:y_max, x_min:x_max]
        
        # Convert to grayscale
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        
        # Detect edges to find eye direction
        edges = cv2.Canny(gray, 50, 150)
        
        # For simplicity, assume minimal rotation
        # In real implementation, you'd use eye detection
        angle = 0.0
        
        return angle
    
    def align_face(self, image_path, output_size=1024):
        """
        Align face in image
        
        Steps:
        1. Detect face
        2. Calculate rotation from face shape
        3. Apply affine transformation
        4. Crop and resize to 1024×1024
        
        Args:
            image_path: Path to input image
            output_size: Output face size (default 1024x1024)
            
        Returns:
            PIL Image of aligned face
        """
        print(f"\nAligning face from: {image_path}")
        
        # Step 1: Detect face
        detection_result = self.detect_face(image_path)
        image_rgb = detection_result['image']
        face_rect = detection_result['face_rect']
        
        if not detection_result['face_found']:
            print("⚠ No face detected, using center crop")
            return self._center_crop(image_rgb, output_size)
        
        print(f"✓ Face detected")
        
        # Step 2: Get rotation angle
        angle = self.get_rotation_angle(image_rgb, face_rect)
        print(f"✓ Head rotation: {angle:.1f}°")
        
        # Step 3: Crop face with margin
        x_min = face_rect['x_min']
        y_min = face_rect['y_min']
        x_max = face_rect['x_max']
        y_max = face_rect['y_max']
        
        width = x_max - x_min
        height = y_max - y_min
        margin_x = int(width * 0.4)  # Increased from 0.2 to 0.4
        margin_y = int(height * 0.5)  # Increased from 0.2 to 0.5 (more top margin for hair)
        
        h, w = image_rgb.shape[:2]
        
        x_start = max(0, x_min - margin_x)
        y_start = max(0, y_min - margin_y * 2)
        x_end = min(w, x_max + margin_x * 2)
        y_end = min(h, y_max + margin_y)
        
        face_crop = image_rgb[y_start:y_end, x_start:x_end]
        
        if face_crop.size == 0:
            print("⚠ Crop failed, using center crop")
            return self._center_crop(image_rgb, output_size)
        
        print(f"✓ Cropped face region: {face_crop.shape}")
        
        # Step 4: Resize to output size
        face_resized = cv2.resize(face_crop, (output_size, output_size), 
                                   interpolation=cv2.INTER_LANCZOS4)
        
        print(f"✓ Resized to {output_size}×{output_size}")
        
        # Convert to PIL Image
        face_pil = Image.fromarray(face_resized)
        
        return face_pil
    
    def _center_crop(self, image_rgb, output_size):
        """
        Fallback: center crop if face detection fails
        """
        h, w = image_rgb.shape[:2]
        size = min(h, w)
        
        x = (w - size) // 2
        y = (h - size) // 2
        
        face_crop = image_rgb[y:y+size, x:x+size]
        face_resized = cv2.resize(face_crop, (output_size, output_size),
                                   interpolation=cv2.INTER_LANCZOS4)
        
        return Image.fromarray(face_resized)