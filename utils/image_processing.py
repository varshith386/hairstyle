import cv2
import numpy as np
from PIL import Image
import os

class ImageProcessor:
    @staticmethod
    def load_image(image_path):
        """
        Load image from file
        
        Args:
            image_path: Path to image
            
        Returns:
            PIL Image
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        return image
    
    @staticmethod
    def save_image(image, output_path):
        """
        Save image to file
        
        Args:
            image: PIL Image or numpy array
            output_path: Where to save
        """
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', 
                    exist_ok=True)
        
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8))
        
        image.save(output_path)
        print(f"✓ Image saved to: {output_path}")
    
    @staticmethod
    def resize_image(image, size):
        """Resize image"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        return image.resize((size, size), Image.Resampling.LANCZOS)
    
    @staticmethod
    def to_numpy(image):
        """Convert PIL Image to numpy array"""
        return np.array(image)
    
    @staticmethod
    def to_pil(array):
        """Convert numpy array to PIL Image"""
        if array.dtype != np.uint8:
            array = (array * 255).astype(np.uint8)
        return Image.fromarray(array)
    
    @staticmethod
    def normalize(image):
        """
        Normalize image to [0, 1] range
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            numpy array in [0, 1]
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        return image.astype(np.float32) / 255.0
    
    @staticmethod
    def denormalize(image):
        """
        Denormalize image from [0, 1] to [0, 255]
        
        Args:
            image: numpy array in [0, 1]
            
        Returns:
            PIL Image
        """
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(image)