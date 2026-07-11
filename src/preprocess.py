import cv2
import numpy as np

def enhance_microscopy_image(image_path):
    """
    Applies custom OpenCV preprocessing to normalize illumination 
    and denoise medical microscopy images.
    """
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    # 1. Denoising using Gaussian Blur
    denoised = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 2. Contrast Enhancement using CLAHE (Ideal for uneven background illumination)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    return enhanced

if __name__ == "__main__":
    print("Preprocessing pipeline initialized successfully.")
