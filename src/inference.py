import torch
import cv2
import numpy as np
from src.model import UNet
from src.preprocess import enhance_microscopy_image
from skimage.measure import label, regionprops

def analyze_cells(image_path, model_path):
    """
    Runs the complete computer vision pipeline: reads an image,
    applies OpenCV preprocessing, runs PyTorch U-Net inference,
    and extracts cell metrics.
    """
    # 1. Preprocess using our custom OpenCV tool
    processed_img = enhance_microscopy_image(image_path)
    
    # Prepare tensor for PyTorch (Normalize to 0-1)
    input_tensor = torch.from_numpy(processed_img).float().unsqueeze(0).unsqueeze(0) / 255.0
    
    # 2. Load trained PyTorch Model
    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    # 3. Predict Segmentation Mask
    with torch.no_grad():
        prediction = torch.sigmoid(model(input_tensor))
        mask = (prediction.squeeze().numpy() > 0.5).astype(np.uint8) * 255

    # 4. Post-processing & Quantitative Feature Extraction
    labeled_mask = label(mask)
    regions = regionprops(labeled_mask)
    
    print(f"--- Pipeline Analysis Report ---")
    print(f"Total Cells Detected: {len(regions)}")
    
    for idx, prop in enumerate(regions[:5]): # Print first 5 for sample verification
        print(f"Cell {idx+1}: Area={prop.area}px, Eccentricity={prop.eccentricity:.2f}")
        
    return mask, regions

if __name__ == "__main__":
    print("Inference and feature extraction pipeline built successfully.")
