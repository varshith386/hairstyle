import os
import sys
from utils.face_alignment import FaceAligner
from utils.image_processing import ImageProcessor
from config import INPUT_DIR, OUTPUT_DIR

def test_face_alignment():
    """Test face alignment on sample images"""
    
    print("\n" + "="*60)
    print("PHASE 1 & 2: Face Alignment Test")
    print("="*60 + "\n")
    
    # Initialize aligner
    try:
        aligner = FaceAligner()
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return False
    
    # Look for test images
    test_images = [f for f in os.listdir(INPUT_DIR) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not test_images:
        print(f"❌ No images found in {INPUT_DIR}")
        print("Please add test images to data/input/")
        return False
    
    print(f"Found {len(test_images)} test image(s)\n")
    
    # Process each image
    for img_name in test_images[:2]:  # Test first 2 images
        img_path = os.path.join(INPUT_DIR, img_name)
        
        try:
            # Align face
            aligned_face = aligner.align_face(img_path, output_size=1024)
            
            # Save result
            output_path = os.path.join(OUTPUT_DIR, f"aligned_{img_name}")
            ImageProcessor.save_image(aligned_face, output_path)
            
            print(f"✓ Successfully aligned and saved\n")
            
        except Exception as e:
            print(f"❌ Error processing {img_name}: {e}\n")
            return False
    
    print("="*60)
    print("✓ Phase 1 & 2 test completed successfully!")
    print("="*60 + "\n")
    
    return True

if __name__ == "__main__":
    success = test_face_alignment()
    sys.exit(0 if success else 1)