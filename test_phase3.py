"""
Phase 3: StyleGAN2 Generation Test
Generates realistic AI faces using NVIDIA's pre-trained weights
"""

import os
import sys
import torch
from models.stylegan2_loader import load_stylegan2, generate_faces, generate_face_with_seed

def test_stylegan2():
    """Test StyleGAN2 model"""
    
    print("\n" + "="*70)
    print(" PHASE 3: StyleGAN2 Generation Test")
    print("="*70 + "\n")
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    if device == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name}")
        print(f"VRAM: {total_memory:.1f} GB")
    print()
    
    # Load model
    try:
        # Use 256x256 for GTX 1650 Ti (fast and fits in 4GB VRAM)
        generator, resolution = load_stylegan2(
            resolution='256',
            device=device
        )
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Make sure you have internet connection for downloading weights")
        return False
    
    # Create output directory
    os.makedirs('data/output', exist_ok=True)
    
    # Test 1: Generate random faces
    try:
        print("\n" + "-"*70)
        print("Test 1: Generate 3 random faces")
        print("-"*70)
        faces = generate_faces(generator, 
                              resolution=resolution,
                              num_faces=3, 
                              device=device)
        
        for i, face in enumerate(faces, 1):
            path = f'data/output/generated_random_{i}.jpg'
            face.save(path)
            print(f"✓ Saved: {path}")
    except Exception as e:
        print(f"❌ Error generating random faces: {e}")
        return False
    
    # Test 2: Generate reproducible faces with seeds
    try:
        print("\n" + "-"*70)
        print("Test 2: Generate reproducible faces (with seed)")
        print("-"*70)
        for seed in [42, 123, 999]:
            face = generate_face_with_seed(generator, 
                                          resolution=resolution,
                                          seed=seed, 
                                          device=device)
            path = f'data/output/generated_seed_{seed}.jpg'
            face.save(path)
            print(f"✓ Seed {seed}: {path}")
    except Exception as e:
        print(f"❌ Error generating seeded faces: {e}")
        return False
    
    # Test 3: Different truncation values
    try:
        print("\n" + "-"*70)
        print("Test 3: Different truncation values (diversity vs realism)")
        print("-"*70)
        for trunc in [0.5, 0.7, 1.0]:
            face = generate_face_with_seed(generator, 
                                          resolution=resolution,
                                          seed=42, 
                                          truncation=trunc,
                                          device=device)
            path = f'data/output/generated_truncation_{trunc}.jpg'
            face.save(path)
            print(f"✓ Truncation {trunc}: {path}")
            if trunc == 0.5:
                print(f"  (More realistic, less diverse)")
            elif trunc == 0.7:
                print(f"  (Balanced - recommended)")
            elif trunc == 1.0:
                print(f"  (More diverse, slightly less realistic)")
    except Exception as e:
        print(f"❌ Error with truncation test: {e}")
        return False
    
    print("\n" + "="*70)
    print(" ✓ Phase 3 test completed successfully!")
    print("="*70)
    print(f"\nGenerated images saved to: data/output/")
    print("\nNext step: Phase 4 - Face Encoder (map faces to latent vectors)")
    print()
    
    return True

if __name__ == "__main__":
    success = test_stylegan2()
    sys.exit(0 if success else 1)