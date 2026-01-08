import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
INPUT_DIR = os.path.join(DATA_DIR, 'input')
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
PRETRAINED_WEIGHTS_DIR = os.path.join(PROJECT_ROOT, 'pretrained_weights')

# Create directories if they don't exist
for directory in [INPUT_DIR, OUTPUT_DIR, PRETRAINED_WEIGHTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Face alignment settings
FACE_ALIGNMENT = {
    'output_size': 1024,
    'face_detector': 'dlib',  # or 'opencv'
}

# StyleGAN2 settings
STYLEGAN2 = {
    'z_dim': 512,
    'w_dim': 512,
    'img_resolution': 1024,
    'img_channels': 3,
}

# Device
DEVICE = 'cuda'  # or 'cpu'

# Paths for pretrained models
PRETRAINED_MODELS = {
    'dlib_landmarks': os.path.join(PRETRAINED_WEIGHTS_DIR, 'shape_predictor_68_face_landmarks.dat'),
    'stylegan2_ffhq': os.path.join(PRETRAINED_WEIGHTS_DIR, 'stylegan2-ffhq-1024x1024.pkl'),
    'psp_encoder': os.path.join(PRETRAINED_WEIGHTS_DIR, 'psp_encoder.pt'),
}