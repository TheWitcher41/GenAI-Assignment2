"""
Model Testing and Evaluation Script
Test CycleGAN on photo and sketch inputs
"""

import torch
import argparse
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np

from model import Generator
from data_loader import get_dataloaders, denormalize


def load_model(checkpoint_path, device):
    """Load trained CycleGAN generators"""
    G_A2B = Generator(3, 3).to(device)
    G_B2A = Generator(3, 3).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    G_A2B.load_state_dict(checkpoint['G_A2B'])
    G_B2A.load_state_dict(checkpoint['G_B2A'])
    
    G_A2B.eval()
    G_B2A.eval()
    
    return G_A2B, G_B2A


@torch.no_grad()
def convert_image(image_path, model, device, img_size=256):
    """Convert a single image"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    output = model(input_tensor)
    output = denormalize(output)
    
    return output.squeeze(0)


@torch.no_grad()
def test_on_dataset(G_A2B, G_B2A, test_loader, device, output_dir='test_results'):
    """Test models on test dataset"""
    Path(output_dir).mkdir(exist_ok=True)
    
    for i, batch in enumerate(test_loader):
        real_A = batch['photo'].to(device)
        real_B = batch['sketch'].to(device)
        
        # Generate fake images
        fake_B = G_A2B(real_A)  # Photo -> Sketch
        fake_A = G_B2A(real_B)  # Sketch -> Photo
        
        # Cycle reconstruction
        cycle_A = G_B2A(fake_B)
        cycle_B = G_A2B(fake_A)
        
        # Denormalize
        real_A = denormalize(real_A)
        real_B = denormalize(real_B)
        fake_A = denormalize(fake_A)
        fake_B = denormalize(fake_B)
        cycle_A = denormalize(cycle_A)
        cycle_B = denormalize(cycle_B)
        
        # Save results
        for j in range(real_A.size(0)):
            idx = i * test_loader.batch_size + j
            
            # Photo -> Sketch -> Photo
            save_image(real_A[j], f'{output_dir}/{idx:04d}_real_photo.png')
            save_image(fake_B[j], f'{output_dir}/{idx:04d}_photo2sketch.png')
            save_image(cycle_A[j], f'{output_dir}/{idx:04d}_photo_cycle.png')
            
            # Sketch -> Photo -> Sketch
            save_image(real_B[j], f'{output_dir}/{idx:04d}_real_sketch.png')
            save_image(fake_A[j], f'{output_dir}/{idx:04d}_sketch2photo.png')
            save_image(cycle_B[j], f'{output_dir}/{idx:04d}_sketch_cycle.png')
        
        if i >= 10:  # Save first 10 batches
            break
    
    print(f"Test results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Test CycleGAN')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/latest.pth',
                        help='Path to checkpoint')
    parser.add_argument('--data_dir', type=str, default='Data',
                        help='Path to data directory')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image to convert')
    parser.add_argument('--mode', type=str, choices=['photo2sketch', 'sketch2photo'],
                        default='photo2sketch', help='Conversion mode')
    parser.add_argument('--output', type=str, default='output.png',
                        help='Output path for single image')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load models
    print(f"Loading checkpoint: {args.checkpoint}")
    G_A2B, G_B2A = load_model(args.checkpoint, device)
    
    if args.image:
        # Convert single image
        model = G_A2B if args.mode == 'photo2sketch' else G_B2A
        output = convert_image(args.image, model, device)
        save_image(output, args.output)
        print(f"Output saved to {args.output}")
    else:
        # Test on dataset
        _, _, test_loader = get_dataloaders(args.data_dir, batch_size=1)
        test_on_dataset(G_A2B, G_B2A, test_loader, device)


if __name__ == '__main__':
    main()
