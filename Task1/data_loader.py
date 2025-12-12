"""
Data Loading and Preprocessing for CycleGAN
Person Face Sketches Dataset
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
import random


class FaceSketchDataset(Dataset):
    """
    Unpaired image-to-image translation dataset
    Domain A: Photos (real face images)
    Domain B: Sketches
    """
    
    def __init__(self, photo_dir, sketch_dir, img_size=256, mode='train'):
        self.mode = mode
        
        # Load image paths
        self.photos = sorted(
            list(Path(photo_dir).glob('*.jpg')) + 
            list(Path(photo_dir).glob('*.png')) +
            list(Path(photo_dir).glob('*.jpeg'))
        )
        self.sketches = sorted(
            list(Path(sketch_dir).glob('*.jpg')) + 
            list(Path(sketch_dir).glob('*.png')) +
            list(Path(sketch_dir).glob('*.jpeg'))
        )
        
        # Transforms for training
        if mode == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size + 30, img_size + 30)),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

    def __len__(self):
        return max(len(self.photos), len(self.sketches))

    def __getitem__(self, idx):
        # Get photo and sketch (unpaired, so we sample randomly for sketches)
        photo_path = self.photos[idx % len(self.photos)]
        
        if self.mode == 'train':
            sketch_idx = random.randint(0, len(self.sketches) - 1)
        else:
            sketch_idx = idx % len(self.sketches)
        sketch_path = self.sketches[sketch_idx]
        
        # Load and transform images
        photo = Image.open(photo_path).convert('RGB')
        sketch = Image.open(sketch_path).convert('RGB')
        
        photo = self.transform(photo)
        sketch = self.transform(sketch)
        
        return {'photo': photo, 'sketch': sketch}


class PairedDataset(Dataset):
    """Paired dataset for validation/testing"""
    
    def __init__(self, photo_dir, sketch_dir, img_size=256):
        self.photos = sorted(
            list(Path(photo_dir).glob('*.jpg')) + 
            list(Path(photo_dir).glob('*.png')) +
            list(Path(photo_dir).glob('*.jpeg'))
        )
        self.sketches = sorted(
            list(Path(sketch_dir).glob('*.jpg')) + 
            list(Path(sketch_dir).glob('*.png')) +
            list(Path(sketch_dir).glob('*.jpeg'))
        )
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return min(len(self.photos), len(self.sketches))

    def __getitem__(self, idx):
        photo = Image.open(self.photos[idx]).convert('RGB')
        sketch = Image.open(self.sketches[idx]).convert('RGB')
        
        photo = self.transform(photo)
        sketch = self.transform(sketch)
        
        return {'photo': photo, 'sketch': sketch}


def get_dataloaders(data_dir='Data', batch_size=1, img_size=256, num_workers=0):
    """
    Create train, validation, and test dataloaders
    
    Args:
        data_dir: Path to data directory with train/val/test subdirs
        batch_size: Batch size (default 1 as per CycleGAN paper)
        img_size: Image size to resize to
        num_workers: Number of data loading workers
    
    Returns:
        train_loader, val_loader, test_loader
    """
    
    train_dataset = FaceSketchDataset(
        f'{data_dir}/train/photos',
        f'{data_dir}/train/sketches',
        img_size=img_size,
        mode='train'
    )
    
    val_dataset = PairedDataset(
        f'{data_dir}/val/photos',
        f'{data_dir}/val/sketches',
        img_size=img_size
    )
    
    test_dataset = PairedDataset(
        f'{data_dir}/test/photos',
        f'{data_dir}/test/sketches',
        img_size=img_size
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader


def denormalize(tensor):
    """Convert from [-1, 1] to [0, 1]"""
    return (tensor + 1) / 2
