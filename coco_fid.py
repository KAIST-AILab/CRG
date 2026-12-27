import argparse
import numpy as np
import os
import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models

class ImageDataset(Dataset):
    """Custom dataset for loading images from a directory"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Supported image extensions
        self.extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        
        # Get all image files
        self.image_paths = []
        for ext in self.extensions:
            self.image_paths.extend(list(self.root_dir.glob(f'**/*{ext}')))
            self.image_paths.extend(list(self.root_dir.glob(f'**/*{ext.upper()}')))
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root_dir}")
            
        print(f"Found {len(self.image_paths)} images in {root_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image if loading fails
            dummy_img = Image.new('RGB', (299, 299), color='black')
            if self.transform:
                dummy_img = self.transform(dummy_img)
            return dummy_img

class InceptionV3FeatureExtractor(nn.Module):
    """InceptionV3 model for feature extraction"""
    
    def __init__(self, normalize_input=True):
        super().__init__()
        
        # Load pre-trained InceptionV3
        inception = models.inception_v3(pretrained=True, transform_input=False)
        inception.eval()
        
        # Remove the final classification layers
        self.normalize_input = normalize_input
        self.blocks = nn.ModuleList([
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        ])
        
        # Freeze parameters
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        if self.normalize_input:
            # Normalize from [0, 1] to [-1, 1]
            x = 2 * x - 1
        
        for block in self.blocks:
            x = block(x)
        
        # Flatten features
        x = x.view(x.size(0), -1)
        return x

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Calculate Fréchet Distance between two multivariate Gaussians
    
    Args:
        mu1, mu2: Mean vectors
        sigma1, sigma2: Covariance matrices
        eps: Small value for numerical stability
    
    Returns:
        Fréchet distance
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    
    # Calculate sqrt of product of covariance matrices
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    # Handle numerical errors
    if not np.isfinite(covmean).all():
        print("Warning: Non-finite values in covariance matrix square root")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # Handle complex numbers due to numerical errors
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m} too large")
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

def extract_features(dataloader, feature_extractor, device):
    """
    Extract features from images using InceptionV3
    
    Args:
        dataloader: PyTorch DataLoader
        feature_extractor: InceptionV3 feature extractor
        device: Computing device (cpu/cuda)
    
    Returns:
        Features as numpy array
    """
    features = []
    
    print(f"Extracting features from {len(dataloader.dataset)} images...")
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            batch = batch.to(device)
            batch_features = feature_extractor(batch)
            features.append(batch_features.cpu().numpy())
            
            if (i + 1) % 50 == 0:
                print(f"Processed {(i + 1) * dataloader.batch_size} images")
    
    return np.concatenate(features, axis=0)

def calculate_fid(path1, path2, batch_size=64, device=None, num_workers=4):
    """
    Calculate FID score between two image datasets
    
    Args:
        path1: Path to first image dataset
        path2: Path to second image dataset
        batch_size: Batch size for processing
        device: Computing device (None for auto-detect)
        num_workers: Number of workers for data loading
    
    Returns:
        FID score
    """
    
    # Setup device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
    ])
    
    # Create datasets
    dataset1 = ImageDataset(path1, transform=transform)
    dataset2 = ImageDataset(path2, transform=transform)
    
    # Create data loaders
    dataloader1 = DataLoader(dataset1, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers)
    dataloader2 = DataLoader(dataset2, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers)
    
    # Initialize feature extractor
    feature_extractor = InceptionV3FeatureExtractor().to(device)
    
    # Extract features
    print("Extracting features from dataset 1...")
    features1 = extract_features(dataloader1, feature_extractor, device)
    
    print("Extracting features from dataset 2...")
    features2 = extract_features(dataloader2, feature_extractor, device)
    
    print(f"Features shape - Dataset 1: {features1.shape}, Dataset 2: {features2.shape}")
    
    # Calculate statistics
    mu1, sigma1 = np.mean(features1, axis=0), np.cov(features1, rowvar=False)
    mu2, sigma2 = np.mean(features2, axis=0), np.cov(features2, rowvar=False)
    
    # Calculate FID
    fid_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    
    return fid_score

def main():
    parser = argparse.ArgumentParser(description='Calculate FID between two image datasets')
    parser.add_argument('--path1', help='Path to first image dataset')
    parser.add_argument('--path2', type=str, default="./results_cfg/coco-1k", help='Path to second image dataset')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers (default: 4)')
    parser.add_argument('--device', type=str, help='Device to use')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.path1):
        raise ValueError(f"Path does not exist: {args.path1}")
    if not os.path.exists(args.path2):
        raise ValueError(f"Path does not exist: {args.path2}")
    
    device = torch.device(args.device) if args.device else None
    
    try:
        fid_score = calculate_fid(
            args.path1, 
            args.path2, 
            batch_size=args.batch_size,
            device=device,
            num_workers=args.num_workers
        )
        
        print(f"\nFID Score: {fid_score:.4f}")
        
    except Exception as e:
        print(f"Error calculating FID: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    # Example usage
    # python fid_calculator.py /path/to/dataset1 /path/to/dataset2
    
    # For direct function call:
    # fid_score = calculate_fid('path/to/real/images', 'path/to/generated/images')
    # print(f"FID Score: {fid_score:.4f}")
    
    exit(main())
