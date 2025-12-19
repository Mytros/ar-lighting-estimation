import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class LightingDataset(Dataset):
    def __init__(self, data_dir, labels_file, transform=None, split='train'):
        """
        Args:
            data_dir: Path to images directory
            labels_file: Path to dataset.json
            transform: Optional transform to apply
            split: 'train', 'val', or 'test'
        """
        self.data_dir = data_dir
        self.transform = transform
        
        with open(labels_file, 'r') as f:
            all_data = json.load(f)
        
        # Shuffle data before splitting
        import random
        random.seed(42)
        random.shuffle(all_data)
        
        # Split data: 70% train, 15% val, 15% test
        total = len(all_data)
        train_size = int(0.7 * total)
        val_size = int(0.15 * total)
        
        if split == 'train':
            self.data = all_data[:train_size]
        elif split == 'val':
            self.data = all_data[train_size:train_size + val_size]
        else:  # test
            self.data = all_data[train_size + val_size:]
        
        print(f"{split} dataset: {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        img_path = os.path.join(self.data_dir, sample['image'])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = sample['category']
        
        return image, label

def get_transforms(img_size=224, augment=True):
    """Get transforms for training and validation"""
    
    if augment:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    return transform

def get_dataloaders(data_dir, labels_file, batch_size=32, img_size=224, num_workers=4):
    """Create train, val, test dataloaders"""
    
    train_transform = get_transforms(img_size, augment=True)
    val_transform = get_transforms(img_size, augment=False)
    
    train_dataset = LightingDataset(data_dir, labels_file, train_transform, 'train')
    val_dataset = LightingDataset(data_dir, labels_file, val_transform, 'val')
    test_dataset = LightingDataset(data_dir, labels_file, val_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test the dataset
    data_dir = "data/generated/images"
    labels_file = "data/generated/labels/dataset.json"
    
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir, labels_file, batch_size=32
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test loading one batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")