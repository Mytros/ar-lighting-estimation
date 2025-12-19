import torch
import torch.nn as nn
import torchvision.models as models

class SimpleCNN(nn.Module):
    """Simple baseline CNN with regularization"""
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.4),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class MobileNetV2Model(nn.Module):
    """MobileNetV2 for efficient inference"""
    def __init__(self, num_classes=4, pretrained=True):
        super(MobileNetV2Model, self).__init__()
        
        self.model = models.mobilenet_v2(pretrained=pretrained)
        
        # Replace classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

class ResNet18Model(nn.Module):
    """ResNet18 for higher accuracy"""
    def __init__(self, num_classes=4, pretrained=True):
        super(ResNet18Model, self).__init__()
        
        self.model = models.resnet18(pretrained=pretrained)
        
        # Replace final layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)

def get_model(model_name, num_classes=4, pretrained=True):
    """Factory function to get model by name"""
    
    if model_name == 'simple_cnn':
        return SimpleCNN(num_classes)
    elif model_name == 'mobilenet_v2':
        return MobileNetV2Model(num_classes, pretrained)
    elif model_name == 'resnet18':
        return ResNet18Model(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test models
    models_list = ['simple_cnn', 'mobilenet_v2', 'resnet18']
    
    for model_name in models_list:
        model = get_model(model_name, num_classes=4)
        params = count_parameters(model)
        
        # Test forward pass
        x = torch.randn(1, 3, 224, 224)
        y = model(x)
        
        print(f"{model_name}:")
        print(f"  Parameters: {params:,}")
        print(f"  Output shape: {y.shape}")
        print()