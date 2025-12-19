import torch
from train import Trainer

def quick_test_all():
    """Quick test all 3 models - 3 epochs each"""
    
    data_dir = "data/generated/images"
    labels_file = "data/generated/labels/dataset.json"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*60)
    print("QUICK TEST ALL MODELS")
    print("="*60)
    print("Testing all 3 models with 3 epochs each")
    print("Total time: ~15-20 minutes")
    print()
    
    models_to_test = ['simple_cnn', 'mobilenet_v2', 'resnet18']
    results_summary = {}
    
    for model_name in models_to_test:
        print("\n" + "="*60)
        print(f"Testing {model_name}")
        print("="*60)
        
        trainer = Trainer(
            model_name=model_name,
            data_dir=data_dir,
            labels_file=labels_file,
            num_classes=4,
            batch_size=64,
            lr=0.001,
            num_epochs=3,
            device=device
        )
        
        trainer.train()
        results = trainer.evaluate()
        results_summary[model_name] = results['accuracy']
    
    print("\n" + "="*60)
    print("QUICK TEST SUMMARY")
    print("="*60)
    for model_name, acc in results_summary.items():
        print(f"{model_name:15s}: {acc:.4f}")
    
    print("\nIf results look good, run: python train.py")

if __name__ == "__main__":
    quick_test_all()