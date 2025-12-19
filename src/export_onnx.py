import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
from models import get_model
import json

def export_to_onnx(model_name='mobilenet_v2', checkpoint_path=None, output_path=None):
    """
    Export trained PyTorch model to ONNX format for Lens Studio
    
    Args:
        model_name: Name of the model architecture
        checkpoint_path: Path to trained .pth file
        output_path: Where to save .onnx file
    """
    
    if checkpoint_path is None:
        checkpoint_path = f'checkpoints/{model_name}_best.pth'
    
    if output_path is None:
        output_path = f'models_onnx/{model_name}.onnx'
    
    print(f"Exporting {model_name} to ONNX...")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output: {output_path}")
    
    # Load model
    device = 'cpu'  # ONNX export on CPU
    model = get_model(model_name, num_classes=4, pretrained=False)
    
    # Load trained weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded, best val acc: {checkpoint['best_val_acc']:.4f}")
    
    # Dummy input (batch_size=1, channels=3, height=224, width=224)
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,  # Compatible with Lens Studio
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ ONNX model saved to {output_path}")
    
    # Verify ONNX model
    verify_onnx_model(output_path, dummy_input)
    
    # Save metadata
    save_model_metadata(model_name, output_path, checkpoint)
    
    return output_path

def verify_onnx_model(onnx_path, dummy_input):
    """Verify ONNX model works correctly"""
    
    print("\nVerifying ONNX model...")
    
    # Check model structure
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model structure is valid")
    
    # Test inference
    ort_session = ort.InferenceSession(onnx_path)
    
    # Get input/output names
    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name
    
    print(f"  Input: {input_name} {ort_session.get_inputs()[0].shape}")
    print(f"  Output: {output_name} {ort_session.get_outputs()[0].shape}")
    
    # Run inference
    dummy_np = dummy_input.numpy()
    outputs = ort_session.run([output_name], {input_name: dummy_np})
    
    print(f"  Output shape: {outputs[0].shape}")
    print(f"  Output range: [{outputs[0].min():.3f}, {outputs[0].max():.3f}]")
    
    # Check output
    predicted_class = np.argmax(outputs[0], axis=1)[0]
    print(f"  Predicted class: {predicted_class}")
    
    print("✓ ONNX inference successful")

def save_model_metadata(model_name, onnx_path, checkpoint):
    """Save model metadata for Lens Studio integration"""
    
    category_names = {
        0: "bright_outdoor",
        1: "soft_indoor",
        2: "dramatic_sunset",
        3: "low_night"
    }
    
    metadata = {
        'model_name': model_name,
        'onnx_path': onnx_path,
        'num_classes': 4,
        'input_size': [224, 224],
        'categories': category_names,
        'preprocessing': {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225],
            'description': 'ImageNet normalization'
        },
        'best_val_acc': float(checkpoint['best_val_acc']),
        'usage': {
            'input': 'RGB image 224x224',
            'output': 'Class probabilities [4]',
            'example': 'output[0] = probability of bright_outdoor'
        }
    }
    
    metadata_path = onnx_path.replace('.onnx', '_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Metadata saved to {metadata_path}")

def export_all_models():
    """Export all trained models"""
    
    import os
    os.makedirs('models_onnx', exist_ok=True)
    
    models = ['simple_cnn', 'mobilenet_v2', 'resnet18']
    
    for model_name in models:
        print("\n" + "="*60)
        try:
            export_to_onnx(model_name)
            print(f"✓ {model_name} exported successfully")
        except Exception as e:
            print(f"✗ Failed to export {model_name}: {e}")
        print("="*60)

def main():
    import os
    os.makedirs('models_onnx', exist_ok=True)
    
    print("="*60)
    print("ONNX MODEL EXPORT FOR LENS STUDIO")
    print("="*60)
    
    # Export best model (MobileNetV2)
    print("\nExporting best model: MobileNetV2")
    export_to_onnx('mobilenet_v2')
    
    print("\n" + "="*60)
    print("EXPORT COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Open Lens Studio")
    print("2. Import: models_onnx/mobilenet_v2.onnx")
    print("3. Add ML Component with this model")
    print("4. Use output for lighting estimation")
    
    # Ask if user wants to export all models
    print("\n" + "="*60)
    choice = input("\nExport all models? (y/n): ").strip().lower()
    if choice == 'y':
        export_all_models()

if __name__ == "__main__":
    main()