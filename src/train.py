import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import json
import time
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import get_dataloaders
from models import get_model, count_parameters

class Trainer:
    def __init__(self, model_name, data_dir, labels_file, num_classes=4, 
                 batch_size=32, lr=0.001, num_epochs=20, device='cuda'):
        
        self.model_name = model_name
        self.device = device
        self.num_epochs = num_epochs
        
        # Create model
        self.model = get_model(model_name, num_classes).to(device)
        print(f"Model: {model_name}")
        print(f"Parameters: {count_parameters(self.model):,}")
        
        # Data loaders (create BEFORE calculating weights)
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            data_dir, labels_file, batch_size=batch_size
        )
        
        # Calculate class weights for imbalanced dataset
        train_labels = [self.train_loader.dataset.data[i]['category'] 
                       for i in range(len(self.train_loader.dataset))]
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * len(class_counts)
        class_weights = torch.FloatTensor(class_weights).to(device)
        
        print(f"Class distribution: {class_counts}")
        print(f"Class weights: {class_weights}")
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )
        
        # Early stopping
        self.early_stopping_patience = 5
        self.early_stopping_counter = 0
        
        # Logging
        self.writer = SummaryWriter(f'runs/{model_name}')
        
        # History
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        self.best_val_acc = 0.0
    
    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def train(self):
        print(f"\nTraining {self.model_name}...")
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Log to tensorboard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model('best')
                self.early_stopping_counter = 0
                print(f"New best model! Val Acc: {val_acc:.4f}")
            else:
                self.early_stopping_counter += 1
                if self.early_stopping_counter >= self.early_stopping_patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time/60:.1f} minutes")
        
        # Save final model
        self.save_model('final')
        self.save_history()
    
    def evaluate(self):
        """Evaluate on test set"""
        print(f"\nEvaluating {self.model_name} on test set...")
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc='Testing'):
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_probs = np.array(all_probs)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )
        conf_matrix = confusion_matrix(all_labels, all_preds)
        
        # Calculate ROC curve and AUC for each class
        n_classes = 4
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            y_true_binary = (np.array(all_labels) == i).astype(int)
            y_score = all_probs[:, i]
            fpr[i], tpr[i], _ = roc_curve(y_true_binary, y_score)
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot ROC curves
        self.plot_roc_curves(fpr, tpr, roc_auc)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(conf_matrix)
        
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': conf_matrix.tolist(),
            'roc_auc': {f'class_{i}': float(roc_auc[i]) for i in range(n_classes)},
            'roc_auc_macro': float(np.mean(list(roc_auc.values())))
        }
        
        print(f"\nTest Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC (macro): {results['roc_auc_macro']:.4f}")
        print(f"\nPer-class ROC AUC:")
        for i in range(n_classes):
            print(f"  Class {i}: {roc_auc[i]:.4f}")
        print(f"\nConfusion Matrix:")
        print(conf_matrix)
        
        # Save results
        os.makedirs('results', exist_ok=True)
        with open(f'results/{self.model_name}_test_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def plot_roc_curves(self, fpr, tpr, roc_auc):
        """Plot ROC curves for all classes"""
        category_names = ['bright_outdoor', 'soft_indoor', 'dramatic_sunset', 'low_night']
        
        plt.figure(figsize=(10, 8))
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, color in enumerate(colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{category_names[i]} (AUC = {roc_auc[i]:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.5)')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {self.model_name}', fontsize=14)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{self.model_name}_roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ROC curves saved to results/plots/{self.model_name}_roc_curves.png")
    
    def plot_confusion_matrix(self, conf_matrix):
        """Plot confusion matrix heatmap"""
        category_names = ['bright_outdoor', 'soft_indoor', 'dramatic_sunset', 'low_night']
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=category_names, yticklabels=category_names)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('True', fontsize=12)
        plt.title(f'Confusion Matrix - {self.model_name}', fontsize=14)
        
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{self.model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to results/plots/{self.model_name}_confusion_matrix.png")
    
    def save_model(self, name):
        os.makedirs('checkpoints', exist_ok=True)
        path = f'checkpoints/{self.model_name}_{name}.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
        }, path)
    
    def save_history(self):
        os.makedirs('results', exist_ok=True)
        with open(f'results/{self.model_name}_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)

def main():
    data_dir = "data/generated/images"
    labels_file = "data/generated/labels/dataset.json"
    
    models_to_train = ['simple_cnn', 'mobilenet_v2', 'resnet18']
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    all_results = {}
    
    for model_name in models_to_train:
        print("\n" + "="*60)
        print(f"Training {model_name}")
        print("="*60)
        
        trainer = Trainer(
            model_name=model_name,
            data_dir=data_dir,
            labels_file=labels_file,
            num_classes=4,
            batch_size=32,
            lr=0.001,
            num_epochs=20,
            device=device
        )
        
        trainer.train()
        results = trainer.evaluate()
        all_results[model_name] = results
    
    # Save comparison
    with open('results/all_models_comparison.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*60)
    print("All models trained!")
    print("="*60)
    
    for model_name, results in all_results.items():
        print(f"\n{model_name}:")
        print(f"  Accuracy: {results['accuracy']:.4f}")
        print(f"  F1 Score: {results['f1_score']:.4f}")

if __name__ == "__main__":
    main()