
import os
import sys
import argparse
import random
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import KFold
from models.tracepath import TracePath, EAPathConfig
from models.text_encoder import CLIPTextEncoder
from models.image_encoder import ImageEncoder
from models.evolution import EvolutionaryFeatureSelector
from models.attention import HierarchicalAttention
from utils import load_conch_model, setup_logger

class WSIDataset(Dataset):
    
    def __init__(self, features_dir: str,
                 labels: Dict[str, int],
                 attributes: Dict[str, List[str]],
                 transform: Optional[callable] = None):
        
        self.features_dir = Path(features_dir)
        self.labels = labels
        self.attributes = attributes
        self.transform = transform
        self.slide_ids = list(labels.keys())
        
    def __len__(self) -> int:
        return len(self.slide_ids)
    
    def __getitem__(self, idx: int) -> Dict:
        slide_id = self.slide_ids[idx]
        
        # Load features
        feat_path = self.features_dir / f"{slide_id}.pt"
        if feat_path.exists():
            data = torch.load(feat_path)
            features = data['features']
            coords = data.get('coords', torch.zeros(features.size(0), 2))
        else:
            # Placeholder features
            features = torch.randn(100, 768)
            coords = torch.rand(100, 2) * 224
        
        label = self.labels[slide_id]
        slide_attributes = self.attributes.get(slide_id, [])
        
        return {
            'slide_id': slide_id,
            'features': features,
            'coords': coords,
            'label': torch.tensor(label),
            'attributes': slide_attributes
        }


class TPTrainer:
    
    def __init__(self,
                 model: nn.Module,
                 conch_model: nn.Module,
                 train_dataset: Dataset,
                 val_dataset: Dataset,
                 config: Dict):
        
        self.model = model
        self.conch_model = conch_model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.conch_model = self.conch_model.to(self.device)
        
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        self.contrastive_loss_fn = nn.CrossEntropyLoss()
        self.classification_loss_fn = nn.CrossEntropyLoss()
        
        self.best_val_acc = 0.0
        self.best_model_path = None
        
    def _create_optimizer(self) -> torch.optim.Optimizer:
        optimizer_name = self.config.get('optimizer', 'adam')
        lr = self.config.get('learning_rate', 1e-4)
        weight_decay = self.config.get('weight_decay', 0.01)
        
        if optimizer_name == 'adam':
            return torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adamw':
            return torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        scheduler_name = self.config.get('scheduler', 'cosine')
        epochs = self.config.get('epochs', 50)
        
        if scheduler_name == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=epochs,
                eta_min=1e-6
            )
        elif scheduler_name == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 10),
                gamma=self.config.get('gamma', 0.1)
            )
        else:
            return torch.optim.lr_scheduler.StepLR(self.optimizer)
    
    def train_epoch(self, dataloader: DataLoader) -> Dict:
        self.model.train()
        total_loss = 0.0
        total_contrastive_loss = 0.0
        total_class_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(dataloader, desc="Training")
        for batch in pbar:
            # Move to device
            features = batch['features'].to(self.device)
            coords = batch['coords'].to(self.device)
            labels = batch['label'].to(self.device)
            attributes = batch.get('attributes', [])
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Get class names from attributes or use default
            class_names = self.config.get('class_names', ['Normal', 'Tumor'])
            texts = [f"A pathology slide showing {name}" for name in class_names]
            
            outputs = self.model(
                patch_features=features,
                texts=texts,
                labels=labels,
                patch_coords=coords,
                attention_mask=None,
                return_embeddings=False
            )
            
            # Compute loss
            loss = outputs['loss']
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            if outputs.get('contrastive_loss') is not None:
                total_contrastive_loss += outputs['contrastive_loss'].item()
            if outputs.get('class_loss') is not None:
                total_class_loss += outputs['class_loss'].item()
            
            # Compute accuracy
            preds = outputs['logits'].argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{total_correct / total_samples:.4f}"
            })
        
        # Compute epoch metrics
        num_batches = len(dataloader)
        return {
            'loss': total_loss / num_batches,
            'contrastive_loss': total_contrastive_loss / num_batches,
            'class_loss': total_class_loss / num_batches,
            'accuracy': total_correct / total_samples
        }
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_predictions = []
        all_labels = []
        all_embeddings = []
        
        class_names = self.config.get('class_names', ['Normal', 'Tumor'])
        texts = [f"A pathology slide showing {name}" for name in class_names]
        
        pbar = tqdm(dataloader, desc="Validating")
        for batch in pbar:
            features = batch['features'].to(self.device)
            coords = batch['coords'].to(self.device)
            labels = batch['label'].to(self.device)
            
            outputs = self.model(
                patch_features=features,
                texts=texts,
                labels=labels,
                patch_coords=coords,
                attention_mask=None,
                return_embeddings=True
            )
            
            if outputs['loss'] is not None:
                total_loss += outputs['loss'].item()
            
            preds = outputs['logits'].argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            
            all_predictions.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_embeddings.append(outputs['image_embeddings'].cpu())
            
            pbar.set_postfix({
                'loss': f"{total_loss / len(all_predictions):.4f}",
                'acc': f"{total_correct / total_samples:.4f}"
            })
            all_embeddings = torch.cat(all_embeddings, dim=0)
        
        return {
            'loss': total_loss / dataloader,
            'accuracy': total_correct / total_samples,
            'predictions': all_predictions,
            'labels': all_labels,
            'embeddings': all_embeddings
        }
    
    def train(self, train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: Optional[int] = None) -> Dict:

        epochs = epochs or self.config.get('epochs', 50)
        output_dir = self.config.get('output_dir', 'experiments')
        exp_name = self.config.get('experiment_name', f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        
        output_dir = Path(output_dir) / exp_name
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'config.json', 'w') as f:
            json.dump(self.config, f, indent=2)
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(epochs):

            train_metrics = self.train_epoch(train_loader)
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])
            
            # Validate
            val_metrics = self.validate(val_loader)
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            logger.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                       f"Train Acc: {train_metrics['accuracy']:.4f}")
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                       f"Val Acc: {val_metrics['accuracy']:.4f}")

            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_model_path = output_dir / 'best_model.pt'
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_metrics['accuracy'],
                    'config': self.config
                }, self.best_model_path)
                
                logger.info(f"New best model saved with val acc: {self.best_val_acc:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_interval', 10) == 0:
                checkpoint_path = output_dir / f'checkpoint_epoch_{epoch+1}.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_metrics['accuracy']
                }, checkpoint_path)
        
        # Save final history
        with open(output_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"\nTraining completed!")
        logger.info(f"Best validation accuracy: {self.best_val_acc:.4f}")
        logger.info(f"Best model saved at: {self.best_model_path}")
        
        return history
    
    def cross_validate(self, dataset: Dataset,
                       n_folds: int = 5,
                       epochs: Optional[int] = None) -> Dict:

        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        epochs = epochs or self.config.get('epochs', 30)
        
        results = {
            'fold_results': [],
            'mean_accuracy': 0.0,
            'std_accuracy': 0.0
        }
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
            # Create data loaders
            train_subset = torch.utils.data.Subset(dataset, train_idx)
            val_subset = torch.utils.data.Subset(dataset, val_idx)
            
            train_loader = DataLoader(
                train_subset,
                batch_size=self.config.get('batch_size', 8),
                shuffle=True,
                num_workers=self.config.get('num_workers', 4)
            )
            
            val_loader = DataLoader(
                val_subset,
                batch_size=self.config.get('batch_size', 8),
                shuffle=False,
                num_workers=self.config.get('num_workers', 4)
            )
            
            # Reset model for each fold
            self.model = TracePath(
                EAPathConfig(**self.config.get('model_config', {})),
                num_classes=self.config.get('num_classes', 2),
                freeze_encoder=self.config.get('freeze_encoder', True)
            ).to(self.device)
            
            self.optimizer = self._create_optimizer()
            self.scheduler = self._create_scheduler()
            
            # Train
            history = self.train(train_loader, val_loader, epochs)
            
            # Get best fold result
            best_fold_acc = max(history['val_acc'])
            results['fold_results'].append(best_fold_acc)
            
            logger.info(f"Fold {fold + 1} Best Accuracy: {best_fold_acc:.4f}")
        
        # Compute statistics
        results['mean_accuracy'] = np.mean(results['fold_results'])
        results['std_accuracy'] = np.std(results['fold_results'])
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Cross-Validation Results:")
        logger.info(f"Mean Accuracy: {results['mean_accuracy']:.4f} ± {results['std_accuracy']:.4f}")
        logger.info(f"{'='*50}")
        
        return results


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description='Train EA-CLIP Model')
    parser.add_argument('--features_dir', type=str, required=True,
                       help='Directory containing pre-extracted features')
    parser.add_argument('--csv_path', type=str, required=True,
                       help='CSV file with slide labels')
    parser.add_argument('--attributes_path', type=str, default=None,
                       help='JSON file with slide attributes')
    parser.add_argument('--num_classes', type=int, default=2,
                       help='Number of output classes')
    parser.add_argument('--freeze_encoder', action='store_true', default=True,
                       help='Freeze the slide encoder')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Experiment name')
    parser.add_argument('--output_dir', type=str, default='experiments',
                       help='Output directory')
    parser.add_argument('--cross_validate', action='store_true',
                       help='Perform cross-validation')
    parser.add_argument('--n_folds', type=int, default=5,
                       help='Number of folds for cross-validation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    import pandas as pd
    df = pd.read_csv(args.csv_path)
    labels = dict(zip(df['slide_id'], df.get('label', 0)))
    
    attributes = {}
    if args.attributes_path and os.path.exists(args.attributes_path):
        with open(args.attributes_path, 'r') as f:
            attributes = json.load(f)

    dataset = WSIDataset(
        features_dir=args.features_dir,
        labels=labels,
        attributes=attributes
    )
    
    from torch.utils.data import random_split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    conch_model, _ = load_conch_model(device=args.device)
    
    config = EAPathConfig(
        num_classes=args.num_classes,
        freeze_encoder=args.freeze_encoder,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    model = TracePath(config, num_classes=args.num_classes)
    
    # Create trainer
    trainer = TPTrainer(
        model=model,
        conch_model=conch_model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config={
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'num_workers': args.num_workers,
            'output_dir': args.output_dir,
            'experiment_name': args.experiment_name,
            'class_names': df.get('class_names', ['Normal', 'Tumor'])
        }
    )
    
    if args.cross_validate:
        results = trainer.cross_validate(dataset, n_folds=args.n_folds, epochs=args.epochs)
        print(f"Cross-validation results: {results}")
    else:
        history = trainer.train(train_loader, val_loader)
        print(f"Training completed. Final val accuracy: {history['val_acc'][-1]:.4f}")


if __name__ == '__main__':
    main()
