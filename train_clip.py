import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import config_clip as config
from dataset_clip import prepare_clip_dataloaders
from model_clip import ChemicalCLIP, compute_loss


def train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch in pbar:
        # Move data to device
        spectra_lists = batch['spectra']
        modalities = batch['modalities']
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Move spectra to device
        spectra_lists = [
            [spec.to(device) for spec in spec_list] 
            for spec_list in spectra_lists
        ]
        
        # Forward pass
        outputs = model(spectra_lists, modalities, input_ids, attention_mask)
        
        # Compute loss (MSE or Cosine - NOT InfoNCE)
        # Pass modalities for modality-specific loss weighting
        loss = compute_loss(
            outputs['predicted_spectrum_embeddings'], 
            outputs['target_text_embeddings'],
            modalities=modalities,  # Added for Raman/MS weighting
            loss_type=config.LOSS_TYPE
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update stats
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Step scheduler
    if scheduler is not None:
        scheduler.step()
    
    avg_loss = total_loss / num_batches
    return avg_loss


@torch.no_grad()
def validate(model, val_loader, device):
    """Validate the model."""
    model.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    all_spectral_embeddings = []
    all_text_embeddings = []
    all_labels = []
    all_modalities = []
    
    for batch in tqdm(val_loader, desc="Validating"):
        # Move data to device
        spectra_lists = batch['spectra']
        modalities = batch['modalities']
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Move spectra to device
        spectra_lists = [
            [spec.to(device) for spec in spec_list] 
            for spec_list in spectra_lists
        ]
        
        # Forward pass
        outputs = model(spectra_lists, modalities, input_ids, attention_mask)
        
        # Compute loss (with modality weighting)
        loss = compute_loss(
            outputs['predicted_spectrum_embeddings'], 
            outputs['target_text_embeddings'],
            modalities=modalities,  # Added for Raman/MS weighting
            loss_type=config.LOSS_TYPE
        )
        
        total_loss += loss.item()
        num_batches += 1
        
        # Collect embeddings for retrieval metrics
        all_spectral_embeddings.append(outputs['predicted_spectrum_embeddings'].cpu())
        all_text_embeddings.append(outputs['target_text_embeddings'].cpu())
        all_labels.append(labels.cpu())
        all_modalities.extend(modalities)
    
    avg_loss = total_loss / num_batches
    
    # Concatenate all embeddings
    all_spectral_embeddings = torch.cat(all_spectral_embeddings, dim=0)
    all_text_embeddings = torch.cat(all_text_embeddings, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Compute retrieval metrics
    metrics = compute_retrieval_metrics(
        all_spectral_embeddings, 
        all_text_embeddings, 
        all_labels
    )
    
    return avg_loss, metrics


def compute_retrieval_metrics(spectral_embeddings, text_embeddings, labels):
    """
    Compute retrieval metrics (Recall@K).
    
    Args:
        spectral_embeddings: [N, embedding_dim]
        text_embeddings: [N, embedding_dim]
        labels: [N]
    """
    # Normalize embeddings for cosine similarity
    spectral_embeddings = F.normalize(spectral_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)
    
    # Compute similarity matrix
    similarity = spectral_embeddings @ text_embeddings.T  # [N, N]
    
    # Spectrum-to-Text retrieval (S2T)
    s2t_ranks = []
    for i in range(len(labels)):
        # Get similarities for this spectrum
        sims = similarity[i]
        
        # Sort in descending order
        sorted_indices = torch.argsort(sims, descending=True)
        
        # Find rank of correct text (same label)
        correct_indices = (labels == labels[i]).nonzero(as_tuple=True)[0]
        
        # Find the highest rank among correct matches
        ranks = []
        for correct_idx in correct_indices:
            rank = (sorted_indices == correct_idx).nonzero(as_tuple=True)[0].item()
            ranks.append(rank)
        
        s2t_ranks.append(min(ranks))
    
    # Text-to-Spectrum retrieval (T2S)
    t2s_ranks = []
    for i in range(len(labels)):
        # Get similarities for this text
        sims = similarity[:, i]
        
        # Sort in descending order
        sorted_indices = torch.argsort(sims, descending=True)
        
        # Find rank of correct spectrum (same label)
        correct_indices = (labels == labels[i]).nonzero(as_tuple=True)[0]
        
        # Find the highest rank among correct matches
        ranks = []
        for correct_idx in correct_indices:
            rank = (sorted_indices == correct_idx).nonzero(as_tuple=True)[0].item()
            ranks.append(rank)
        
        t2s_ranks.append(min(ranks))
    
    s2t_ranks = np.array(s2t_ranks)
    t2s_ranks = np.array(t2s_ranks)
    
    # Compute Recall@K
    metrics = {
        'S2T_R@1': (s2t_ranks < 1).mean() * 100,
        'S2T_R@5': (s2t_ranks < 5).mean() * 100,
        'S2T_R@10': (s2t_ranks < 10).mean() * 100,
        'T2S_R@1': (t2s_ranks < 1).mean() * 100,
        'T2S_R@5': (t2s_ranks < 5).mean() * 100,
        'T2S_R@10': (t2s_ranks < 10).mean() * 100,
    }
    
    # Average
    metrics['Avg_R@1'] = (metrics['S2T_R@1'] + metrics['T2S_R@1']) / 2
    metrics['Avg_R@5'] = (metrics['S2T_R@5'] + metrics['T2S_R@5']) / 2
    metrics['Avg_R@10'] = (metrics['S2T_R@10'] + metrics['T2S_R@10']) / 2
    
    return metrics


def main():
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Set device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    train_loader, val_loader, tokenizer = prepare_clip_dataloaders()
    
    # Create model
    print("Creating model...")
    model = ChemicalCLIP().to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    
    # Optimizer - ONLY spectral encoders (Raman + MS)
    # Text encoder is completely frozen
    trainable_params_list = []
    trainable_params_list.extend(model.raman_encoder.parameters())
    trainable_params_list.extend(model.ms_encoder.parameters())
    
    # Verify text encoder is not in optimizer
    text_encoder_params = set(model.text_encoder.parameters())
    for param in trainable_params_list:
        assert param not in text_encoder_params, "Text encoder should NOT be in optimizer!"
    
    print(f"\nOptimizer will train:")
    print(f"  - Raman Encoder: {sum(p.numel() for p in model.raman_encoder.parameters()):,} params")
    print(f"  - MS Encoder: {sum(p.numel() for p in model.ms_encoder.parameters()):,} params")
    print(f"  - Text Encoder: FROZEN (not in optimizer)")
    
    optimizer = optim.AdamW(
        trainable_params_list, 
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler with warmup
    def warmup_lambda(epoch):
        if epoch < config.WARMUP_EPOCHS:
            return (epoch + 1) / config.WARMUP_EPOCHS
        else:
            # Cosine annealing after warmup
            progress = (epoch - config.WARMUP_EPOCHS) / (config.NUM_EPOCHS - config.WARMUP_EPOCHS)
            return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)
    
    # TensorBoard writer
    writer = SummaryWriter(config.LOG_DIR)
    
    # Training loop
    best_val_loss = float('inf')
    best_recall = 0.0
    
    print(f"\nStarting training for {config.NUM_EPOCHS} epochs...")
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{config.NUM_EPOCHS}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, device)
        
        # Log to tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        for metric_name, metric_value in val_metrics.items():
            writer.add_scalar(f'Metrics/{metric_name}', metric_value, epoch)
        
        # Print results
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"\nRetrieval Metrics:")
        print(f"  S2T R@1: {val_metrics['S2T_R@1']:.2f}%  R@5: {val_metrics['S2T_R@5']:.2f}%  R@10: {val_metrics['S2T_R@10']:.2f}%")
        print(f"  T2S R@1: {val_metrics['T2S_R@1']:.2f}%  R@5: {val_metrics['T2S_R@5']:.2f}%  R@10: {val_metrics['T2S_R@10']:.2f}%")
        print(f"  Avg R@1: {val_metrics['Avg_R@1']:.2f}%  R@5: {val_metrics['Avg_R@5']:.2f}%  R@10: {val_metrics['Avg_R@10']:.2f}%")
        
        # Save best model
        if val_metrics['Avg_R@1'] > best_recall:
            best_recall = val_metrics['Avg_R@1']
            best_model_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, best_model_path)
            print(f"  ✓ Saved best model (R@1: {best_recall:.2f}%)")
        
        # Save checkpoint periodically
        if epoch % config.SAVE_INTERVAL == 0:
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint at epoch {epoch}")
    
    writer.close()
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best Recall@1: {best_recall:.2f}%")
    print("="*50)


if __name__ == '__main__':
    main()
