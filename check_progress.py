#!/usr/bin/env python3
"""
Quick check of training progress.
Shows latest metrics without full evaluation.
"""

import os
import glob
import torch

def check_training_progress():
    """Check current training progress."""
    
    checkpoint_dir = './models'
    
    if not os.path.exists(checkpoint_dir):
        print("❌ No models directory found. Training not started?")
        return
    
    # Find all checkpoints
    checkpoints = glob.glob(os.path.join(checkpoint_dir, 'checkpoint_epoch_*.pt'))
    best_checkpoint = os.path.join(checkpoint_dir, 'best_model.pt')
    
    if not checkpoints and not os.path.exists(best_checkpoint):
        print("❌ No checkpoints found. Training not started?")
        return
    
    print("="*80)
    print("TRAINING PROGRESS CHECK")
    print("="*80)
    
    # Check best model
    if os.path.exists(best_checkpoint):
        print("\n📊 BEST MODEL:")
        checkpoint = torch.load(best_checkpoint, map_location='cpu')
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Train Loss: {checkpoint['train_loss']:.4f}")
        print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
        
        if 'val_metrics' in checkpoint:
            metrics = checkpoint['val_metrics']
            print(f"\n  Retrieval Metrics:")
            print(f"    S2T R@1: {metrics['S2T_R@1']:.2f}%  R@5: {metrics['S2T_R@5']:.2f}%  R@10: {metrics['S2T_R@10']:.2f}%")
            print(f"    T2S R@1: {metrics['T2S_R@1']:.2f}%  R@5: {metrics['T2S_R@5']:.2f}%  R@10: {metrics['T2S_R@10']:.2f}%")
            print(f"    Avg R@1: {metrics['Avg_R@1']:.2f}%  R@5: {metrics['Avg_R@5']:.2f}%  R@10: {metrics['Avg_R@10']:.2f}%")
    
    # Check latest checkpoint
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        epoch_num = int(latest_checkpoint.split('_')[-1].split('.')[0])
        
        print(f"\n📊 LATEST CHECKPOINT (Epoch {epoch_num}):")
        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
        print(f"  Train Loss: {checkpoint['train_loss']:.4f}")
        print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
        
        if 'val_metrics' in checkpoint:
            metrics = checkpoint['val_metrics']
            print(f"\n  Retrieval Metrics:")
            print(f"    S2T R@1: {metrics['S2T_R@1']:.2f}%  R@5: {metrics['S2T_R@5']:.2f}%  R@10: {metrics['S2T_R@10']:.2f}%")
            print(f"    T2S R@1: {metrics['T2S_R@1']:.2f}%  R@5: {metrics['T2S_R@5']:.2f}%  R@10: {metrics['T2S_R@10']:.2f}%")
            print(f"    Avg R@1: {metrics['Avg_R@1']:.2f}%  R@5: {metrics['Avg_R@5']:.2f}%  R@10: {metrics['Avg_R@10']:.2f}%")
    
    # Count total checkpoints
    print(f"\n📁 SAVED CHECKPOINTS:")
    print(f"  Total: {len(checkpoints)} checkpoints")
    print(f"  Best model: {'✓' if os.path.exists(best_checkpoint) else '✗'}")
    
    # Training status
    print(f"\n🎯 TRAINING STATUS:")
    if checkpoints:
        latest_epoch = max([int(cp.split('_')[-1].split('.')[0]) for cp in checkpoints])
        progress = (latest_epoch / 200) * 100  # Assuming 200 epochs
        print(f"  Progress: {latest_epoch}/200 epochs ({progress:.1f}%)")
        
        if latest_epoch >= 200:
            print(f"  Status: ✅ TRAINING COMPLETE!")
            print(f"\n  Next steps:")
            print(f"    1. Run: python evaluate_clip.py")
            print(f"    2. Run: python inference_clip.py")
        else:
            print(f"  Status: 🔄 TRAINING IN PROGRESS")
            print(f"  Remaining: ~{200 - latest_epoch} epochs")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    check_training_progress()
