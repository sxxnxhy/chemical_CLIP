"""
Evaluation script for trained Chemical CLIP model.
Provides comprehensive analysis of the trained model including:
- Retrieval metrics
- Embedding visualization
- Confusion matrix
- Cross-modal retrieval examples
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tqdm import tqdm
import pandas as pd

import config_clip as config
from dataset_clip import prepare_clip_dataloaders
from model_clip import ChemicalCLIP


def load_trained_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    print(f"Loading model from: {checkpoint_path}")
    
    model = ChemicalCLIP().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from epoch {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")
    if 'val_metrics' in checkpoint:
        print(f"Best Avg R@1: {checkpoint['val_metrics']['Avg_R@1']:.2f}%")
    
    return model, checkpoint


@torch.no_grad()
def extract_all_embeddings(model, dataloader, device):
    """Extract all embeddings from the validation set."""
    all_spectral_emb = []
    all_text_emb = []
    all_labels = []
    all_modalities = []
    all_texts = []
    
    print("\nExtracting embeddings...")
    for batch in tqdm(dataloader):
        spectra_lists = batch['spectra']
        modalities = batch['modalities']
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels']
        texts = batch['texts']
        
        # Move spectra to device
        spectra_lists = [
            [spec.to(device) for spec in spec_list] 
            for spec_list in spectra_lists
        ]
        
        # Get embeddings
        outputs = model(spectra_lists, modalities, input_ids, attention_mask)
        
        all_spectral_emb.append(outputs['predicted_spectrum_embeddings'].cpu())
        all_text_emb.append(outputs['target_text_embeddings'].cpu())
        all_labels.append(labels)
        all_modalities.extend(modalities)
        all_texts.extend(texts)
    
    # Concatenate
    spectral_emb = torch.cat(all_spectral_emb, dim=0)
    text_emb = torch.cat(all_text_emb, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    # Normalize for cosine similarity
    spectral_emb = F.normalize(spectral_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    
    return {
        'spectral_embeddings': spectral_emb,
        'text_embeddings': text_emb,
        'labels': labels,
        'modalities': all_modalities,
        'texts': all_texts
    }


def compute_detailed_metrics(embeddings):
    """Compute detailed retrieval metrics."""
    spectral_emb = embeddings['spectral_embeddings']
    text_emb = embeddings['text_embeddings']
    labels = embeddings['labels']
    modalities = embeddings['modalities']
    
    # Compute similarity matrix
    similarity = spectral_emb @ text_emb.T  # [N, N]
    
    print("\n" + "="*80)
    print("DETAILED RETRIEVAL METRICS")
    print("="*80)
    
    # Overall metrics
    metrics = {}
    
    # Spectrum-to-Text
    s2t_ranks = []
    for i in range(len(labels)):
        sims = similarity[i]
        sorted_indices = torch.argsort(sims, descending=True)
        correct_indices = (labels == labels[i]).nonzero(as_tuple=True)[0]
        ranks = [(sorted_indices == idx).nonzero(as_tuple=True)[0].item() for idx in correct_indices]
        s2t_ranks.append(min(ranks))
    
    s2t_ranks = np.array(s2t_ranks)
    
    # Text-to-Spectrum
    t2s_ranks = []
    for i in range(len(labels)):
        sims = similarity[:, i]
        sorted_indices = torch.argsort(sims, descending=True)
        correct_indices = (labels == labels[i]).nonzero(as_tuple=True)[0]
        ranks = [(sorted_indices == idx).nonzero(as_tuple=True)[0].item() for idx in correct_indices]
        t2s_ranks.append(min(ranks))
    
    t2s_ranks = np.array(t2s_ranks)
    
    # Overall
    print("\n📊 OVERALL PERFORMANCE:")
    for k in [1, 5, 10]:
        s2t = (s2t_ranks < k).mean() * 100
        t2s = (t2s_ranks < k).mean() * 100
        avg = (s2t + t2s) / 2
        print(f"  R@{k:2d}: S2T={s2t:5.2f}%  T2S={t2s:5.2f}%  Avg={avg:5.2f}%")
        metrics[f'S2T_R@{k}'] = s2t
        metrics[f'T2S_R@{k}'] = t2s
        metrics[f'Avg_R@{k}'] = avg
    
    # Per-modality metrics
    print("\n📊 PER-MODALITY PERFORMANCE:")
    for modality in ['raman', 'ms']:
        modality_mask = np.array([m == modality for m in modalities])
        if modality_mask.sum() == 0:
            continue
        
        modality_ranks = s2t_ranks[modality_mask]
        print(f"\n  {modality.upper()} (n={modality_mask.sum()}):")
        for k in [1, 5, 10]:
            recall = (modality_ranks < k).mean() * 100
            print(f"    R@{k:2d}: {recall:5.2f}%")
    
    # Per-class metrics
    print("\n📊 PER-CLASS PERFORMANCE:")
    for class_idx, class_name in enumerate(config.CLASSES):
        class_mask = (labels == class_idx).numpy()
        if class_mask.sum() == 0:
            continue
        
        class_ranks = s2t_ranks[class_mask]
        print(f"\n  {class_name} (n={class_mask.sum()}):")
        for k in [1, 5, 10]:
            recall = (class_ranks < k).mean() * 100
            print(f"    R@{k:2d}: {recall:5.2f}%")
    
    return metrics, s2t_ranks, t2s_ranks


def visualize_embeddings(embeddings, save_dir='./visualizations'):
    """Visualize embeddings using t-SNE and PCA."""
    os.makedirs(save_dir, exist_ok=True)
    
    spectral_emb = embeddings['spectral_embeddings'].numpy()
    text_emb = embeddings['text_embeddings'].numpy()
    labels = embeddings['labels'].numpy()
    modalities = embeddings['modalities']
    
    print("\n📊 Generating embedding visualizations...")
    
    # Combine spectral and text embeddings
    all_emb = np.concatenate([spectral_emb, text_emb], axis=0)
    all_labels = np.concatenate([labels, labels], axis=0)
    all_types = ['Spectral']*len(spectral_emb) + ['Text']*len(text_emb)
    
    # t-SNE
    print("  Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(all_emb)
    
    # Plot t-SNE
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Plot 1: By class
    ax = axes[0]
    for class_idx, class_name in enumerate(config.CLASSES):
        mask = all_labels == class_idx
        spectral_mask = mask & (np.array(all_types) == 'Spectral')
        text_mask = mask & (np.array(all_types) == 'Text')
        
        color = plt.cm.Set3(class_idx)
        
        # Spectral embeddings
        ax.scatter(emb_2d[spectral_mask, 0], emb_2d[spectral_mask, 1], 
                  c=[color], marker='o', s=100, alpha=0.6, 
                  label=f'{class_name} (Spectral)', edgecolors='black', linewidth=1)
        
        # Text embeddings
        ax.scatter(emb_2d[text_mask, 0], emb_2d[text_mask, 1], 
                  c=[color], marker='*', s=300, alpha=0.9,
                  label=f'{class_name} (Text)', edgecolors='black', linewidth=1.5)
    
    ax.set_title('t-SNE: Spectral vs Text Embeddings (by Class)', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(alpha=0.3)
    
    # Plot 2: By modality (spectral only)
    ax = axes[1]
    spectral_mask = np.array(all_types) == 'Spectral'
    spectral_emb_2d = emb_2d[spectral_mask]
    spectral_labels = all_labels[spectral_mask]
    
    for i, (class_idx, class_name) in enumerate(enumerate(config.CLASSES)):
        class_mask = spectral_labels == class_idx
        if class_mask.sum() == 0:
            continue
        
        # Separate by modality
        raman_mask = class_mask & (np.array([m for m in modalities]) == 'raman')
        ms_mask = class_mask & (np.array([m for m in modalities]) == 'ms')
        
        color = plt.cm.Set3(i)
        
        if raman_mask.sum() > 0:
            ax.scatter(spectral_emb_2d[raman_mask, 0], spectral_emb_2d[raman_mask, 1],
                      c=[color], marker='o', s=100, alpha=0.6,
                      label=f'{class_name} (Raman)', edgecolors='black', linewidth=1)
        
        if ms_mask.sum() > 0:
            ax.scatter(spectral_emb_2d[ms_mask, 0], spectral_emb_2d[ms_mask, 1],
                      c=[color], marker='s', s=100, alpha=0.6,
                      label=f'{class_name} (MS)', edgecolors='black', linewidth=1)
    
    ax.set_title('t-SNE: Spectral Embeddings (Raman vs MS)', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'embeddings_tsne.png'), dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {save_dir}/embeddings_tsne.png")
    plt.close()
    
    # PCA
    print("  Computing PCA...")
    pca = PCA(n_components=2)
    emb_pca = pca.fit_transform(all_emb)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    for class_idx, class_name in enumerate(config.CLASSES):
        mask = all_labels == class_idx
        spectral_mask = mask & (np.array(all_types) == 'Spectral')
        text_mask = mask & (np.array(all_types) == 'Text')
        
        color = plt.cm.Set3(class_idx)
        
        ax.scatter(emb_pca[spectral_mask, 0], emb_pca[spectral_mask, 1], 
                  c=[color], marker='o', s=100, alpha=0.6, 
                  label=f'{class_name} (Spectral)', edgecolors='black', linewidth=1)
        
        ax.scatter(emb_pca[text_mask, 0], emb_pca[text_mask, 1], 
                  c=[color], marker='*', s=300, alpha=0.9,
                  label=f'{class_name} (Text)', edgecolors='black', linewidth=1.5)
    
    ax.set_title(f'PCA: Spectral vs Text Embeddings\n(Explained variance: {pca.explained_variance_ratio_.sum():.2%})', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'embeddings_pca.png'), dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {save_dir}/embeddings_pca.png")
    plt.close()


def plot_confusion_matrix(embeddings, save_dir='./visualizations'):
    """Plot confusion matrices for both S2T and T2S retrieval."""
    os.makedirs(save_dir, exist_ok=True)
    
    spectral_emb = embeddings['spectral_embeddings']
    text_emb = embeddings['text_embeddings']
    labels = embeddings['labels']
    
    print("\n📊 Generating confusion matrices...")
    
    # Compute similarity
    similarity = spectral_emb @ text_emb.T
    
    n_classes = len(config.CLASSES)
    
    # ===== Spectrum-to-Text Confusion Matrix =====
    _, s2t_pred_indices = similarity.max(dim=1)
    s2t_pred_labels = labels[s2t_pred_indices]
    
    s2t_confusion = np.zeros((n_classes, n_classes))
    for true_label, pred_label in zip(labels.numpy(), s2t_pred_labels.numpy()):
        s2t_confusion[true_label, pred_label] += 1
    
    s2t_confusion_norm = s2t_confusion / (s2t_confusion.sum(axis=1, keepdims=True) + 1e-10)
    
    # ===== Text-to-Spectrum Confusion Matrix =====
    _, t2s_pred_indices = similarity.max(dim=0)
    t2s_pred_labels = labels[t2s_pred_indices]
    
    t2s_confusion = np.zeros((n_classes, n_classes))
    for true_label, pred_label in zip(labels.numpy(), t2s_pred_labels.numpy()):
        t2s_confusion[true_label, pred_label] += 1
    
    t2s_confusion_norm = t2s_confusion / (t2s_confusion.sum(axis=1, keepdims=True) + 1e-10)
    
    # ===== Plot Both Side by Side =====
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # S2T
    sns.heatmap(s2t_confusion_norm, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=config.CLASSES, yticklabels=config.CLASSES,
                ax=axes[0], cbar_kws={'label': 'Accuracy'})
    
    axes[0].set_title('Spectrum-to-Text Retrieval', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted Class', fontsize=12)
    axes[0].set_ylabel('True Class', fontsize=12)
    
    # T2S
    sns.heatmap(t2s_confusion_norm, annot=True, fmt='.2%', cmap='Greens', 
                xticklabels=config.CLASSES, yticklabels=config.CLASSES,
                ax=axes[1], cbar_kws={'label': 'Accuracy'})
    
    axes[1].set_title('Text-to-Spectrum Retrieval', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted Class', fontsize=12)
    axes[1].set_ylabel('True Class', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {save_dir}/confusion_matrix.png")
    plt.close()
    
    # Print accuracy per class for both directions
    print("\n📊 Per-class Accuracy (S2T):")
    for i, class_name in enumerate(config.CLASSES):
        acc = s2t_confusion_norm[i, i] * 100
        print(f"  {class_name:15s}: {acc:5.2f}%")
    
    print("\n📊 Per-class Accuracy (T2S):")
    for i, class_name in enumerate(config.CLASSES):
        acc = t2s_confusion_norm[i, i] * 100
        print(f"  {class_name:15s}: {acc:5.2f}%")


def show_retrieval_examples(model, embeddings, dataloader, device, n_examples=5, save_dir='./visualizations'):
    """Show example retrievals."""
    os.makedirs(save_dir, exist_ok=True)
    
    spectral_emb = embeddings['spectral_embeddings']
    text_emb = embeddings['text_embeddings']
    labels = embeddings['labels']
    texts = embeddings['texts']
    modalities = embeddings['modalities']
    
    print(f"\n📊 Generating {n_examples} retrieval examples...")
    
    # Compute similarity
    similarity = spectral_emb @ text_emb.T
    
    # Select random examples
    indices = np.random.choice(len(labels), n_examples, replace=False)
    
    results = []
    
    for idx in indices:
        query_label = labels[idx].item()
        query_modality = modalities[idx]
        query_text = texts[idx]
        
        # Top-5 retrievals
        top5_scores, top5_indices = similarity[idx].topk(5)
        
        result = {
            'query_idx': idx,
            'query_class': config.CLASSES[query_label],
            'query_modality': query_modality,
            'query_text': query_text,
            'retrievals': []
        }
        
        for rank, (score, ret_idx) in enumerate(zip(top5_scores, top5_indices)):
            ret_label = labels[ret_idx].item()
            ret_text = texts[ret_idx]
            
            result['retrievals'].append({
                'rank': rank + 1,
                'class': config.CLASSES[ret_label],
                'text': ret_text,
                'score': score.item(),
                'correct': ret_label == query_label
            })
        
        results.append(result)
    
    # Print results
    print("\n" + "="*80)
    print("RETRIEVAL EXAMPLES")
    print("="*80)
    
    for i, result in enumerate(results):
        print(f"\n[Example {i+1}]")
        print(f"Query: {result['query_class']} ({result['query_modality']})")
        print(f"Text: {result['query_text']}")
        print("\nTop-5 Retrievals:")
        
        for ret in result['retrievals']:
            correct_mark = "✓" if ret['correct'] else "✗"
            print(f"  {ret['rank']}. [{correct_mark}] {ret['class']:15s} (score: {ret['score']:.4f})")
    
    # Save to file
    with open(os.path.join(save_dir, 'retrieval_examples.txt'), 'w') as f:
        f.write("="*80 + "\n")
        f.write("RETRIEVAL EXAMPLES\n")
        f.write("="*80 + "\n")
        
        for i, result in enumerate(results):
            f.write(f"\n[Example {i+1}]\n")
            f.write(f"Query: {result['query_class']} ({result['query_modality']})\n")
            f.write(f"Text: {result['query_text']}\n")
            f.write("\nTop-5 Retrievals:\n")
            
            for ret in result['retrievals']:
                correct_mark = "✓" if ret['correct'] else "✗"
                f.write(f"  {ret['rank']}. [{correct_mark}] {ret['class']:15s} (score: {ret['score']:.4f})\n")
    
    print(f"\n  ✓ Saved: {save_dir}/retrieval_examples.txt")


def main():
    print("="*80)
    print("CHEMICAL CLIP MODEL EVALUATION")
    print("="*80)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load best model
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if not os.path.exists(checkpoint_path):
        print(f"\n❌ Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first using train_clip.py")
        return
    
    model, checkpoint = load_trained_model(checkpoint_path, device)
    
    # Load data
    print("\nLoading validation data...")
    train_loader, val_loader, tokenizer = prepare_clip_dataloaders()
    
    # Extract embeddings
    embeddings = extract_all_embeddings(model, val_loader, device)
    
    # Compute metrics
    metrics, s2t_ranks, t2s_ranks = compute_detailed_metrics(embeddings)
    
    # Visualizations
    save_dir = './visualizations'
    os.makedirs(save_dir, exist_ok=True)
    
    visualize_embeddings(embeddings, save_dir)
    plot_confusion_matrix(embeddings, save_dir)
    show_retrieval_examples(model, embeddings, val_loader, device, n_examples=10, save_dir=save_dir)
    
    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(os.path.join(save_dir, 'final_metrics.csv'), index=False)
    print(f"\n  ✓ Saved: {save_dir}/final_metrics.csv")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)
    print(f"\nAll results saved to: {save_dir}/")
    print("  - embeddings_tsne.png: t-SNE visualization")
    print("  - embeddings_pca.png: PCA visualization")
    print("  - confusion_matrix.png: Confusion matrix")
    print("  - retrieval_examples.txt: Example retrievals")
    print("  - final_metrics.csv: All metrics")


if __name__ == '__main__':
    main()
