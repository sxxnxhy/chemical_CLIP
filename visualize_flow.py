import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(20, 14))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis('off')

# Define colors
color_data = '#E3F2FD'  # Light blue - data
color_trainable = '#FFEBEE'  # Light red - trainable
color_frozen = '#E8F5E9'  # Light green - frozen
color_loss = '#FFF9C4'  # Light yellow - loss
color_embedding = '#F3E5F5'  # Light purple - embedding

# Title
ax.text(10, 13.5, 'Chemical CLIP: Dual-Encoder Architecture Flow', 
        fontsize=24, fontweight='bold', ha='center')
ax.text(10, 12.8, 'Raman & MS Spectroscopy → Unified Chemical Embedding Space via SciBERT', 
        fontsize=14, ha='center', style='italic', color='gray')

# ============================================================================
# SECTION 1: DATA INPUT (Top)
# ============================================================================
ax.text(10, 11.8, '1. DATA INPUT', fontsize=16, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

# Raman Data
raman_box = FancyBboxPatch((0.5, 10.2), 3.5, 1.2, boxstyle="round,pad=0.1", 
                           edgecolor='blue', facecolor=color_data, linewidth=2)
ax.add_patch(raman_box)
ax.text(2.25, 11.0, 'Raman Data', fontsize=12, fontweight='bold', ha='center')
ax.text(2.25, 10.65, '• Single file per sample', fontsize=9, ha='center')
ax.text(2.25, 10.4, '• Shape: [4096]', fontsize=9, ha='center', style='italic')

# MS Data
ms_box = FancyBboxPatch((5, 10.2), 3.5, 1.2, boxstyle="round,pad=0.1", 
                        edgecolor='green', facecolor=color_data, linewidth=2)
ax.add_patch(ms_box)
ax.text(6.75, 11.0, 'MS Data (GC-MS)', fontsize=12, fontweight='bold', ha='center')
ax.text(6.75, 10.65, '• Multiple files per sample', fontsize=9, ha='center')
ax.text(6.75, 10.4, '• Each: [4096]', fontsize=9, ha='center', style='italic')

# Text Description
text_box = FancyBboxPatch((11.5, 10.2), 7.5, 1.2, boxstyle="round,pad=0.1", 
                          edgecolor='purple', facecolor=color_data, linewidth=2)
ax.add_patch(text_box)
ax.text(15.25, 11.0, 'Text Description (Same for both modalities)', 
        fontsize=12, fontweight='bold', ha='center')
ax.text(15.25, 10.6, 'Example: "A Raman spectrum of DMMP (Dimethyl methylphosphonate),', 
        fontsize=8, ha='center')
ax.text(15.25, 10.35, 'an organophosphorus compound and nerve agent simulant, formula C3H9O3P."', 
        fontsize=8, ha='center')

# ============================================================================
# SECTION 2: ENCODERS
# ============================================================================
ax.text(10, 9.3, '2. DUAL SPECTRAL ENCODERS (TRAINABLE) + TEXT ENCODER (FROZEN)', 
        fontsize=16, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

# Arrows from data to encoders
arrow1 = FancyArrowPatch((2.25, 10.2), (2.25, 8.8), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='blue')
ax.add_patch(arrow1)

arrow2 = FancyArrowPatch((6.75, 10.2), (6.75, 8.8), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='green')
ax.add_patch(arrow2)

arrow3 = FancyArrowPatch((15.25, 10.2), (15.25, 8.8), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='purple')
ax.add_patch(arrow3)

# Raman Encoder
raman_encoder = FancyBboxPatch((0.5, 6.5), 3.5, 2.2, boxstyle="round,pad=0.1", 
                               edgecolor='red', facecolor=color_trainable, linewidth=3)
ax.add_patch(raman_encoder)
ax.text(2.25, 8.3, '🔥 Raman Encoder', fontsize=12, fontweight='bold', ha='center', color='red')
ax.text(2.25, 7.95, '(TRAINABLE)', fontsize=10, fontweight='bold', ha='center', color='red')
ax.text(2.25, 7.6, '1D CNN:', fontsize=9, ha='center')
ax.text(2.25, 7.35, 'Conv+BN+ReLU+Pool', fontsize=8, ha='center')
ax.text(2.25, 7.1, '[64→128→256→512]', fontsize=8, ha='center', style='italic')
ax.text(2.25, 6.85, '↓ Projection', fontsize=8, ha='center')
ax.text(2.25, 6.6, 'Output: [512]', fontsize=9, ha='center', fontweight='bold')

# MS Encoder
ms_encoder = FancyBboxPatch((5, 6.5), 3.5, 2.2, boxstyle="round,pad=0.1", 
                            edgecolor='red', facecolor=color_trainable, linewidth=3)
ax.add_patch(ms_encoder)
ax.text(6.75, 8.3, '🔥 MS Encoder', fontsize=12, fontweight='bold', ha='center', color='red')
ax.text(6.75, 7.95, '(TRAINABLE)', fontsize=10, fontweight='bold', ha='center', color='red')
ax.text(6.75, 7.6, '1D CNN:', fontsize=9, ha='center')
ax.text(6.75, 7.35, 'Conv+BN+ReLU+Pool', fontsize=8, ha='center')
ax.text(6.75, 7.1, '[64→128→256→512]', fontsize=8, ha='center', style='italic')
ax.text(6.75, 6.85, '↓ Mean pooling if multiple files', fontsize=8, ha='center')
ax.text(6.75, 6.6, 'Output: [512]', fontsize=9, ha='center', fontweight='bold')

# Text Encoder (SciBERT)
text_encoder = FancyBboxPatch((11.5, 6.5), 7.5, 2.2, boxstyle="round,pad=0.1", 
                              edgecolor='darkgreen', facecolor=color_frozen, linewidth=3)
ax.add_patch(text_encoder)
ax.text(15.25, 8.3, '❄️ Text Encoder (SciBERT)', fontsize=12, fontweight='bold', ha='center', color='darkgreen')
ax.text(15.25, 7.95, '(FROZEN - NOT TRAINABLE)', fontsize=10, fontweight='bold', ha='center', color='darkgreen')
ax.text(15.25, 7.6, 'Model: allenai/scibert_scivocab_cased', fontsize=8, ha='center', style='italic')
ax.text(15.25, 7.35, 'BERT [CLS] token → [768]', fontsize=9, ha='center')
ax.text(15.25, 7.1, '↓ Projection (frozen)', fontsize=8, ha='center')
ax.text(15.25, 6.85, 'Output: [512]', fontsize=9, ha='center', fontweight='bold')
ax.text(15.25, 6.6, '⚠️ No gradient flow!', fontsize=8, ha='center', color='darkgreen', fontweight='bold')

# ============================================================================
# SECTION 3: EMBEDDINGS
# ============================================================================
ax.text(10, 5.7, '3. EMBEDDING SPACE', fontsize=16, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

# Arrows to embeddings
arrow4 = FancyArrowPatch((2.25, 6.5), (2.25, 5.2), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='red')
ax.add_patch(arrow4)

arrow5 = FancyArrowPatch((6.75, 6.5), (6.75, 5.2), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='red')
ax.add_patch(arrow5)

arrow6 = FancyArrowPatch((15.25, 6.5), (15.25, 5.2), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='darkgreen')
ax.add_patch(arrow6)

# Predicted Embeddings
pred_box = FancyBboxPatch((0.5, 4.0), 8, 1.0, boxstyle="round,pad=0.1", 
                          edgecolor='red', facecolor=color_embedding, linewidth=2)
ax.add_patch(pred_box)
ax.text(4.5, 4.7, 'Predicted Spectral Embeddings', fontsize=11, fontweight='bold', ha='center')
ax.text(4.5, 4.4, '[batch, 512] - Trainable', fontsize=9, ha='center', style='italic')
ax.text(4.5, 4.15, '(Raman or MS, depending on sample)', fontsize=8, ha='center')

# Target Embeddings
target_box = FancyBboxPatch((11.5, 4.0), 7.5, 1.0, boxstyle="round,pad=0.1", 
                            edgecolor='darkgreen', facecolor=color_embedding, linewidth=2)
ax.add_patch(target_box)
ax.text(15.25, 4.7, 'Target Text Embeddings', fontsize=11, fontweight='bold', ha='center')
ax.text(15.25, 4.4, '[batch, 512] - Frozen', fontsize=9, ha='center', style='italic')
ax.text(15.25, 4.15, '(Chemical knowledge from SciBERT)', fontsize=8, ha='center')

# ============================================================================
# SECTION 4: LOSS COMPUTATION
# ============================================================================
ax.text(10, 3.2, '4. LOSS COMPUTATION (MSE or Cosine)', fontsize=16, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

# Arrows to loss
arrow7 = FancyArrowPatch((4.5, 4.0), (8.5, 2.5), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='red', linestyle='dashed')
ax.add_patch(arrow7)

arrow8 = FancyArrowPatch((15.25, 4.0), (11.5, 2.5), arrowstyle='->', 
                         mutation_scale=20, linewidth=2, color='darkgreen', linestyle='dashed')
ax.add_patch(arrow8)

# Loss box
loss_box = FancyBboxPatch((7.5, 1.2), 5, 1.2, boxstyle="round,pad=0.1", 
                          edgecolor='orange', facecolor=color_loss, linewidth=3)
ax.add_patch(loss_box)
ax.text(10, 2.1, '⚠️ NO InfoNCE! Use Simple Loss:', fontsize=11, fontweight='bold', ha='center')
ax.text(10, 1.8, 'MSE: || predicted - target ||²', fontsize=9, ha='center')
ax.text(10, 1.55, 'OR', fontsize=8, ha='center', fontweight='bold')
ax.text(10, 1.3, 'Cosine: 1 - cos(predicted, target)', fontsize=9, ha='center')

# ============================================================================
# SECTION 5: GRADIENT FLOW
# ============================================================================
ax.text(10, 0.4, '5. GRADIENT FLOW', fontsize=16, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

# Backward arrows
backward1 = FancyArrowPatch((8.5, 1.2), (2.25, 0.1), arrowstyle='->', 
                           mutation_scale=20, linewidth=3, color='red', linestyle='solid')
ax.add_patch(backward1)
ax.text(5, 0.6, '✓ Gradient flows back', fontsize=9, color='red', fontweight='bold')

backward2 = FancyArrowPatch((11.5, 1.2), (6.75, 0.1), arrowstyle='->', 
                           mutation_scale=20, linewidth=3, color='red', linestyle='solid')
ax.add_patch(backward2)

# No gradient to text encoder
no_grad = FancyArrowPatch((11.5, 1.2), (15.25, 0.1), arrowstyle='->',
                         mutation_scale=20, linewidth=3, color='gray', linestyle='dotted')
ax.add_patch(no_grad)
ax.text(13.5, 0.6, '✗ NO gradient!', fontsize=9, color='darkgreen', fontweight='bold')

# Bottom boxes
raman_update = FancyBboxPatch((0.5, -0.7), 3.5, 0.6, boxstyle="round,pad=0.05", 
                              edgecolor='red', facecolor=color_trainable, linewidth=2)
ax.add_patch(raman_update)
ax.text(2.25, -0.25, '✓ Raman Encoder', fontsize=9, ha='center', fontweight='bold')
ax.text(2.25, -0.5, 'Updated by optimizer', fontsize=7, ha='center')

ms_update = FancyBboxPatch((5, -0.7), 3.5, 0.6, boxstyle="round,pad=0.05", 
                           edgecolor='red', facecolor=color_trainable, linewidth=2)
ax.add_patch(ms_update)
ax.text(6.75, -0.25, '✓ MS Encoder', fontsize=9, ha='center', fontweight='bold')
ax.text(6.75, -0.5, 'Updated by optimizer', fontsize=7, ha='center')

text_frozen = FancyBboxPatch((11.5, -0.7), 7.5, 0.6, boxstyle="round,pad=0.05", 
                             edgecolor='darkgreen', facecolor=color_frozen, linewidth=2)
ax.add_patch(text_frozen)
ax.text(15.25, -0.25, '✗ Text Encoder (SciBERT)', fontsize=9, ha='center', fontweight='bold')
ax.text(15.25, -0.5, 'FROZEN - Not in optimizer', fontsize=7, ha='center')

# ============================================================================
# KEY INSIGHTS (Right side)
# ============================================================================
insights_box = FancyBboxPatch((0.3, -2.5), 19.4, 1.6, boxstyle="round,pad=0.15", 
                              edgecolor='black', facecolor='lightyellow', linewidth=2)
ax.add_patch(insights_box)

ax.text(10, -0.95, '🎯 KEY INSIGHTS & TRAINING STRATEGY', 
        fontsize=13, fontweight='bold', ha='center')

insights_text = """
• Dual Encoders: Separate CNN encoders for Raman (single file) and MS (multiple files → averaged)
• Text Encoder: SciBERT provides chemical knowledge as FIXED TARGETS (not trained)
• Loss: Simple MSE or Cosine loss (NOT InfoNCE) - stable for small datasets
• Optimizer: Only includes Raman & MS encoder parameters (Text encoder excluded)
• Result: Spectral data (Raman/MS) learns to align to chemical text embeddings
• Unified Space: Both modalities mapped to same 512-dim embedding space via chemical descriptions
"""

y_pos = -1.4
for line in insights_text.strip().split('\n'):
    ax.text(0.8, y_pos, line.strip(), fontsize=8, ha='left', family='monospace')
    y_pos -= 0.18

# Add legend
legend_elements = [
    mpatches.Patch(facecolor=color_trainable, edgecolor='red', label='Trainable Components', linewidth=2),
    mpatches.Patch(facecolor=color_frozen, edgecolor='darkgreen', label='Frozen Components', linewidth=2),
    mpatches.Patch(facecolor=color_loss, edgecolor='orange', label='Loss Computation', linewidth=2),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10, 
         bbox_to_anchor=(0.98, -0.15), framealpha=0.9)

plt.tight_layout()
plt.savefig('/home/syoo/code/chemical_CLIP/CLIP_Architecture_Flow.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Flow diagram saved to: /home/syoo/code/chemical_CLIP/CLIP_Architecture_Flow.png")
plt.close()

print("\n" + "="*80)
print("ARCHITECTURE SUMMARY")
print("="*80)
print("\n1. DATA FLOW:")
print("   - Raman: Single CSV file → [4096] → Raman Encoder")
print("   - MS: Multiple CSV files → Each [4096] → MS Encoder → Mean pooling")
print("   - Text: Chemical description → SciBERT Tokenizer → [seq_len]")
print("\n2. ENCODERS:")
print("   - Raman Encoder: 1D CNN [64→128→256→512] → Projection → [512] (TRAINABLE)")
print("   - MS Encoder: 1D CNN [64→128→256→512] → Projection → [512] (TRAINABLE)")
print("   - Text Encoder: SciBERT → [CLS] → Projection → [512] (FROZEN)")
print("\n3. EMBEDDING SPACE:")
print("   - Predicted: [batch, 512] from Raman/MS encoder (trainable)")
print("   - Target: [batch, 512] from SciBERT (frozen, provides chemical knowledge)")
print("\n4. LOSS:")
print("   - MSE: || predicted - target ||²")
print("   - OR Cosine: 1 - cos(predicted, target)")
print("   - NO InfoNCE (too unstable for small datasets)")
print("\n5. OPTIMIZATION:")
print("   - Optimizer ONLY contains: Raman Encoder + MS Encoder parameters")
print("   - Text Encoder: Completely frozen, NOT in optimizer")
print("   - Gradient flows back only to spectral encoders")
print("\n6. RESULT:")
print("   - Raman and MS learn to produce embeddings similar to chemical text embeddings")
print("   - Unified 512-dim space where similar chemicals are close together")
print("   - Can do: Cross-modal retrieval, Zero-shot classification, Similarity search")
print("="*80)
