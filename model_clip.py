import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import config_clip as config


class SpectralAttention(nn.Module):
    """Self-attention module for spectral features to focus on important peaks."""
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv1d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        """
        Args:
            x: [batch, channels, length]
        Returns:
            [batch, channels, length] with attention applied
        """
        batch_size, C, length = x.size()
        
        # Query, Key, Value
        proj_query = self.query(x).view(batch_size, -1, length).permute(0, 2, 1)  # [B, L, C']
        proj_key = self.key(x).view(batch_size, -1, length)  # [B, C', L]
        proj_value = self.value(x).view(batch_size, -1, length)  # [B, C, L]
        
        # Attention scores
        energy = torch.bmm(proj_query, proj_key)  # [B, L, L]
        attention = F.softmax(energy, dim=-1)  # [B, L, L]
        
        # Apply attention
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # [B, C, L]
        out = self.gamma * out + x  # Residual connection with learnable weight
        
        return out


class SpectralEncoder(nn.Module):
    """1D CNN Encoder with Attention and L2 Normalization for spectral data."""
    
    def __init__(self, encoder_config, embedding_dim):
        super().__init__()
        
        layers = []
        in_channels = encoder_config['input_channels']
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(zip(
            encoder_config['channels'],
            encoder_config['kernel_sizes'],
            encoder_config['pool_sizes']
        )):
            # Convolutional block
            layers.append(nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2))
            layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(pool_size))
            layers.append(nn.Dropout(encoder_config['dropout']))
            
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Add attention after conv layers
        final_channels = encoder_config['channels'][-1]
        self.attention = SpectralAttention(final_channels)
        
        # Calculate the output size after convolutions
        test_input = torch.zeros(1, encoder_config['input_channels'], config.COMMON_LENGTH)
        test_output = self.conv_layers(test_input)
        test_output = self.attention(test_output)
        flattened_size = test_output.view(1, -1).shape[1]
        
        # Improved projection head with LayerNorm (better for small batches)
        self.projection = nn.Sequential(
            nn.Linear(flattened_size, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(encoder_config['dropout']),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch, 1, seq_len] - Single spectrum
        Returns:
            [batch, embedding_dim] - L2-normalized embedding vector
        """
        # CNN features
        x = self.conv_layers(x)
        
        # Apply attention to focus on important peaks
        x = self.attention(x)
        
        # Flatten and project
        x = x.view(x.size(0), -1)
        x = self.projection(x)
        
        # L2 normalization: force embeddings onto unit hypersphere
        # This prevents embedding collapse and improves cosine similarity
        x = F.normalize(x, p=2, dim=1)
        
        return x


class TextEncoder(nn.Module):
    """SciBERT-based text encoder."""
    
    def __init__(self, model_name, embedding_dim, freeze_bert):
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Freeze BERT if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_dim = self.bert.config.hidden_size  # 768 for BERT-base
        
        # Projection to embedding space
        self.projection = nn.Sequential(
            nn.Linear(bert_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
        
    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
        Returns:
            [batch, embedding_dim] - Text embedding
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, bert_dim]
        
        # Project to shared embedding space
        text_embedding = self.projection(cls_embedding)
        
        # L2 normalization: same as spectral encoder
        text_embedding = F.normalize(text_embedding, p=2, dim=1)
        
        return text_embedding


class ChemicalCLIP(nn.Module):
    """CLIP model for chemical spectroscopy with dual spectral encoders.
    
    Uses MSE/Cosine loss instead of InfoNCE for stable training on small datasets.
    Text encoder is FROZEN - only spectral encoders are trained.
    """
    
    def __init__(self):
        super().__init__()
        
        # Separate encoders for Raman and MS (TRAINABLE)
        self.raman_encoder = SpectralEncoder(
            config.RAMAN_ENCODER, 
            config.EMBEDDING_DIM
        )
        self.ms_encoder = SpectralEncoder(
            config.MS_ENCODER, 
            config.EMBEDDING_DIM
        )
        
        # Text encoder (SciBERT) - FROZEN
        self.text_encoder = TextEncoder(
            config.TEXT_ENCODER['model_name'],
            config.EMBEDDING_DIM,
            freeze_bert=True  # ALWAYS frozen
        )
        
        # Freeze text encoder completely
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        
    def encode_spectra(self, spectra_list, modality):
        """
        Encode a list of spectra (for MS with multiple files).
        For Raman (single spectrum), the list has length 1.
        For MS (multiple spectra), average the embeddings.
        
        Args:
            spectra_list: List of tensors, each [seq_len]
            modality: 'raman' or 'ms'
        Returns:
            [embedding_dim] - Single embedding vector
        """
        embeddings = []
        
        for spectrum in spectra_list:
            # Add batch and channel dimensions: [1, seq_len] -> [1, 1, seq_len]
            spectrum = spectrum.unsqueeze(0).unsqueeze(0)
            
            # Encode with appropriate encoder
            if modality == 'raman':
                embedding = self.raman_encoder(spectrum)  # [1, embedding_dim]
            elif modality == 'ms':
                embedding = self.ms_encoder(spectrum)  # [1, embedding_dim]
            else:
                raise ValueError(f"Unknown modality: {modality}")
            
            embeddings.append(embedding)
        
        # Stack and average: [num_spectra, 1, embedding_dim] -> [1, embedding_dim]
        embeddings = torch.cat(embeddings, dim=0)  # [num_spectra, embedding_dim]
        avg_embedding = embeddings.mean(dim=0, keepdim=True)  # [1, embedding_dim]
        
        return avg_embedding.squeeze(0)  # [embedding_dim]
    
    def encode_batch_spectra(self, spectra_lists, modalities):
        """
        Encode a batch of spectral samples.
        
        Args:
            spectra_lists: List of lists of tensors (batch of samples)
            modalities: List of modality strings
        Returns:
            [batch, embedding_dim] - Batch of embeddings
        """
        batch_embeddings = []
        
        for spectra_list, modality in zip(spectra_lists, modalities):
            embedding = self.encode_spectra(spectra_list, modality)
            batch_embeddings.append(embedding)
        
        return torch.stack(batch_embeddings)  # [batch, embedding_dim]
    
    def encode_text(self, input_ids, attention_mask):
        """
        Encode text descriptions.
        
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
        Returns:
            [batch, embedding_dim] - Text embeddings
        """
        return self.text_encoder(input_ids, attention_mask)
    
    def forward(self, spectra_lists, modalities, input_ids, attention_mask):
        """
        Forward pass for training.
        
        Args:
            spectra_lists: List of lists of tensors (batch of spectral samples)
            modalities: List of modality strings
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
        Returns:
            Dictionary with predicted (spectral) and target (text) embeddings
        """
        # Encode spectra (TRAINABLE - these are predictions)
        spectral_embeddings = self.encode_batch_spectra(spectra_lists, modalities)
        
        # Encode text (FROZEN - these are targets)
        with torch.no_grad():
            text_embeddings = self.encode_text(input_ids, attention_mask)
        
        return {
            'predicted_spectrum_embeddings': spectral_embeddings,
            'target_text_embeddings': text_embeddings
        }


def compute_loss(predicted_spectrum_embeddings, target_text_embeddings, modalities=None, loss_type=config.LOSS_TYPE):
    """
    Compute alignment loss between L2-normalized spectral and text embeddings.
    Optionally applies modality-specific weights to handle learning difficulty imbalance.
    
    NOTE: Both embeddings are already L2-normalized in their respective encoders.
    This means they lie on the unit hypersphere, making cosine similarity more appropriate.
    
    Args:
        predicted_spectrum_embeddings: [batch, embedding_dim] - L2-normalized, from trainable encoders
        target_text_embeddings: [batch, embedding_dim] - L2-normalized, from frozen text encoder
        modalities: list of modality strings ('raman' or 'ms'), optional for weighted loss
        loss_type: 'mse' or 'cosine' (cosine recommended for normalized embeddings)
    Returns:
        loss: scalar
    """
    if loss_type == 'mse':
        # MSE loss on normalized embeddings (per-sample)
        # Note: Since embeddings are normalized, this is equivalent to 2(1 - cosine_sim)
        losses = ((predicted_spectrum_embeddings - target_text_embeddings) ** 2).sum(dim=-1)  # [batch]
        
    elif loss_type == 'cosine':
        # Cosine similarity loss (better for normalized embeddings)
        # Both are already normalized, so just compute dot product
        cosine_sim = (predicted_spectrum_embeddings * target_text_embeddings).sum(dim=-1)  # [batch]
        
        # Loss: minimize distance (1 - similarity)
        # We want similarity = 1 for all pairs (perfect alignment)
        losses = 1 - cosine_sim  # [batch]
        
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    # Apply modality-specific weights if provided
    if modalities is not None and hasattr(config, 'MODALITY_LOSS_WEIGHTS'):
        weights = torch.tensor([
            config.MODALITY_LOSS_WEIGHTS[m] for m in modalities
        ], device=losses.device, dtype=losses.dtype)
        loss = (losses * weights).mean()
    else:
        loss = losses.mean()
    
    return loss


import numpy as np

if __name__ == '__main__':
    print("Testing ChemicalCLIP model...")
    
    # Create model
    model = ChemicalCLIP()
    print(f"Model created successfully!")
    print(f"Raman encoder parameters: {sum(p.numel() for p in model.raman_encoder.parameters()):,}")
    print(f"MS encoder parameters: {sum(p.numel() for p in model.ms_encoder.parameters()):,}")
    print(f"Text encoder parameters: {sum(p.numel() for p in model.text_encoder.parameters()):,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    batch_size = 4
    
    # Create dummy spectral data
    spectra_lists = [
        [torch.randn(config.COMMON_LENGTH)],  # Raman sample
        [torch.randn(config.COMMON_LENGTH), torch.randn(config.COMMON_LENGTH)],  # MS sample (2 files)
        [torch.randn(config.COMMON_LENGTH)],  # Raman sample
        [torch.randn(config.COMMON_LENGTH), torch.randn(config.COMMON_LENGTH), torch.randn(config.COMMON_LENGTH)],  # MS sample (3 files)
    ]
    modalities = ['raman', 'ms', 'raman', 'ms']
    
    # Create dummy text data
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_ENCODER['model_name'])
    texts = [
        "A Raman spectrum of DMMP",
        "A mass spectrum of 2-CEES",
        "A Raman spectrum of 4-nitrophenol",
        "A mass spectrum of DMMP"
    ]
    text_encoding = tokenizer(
        texts,
        max_length=config.TEXT_ENCODER['max_length'],
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # Forward pass
    outputs = model(spectra_lists, modalities, text_encoding['input_ids'], text_encoding['attention_mask'])
    
    print(f"\nPredicted spectral embeddings shape: {outputs['predicted_spectrum_embeddings'].shape}")
    print(f"Target text embeddings shape: {outputs['target_text_embeddings'].shape}")
    
    # Test loss (both MSE and Cosine)
    mse_loss = compute_loss(outputs['predicted_spectrum_embeddings'], outputs['target_text_embeddings'], loss_type='mse')
    cosine_loss = compute_loss(outputs['predicted_spectrum_embeddings'], outputs['target_text_embeddings'], loss_type='cosine')
    print(f"MSE Loss: {mse_loss.item():.4f}")
    print(f"Cosine Loss: {cosine_loss.item():.4f}")
    
    print("\nModel test passed!")
