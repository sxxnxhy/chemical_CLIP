"""
Inference script for Chemical CLIP model.
Use trained model for:
1. Zero-shot classification with text queries
2. Cross-modal retrieval (Raman ↔ MS)
3. Chemical similarity search
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer

import config_clip as config
from model_clip import ChemicalCLIP


class ChemicalCLIPInference:
    """Inference interface for Chemical CLIP."""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        print(f"Loading model from: {checkpoint_path}")
        self.model = ChemicalCLIP().to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_ENCODER['model_name'])
        
        print(f"✓ Model loaded (epoch {checkpoint['epoch']})")
        print(f"  Device: {self.device}")
    
    @torch.no_grad()
    def encode_text(self, text):
        """
        Encode text description to embedding.
        
        Args:
            text: str or list of str
        Returns:
            embeddings: [1, 512] or [n, 512]
        """
        if isinstance(text, str):
            text = [text]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=config.TEXT_ENCODER['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Encode
        embeddings = self.model.encode_text(input_ids, attention_mask)
        embeddings = F.normalize(embeddings, dim=-1)
        
        return embeddings
    
    @torch.no_grad()
    def encode_spectrum(self, spectrum, modality='raman'):
        """
        Encode spectrum to embedding.
        
        Args:
            spectrum: numpy array [4096] or list of arrays (for MS)
            modality: 'raman' or 'ms'
        Returns:
            embedding: [512]
        """
        # Convert to list of tensors
        if isinstance(spectrum, np.ndarray):
            spectra_list = [torch.from_numpy(spectrum).float()]
        else:
            spectra_list = [torch.from_numpy(s).float() for s in spectrum]
        
        # Encode
        embedding = self.model.encode_spectra(spectra_list, modality)
        embedding = F.normalize(embedding, dim=-1)
        
        return embedding
    
    @torch.no_grad()
    def compute_similarity(self, emb1, emb2):
        """Compute cosine similarity between embeddings."""
        return (emb1 * emb2).sum().item()
    
    def zero_shot_classify(self, spectrum, modality, candidate_texts):
        """
        Zero-shot classification: find best matching text.
        
        Args:
            spectrum: numpy array or list of arrays
            modality: 'raman' or 'ms'
            candidate_texts: list of text descriptions
        Returns:
            best_idx: index of best matching text
            scores: similarity scores for all candidates
        """
        # Encode spectrum
        spec_emb = self.encode_spectrum(spectrum, modality)
        
        # Encode texts
        text_embs = self.encode_text(candidate_texts)
        
        # Compute similarities
        similarities = (spec_emb @ text_embs.T).squeeze().cpu().numpy()
        
        best_idx = similarities.argmax()
        
        return best_idx, similarities
    
    def cross_modal_retrieval(self, query_spectrum, query_modality, database_spectra, database_modalities, top_k=5):
        """
        Cross-modal retrieval: find similar spectra in database.
        
        Args:
            query_spectrum: numpy array or list
            query_modality: 'raman' or 'ms'
            database_spectra: list of spectra
            database_modalities: list of modalities
            top_k: number of results to return
        Returns:
            top_indices: indices of top-k matches
            top_scores: similarity scores
        """
        # Encode query
        query_emb = self.encode_spectrum(query_spectrum, query_modality)
        
        # Encode database
        db_embs = []
        for spec, mod in zip(database_spectra, database_modalities):
            emb = self.encode_spectrum(spec, mod)
            db_embs.append(emb)
        
        db_embs = torch.stack(db_embs)
        
        # Compute similarities
        similarities = (query_emb @ db_embs.T).cpu().numpy()
        
        # Top-k
        top_indices = similarities.argsort()[-top_k:][::-1]
        top_scores = similarities[top_indices]
        
        return top_indices, top_scores


def demo_zero_shot_classification():
    """Demo: Zero-shot classification."""
    print("\n" + "="*80)
    print("DEMO 1: Zero-shot Classification")
    print("="*80)
    
    # Load model
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if not os.path.exists(checkpoint_path):
        print("❌ Model checkpoint not found. Please train the model first.")
        return
    
    inferencer = ChemicalCLIPInference(checkpoint_path)
    
    # Create dummy spectrum (in practice, load from CSV)
    print("\nCreating synthetic spectrum...")
    spectrum = np.random.randn(config.COMMON_LENGTH).astype(np.float32)
    modality = 'raman'
    
    # Candidate texts
    candidate_texts = [
        "A Raman spectrum of DMMP (Dimethyl methylphosphonate), an organophosphorus compound and nerve agent simulant.",
        "A Raman spectrum of 2-CEES (2-Chloroethyl ethyl sulfide), a sulfur mustard simulant.",
        "A Raman spectrum of 2-CEPS (2-Chloroethyl phenyl sulfide), a chemical warfare agent simulant.",
        "A Raman spectrum of 4-nitrophenol, a nitroaromatic compound."
    ]
    
    # Classify
    print("\nClassifying spectrum...")
    best_idx, scores = inferencer.zero_shot_classify(spectrum, modality, candidate_texts)
    
    print("\nResults:")
    for i, (text, score) in enumerate(zip(candidate_texts, scores)):
        marker = "✓" if i == best_idx else " "
        class_name = config.CLASSES[i]
        print(f"  [{marker}] {class_name:15s}: {score:.4f}")
        print(f"      \"{text[:60]}...\"")
    
    print(f"\n✓ Best match: {config.CLASSES[best_idx]}")


def demo_text_query():
    """Demo: Text-based query."""
    print("\n" + "="*80)
    print("DEMO 2: Text-based Query")
    print("="*80)
    
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if not os.path.exists(checkpoint_path):
        print("❌ Model checkpoint not found. Please train the model first.")
        return
    
    inferencer = ChemicalCLIPInference(checkpoint_path)
    
    # Text queries
    queries = [
        "nerve agent simulant",
        "sulfur mustard",
        "organophosphorus compound",
        "nitroaromatic compound"
    ]
    
    # Database texts (known chemicals)
    database_texts = [
        "A Raman spectrum of DMMP, an organophosphorus compound and nerve agent simulant.",
        "A Raman spectrum of 2-CEES, a sulfur mustard simulant.",
        "A Raman spectrum of 4-nitrophenol, a nitroaromatic compound."
    ]
    
    print("\nSearching database for text queries...\n")
    
    for query in queries:
        print(f"Query: \"{query}\"")
        
        query_emb = inferencer.encode_text(query)
        db_embs = inferencer.encode_text(database_texts)
        
        similarities = (query_emb @ db_embs.T).squeeze().cpu().numpy()
        best_idx = similarities.argmax()
        
        print(f"  → Best match: {database_texts[best_idx][:60]}...")
        print(f"     (similarity: {similarities[best_idx]:.4f})\n")


def demo_embedding_similarity():
    """Demo: Compute embedding similarities."""
    print("\n" + "="*80)
    print("DEMO 3: Embedding Similarity Matrix")
    print("="*80)
    
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    if not os.path.exists(checkpoint_path):
        print("❌ Model checkpoint not found. Please train the model first.")
        return
    
    inferencer = ChemicalCLIPInference(checkpoint_path)
    
    # Generate text embeddings for all classes
    texts = [config.generate_text_description(cls, 'raman') for cls in config.CLASSES]
    
    print("\nComputing pairwise similarities between chemical descriptions...\n")
    
    text_embs = inferencer.encode_text(texts)
    similarity_matrix = (text_embs @ text_embs.T).cpu().numpy()
    
    # Print matrix
    print("Similarity Matrix:")
    print("                   ", end="")
    for cls in config.CLASSES:
        print(f"{cls[:8]:>8s}", end=" ")
    print()
    
    for i, cls1 in enumerate(config.CLASSES):
        print(f"{cls1[:18]:18s}", end=" ")
        for j, cls2 in enumerate(config.CLASSES):
            sim = similarity_matrix[i, j]
            print(f"{sim:8.4f}", end=" ")
        print()
    
    print("\nNote: Diagonal = 1.0 (self-similarity)")
    print("      Higher values = more similar chemicals")


def main():
    """Run all demos."""
    print("="*80)
    print("CHEMICAL CLIP INFERENCE DEMOS")
    print("="*80)
    print("\nThese demos show how to use the trained model for:")
    print("  1. Zero-shot classification")
    print("  2. Text-based queries")
    print("  3. Chemical similarity analysis")
    
    try:
        demo_zero_shot_classification()
        demo_text_query()
        demo_embedding_similarity()
        
        print("\n" + "="*80)
        print("ALL DEMOS COMPLETED!")
        print("="*80)
        print("\nYou can now use ChemicalCLIPInference class in your own code:")
        print("  from inference_clip import ChemicalCLIPInference")
        print("  inferencer = ChemicalCLIPInference('models/best_model.pt')")
        print("  embedding = inferencer.encode_spectrum(spectrum, 'raman')")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
