import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
import config_clip as config


def load_ms_folder(ms_folder):
    """Load all MS CSV files in a folder and normalize them together.
    Returns a list of normalized spectra (one per CSV file)."""
    ms_files = glob.glob(os.path.join(ms_folder, '*.csv'))
    if len(ms_files) == 0:
        return []
    
    common_mz = np.linspace(config.MS_X_MIN, config.MS_X_MAX, config.COMMON_LENGTH)
    all_spectra = []
    
    # Load and interpolate all files
    for ms_file in ms_files:
        try:
            data = np.loadtxt(ms_file, delimiter=',', dtype=np.float32, skiprows=1)
            if data.ndim == 2 and data.shape[1] >= 3:
                mz = data[:, 1]
                intensity = data[:, 2]
                intensity_aligned = np.interp(common_mz, mz, intensity, left=0.0, right=0.0)
                all_spectra.append(intensity_aligned)
        except:
            continue
    
    if len(all_spectra) == 0:
        return []
    
    # Normalize all spectra together using global min/max
    stacked = np.stack(all_spectra, axis=0)
    global_min = stacked.min()
    global_max = stacked.max()
    
    if global_max - global_min > 1e-10:
        normalized = (stacked - global_min) / (global_max - global_min)
    else:
        normalized = stacked
    
    # Return list of individual normalized spectra
    return [spec.astype(np.float32) for spec in normalized]


def load_raman(filepath):
    """Load and preprocess a single Raman spectrum."""
    try:
        data = np.loadtxt(filepath, delimiter=',', dtype=np.float32)
        if data.ndim == 1:
            y = data
            x = np.arange(len(y), dtype=np.float32)
        else:
            x = data[:, 0]
            y = data[:, 1]
        
        common_x = np.linspace(config.RAMAN_X_MIN, config.RAMAN_X_MAX, config.COMMON_LENGTH)
        y_aligned = np.interp(common_x, x, y, left=0.0, right=0.0)
        
        y_min, y_max = y_aligned.min(), y_aligned.max()
        y_normalized = (y_aligned - y_min) / (y_max - y_min + 1e-10)
        
        return y_normalized.astype(np.float32)
    except:
        return None


def load_all_data():
    """Load Raman and MS data with labels and modality information."""
    all_data = []
    all_labels = []
    all_modalities = []  # 'raman' or 'ms'
    all_class_names = []  # Store class name for text generation
    
    # Mapping from config class names to folder names
    class_to_folder = {
        "2-CEES": "CEES",
        "2-CEPS": "CEPS",
        "DMMP": "DMMP",
        "4-nitrophenol": "4NP"
    }
    
    for class_idx, class_name in enumerate(config.CLASSES):
        print(f"Loading {class_name}...")
        folder_name = class_to_folder[class_name]
        
        # Load Raman data as single spectra
        raman_class_dir = os.path.join(config.RAMAN_DIR, folder_name)
        if os.path.exists(raman_class_dir):
            raman_files = [f for f in os.listdir(raman_class_dir) if f.endswith('.csv')]
            
            # Apply sampling if USE_RAMAN_SUBSET is True
            if config.USE_RAMAN_SUBSET:
                np.random.seed(42)  # For reproducibility
                num_samples = max(1, int(len(raman_files) * config.RAMAN_SUBSET_RATIO))
                raman_files = np.random.choice(raman_files, size=num_samples, replace=False).tolist()
                print(f"  Using {num_samples}/{len(os.listdir(raman_class_dir))} Raman files for {class_name}")
            
            for filename in raman_files:
                filepath = os.path.join(raman_class_dir, filename)
                spectrum = load_raman(filepath)
                if spectrum is not None:
                    all_data.append([spectrum])  # Wrap in list for consistency
                    all_labels.append(class_idx)
                    all_modalities.append('raman')
                    all_class_names.append(class_name)
        
        # Load MS data as lists of spectra (one list per folder)
        ms_class_dir = os.path.join(config.GCMS_MS_DIR, folder_name)
        if os.path.exists(ms_class_dir):
            for subfolder_name in os.listdir(ms_class_dir):
                subfolder_path = os.path.join(ms_class_dir, subfolder_name)
                if os.path.isdir(subfolder_path):
                    spectra_list = load_ms_folder(subfolder_path)
                    if len(spectra_list) > 0:
                        all_data.append(spectra_list)
                        all_labels.append(class_idx)
                        all_modalities.append('ms')
                        all_class_names.append(class_name)
    
    print(f"Loaded: {len(all_data)} samples total")
    raman_count = sum(1 for m in all_modalities if m == 'raman')
    ms_count = sum(1 for m in all_modalities if m == 'ms')
    print(f"  Raman: {raman_count}, MS: {ms_count}")
    
    return all_data, np.array(all_labels), all_modalities, all_class_names


class CLIPDataset(Dataset):
    """Dataset for CLIP training with spectral data and text descriptions."""
    
    def __init__(self, data, labels, modalities, class_names, tokenizer):
        """
        Args:
            data: List of lists (each inner list contains 1+ spectra)
            labels: numpy array of class labels
            modalities: list of modality strings ('raman' or 'ms')
            class_names: list of class names for each sample
            tokenizer: HuggingFace tokenizer for text encoding
        """
        self.data = data
        self.labels = torch.from_numpy(labels).long()
        self.modalities = modalities
        self.class_names = class_names
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Get spectral data
        spec_list = self.data[idx]
        spec_tensors = [torch.from_numpy(spec).float() for spec in spec_list]
        
        # Generate text description
        text = config.generate_text_description(
            self.class_names[idx], 
            self.modalities[idx]
        )
        
        # Tokenize text
        text_encoding = self.tokenizer(
            text,
            max_length=config.TEXT_ENCODER['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'spectra': spec_tensors,  # List of tensors
            'modality': self.modalities[idx],  # 'raman' or 'ms'
            'label': self.labels[idx],
            'input_ids': text_encoding['input_ids'].squeeze(0),
            'attention_mask': text_encoding['attention_mask'].squeeze(0),
            'text': text  # For debugging
        }


def collate_clip_batch(batch):
    """Custom collate function for CLIP training."""
    spectra_lists = []
    modalities = []
    labels = []
    input_ids = []
    attention_masks = []
    texts = []
    
    for item in batch:
        spectra_lists.append(item['spectra'])
        modalities.append(item['modality'])
        labels.append(item['label'])
        input_ids.append(item['input_ids'])
        attention_masks.append(item['attention_mask'])
        texts.append(item['text'])
    
    labels_batch = torch.stack(labels)
    input_ids_batch = torch.stack(input_ids)
    attention_masks_batch = torch.stack(attention_masks)
    
    return {
        'spectra': spectra_lists,  # List of lists of tensors
        'modalities': modalities,  # List of strings
        'labels': labels_batch,
        'input_ids': input_ids_batch,
        'attention_mask': attention_masks_batch,
        'texts': texts
    }


def prepare_clip_dataloaders():
    """Prepare train and validation dataloaders for CLIP training."""
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_ENCODER['model_name'])
    
    # Load data
    all_data, all_labels, all_modalities, all_class_names = load_all_data()
    
    # Split into train/val
    indices = np.arange(len(all_labels))
    train_idx, val_idx = train_test_split(
        indices, test_size=config.VAL_SPLIT, random_state=42, 
        stratify=all_labels
    )
    
    # Create datasets
    train_dataset = CLIPDataset(
        [all_data[i] for i in train_idx],
        all_labels[train_idx],
        [all_modalities[i] for i in train_idx],
        [all_class_names[i] for i in train_idx],
        tokenizer
    )
    
    val_dataset = CLIPDataset(
        [all_data[i] for i in val_idx],
        all_labels[val_idx],
        [all_modalities[i] for i in val_idx],
        [all_class_names[i] for i in val_idx],
        tokenizer
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True,
        collate_fn=collate_clip_batch,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False,
        collate_fn=collate_clip_batch,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    return train_loader, val_loader, tokenizer


if __name__ == '__main__':
    # Test the dataset
    print("Testing CLIP dataset...")
    train_loader, val_loader, tokenizer = prepare_clip_dataloaders()
    
    print("\nTesting first batch...")
    batch = next(iter(train_loader))
    
    print(f"Batch size: {len(batch['spectra'])}")
    print(f"First sample modality: {batch['modalities'][0]}")
    print(f"First sample label: {batch['labels'][0]}")
    print(f"Number of spectra in first sample: {len(batch['spectra'][0])}")
    print(f"First spectrum shape: {batch['spectra'][0][0].shape}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"First text: {batch['texts'][0]}")
    print("\nDataset test passed!")
