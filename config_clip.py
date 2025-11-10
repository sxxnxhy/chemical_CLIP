# CLIP Configuration for Chemical Spectroscopy

# Data configuration
BASE_DATA_DIR = './data'

CLASSES = [
    "2-CEES", "2-CEPS", "DMMP"
]

# Directory paths
# GCMS_MS_DIR = './data/MS/MS_single_class_real_4-NP_augmented'
# RAMAN_DIR = './data/Raman/Raman_single_class_real'

GCMS_MS_DIR = './data/MS/MS_single_class_generated'
RAMAN_DIR = './data/Raman/Raman_single_class_generated'

# Data preprocessing parameters
COMMON_LENGTH = 4096  # Both Raman and MS interpolated to this length

# Data sampling (for imbalanced experiments)
USE_RAMAN_SUBSET = True  # If True, use only 5% of Raman data
RAMAN_SUBSET_RATIO = 0.01  # Fraction of Raman data to use when USE_RAMAN_SUBSET=True

# Raman X-axis range 
RAMAN_X_MIN = 300.0    
RAMAN_X_MAX = 3400.0  

# MS (Mass Spectrometry) range
MS_X_MIN = 40.0    
MS_X_MAX = 300.0   

# Chemical information for text generation (ENHANCED for better discrimination)
CHEMICAL_INFO = {
    "2-CEES": {
        "full_name": "2-Chloroethyl ethyl sulfide",
        "formula": "C4H9ClS",
        "mol_weight": "124.6",
        "category": "aliphatic sulfide",
        "functional_groups": "chloroalkyl, thioether",
        "key_features": "vesicant blister agent simulant, ethyl substituent, simple aliphatic chain",
        "spectral_features": "C-S stretching, C-Cl bond, no aromatic signals",
        "toxicity": "skin vesicant, sulfur mustard analog",
        "physical": "colorless to pale yellow liquid, garlic-like odor"
    },
    "2-CEPS": {
        "full_name": "2-Chloroethyl phenyl sulfide",
        "formula": "C8H9ClS",
        "mol_weight": "172.7",
        "category": "aromatic sulfide",
        "functional_groups": "chloroalkyl, aryl thioether, benzene ring",
        "key_features": "chemical warfare agent simulant, phenyl substituent, aromatic compound",
        "spectral_features": "aromatic C-H stretching, benzene ring vibrations, conjugated system",
        "toxicity": "CWA simulant, aromatic sulfide derivative",
        "physical": "crystalline solid, benzene derivative structure"
    },
    "DMMP": {
        "full_name": "Dimethyl methylphosphonate",
        "formula": "C3H9O3P",
        "mol_weight": "124.1",
        "category": "organophosphate ester",
        "functional_groups": "phosphonate, methoxy groups, P=O double bond",
        "key_features": "nerve agent simulant, organophosphorus compound, sarin analog",
        "spectral_features": "strong P=O stretching, P-O-C bonds, methyl groups on phosphorus",
        "toxicity": "acetylcholinesterase inhibitor simulant, G-series nerve agent analog",
        "physical": "clear liquid, phosphorus-containing compound, non-aromatic"
    },
    "4-nitrophenol": {
        "full_name": "4-Nitrophenol (para-nitrophenol)",
        "formula": "C6H5NO3",
        "mol_weight": "139.1",
        "category": "nitroaromatic phenol",
        "functional_groups": "nitro group, phenolic hydroxyl, para-substituted benzene",
        "key_features": "yellow crystalline solid, acidic phenol, electron-withdrawing nitro group",
        "spectral_features": "strong NO2 symmetric and asymmetric stretching, aromatic ring modes, O-H stretching",
        "toxicity": "moderately toxic, phenolic compound, environmental pollutant",
        "physical": "bright yellow crystals, weakly acidic, conjugated aromatic system"
    }
}

# Focused text descriptions: Name + Formula + GCMS features + Raman features
def generate_text_description(class_name, modality=None):
    """
    Generate focused text descriptions with only essential information:
    - Chemical name and formula
    - GCMS/Mass spectrum characteristics
    - Raman spectroscopy characteristics
    
    Args:
        class_name: One of CLASSES
        modality: 'raman' or 'ms' (IGNORED - modality-agnostic)
    Returns:
        Text description with name, formula, GCMS features, and Raman features
    """
    
    if class_name == "2-CEES":
        text = (
            "2-CEES, C4H9ClS (MW 124.6). Mustard vesicant simulant. "
            "MS: m/z 124, 89, 75. Aliphatic sulfide with chlorine isotope. "
            "Raman: C-S 700 cm⁻¹, C-Cl 650 cm⁻¹, aliphatic C-H 2900-3000 cm⁻¹. No aromatic."
        )
    
    elif class_name == "2-CEPS":
        text = (
            "2-CEPS, C8H9ClS (MW 172.7). Aromatic mustard vesicant simulant. "
            "MS: m/z 172-174, 137, 109, 77 (phenyl). Aromatic sulfide with chlorine. "
            "Raman: aromatic C-H 3050-3100 cm⁻¹, ring breathing 1000 cm⁻¹, aromatic 1585-1600 cm⁻¹, C-S 1080 cm⁻¹."
        )
    
    elif class_name == "DMMP":
        text = (
            "DMMP, C3H9O3P (MW 124.1). Sarin nerve agent simulant. "
            "MS: m/z 124, 109, 94, 79, 47. Organophosphate pattern. "
            "Raman: strong P=O 1200-1300 cm⁻¹, P-O-C 800-900 cm⁻¹, P-CH3 700 cm⁻¹. No aromatic."
        )
    
    elif class_name == "4-nitrophenol":
        text = (
            "4-nitrophenol, C6H5NO3 (MW 139.1). Environmental pollutant, NOT CWA simulant. "
            "MS: m/z 139, 109, 93, 81, 65. Nitroaromatic pattern. "
            "Raman: strong NO2 1340 cm⁻¹, NO2 asymmetric 1520 cm⁻¹, aromatic 1600 cm⁻¹, O-H 3300 cm⁻¹."
        )
    
    else:
        raise ValueError(f"Unknown class: {class_name}")
    
    return text


# Model architecture
EMBEDDING_DIM = 512  # Shared embedding space dimension

# Raman Encoder (1D CNN)
RAMAN_ENCODER = {
    'input_channels': 1,
    'channels': [64, 128, 256, 512],
    'kernel_sizes': [7, 5, 3, 3],
    'pool_sizes': [4, 4, 4, 4],
    'dropout': 0.3
}

# MS Encoder (1D CNN)
MS_ENCODER = {
    'input_channels': 1,
    'channels': [64, 128, 256, 512],
    'kernel_sizes': [7, 5, 3, 3],
    'pool_sizes': [4, 4, 4, 4],
    'dropout': 0.3
}

# Text Encoder (SciBERT)
TEXT_ENCODER = {
    'model_name': 'allenai/scibert_scivocab_cased',
    'max_length': 256,  # Increased to 256 to accommodate detailed descriptions (was 128)
    'freeze_bert': True  # ALWAYS freeze BERT - only train spectral encoders
}

# Training parameters
BATCH_SIZE = 64  # Increased from 32 to get more Raman samples per batch
VAL_SPLIT = 0.2
NUM_EPOCHS = 200
LEARNING_RATE = 2e-4  # Scaled with batch size (linear scaling rule)
WARMUP_EPOCHS = 10
WEIGHT_DECAY = 1e-4

# Loss parameters
LOSS_TYPE = 'mse'  # 'mse' or 'cosine' - DO NOT USE InfoNCE for small datasets
COSINE_MARGIN = 0.0  # Margin for cosine embedding loss (positive pairs should have similarity = 1)

# Modality-specific loss weights (to handle Raman being harder to learn)
MODALITY_LOSS_WEIGHTS = {
    'raman': 2.5,  # Raman gets 2.5x weight (harder to learn due to sharp peaks)
    'ms': 1.0      # MS baseline weight
}

# Logging
LOG_INTERVAL = 10
SAVE_INTERVAL = 100
CHECKPOINT_DIR = './models'
LOG_DIR = './logs'

# Device
DEVICE = 'cuda'  # or 'cpu'
