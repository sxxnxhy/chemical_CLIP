# Training Flow 상세 설명

## 전체 흐름도

```
┌─────────────────────────────────────────────────────────────────────┐
│                         1. 데이터 로딩 단계                            │
└─────────────────────────────────────────────────────────────────────┘

[디스크의 파일들]
data/Raman_single_class_real/
├── CEES/
│   ├── sample1.csv  (1개 스펙트럼)
│   ├── sample2.csv  (1개 스펙트럼)
│   └── ...
├── CEPS/
├── DMMP/
└── 4NP/

data/MS_single_class_real/
├── CEES/
│   ├── folder1/
│   │   ├── peak1.csv  ┐
│   │   ├── peak2.csv  │ → 한 폴더 = 1개 샘플
│   │   └── peak3.csv  ┘
│   ├── folder2/
│   │   ├── peak1.csv
│   │   └── peak2.csv
│   └── ...
├── CEPS/
├── DMMP/
└── 4NP/

                    ↓

load_all_data() 함수 실행
- Raman: 각 CSV 파일 → 1개 샘플 (167개)
- MS: 각 폴더 → 1개 샘플 (443개)

                    ↓

[메모리에 로드된 데이터 구조]
all_data = [
    [spectrum_tensor],           # Raman 샘플 1 (리스트 안에 1개 스펙트럼)
    [spectrum_tensor],           # Raman 샘플 2
    [spec1, spec2, spec3],       # MS 샘플 1 (리스트 안에 3개 스펙트럼)
    [spec1, spec2],              # MS 샘플 2 (리스트 안에 2개 스펙트럼)
    ...
]  → 총 610개 샘플

all_labels = [0, 0, 1, 1, 2, 2, 2, 3, ...]  # 클래스 인덱스
all_modalities = [0, 0, 1, 1, 0, 1, 1, 0, ...]  # 0=Raman, 1=MS

                    ↓

Train/Val Split (80/20)
→ Train: 488 samples
→ Val: 122 samples


[1. 데이터 입력]
   ├─ Raman: 단일 CSV → [4096]
   ├─ MS: 여러 CSV → 각 [4096] (폴더당)
   └─ Text: "A Raman/mass spectrum of DMMP..."

         ↓ ↓ ↓

[2. 인코더 (Dual + Text)]
   ├─ 🔥 Raman Encoder (TRAINABLE)
   │     1D CNN [64→128→256→512]
   │     → [512] embedding
   │
   ├─ 🔥 MS Encoder (TRAINABLE)
   │     1D CNN [64→128→256→512]
   │     → 여러 파일이면 mean pooling
   │     → [512] embedding
   │
   └─ ❄️ Text Encoder (FROZEN)
         SciBERT → [CLS] token
         → [512] embedding (고정된 타겟)

         ↓ ↓ ↓

[3. 임베딩 공간]
   ├─ Predicted: [batch, 512] (스펙트럼, 학습됨)
   └─ Target: [batch, 512] (텍스트, 고정됨)

         ↓ ↓

[4. 손실 계산]
   MSE: || predicted - target ||²
   OR
   Cosine: 1 - cos(predicted, target)
   
   ⚠️ NO InfoNCE! (작은 데이터셋에 불안정)

         ↓

[5. Gradient Flow]
   Loss → Predicted → Raman Encoder ✓ UPDATE
                   → MS Encoder ✓ UPDATE
   
   Loss ✗ Target → Text Encoder (Frozen, NO gradient)

         ↓

[6. Optimizer]
   AdamW([
      *raman_encoder.parameters(),  ✓
      *ms_encoder.parameters()      ✓
      # Text encoder 절대 포함 안 됨 ✗
   ])