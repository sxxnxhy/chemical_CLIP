# Chemical CLIP: Dual-Encoder Architecture for Raman & MS Spectroscopy

## 🎯 프로젝트 목표

**서로 다른 도메인(Raman과 MS 스펙트럼)을 SciBERT 기반의 통합 화학 임베딩 공간으로 매핑**

- ✅ **도메인 극복**: Raman과 MS는 완전히 다른 물리적 원리와 데이터 형태를 가지지만, SciBERT의 화학 지식을 "공통 언어"로 사용하여 하나의 임베딩 공간에 정렬
- ✅ **화학 데이터베이스 구축**: 훈련 후, 각 화학물질의 "의미"는 512차원 임베딩 공간의 특정 좌표가 됨
- ✅ **Zero-shot 식별**: 새로운 텍스트 쿼리로 스펙트럼 검색 가능
- ✅ **Cross-modal 검색**: Raman 쿼리 → MS 검색, 또는 그 반대

---

## 🏗️ 아키텍처 설계

### 핵심 원칙

1. **듀얼 인코더 (Dual Encoder)**
   - Raman과 MS는 물리적으로 다른 도메인이므로 **별도의 인코더 사용**
   - 각각 독립적인 1D CNN 구조

2. **Text Encoder는 FROZEN**
   - SciBERT는 사전학습된 화학 지식의 "고정된 타겟"으로 사용
   - **절대로 학습하지 않음** - 오직 스펙트럼 인코더만 학습

3. **Simple Loss (MSE or Cosine)**
   - InfoNCE (대조 학습) 사용 금지 - 작은 데이터셋에서 불안정
   - 스펙트럼 임베딩이 텍스트 임베딩에 직접 정렬되도록 학습

---

## 📂 파일 구조

```
chemical_CLIP/
│
├── config_clip.py          # 모든 설정 (모델, 학습, 데이터)
├── dataset_clip.py         # 데이터 로딩 + 텍스트 생성
├── model_clip.py           # 듀얼 인코더 + SciBERT 모델
├── train_clip.py           # 학습 루프
├── visualize_flow.py       # 아키텍처 다이어그램 생성
│
├── data/
│   ├── Raman_single_class_real/
│   │   ├── CEES/*.csv      # Raman 단일 파일
│   │   ├── DMMP/*.csv
│   │   └── ...
│   │
│   └── MS_single_class_real/
│       ├── CEES/
│       │   ├── subfolder1/*.csv  # MS 여러 파일 (폴더당)
│       │   └── subfolder2/*.csv
│       └── ...
│
├── models/                 # 체크포인트 저장
└── logs/                   # TensorBoard 로그
```

---

## 🔄 데이터 플로우

### 1. 데이터 입력

#### Raman
- **구조**: 하나의 CSV 파일 = 하나의 샘플
- **전처리**: 
  - X축 범위: 300-3400 cm⁻¹
  - 보간 (interpolation) → [4096] 길이
  - Min-Max 정규화

#### MS (GC-MS)
- **구조**: 하나의 폴더 = 하나의 샘플, 폴더 안에 여러 CSV 파일
- **전처리**:
  - X축 범위: 40-300 m/z
  - 각 파일 보간 → [4096] 길이
  - 폴더 내 모든 파일 함께 정규화 (global min/max)
  - **여러 파일의 임베딩을 평균하여 하나의 임베딩 생성**

#### Text
- **생성 템플릿**:
  ```python
  # Raman 예시
  "A Raman spectrum of DMMP (Dimethyl methylphosphonate), 
   an organophosphorus compound and nerve agent simulant, 
   chemical formula C3H9O3P."
  
  # MS 예시
  "A mass spectrum of DMMP (Dimethyl methylphosphonate), 
   identified by GC-MS as an organophosphorus compound, 
   chemical formula C3H9O3P."
  ```

---

## 🧠 모델 아키텍처

### Raman Encoder (TRAINABLE 🔥)
```
Input: [batch, 1, 4096]
  ↓
Conv1D(1→64) + BN + ReLU + MaxPool(4) + Dropout(0.3)
  ↓
Conv1D(64→128) + BN + ReLU + MaxPool(4) + Dropout(0.3)
  ↓
Conv1D(128→256) + BN + ReLU + MaxPool(4) + Dropout(0.3)
  ↓
Conv1D(256→512) + BN + ReLU + MaxPool(4) + Dropout(0.3)
  ↓
Flatten → Linear(flattened_dim → 1024) + ReLU + Dropout(0.3)
  ↓
Linear(1024 → 512)
  ↓
Output: [batch, 512] - Predicted Embedding
```

### MS Encoder (TRAINABLE 🔥)
- **동일한 구조**로 Raman Encoder와 독립적
- 여러 파일이 있는 경우:
  1. 각 파일을 개별적으로 인코딩 → [512]
  2. 모든 임베딩을 평균 (mean pooling) → [512]

### Text Encoder (FROZEN ❄️)
```
Input: Tokenized text [batch, seq_len]
  ↓
SciBERT (allenai/scibert_scivocab_cased) - FROZEN
  ↓
[CLS] token embedding: [batch, 768]
  ↓
Linear(768 → 1024) + ReLU + Dropout(0.1) - FROZEN
  ↓
Linear(1024 → 512) - FROZEN
  ↓
Output: [batch, 512] - Target Embedding (Fixed)
```

**중요**: SciBERT의 모든 파라미터는 `requires_grad=False`

---

## 📊 손실 함수

### Option 1: MSE Loss (Mean Squared Error)
```python
loss = MSE(predicted_spectrum_embeddings, target_text_embeddings)
     = || predicted - target ||²
```

### Option 2: Cosine Loss (현재 기본값)
```python
pred_norm = normalize(predicted_spectrum_embeddings)
target_norm = normalize(target_text_embeddings)
cosine_sim = (pred_norm * target_norm).sum(dim=-1)
loss = (1 - cosine_sim).mean()
```

### ⚠️ InfoNCE (대조 학습) 사용 금지
- **이유**: 
  - 작은 데이터셋에서 불안정
  - Frozen target으로는 효과적이지 않음
  - Negative sampling이 필요하지만 샘플 수가 적음

---

## 🎓 학습 전략

### Optimizer
```python
# ✓ 오직 스펙트럼 인코더만 포함
optimizer = AdamW([
    *raman_encoder.parameters(),
    *ms_encoder.parameters()
], lr=1e-4, weight_decay=1e-4)

# ✗ Text encoder는 절대 포함 안 됨
```

### Learning Rate Schedule
- **Warmup**: 처음 10 epoch 동안 linear warmup
- **Cosine Annealing**: 이후 cosine decay

### Gradient Flow
```
Loss → Predicted Embeddings (Spectral) → Raman/MS Encoder ✓
                                                           Update!

Loss ✗ Target Embeddings (Text) → Text Encoder (Frozen)
                                   No gradient!
```

---

## 🚀 사용 방법

### 1. 환경 설정
```bash
conda activate syoo39
cd /home/syoo/code/chemical_CLIP
```

### 2. 데이터셋 테스트
```bash
python dataset_clip.py
```

**예상 출력**:
```
Loading 2-CEES...
Loading 2-CEPS...
Loading DMMP...
Loading 4-nitrophenol...
Loaded: XXX samples total
  Raman: XX, MS: XX
Train: XX, Val: XX
```

### 3. 모델 테스트
```bash
python model_clip.py
```

**예상 출력**:
```
Model created successfully!
Raman encoder parameters: XXX,XXX
MS encoder parameters: XXX,XXX
Text encoder parameters: XXX,XXX
Total parameters: XXX,XXX

Predicted spectral embeddings shape: torch.Size([4, 512])
Target text embeddings shape: torch.Size([4, 512])
MSE Loss: X.XXXX
Cosine Loss: X.XXXX
```

### 4. 학습 시작
```bash
python train_clip.py
```

**모니터링**:
```bash
tensorboard --logdir=./logs
```

---

## 📈 평가 지표

### Retrieval Metrics (Recall@K)

#### Spectrum-to-Text (S2T)
- 스펙트럼을 쿼리로, 올바른 텍스트 설명 찾기
- R@1, R@5, R@10

#### Text-to-Spectrum (T2S)
- 텍스트 설명을 쿼리로, 올바른 스펙트럼 찾기
- R@1, R@5, R@10

**예시**:
```
Epoch 100 Results:
  Train Loss: 0.0234
  Val Loss: 0.0289

Retrieval Metrics:
  S2T R@1: 85.67%  R@5: 96.23%  R@10: 98.45%
  T2S R@1: 83.12%  R@5: 94.89%  R@10: 97.67%
  Avg R@1: 84.40%  R@5: 95.56%  R@10: 98.06%
```

---

## 🎯 훈련 후 활용

### 1. Zero-Shot Classification
```python
# 새로운 텍스트 쿼리
query_text = "A toxic organophosphate compound"
query_embedding = model.encode_text(tokenize(query_text))

# 스펙트럼 데이터베이스와 비교
similarities = cosine_similarity(query_embedding, spectrum_database)
top_matches = similarities.topk(k=5)
```

### 2. Cross-Modal Retrieval
```python
# Raman 스펙트럼으로 MS 스펙트럼 찾기
raman_embedding = model.encode_spectra(raman_spectrum, 'raman')
similarities = cosine_similarity(raman_embedding, ms_database)
```

### 3. Chemical Similarity Search
```python
# 유사한 화학물질 찾기
dmmp_embedding = model.encode_text("DMMP")
similar_chemicals = find_nearest_neighbors(dmmp_embedding, chemical_database)
```

---

## 🔬 실험적 결정 사항

### 왜 듀얼 인코더?
- Raman: 분자 진동 모드
- MS: 질량/전하 비율
- **완전히 다른 물리적 현상** → 별도의 feature extraction 필요

### 왜 SciBERT를 frozen?
- 사전학습된 화학 지식 보존
- 작은 데이터셋에서 overfitting 방지
- "고정된 타겟"으로 사용하여 안정적인 학습

### 왜 MSE/Cosine Loss?
- 작은 배치 크기에서 안정적
- Frozen target과 잘 작동
- InfoNCE는 더 많은 negative sample 필요

### 왜 MS는 여러 파일?
- GC-MS 특성: 시간에 따라 여러 성분 분리
- 각 파일 = 다른 retention time
- 평균하여 "전체 샘플" 표현

---

## 📝 설정 커스터마이징

### `config_clip.py` 주요 설정

```python
# 임베딩 차원
EMBEDDING_DIM = 512

# 손실 함수 타입
LOSS_TYPE = 'cosine'  # 'mse' or 'cosine'

# 학습 파라미터
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 200

# Text Encoder (항상 frozen)
TEXT_ENCODER = {
    'model_name': 'allenai/scibert_scivocab_cased',
    'freeze_bert': True  # 절대 False로 바꾸지 마세요!
}
```

---

## 🐛 트러블슈팅

### 문제: OOM (Out of Memory)
**해결**: `config_clip.py`에서 `BATCH_SIZE` 줄이기

### 문제: Loss가 너무 천천히 감소
**해결**: 
1. `LOSS_TYPE = 'mse'`로 변경 (더 강한 gradient)
2. `LEARNING_RATE` 증가 (1e-3까지)

### 문제: Text encoder가 학습되고 있음
**확인**:
```python
for param in model.text_encoder.parameters():
    assert not param.requires_grad
```

---

## 📚 참고 자료

- **SciBERT**: [allenai/scibert_scivocab_cased](https://huggingface.co/allenai/scibert_scivocab_cased)
- **CLIP 원본 논문**: Learning Transferable Visual Models From Natural Language Supervision
- **핵심 차이점**: 우리는 InfoNCE 대신 MSE/Cosine loss 사용

---

## ✨ 기대 결과

훈련이 완료되면:

1. **통합 임베딩 공간**
   - Raman(DMMP)과 MS(DMMP)는 서로 가까이 위치
   - 다른 화학물질들은 멀리 분리

2. **제로샷 능력**
   - "nerve agent simulant" 검색 → DMMP 스펙트럼 찾기
   - "sulfur mustard" 검색 → 2-CEES 스펙트럼 찾기

3. **교차 모달 검색**
   - Raman 스펙트럼으로 MS 데이터베이스 검색
   - 텍스트 설명으로 모든 스펙트럼 검색

---

## 🎉 결론

이 아키텍처는:
- ✅ **안정적**: Simple loss로 작은 데이터셋에서도 잘 작동
- ✅ **효율적**: Text encoder frozen으로 빠른 학습
- ✅ **확장 가능**: 새로운 모달리티 추가 용이
- ✅ **실용적**: Zero-shot, cross-modal 검색 가능

**핵심**: SciBERT의 화학 지식을 "공통 언어"로 사용하여, 물리적으로 다른 Raman과 MS를 하나의 의미 공간으로 통합! 🚀
