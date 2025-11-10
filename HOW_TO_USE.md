# 학습 완료 후 사용 가이드

## 🎉 학습이 완료되면...

### 1️⃣ 모델 평가 (필수!)

학습이 끝나면 먼저 모델 성능을 종합적으로 평가하세요:

```bash
python evaluate_clip.py
```

**생성되는 결과물:**
- `visualizations/embeddings_tsne.png` - t-SNE 시각화 (클래스 분리 확인)
- `visualizations/embeddings_pca.png` - PCA 시각화
- `visualizations/confusion_matrix.png` - 혼동 행렬 (어떤 클래스를 잘못 분류하는지)
- `visualizations/retrieval_examples.txt` - 검색 예시 10개
- `visualizations/final_metrics.csv` - 모든 메트릭 (R@1, R@5, R@10 등)

**출력 예시:**
```
================================================================================
DETAILED RETRIEVAL METRICS
================================================================================

📊 OVERALL PERFORMANCE:
  R@ 1: S2T=75.23%  T2S=89.34%  Avg=82.29%
  R@ 5: S2T=89.12%  T2S=98.76%  Avg=93.94%
  R@10: S2T=93.45%  T2S=100.00%  Avg=96.73%

📊 PER-MODALITY PERFORMANCE:

  RAMAN (n=35):
    R@ 1: 78.57%
    R@ 5: 92.86%
    R@10: 95.71%

  MS (n=87):
    R@ 1: 86.21%
    R@ 5: 96.55%
    R@10: 98.85%

📊 PER-CLASS PERFORMANCE:

  2-CEES (n=28):
    R@ 1: 85.71%
    R@ 5: 96.43%
    R@10: 100.00%

  DMMP (n=42):
    R@ 1: 80.95%
    R@ 5: 92.86%
    R@10: 95.24%
  ...
```

---

### 2️⃣ 모델 사용하기 (실전!)

#### Option A: 데모 실행

```bash
python inference_clip.py
```

이 스크립트는 3가지 데모를 보여줍니다:
1. **Zero-shot 분류**: 스펙트럼 → 화학물질 이름
2. **텍스트 쿼리**: "nerve agent" → DMMP 찾기
3. **유사도 분석**: 화학물질 간 유사도

#### Option B: 자신의 코드에 통합

```python
from inference_clip import ChemicalCLIPInference
import numpy as np

# 1. 모델 로드
inferencer = ChemicalCLIPInference('models/best_model.pt')

# 2. Raman 스펙트럼 인코딩
raman_spectrum = np.load('my_raman.npy')  # [4096]
raman_embedding = inferencer.encode_spectrum(raman_spectrum, 'raman')

# 3. MS 스펙트럼 인코딩 (여러 파일)
ms_spectra = [np.load('ms1.npy'), np.load('ms2.npy')]  # 각 [4096]
ms_embedding = inferencer.encode_spectrum(ms_spectra, 'ms')

# 4. 텍스트 인코딩
text = "A nerve agent simulant organophosphorus compound"
text_embedding = inferencer.encode_text(text)

# 5. 유사도 계산
similarity = inferencer.compute_similarity(raman_embedding, text_embedding)
print(f"Similarity: {similarity:.4f}")

# 6. Zero-shot 분류
candidate_texts = [
    "A Raman spectrum of DMMP, an organophosphorus compound.",
    "A Raman spectrum of 2-CEES, a sulfur mustard simulant.",
    "A Raman spectrum of 4-nitrophenol, a nitroaromatic compound."
]
best_idx, scores = inferencer.zero_shot_classify(
    raman_spectrum, 'raman', candidate_texts
)
print(f"Best match: {best_idx} with score {scores[best_idx]:.4f}")
```

---

### 3️⃣ 실제 사용 시나리오

#### 시나리오 1: 미지의 스펙트럼 식별

```python
# 새로운 Raman 스펙트럼 측정
unknown_spectrum = load_raman_from_csv('unknown_sample.csv')  # [4096]

# 데이터베이스에서 검색
candidate_texts = [
    "DMMP (nerve agent simulant)",
    "2-CEES (sulfur mustard simulant)",
    "2-CEPS (chemical warfare agent simulant)",
    "4-nitrophenol (nitroaromatic compound)"
]

best_idx, scores = inferencer.zero_shot_classify(
    unknown_spectrum, 'raman', candidate_texts
)

print(f"This is likely: {candidate_texts[best_idx]}")
print(f"Confidence: {scores[best_idx]:.2%}")
```

#### 시나리오 2: Raman으로 MS 검색

```python
# Raman 스펙트럼으로 MS 데이터베이스 검색
query_raman = load_raman('sample1.csv')

# MS 데이터베이스
ms_database = [
    load_ms_folder('ms_dmmp_1/'),
    load_ms_folder('ms_dmmp_2/'),
    load_ms_folder('ms_cees_1/'),
    # ...
]
ms_modalities = ['ms'] * len(ms_database)

# 검색
top_indices, top_scores = inferencer.cross_modal_retrieval(
    query_raman, 'raman', 
    ms_database, ms_modalities, 
    top_k=5
)

print("Top 5 MS matches:")
for i, (idx, score) in enumerate(zip(top_indices, top_scores)):
    print(f"  {i+1}. Database[{idx}]: {score:.4f}")
```

#### 시나리오 3: 화학물질 데이터베이스 구축

```python
# 모든 화학물질의 임베딩 미리 계산
database = {}

for chemical in ['DMMP', '2-CEES', '2-CEPS', '4-nitrophenol']:
    # Raman
    raman_text = f"A Raman spectrum of {chemical}"
    raman_emb = inferencer.encode_text(raman_text)
    
    # MS
    ms_text = f"A mass spectrum of {chemical}"
    ms_emb = inferencer.encode_text(ms_text)
    
    database[chemical] = {
        'raman_embedding': raman_emb,
        'ms_embedding': ms_emb
    }

# 나중에 빠른 검색
query_spectrum = load_spectrum('new_sample.csv')
query_emb = inferencer.encode_spectrum(query_spectrum, 'raman')

# 모든 화학물질과 비교
for chemical, embeddings in database.items():
    sim = (query_emb @ embeddings['raman_embedding'].T).item()
    print(f"{chemical}: {sim:.4f}")
```

---

### 4️⃣ 결과 해석

#### 좋은 결과란?
- **R@1 > 70%**: 대부분의 경우 정확한 화학물질 찾기
- **R@5 > 90%**: Top-5 안에 거의 항상 정답 포함
- **T2S > S2T**: 정상! (같은 클래스에 여러 샘플 있음)

#### 시각화 해석
- **t-SNE 그림**: 
  - ⭐(별) = Text embedding (고정된 타겟)
  - ●(원) = Spectral embedding (학습됨)
  - 같은 색 = 같은 클래스
  - **같은 클래스가 가까이 모여있으면 성공!**

#### Confusion Matrix 해석
- **대각선이 진하면 좋음** (정확한 분류)
- Off-diagonal이 밝으면 혼동 발생
- 예: DMMP ↔ 2-CEPS 혼동 → 화학적으로 유사?

---

### 5️⃣ 체크포인트 관리

```bash
models/
├── best_model.pt              # 최고 성능 모델 (R@1 기준)
├── checkpoint_epoch_100.pt    # 중간 체크포인트
├── checkpoint_epoch_200.pt    # 마지막 에폭
└── ...
```

**추천:**
- `best_model.pt` 사용 (가장 좋은 성능)
- 특정 에폭 필요시 `checkpoint_epoch_XXX.pt` 사용

**체크포인트 로드:**
```python
checkpoint = torch.load('models/checkpoint_epoch_150.pt')
print(f"Epoch: {checkpoint['epoch']}")
print(f"Val Loss: {checkpoint['val_loss']:.4f}")
print(f"Metrics: {checkpoint['val_metrics']}")
```

---

### 6️⃣ 문제 해결

#### Q: "모델이 특정 클래스를 못 찾아요"
**A**: `evaluate_clip.py` 실행 후 confusion matrix 확인
- 데이터가 부족한 클래스?
- 비슷한 클래스와 혼동?

#### Q: "Cross-modal retrieval이 안 돼요 (Raman → MS)"
**A**: 정상일 수 있습니다
- 같은 화학물질이지만 Raman과 MS는 다른 정보
- t-SNE에서 같은 클래스 내 Raman과 MS가 가까운지 확인

#### Q: "새로운 화학물질 추가하려면?"
**A**: 
1. 텍스트 설명만 추가
   ```python
   new_text = "A Raman spectrum of NEW_CHEMICAL, description..."
   new_emb = inferencer.encode_text(new_text)
   # 이제 이 embedding으로 검색 가능!
   ```
2. 재학습 필요 없음 (Zero-shot!)

---

### 7️⃣ 성능 최적화

#### GPU 사용
```python
# CUDA 사용 (기본값)
inferencer = ChemicalCLIPInference('models/best_model.pt', device='cuda')

# CPU 사용
inferencer = ChemicalCLIPInference('models/best_model.pt', device='cpu')
```

#### 배치 처리
```python
# 여러 텍스트 한번에 인코딩
texts = ["text1", "text2", "text3", ...]
embeddings = inferencer.encode_text(texts)  # [n, 512]

# 여러 스펙트럼은 loop
embeddings = []
for spectrum in spectra_list:
    emb = inferencer.encode_spectrum(spectrum, 'raman')
    embeddings.append(emb)
embeddings = torch.stack(embeddings)
```

---

### 8️⃣ 다음 단계

#### 연구 확장
1. **새로운 화학물질 추가**: 텍스트 설명만 추가하면 Zero-shot 가능
2. **다른 모달리티**: IR, NMR 등 추가 인코더 학습
3. **Fine-tuning**: 특정 application에 맞게 추가 학습

#### 응용
1. **실시간 식별**: 스펙트럼 측정 → 즉시 화학물질 식별
2. **화학 검색 엔진**: "nerve agent" 검색 → 관련 스펙트럼 찾기
3. **품질 관리**: 제품 스펙트럼이 표준과 얼마나 유사한지

---

## 📞 도움말

**파일 구조:**
```
chemical_CLIP/
├── evaluate_clip.py       # 종합 평가 (먼저 실행!)
├── inference_clip.py      # 실제 사용 (데모 + API)
├── models/best_model.pt   # 학습된 모델
└── visualizations/        # 모든 결과물
```

**실행 순서:**
1. 학습 완료 확인
2. `python evaluate_clip.py` - 성능 평가
3. `python inference_clip.py` - 사용법 배우기
4. 자신의 코드에 통합

**Happy Chemical CLIP! 🚀**
