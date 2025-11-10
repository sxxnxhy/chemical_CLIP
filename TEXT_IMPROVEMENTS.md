# 텍스트 개선 전후 비교

## 🔄 변경 사항

### ❌ 이전 (문제점)

```
2-CEES: "A Raman spectrum of 2-CEES (2-Chloroethyl ethyl sulfide), 
         a sulfur mustard simulant, chemical formula C4H9ClS."

2-CEPS: "A Raman spectrum of 2-CEPS (2-Chloroethyl phenyl sulfide), 
         a chemical warfare agent simulant, chemical formula C8H9ClS."
```

**문제**: 
- 너무 유사함! SciBERT가 구별하기 어려움
- "sulfur mustard simulant" vs "chemical warfare agent simulant" → 의미가 거의 같음
- 화학적 차이가 명확하지 않음

---

### ✅ 이후 (개선됨)

```
2-CEES: "Raman spectroscopy of 2-CEES (2-Chloroethyl ethyl sulfide): 
         aliphatic sulfide with formula C4H9ClS (MW 124.6). 
         Contains chloroalkyl, thioether. 
         Characteristic features: C-S stretching, C-Cl bond, no aromatic signals. 
         Application: vesicant blister agent simulant, ethyl substituent, 
         simple aliphatic chain."

2-CEPS: "Raman spectroscopy of 2-CEPS (2-Chloroethyl phenyl sulfide): 
         aromatic sulfide with formula C8H9ClS (MW 172.7). 
         Contains chloroalkyl, aryl thioether, benzene ring. 
         Characteristic features: aromatic C-H stretching, 
         benzene ring vibrations, conjugated system. 
         Application: chemical warfare agent simulant, phenyl substituent, 
         aromatic compound."
```

**개선점**:
1. ✅ **분자량 추가**: 124.6 vs 172.7 (명확한 차이!)
2. ✅ **카테고리**: "aliphatic" vs "aromatic" (핵심 차이!)
3. ✅ **스펙트럼 특징**: "no aromatic signals" vs "aromatic C-H stretching"
4. ✅ **구조적 특징**: "simple aliphatic chain" vs "benzene ring"

---

## 📊 주요 구별 포인트

### 2-CEES vs 2-CEPS
| 특징 | 2-CEES | 2-CEPS |
|------|--------|--------|
| 분자량 | 124.6 | 172.7 |
| 구조 | aliphatic (지방족) | aromatic (방향족) |
| 치환기 | ethyl | phenyl (벤젠 고리) |
| 스펙트럼 | C-S, C-Cl 만 | 방향족 C-H, 벤젠 진동 |

### DMMP (유일한 인 화합물)
- 카테고리: **organophosphate ester**
- 핵심: **P=O bond, phosphorus compound**
- 스펙트럼: **P=O stretching** (다른 것들과 완전히 다름)

### 4-nitrophenol (유일한 니트로 화합물)
- 카테고리: **nitroaromatic phenol**
- 핵심: **NO2 group, yellow crystals**
- 스펙트럼: **NO2 stretching, O-H stretching**

---

## 🎯 예상 효과

### SciBERT의 관점:

**이전**:
```
Input: "sulfur mustard simulant" 
       "chemical warfare agent simulant"
       
→ 거의 같은 의미! 혼란스러움 😵
```

**이후**:
```
Input: "aliphatic sulfide, ethyl substituent, NO aromatic signals, MW 124.6"
       "aromatic sulfide, phenyl substituent, benzene ring vibrations, MW 172.7"
       
→ 완전히 다른 화합물! 명확함 ✨
```

---

## 🚀 다음 단계

1. **재학습 필요** (텍스트가 바뀌었으므로)
   ```bash
   # 기존 모델 백업
   mv models/best_model.pt models/best_model_old.pt
   
   # 재학습
   python train_clip.py
   ```

2. **기대 효과**:
   - 2-CEES와 2-CEPS 구별 향상 (33% → 60%+ 예상)
   - 전체 R@1: 75% → 80-85% 예상
   - 클래스 불균형 완화

3. **재평가**:
   ```bash
   python evaluate_clip.py
   ```

---

## 📝 참고사항

- **텍스트 길이**: 305-412 characters (이전 ~100 characters)
  - 더 길지만, SciBERT는 128 tokens까지 처리 가능
  - 정보량 3-4배 증가!

- **화학 용어**: 더 전문적이고 정확함
  - "aliphatic" vs "aromatic"
  - "organophosphate" vs "nitroaromatic"
  - Functional groups 명시

- **SciBERT 친화적**: 과학 논문에 자주 나오는 용어 사용
  - "spectroscopy", "molecular weight"
  - "functional groups", "characteristic features"
