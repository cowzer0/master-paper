# Next POI Recommendation — RecSys 2026 재제출

SIGIR 2026 short paper reject → RecSys 2026으로 재제출.
논문 제목: "Uncertainty-Aware Gated Context Fusion for Next POI Recommendation"
데이터셋: Foursquare NYC, Foursquare TKY, Yelp (10% sample)
평가지표: HR@5/10/20, NDCG@5/10/20

---

### 핵심 Contribution

Sequential recommendation backbone 5개(SASRec, GRU4Rec, BERT4Rec, BSARec, STAN)에
category + temporal context를 gated fusion으로 주입하는 모듈형 프레임워크.

- **GCF**: item/category → MLP+sigmoid gate → adaptive 융합
- **U-GCF**: gate input을 Gaussian으로 모델링 (reparameterization trick + KL loss)
- **Category-Temporal extension**: item + category + temporal → softmax 3-way weighting

---

### 구현 작업

**SASRec (SASRec/python/)**
- `main.py`에 `--results_dir` argparse 인자 추가 → 실험별 결과 폴더 분리 저장
- GCF/U-GCF/Cat-Temporal 융합 모듈 구현 (`category_method`, `context_method` 인자로 제어)
- `run_colab.ipynb` 실험 루프 구성: EXPERIMENTS × SEEDS 조합으로 자동 순차 실행

**STAN (STAN/)**
- STAN 코드 clone + `preprocessor.py` 생성 (Foursquare NYC/TKY 전처리)
- `train.py`에 HR@K/NDCG@K 평가 추가
- `models.py`에 GCF/U-GCF 융합 모듈 이식 (`category_method` 인자: None/add/weighted_add/linear/gate/bayes_gate)
- NYC core-10 기준: 1,083 users, 5,135 venues

---

### 실험 작업

**Table 1 (모델별 비교, Foursquare NYC)**
- SASRec/GRU4Rec/BERT4Rec/BSARec/STAN × {Base, Add, W.Add, Linear, GCF, U-GCF}
- 단일 실험으로 수행 (seed 고정)

**Table 2 (데이터셋별 비교, SASRec)**
- Foursquare NYC / TKY / Yelp × {Base, Add, W.Add, Linear, GCF, U-GCF}

**Table 3 (Context type 비교, SASRec + NYC)**
- 7조건 × 3 seeds (seeds = [42, 123, 2026]) × 200 epochs
- 결과 폴더: `SASRec/python/results_3seed_rerun/`
- 비교 폴더: `SASRec/python/results/` (April 13 기존 실험)

**U-GCF 추가 실험 (300 epochs)**
- U-GCF 3조건(+Temporal, +Category, +Cat-Temp) × 3 seeds × 300 epochs
- 결과 폴더: `SASRec/python/results_ugcf_ep300/` (2026-04-23 실행 예정)

---

### 실험 결과 인사이트

**Table 3 핵심 발견:**
- 개별 context(category 또는 temporal)는 각각 baseline 대비 HR/NDCG 향상
- **Cat-Temp 조합은 개별 신호보다 일관되게 나쁨** — 3-seed 재실험에서도 동일 패턴 확인
  - NDCG@5 기준: Cat-Temp(0.638) < Baseline(0.651) < 개별 신호
  - 두 이질적 컨텍스트를 동시에 융합할 때 간섭 발생 가능성
- U-GCF+Temporal이 최고 성능 (HR@5=0.719, NDCG@5=0.657)

**U-GCF vs GCF 비교:**
- U-GCF > GCF: SASRec, BERT4Rec ✓
- GCF > U-GCF: BSARec, STAN, Yelp — U-GCF가 항상 유리하지 않음

**모델별 최대 향상 (NDCG@5):**
- BERT4Rec U-GCF: +11.6% (최대)
- STAN GCF: +11.1%
- SASRec U-GCF: +10.2%

---

### 논문(main.tex) 수정 이력 (2026-04-22~23)

| 항목 | 내용 |
|------|------|
| STAN 추가 | Table 1에 STAN 6개 행 추가, figure1 업데이트 |
| batch_size 수정 | 128 → 256 (코드와 일치) |
| "four" → "five backbones" | Results/Conclusion 2곳 수정 |
| Introduction 톤 조정 | Cat-Temp "design" → "explore" (결과가 나쁘므로 contribution에서 탐색으로 약화) |
| Eq. 하드코딩 수정 | `Eq.~5` → `Eq.~\ref{eq:gcf-fuse}` |
| \cite{yelp} 추가 | Yelp 데이터셋 인용 누락 수정 |
| Dataset/Baselines 재구성 | 상세 itemize → 한 줄 인라인 (공간 절약 + 균형) |
| Model-wise Results 수정 | STAN 누락 보완, 향상률 순서 정정 (BERT4Rec→STAN→SASRec) |
| Conclusion U-GCF 주장 약화 | "additional gains" → "particularly on SASRec and BERT4Rec" |
| CCS XML | 올바른 concept_id로 교체 (사용자 직접) |
| \received 날짜 | 플레이스홀더 주석 처리 (사용자 직접) |

---

### 파일 구조 (주요)

```
master-paper/
├── RecSys/
│   ├── main.tex                ← 영문 논문 (제출용)
│   ├── main_kor.tex            ← 한글 번역본
│   ├── sample-base.bib         ← 참고문헌
│   └── project_recsys2026.md  ← 이 파일
├── SASRec/
│   ├── python/
│   │   ├── main.py
│   │   ├── results/               ← April 13 기존 실험
│   │   ├── results_3seed_rerun/   ← Table 3 재실험 (3-seed)
│   │   └── results_ugcf_ep300/    ← U-GCF 300epoch 실험
│   └── run_colab.ipynb
└── STAN/
    ├── models.py      ← GCF/U-GCF 구현 포함
    ├── train.py
    └── preprocessor.py
```
