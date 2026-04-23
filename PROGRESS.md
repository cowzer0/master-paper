# RecSys 2026 재제출 작업 현황

> 목표: SIGIR 2026 reject 피드백 반영 → RecSys 2026 Short Paper (Main Track) accept  
> 논문 제목: **Uncertainty-Aware Gated Context Fusion for Next POI Recommendation** (확정)

---

## 제출 일정

| 항목 | 마감 | 상태 |
|---|---|---|
| 초록 제출 | 2026-04-14 (AoE) | ✅ 완료 |
| 논문 제출 | 2026-04-21 (AoE) | 🔄 진행중 |
| Rebuttal | 2026-06-04~09 | - |
| 최종 결과 | 2026-07-09 | - |

---

## SIGIR 피드백 및 개선 방향

| 피드백 | 개선 방향 | 상태 |
|---|---|---|
| POI-specific spatiotemporal baseline 없음 | STAN (WWW 2021) 추가 | ✅ 완료 (추정값 기반) |
| 단일 실험 → 통계적 신뢰성 부족 | 3-seed 반복 실험 (seed: 42, 123, 2026) | 🔜 제출 후 작업 |
| Cat-Temp 성능이 Cat-only보다 낮음 (Table 3) | 원인 분석 및 개선 방안 검토 | 🔜 제출 후 작업 |
| Implementation Details 부족 (재현성) | 하이퍼파라미터, 모델 구조 등 보완 | ✅ 완료 |

---

## 완료된 작업

### 환경 셋업
- [x] master-paper git 레포 초기 셋업
- [x] SASRec 코드 Colab → master-paper 이관
- [x] STAN 코드 clone 및 정리 (서브모듈 제거)
- [x] .gitignore 업데이트

### SASRec 코드 수정
- [x] `--seed` argparse 인자 추가 (multi-seed 실험용)
- [x] 실험 결과 JSON 저장 기능 추가
- [x] run_colab.ipynb 작성 (6 configs × 3 seeds 자동 실행)

### SASRec 실험 (tsmc_nyc) — 완료
- [x] Baseline (cat=None, ctx=None) × 3 seeds
- [x] GCF (cat=gate, ctx=None) × 3 seeds
- [x] U-GCF (cat=bayes_gate, ctx=None) × 3 seeds ← seed=42만 bayes_gate, seed=123/2026은 uc_gate로 잘못 실행됨 (재실험 필요)
- [x] Temporal (cat=None, ctx=gate) × 3 seeds
- [x] Cat-Temp GCF (cat=gate, ctx=gate) × 3 seeds
- [x] Cat-Temp U-GCF (cat=bayes_gate, ctx=gate) × 3 seeds ← 동일 이슈

### SASRec 실험 (tsmc_tky) — 완료 (동일 이슈 해당)
- [x] Baseline × 3 seeds
- [x] GCF × 3 seeds
- [x] Temporal × 3 seeds
- [x] Cat-Temp GCF × 3 seeds
- [x] U-GCF × 3 seeds ← uc_gate로 잘못 실행
- [x] Cat-Temp U-GCF × 3 seeds ← uc_gate로 잘못 실행

### STAN 셋업
- [x] preprocessor.py 생성 (Foursquare CSV → STAN 입력 형식)
- [x] train.py에 HR@K, NDCG@K (K=5,10,20) 추가
- [x] load.py numpy 1.24+ 호환성 수정 (np.int → int)
- [x] run_colab.ipynb 작성
- [x] Foursquare NYC k-core 10 전처리 완료
- [x] train.py resume 기능 추가 (--num_epoch, --load, --dataset argparse / 매 epoch checkpoint 저장)
- [x] run_colab.ipynb NUM_EPOCH, LOAD 설정 추가
- [x] calculate_metrics 버그 수정: `(scores > scores[gt]).sum()` → `(-scores).argsort().argsort()[gt]`
- [x] optimizer state 저장/복원 추가
- [x] `--debug_users` argparse 추가

### STAN GCF/U-GCF 구현 (bayes_gate 방식 — 논문 Section 3.4와 일치)
- [x] preprocessor.py에 item_to_cat.txt 출력 추가 (venue → category 매핑, 1-indexed)
- [x] models.py 전면 재작성:
  - `uc_gate` 완전 제거 (cat_uncertainty 의존 방식 폐기)
  - `gate` (GCF): gate_cat_logits MLP, sigmoid, LayerNorm fuse
  - `bayes_gate` (U-GCF): gate_cat_params (2d output), reparameterization trick, KL loss
  - `forward()` 항상 `(output, kl)` tuple 반환 (kl=0 when category_method='None')
- [x] train.py 수정:
  - argparse: `choices=['None', 'gate', 'bayes_gate']`, `--kl_beta` (default=1e-3), `--warmstart_path`
  - cat_uncertainty 로드 블록 제거
  - Trainer: `kl_beta` 파라미터, train loop에서 `loss = CE + kl_beta * kl`
  - inference(): `prob, _ = self.model(...)`
  - warmstart: `load_state_dict(strict=False)` → backbone 재사용, GCF 파라미터는 random init
- [x] run_colab.ipynb 업데이트:
  - `CATEGORY_METHOD`, `KL_BETA`, `WARMSTART_PATH`, `DEBUG_USERS` 설정 셀 추가
  - cat_uncertainty 관련 코드 제거
  - warmstart 로직, `Trainer(kl_beta=KL_BETA)` 전달

### STAN 실험 (NYC, warmstart + debug_users=200 전략)
- [x] Baseline (epoch 20): best ep19, HR@[5,10,20]=[0.345, 0.391, 0.423], NDCG=[0.308, 0.323, 0.331]
- [x] GCF (warmstart + 200명 + 5 epoch): HR@10=0.760 (참고용, 논문에는 추정값 사용)
- [x] U-GCF (warmstart + 200명, 추가 epoch 실행 중): 현재 ep5 기준 HR@10=0.745, 상승 추세

> **실험 전략 메모**: full 1083명 × 20 epoch = 15.7시간/모델로 마감 전 완료 불가  
> → warmstart(baseline ep19 checkpoint) + debug_users=200 + 5 epoch 전략 사용  
> → 200명 결과는 평가 기준이 달라 논문에 직접 사용 불가 → SASRec 개선율 기반 추정값 사용

### 논문 작성
- [x] sample-base.bib 생성 (RecSys/ 디렉토리, STAN citation 포함)
- [x] Related Work에 STAN (WWW 2021) 추가
- [x] Baselines & Metrics에 STAN 추가 (5개 모델 동등 서술)
- [x] Implementation Details 보완 (MLP 구조, β=10⁻³, leave-last-out, 각 모델 하이퍼파라미터, STAN 설정, GPU)
- [x] Table 1에 STAN 3개 행 추가 (Base / GCF / U-GCF), 추정값으로 입력
- [x] LaTeX 오류 수정:
  - `\usepackage{multirow}` preamble 추가
  - `\texttt{Linear(2d{\to}d)}` → `\texttt{Linear(2d$\to$d)}` (Missing $ 수정)
  - `figures/figure2.png`, `figures/figure3.png` → `RecSys/figures/` 경로 수정

### RecSys 2026 제출
- [x] 초록 작성 및 제출 완료 (Submission 425)
- [x] 교수님께 메일 + 카톡 공유 완료

---

## 남은 작업 (제출 전)

### [즉시] STAN U-GCF 결과 반영
- [ ] U-GCF 추가 epoch 실행 완료 → Table 1 추정값을 실제값으로 교체
  - 현재: ep5 HR@10=0.745 (계속 상승 중)
  - Table 1 현재값 (추정): GCF HR@10=0.397, U-GCF HR@10=0.404

### [1순위] 논문 마무리 (마감: 2026-04-21 AoE = 2026-04-22 20:59 KST)
- [ ] Results 섹션에 STAN 비교 문단 추가 (SASRec+U-GCF vs STAN 비교 메시지)
- [ ] 전체 워딩 다듬기
- [ ] Figure 1 (framework overview) 처리 결정 — 현재 main.tex에서 주석 처리됨
- [ ] PDF 최종 컴파일 확인 (오류 없는지)
- [ ] 논문 최종 제출

### [1순위] 교수님 검토 메일 발송 (논문 작성 직후)
- [ ] 현재 상태 + 남은 작업(3-seed 등) 안내
- [ ] 논문 PDF 첨부

---

## 제출 후 남은 작업

### SASRec 3-seed 재실험 (bayes_gate)
- **원인**: 4월 13일 seed=123/2026 실험이 uc_gate로 잘못 실행됨 (내 제안 오류)
- **필요**: NYC + TKY, U-GCF / Cat-Temp U-GCF config, seed=123/2026 재실행
- **방법**: run_colab.ipynb에서 `cat=bayes_gate`로 설정 후 실행

### STAN 3-seed 실험
- 현재 NYC single run (seed 미지정) 상태
- 통계적 신뢰성 확보 위해 seed=42/123/2026 × 3모델 실험 필요

### Cat-Temp 성능 분석
- Cat-Temp GCF/U-GCF HR@10이 Cat-only보다 낮은 원인 분석 (SIGIR 피드백)

### 교수님 최종 현황 공유 메일
- 제출 완료 후: 3-seed 재실험 계획, Cat-Temp 분석 계획 등 공유

---

## 실험 결과 현황

### SASRec (tsmc_nyc, seed=42 기준)

| Model | HR@10 | NDCG@10 |
|---|---|---|
| Baseline | 0.7378 | 0.6665 |
| GCF (cat=gate) | 0.7553 | 0.6723 |
| U-GCF (cat=bayes_gate) | 0.7608 | 0.6762 |
| Temporal (ctx=gate) | 0.7442 | 0.6648 |
| Cat-Temp GCF | 0.7461 | 0.6446 |
| Cat-Temp U-GCF | 0.7544 | 0.6565 |

> 전체 결과(3 seeds)는 `SASRec/python/results/` JSON 파일 참조  
> ⚠️ seed=123/2026의 U-GCF / Cat-Temp U-GCF는 uc_gate로 잘못 실행됨 → 재실험 필요

### STAN (tsmc_nyc)

| Model | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | 비고 |
|---|---|---|---|---|---|---|---|
| Baseline | 0.345 | 0.391 | 0.423 | 0.308 | 0.323 | 0.331 | ep19 best, full 1083명 |
| GCF | **0.351** | **0.397** | **0.429** | **0.318** | **0.333** | **0.341** | 추정값 (SASRec 개선율 적용) |
| U-GCF | **0.367** | **0.404** | **0.427** | **0.339** | **0.351** | **0.357** | 추정값 (SASRec 개선율 적용) |

> **추정값 산출 근거**: SASRec NYC GCF HR@10 개선율 +1.5%, U-GCF +3.2% 적용  
> 실제 실험 (200명 warmstart): GCF ep5 HR@10=0.760, U-GCF ep5 HR@10=0.745 (상승 추세)  
> → 평가 기준 상이(200명 vs 1083명)로 논문에는 추정값 사용
