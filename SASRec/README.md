to train:

```
<!-- python main.py --dataset=ml-1m --train_dir=default --maxlen=200 --dropout_rate=0.2 --device=cuda -->
python main.py --dataset=tsmc_nyc --train_dir=default --num_epochs=200 --maxlen=200 --dropout_rate=0.2 --device=cpu
```

output log:

```
# 결과는 스프레드시트에 기록 (20251109 ~) 
# https://docs.google.com/spreadsheets/d/1ayL43ZW137Rbme_yLLpOcAfjwQ-J5nfR_h_pXLKDwTw/edit?gid=1147705616#gid=1147705616
---------------------------------------------------------------
python main.py --dataset=tsmc_nyc --category_method=gate --context_method=gate --num_epochs=500 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu
---------------------------------------------------------------


# 실행: 로컬 cpu (20251109 ~)

```


python main.py --dataset=tsmc_tky --category_method=gate --context_method=gate --num_epochs=200 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cuda

# 참고: None 성능 
(HR@1=0.6751, HR@5=0.7776, HR@10=0.8125, HR@20=0.8447, 
NDCG@1=0.6751, NDCG@5=0.7314, NDCG@10=0.7428, NDCG@20=0.7510)


## 예시 --
# 예시 --
# dataset --
python main.py --dataset=tsmc_nyc --category_method=None --context_method=gate --num_epochs=20 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu

# dataset cross --
python main.py --train_dataset=tsmc_nyc --test_dataset=tsmc_tky --category_method=None --context_method=gate --num_epochs=20 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu


# dataset concat --
# (ing)
python main.py --train_dataset=tsmc_nyc_tky --test_dataset=tsmc_tky_v2 --category_method=gate --context_method=gate --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cuda



##### Uncertainty Gate (A) -- 
# 초기 uc 세팅 
python main.py --dataset tsmc_nyc --category_method gate --context_method None --num_epochs=100 --batch_size=256 --maxlen=20 --dropout_rate=0.2

python compute_cat_uncertainty.py \
  --dataset tsmc_nyc \
  --state_dict_path log_train/tsmc_nyc_cat_gate_ctx_None/SASRec.epoch=100.lr=0.001.layer=2.head=1.hidden=50.maxlen=200.pth


python main.py \
  --dataset tsmc_nyc \
  --category_method uc_gate \
  --context_method None \
  --num_epochs 100 \
  --batch_size 256 \
  --maxlen 20 \
  --dropout_rate 0.2


##### Uncertainty Gate (B) (260208) -- 
<!-- kl_beta 스윕(필수): 성능/안정성에 영향이 커서 최소 3개는 돌려보는 게 좋아
추천 범위: 0(베이스라인), 1e-4, 1e-3, 1e-2
관찰 포인트:
학습 loss가 정상 감소하는지
HR/NDCG가 gate 대비 개선/유지되는지
kl_beta가 너무 크면 성능이 꺾이거나 gate가 과하게 “평평”해질 수 있음 -->


# bayes_gate (예시)
python main.py \
  --dataset tsmc_nyc \
  --category_method bayes_gate \
  --context_method None \
  --kl_beta 1e-3 \
  --num_epochs 100 \
  --batch_size 256 \
  --maxlen 200 \
  --dropout_rate 0.2 \
  --device cuda



# ing --------- 
python main.py \
--dataset yelp \
--category_method None \
--context_method None \
--num_epochs 500 \
--batch_size 256 \
--maxlen 200 \
--dropout_rate 0.2 \
--device cuda

# TODO ---------
python main.py \
--dataset yelp \
--category_method bayes_gate \
--context_method None \
--kl_beta 1e-3 \
--num_epochs 500 \
--batch_size 256 \
--maxlen 200 \
--dropout_rate 0.2 \
--device cuda

python main.py \
--dataset yelp \
--category_method gate \
--context_method None \
--num_epochs 500 \
--batch_size 256 \
--maxlen 200 \
--dropout_rate 0.2 \
--device cuda

