to train:

```
<!-- python main.py --dataset=ml-1m --train_dir=default --maxlen=200 --dropout_rate=0.2 --device=cuda -->
python main.py --dataset=tsmc_nyc --train_dir=default --num_epochs=200 --maxlen=200 --dropout_rate=0.2 --device=cpu
```

output log:

```
250919
1. 기본 
    python main.py --dataset=tsmc_nyc --train_dir=default --num_epochs=200 --maxlen=200 --dropout_rate=0.2 --device=cpu
Evaluating....................epoch:200, time: 444.002307(s), valid (NDCG@10: 0.6888, HR@10: 0.7729), test (NDCG@10: 0.6485, HR@10: 0.7359)

2. category
    seqs = seqs + self.category_emb(cat_seqs)   
Evaluating....................epoch:200, time: 559.113728(s), valid (NDCG@10: 0.6551, HR@10: 0.7544), test (NDCG@10: 0.6111, HR@10: 0.7239)

3. 
    self.cat_scale = torch.nn.Parameter(torch.tensor(0.2))  # 학습 가능한 α
    self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)  # 선택: 합 후 안정화
Evaluating....................epoch:200, time: 559.802081(s), valid (NDCG@10: 0.5752, HR@10: 0.6971), test (NDCG@10: 0.5326, HR@10: 0.6556)

4. 게이트 융합
Evaluating....................epoch:200, time: 574.820413(s), valid (NDCG@10: 0.6806, HR@10: 0.7655), test (NDCG@10: 0.6661, HR@10: 0.7507)

5. concat -> projection
Evaluating....................epoch:200, time: 534.104073(s), valid (NDCG@10: 0.6686, HR@10: 0.7535), test (NDCG@10: 0.6521, HR@10: 0.7378)


251011

1. 
CLI: python main.py --dataset=tsmc_nyc --train_dir=default --num_epochs=20 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 208.00
category_num: 251
epoch:20, time:103.60(s), valid (HR@5=0.5217, HR@10=0.6260, HR@20=0.7248, NDCG@5=0.4156, NDCG@10=0.4499, NDCG@20=0.4750), test (HR@5=0.5199, HR@10=0.6113, HR@20=0.7304, NDCG@5=0.4185, NDCG@10=0.4478, NDCG@20=0.4780)


2. 
CLI: python main.py --dataset=tsmc_nyc --train_dir=default --num_epochs=200 --maxlen=200 --dropout_rate=0.2 --device=cpu
epoch:200, time:6727.72(s), valid (HR@5=0.7156, HR@10=0.7673, HR@20=0.8144, NDCG@5=0.6646, NDCG@10=0.6810, NDCG@20=0.6930), test (HR@5=0.6934, HR@10=0.7368, HR@20=0.7849, NDCG@5=0.6499, NDCG@10=0.6639, NDCG@20=0.6761)


251012
1. 
CLI: python main.py --dataset=tsmc_tky --train_dir=default --num_epochs=20 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 248.20
category_num: 247
epoch:20, time:192.51(s), valid (HR@5=0.7327, HR@10=0.7824, HR@20=0.8360, NDCG@5=0.6345, NDCG@10=0.6506, NDCG@20=0.6643), test (HR@5=0.6882, HR@10=0.7501, HR@20=0.8068, NDCG@5=0.6006, NDCG@10=0.6210, NDCG@20=0.6355)

2. 
CLI: python main.py --dataset=yelp --train_dir=default --category_method=gate --num_epochs=2 --batch_size=512 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 3.06
category_num: 885
epoch:2, time:86.88(s), valid (HR@5=0.1340, HR@10=0.2071, HR@20=0.3040, NDCG@5=0.0897, NDCG@10=0.1132, NDCG@20=0.1374), test (HR@5=0.1174, HR@10=0.1902, HR@20=0.2706, NDCG@5=0.0779, NDCG@10=0.1013, NDCG@20=0.1214)

3.  
python main.py --dataset=tsmc_nyc --train_dir=default --category_method=gate --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 208.00
category_num: 251
epoch:20, time:53.55(s), valid (HR@5=0.5180, HR@10=0.6187, HR@20=0.7211, NDCG@5=0.4130, NDCG@10=0.4452, NDCG@20=0.4714), test (HR@5=0.5263, HR@10=0.6196, HR@20=0.7175, NDCG@5=0.4125, NDCG@10=0.4425, NDCG@20=0.4673)

4. 
python main.py --dataset=yelp --train_dir=default --category_method=gate --num_epochs=10 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:10, time:451.48(s), valid (HR@5=0.1630, HR@10=0.2239, HR@20=0.3044, NDCG@5=0.1212, NDCG@10=0.1406, NDCG@20=0.1608), test (HR@5=0.1199, HR@10=0.1636, HR@20=0.2452, NDCG@5=0.0934, NDCG@10=0.1076, NDCG@20=0.1280)

5. 
python main.py --dataset=yelp --train_dir=default --category_method=gate --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:20, time:912.52(s), valid (HR@5=0.2071, HR@10=0.2732, HR@20=0.3413, NDCG@5=0.1626, NDCG@10=0.1840, NDCG@20=0.2011), test (HR@5=0.1571, HR@10=0.2199, HR@20=0.3153, NDCG@5=0.1181, NDCG@10=0.1381, NDCG@20=0.1620)

6. 
python main.py --dataset=yelp --train_dir=default --category_method=add --num_epochs=10 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:10, time:409.47(s), valid (HR@5=0.1440, HR@10=0.2071, HR@20=0.3103, NDCG@5=0.1084, NDCG@10=0.1288, NDCG@20=0.1549), test (HR@5=0.1305, HR@10=0.1801, HR@20=0.2805, NDCG@5=0.0907, NDCG@10=0.1068, NDCG@20=0.1318)
epoch:10, time:400.97(s), valid (HR@5=0.1450, HR@10=0.2108, HR@20=0.3105, NDCG@5=0.1047, NDCG@10=0.1258, NDCG@20=0.1509), test (HR@5=0.1280, HR@10=0.1825, HR@20=0.2754, NDCG@5=0.0894, NDCG@10=0.1068, NDCG@20=0.1300)

7.  
python main.py --dataset=yelp --train_dir=default --category_method=add --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:20, time:816.52(s), valid (HR@5=0.1605, HR@10=0.2274, HR@20=0.3220, NDCG@5=0.1201, NDCG@10=0.1417, NDCG@20=0.1654), test (HR@5=0.1165, HR@10=0.1766, HR@20=0.2633, NDCG@5=0.0811, NDCG@10=0.1002, NDCG@20=0.1221)

8. 
python main.py --dataset=yelp --train_dir=default --category_method=scalar --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
average sequence length: 3.06
category_num: 885
epoch:20, time:865.70(s), valid (HR@5=0.1987, HR@10=0.2598, HR@20=0.3385, NDCG@5=0.1544, NDCG@10=0.1743, NDCG@20=0.1939), test (HR@5=0.1651, HR@10=0.2139, HR@20=0.3129, NDCG@5=0.1237, NDCG@10=0.1394, NDCG@20=0.1643)


9. 
python main.py --dataset=yelp --train_dir=default --category_method=concat --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
Evaluating....................................epoch:20, time:955.18(s), valid (HR@5=0.1924, HR@10=0.2563, HR@20=0.3471, NDCG@5=0.1472, NDCG@10=0.1678, NDCG@20=0.1907), test (HR@5=0.1342, HR@10=0.1881, HR@20=0.2699, NDCG@5=0.0995, NDCG@10=0.1168, NDCG@20=0.1372)



10. 
python main.py --dataset=tsmc_tky --train_dir=default --category_method=None --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
average sequence length: 248.20
epoch:20, time:85.75(s), valid (HR@5=0.6616, HR@10=0.7519, HR@20=0.8269, NDCG@5=0.5500, NDCG@10=0.5792, NDCG@20=0.5982), test (HR@5=0.6337, HR@10=0.7266, HR@20=0.7985, NDCG@5=0.5181, NDCG@10=0.5482, NDCG@20=0.5666)


11. 
python main.py --dataset=tsmc_tky --train_dir=default --category_method=add --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
average sequence length: 248.20
category_num: 247
epoch:20, time:89.31(s), valid (HR@5=0.6912, HR@10=0.7562, HR@20=0.8264, NDCG@5=0.5864, NDCG@10=0.6076, NDCG@20=0.6253), test (HR@5=0.6546, HR@10=0.7266, HR@20=0.7985, NDCG@5=0.5625, NDCG@10=0.5858, NDCG@20=0.6039)



12. 
python main.py --dataset=tsmc_tky --train_dir=default --category_method=scalar --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:20, time:92.08(s), valid (HR@5=0.7462, HR@10=0.7976, HR@20=0.8452, NDCG@5=0.6554, NDCG@10=0.6721, NDCG@20=0.6841), test (HR@5=0.7004, HR@10=0.7584, HR@20=0.8168, NDCG@5=0.6165, NDCG@10=0.6354, NDCG@20=0.6502)


13. ing
python main.py --dataset=tsmc_tky --train_dir=default --category_method=gate --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:20, time:108.14(s), valid (HR@5=0.7309, HR@10=0.7907, HR@20=0.8447, NDCG@5=0.6386, NDCG@10=0.6579, NDCG@20=0.6716), test (HR@5=0.6886, HR@10=0.7523, HR@20=0.8133, NDCG@5=0.5990, NDCG@10=0.6198, NDCG@20=0.6353)

14. tobe
python main.py --dataset=tsmc_tky --train_dir=default --category_method=concat --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
epoch:20, time:102.29(s), valid (HR@5=0.7004, HR@10=0.7789, HR@20=0.8356, NDCG@5=0.6052, NDCG@10=0.6308, NDCG@20=0.6452), test (HR@5=0.6764, HR@10=0.7457, HR@20=0.8085, NDCG@5=0.5801, NDCG@10=0.6024, NDCG@20=0.6184)

15.
python main.py --dataset=yelp --train_dir=default --category_method=None --num_epochs=20 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu 
Evaluating....................................epoch:20, time:1034.68(s), valid (HR@5=0.1881, HR@10=0.2503, HR@20=0.3480, NDCG@5=0.1423, NDCG@10=0.1623, NDCG@20=0.1870), test (HR@5=0.1450, HR@10=0.2057, HR@20=0.2922, NDCG@5=0.1057, NDCG@10=0.1251, NDCG@20=0.1470)





251017
1. 
python main.py --dataset=tsmc_nyc --train_dir=default --category_method=None --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 208.00
loss in epoch 100 iteration 0: 0.16626882553100586
loss in epoch 100 iteration 1: 0.17056024074554443
loss in epoch 100 iteration 2: 0.1594182550907135
loss in epoch 100 iteration 3: 0.16131459176540375
loss in epoch 100 iteration 4: 0.17177560925483704
loss in epoch 100 iteration 5: 0.16409331560134888
loss in epoch 100 iteration 6: 0.1619049459695816
loss in epoch 100 iteration 7: 0.16533352434635162
loss in epoch 100 iteration 8: 0.16189396381378174
Evaluating....................epoch:100, time:372.27(s), valid (HR@5=0.7313, HR@10=0.7867, HR@20=0.8264, NDCG@5=0.6580, NDCG@10=0.6756, NDCG@20=0.6856), test (HR@5=0.6842, HR@10=0.7424, HR@20=0.7969, NDCG@5=0.6172, NDCG@10=0.6362, NDCG@20=0.6499)

python main.py --dataset=tsmc_nyc --train_dir=default --category_method=add --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 208.00
category_num: 251
loss in epoch 100 iteration 0: 0.14555391669273376
loss in epoch 100 iteration 1: 0.15337352454662323
loss in epoch 100 iteration 2: 0.1442238837480545
loss in epoch 100 iteration 3: 0.1502649188041687
loss in epoch 100 iteration 4: 0.14444199204444885
loss in epoch 100 iteration 5: 0.1490722894668579
loss in epoch 100 iteration 6: 0.14014986157417297
loss in epoch 100 iteration 7: 0.14599642157554626
loss in epoch 100 iteration 8: 0.14449818432331085
Evaluating....................epoch:100, time:305.05(s), valid (HR@5=0.6353, HR@10=0.7119, HR@20=0.7922, NDCG@5=0.5438, NDCG@10=0.5688, NDCG@20=0.5893), test (HR@5=0.5965, HR@10=0.6777, HR@20=0.7784, NDCG@5=0.5085, NDCG@10=0.5351, NDCG@20=0.5607)


python main.py --dataset=tsmc_nyc --train_dir=default --category_method=scalar --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.03427000716328621
loss in epoch 100 iteration 1: 0.04289092868566513
loss in epoch 100 iteration 2: 0.036033742129802704
loss in epoch 100 iteration 3: 0.04023309797048569
loss in epoch 100 iteration 4: 0.03828582540154457
loss in epoch 100 iteration 5: 0.03620866313576698
loss in epoch 100 iteration 6: 0.03677748888731003
loss in epoch 100 iteration 7: 0.03879249095916748
loss in epoch 100 iteration 8: 0.0334184393286705
Evaluating....................epoch:100, time:274.43(s), valid (HR@5=0.6971, HR@10=0.7535, HR@20=0.8079, NDCG@5=0.6401, NDCG@10=0.6583, NDCG@20=0.6721), test (HR@5=0.6833, HR@10=0.7415, HR@20=0.7876, NDCG@5=0.6225, NDCG@10=0.6411, NDCG@20=0.6528)




python main.py --dataset=tsmc_nyc --train_dir=default --category_method=concat --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.05734805390238762
loss in epoch 100 iteration 1: 0.05365186557173729
loss in epoch 100 iteration 2: 0.05986502766609192
loss in epoch 100 iteration 3: 0.0567680187523365
loss in epoch 100 iteration 4: 0.056177787482738495
loss in epoch 100 iteration 5: 0.050810977816581726
loss in epoch 100 iteration 6: 0.05738271772861481
loss in epoch 100 iteration 7: 0.05862949788570404
loss in epoch 100 iteration 8: 0.058208104223012924
Evaluating....................epoch:100, time:325.80(s), valid (HR@5=0.6833, HR@10=0.7378, HR@20=0.8024, NDCG@5=0.6246, NDCG@10=0.6426, NDCG@20=0.6589), test (HR@5=0.6620, HR@10=0.7276, HR@20=0.7969, NDCG@5=0.5930, NDCG@10=0.6139, NDCG@20=0.6313)


python main.py --dataset=tsmc_nyc --train_dir=default --category_method=gate --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.0350101962685585
loss in epoch 100 iteration 1: 0.04353019967675209
loss in epoch 100 iteration 2: 0.03920440375804901
loss in epoch 100 iteration 3: 0.040705982595682144
loss in epoch 100 iteration 4: 0.03444790840148926
loss in epoch 100 iteration 5: 0.04066974297165871
loss in epoch 100 iteration 6: 0.03577476367354393
loss in epoch 100 iteration 7: 0.03946366161108017
loss in epoch 100 iteration 8: 0.03806806355714798
Evaluating..........
Saved gate stats to log/gate_stats.csv
..........
Saved gate stats to log/gate_stats_valid.csv
epoch:100, time:331.11(s), valid (HR@5=0.7027, HR@10=0.7498, HR@20=0.8042, NDCG@5=0.6452, NDCG@10=0.6608, NDCG@20=0.6748), test (HR@5=0.6953, HR@10=0.7525, HR@20=0.8089, NDCG@5=0.6373, NDCG@10=0.6560, NDCG@20=0.6702)



2. 
python main.py --dataset=tsmc_tky --train_dir=default --category_method=None --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.09008797258138657
loss in epoch 100 iteration 1: 0.09722288697957993
loss in epoch 100 iteration 2: 0.09694236516952515
loss in epoch 100 iteration 3: 0.0837993249297142
loss in epoch 100 iteration 4: 0.0934392511844635
loss in epoch 100 iteration 5: 0.09105196595191956
loss in epoch 100 iteration 6: 0.0931636393070221
loss in epoch 100 iteration 7: 0.09479759633541107
loss in epoch 100 iteration 8: 0.0894801914691925
loss in epoch 100 iteration 9: 0.09253248572349548
loss in epoch 100 iteration 10: 0.09079442918300629
loss in epoch 100 iteration 11: 0.09507489949464798
loss in epoch 100 iteration 12: 0.09090173244476318
loss in epoch 100 iteration 13: 0.0888989120721817
loss in epoch 100 iteration 14: 0.08928853273391724
loss in epoch 100 iteration 15: 0.08860228955745697
loss in epoch 100 iteration 16: 0.09376363456249237
loss in epoch 100 iteration 17: 0.08927904069423676
Evaluating............................................epoch:100, time:840.25(s), valid (HR@5=0.8051, HR@10=0.8391, HR@20=0.8635, NDCG@5=0.7457, NDCG@10=0.7567, NDCG@20=0.7629), test (HR@5=0.7815, HR@10=0.8099, HR@20=0.8421, NDCG@5=0.7141, NDCG@10=0.7234, NDCG@20=0.7316)


python main.py --dataset=tsmc_tky --train_dir=default --category_method=add --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.08981990814208984
loss in epoch 100 iteration 1: 0.08471499383449554
loss in epoch 100 iteration 2: 0.08556190133094788
loss in epoch 100 iteration 3: 0.0846608504652977
loss in epoch 100 iteration 4: 0.08905008435249329
loss in epoch 100 iteration 5: 0.08615238219499588
loss in epoch 100 iteration 6: 0.08021192252635956
loss in epoch 100 iteration 7: 0.07999920845031738
loss in epoch 100 iteration 8: 0.0801873654127121
loss in epoch 100 iteration 9: 0.08267736434936523
loss in epoch 100 iteration 10: 0.08538362383842468
loss in epoch 100 iteration 11: 0.0827464908361435
loss in epoch 100 iteration 12: 0.08401355892419815
loss in epoch 100 iteration 13: 0.07866585999727249
loss in epoch 100 iteration 14: 0.0842776745557785
loss in epoch 100 iteration 15: 0.08037102222442627
loss in epoch 100 iteration 16: 0.08203558623790741
loss in epoch 100 iteration 17: 0.0856628268957138
Evaluating............................................epoch:100, time:562.25(s), valid (HR@5=0.7815, HR@10=0.8208, HR@20=0.8552, NDCG@5=0.7119, NDCG@10=0.7248, NDCG@20=0.7334), test (HR@5=0.7523, HR@10=0.7955, HR@20=0.8386, NDCG@5=0.6785, NDCG@10=0.6926, NDCG@20=0.7035)




python main.py --dataset=tsmc_tky --train_dir=default --category_method=scalar --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.03544902056455612
loss in epoch 100 iteration 1: 0.03156040608882904
loss in epoch 100 iteration 2: 0.03134572505950928
loss in epoch 100 iteration 3: 0.036578886210918427
loss in epoch 100 iteration 4: 0.03571222350001335
loss in epoch 100 iteration 5: 0.03549378737807274
loss in epoch 100 iteration 6: 0.03196294978260994
loss in epoch 100 iteration 7: 0.033801257610321045
loss in epoch 100 iteration 8: 0.030088577419519424
loss in epoch 100 iteration 9: 0.03411571681499481
loss in epoch 100 iteration 10: 0.032409749925136566
loss in epoch 100 iteration 11: 0.03727873042225838
loss in epoch 100 iteration 12: 0.03542023152112961
loss in epoch 100 iteration 13: 0.03498391807079315
loss in epoch 100 iteration 14: 0.032798007130622864
loss in epoch 100 iteration 15: 0.033618733286857605
loss in epoch 100 iteration 16: 0.03150646388530731
loss in epoch 100 iteration 17: 0.036165788769721985
Evaluating............................................epoch:100, time:947.82(s), valid (HR@5=0.8046, HR@10=0.8391, HR@20=0.8670, NDCG@5=0.7521, NDCG@10=0.7632, NDCG@20=0.7703), test (HR@5=0.7758, HR@10=0.8077, HR@20=0.8399, NDCG@5=0.7289, NDCG@10=0.7393, NDCG@20=0.7476)




python main.py --dataset=tsmc_tky --train_dir=default --category_method=concat --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
loss in epoch 100 iteration 0: 0.04928898066282272
loss in epoch 100 iteration 1: 0.049716584384441376
loss in epoch 100 iteration 2: 0.04149223491549492
loss in epoch 100 iteration 3: 0.04342813044786453
loss in epoch 100 iteration 4: 0.046495936810970306
loss in epoch 100 iteration 5: 0.048397235572338104
loss in epoch 100 iteration 6: 0.043153565376996994
loss in epoch 100 iteration 7: 0.046814367175102234
loss in epoch 100 iteration 8: 0.043212249875068665
loss in epoch 100 iteration 9: 0.0405898317694664
loss in epoch 100 iteration 10: 0.04852212220430374
loss in epoch 100 iteration 11: 0.049790311604738235
loss in epoch 100 iteration 12: 0.04886390268802643
loss in epoch 100 iteration 13: 0.04581112414598465
loss in epoch 100 iteration 14: 0.045227497816085815
loss in epoch 100 iteration 15: 0.04497777670621872
loss in epoch 100 iteration 16: 0.047177545726299286
loss in epoch 100 iteration 17: 0.04535520076751709
Evaluating............................................epoch:100, time:839.33(s), valid (HR@5=0.8007, HR@10=0.8334, HR@20=0.8644, NDCG@5=0.7478, NDCG@10=0.7584, NDCG@20=0.7663), test (HR@5=0.7815, HR@10=0.8177, HR@20=0.8456, NDCG@5=0.7179, NDCG@10=0.7295, NDCG@20=0.7366)



python main.py --dataset=tsmc_tky --train_dir=default --category_method=gate --num_epochs=100 --batch_size=128 --maxlen=200 --dropout_rate=0.2 --device=cpu
average sequence length: 248.20
category_num: 247
loss in epoch 100 iteration 0: 0.03515583649277687
loss in epoch 100 iteration 1: 0.03328216075897217
loss in epoch 100 iteration 2: 0.03375991806387901
loss in epoch 100 iteration 3: 0.03626322001218796
loss in epoch 100 iteration 4: 0.030896347016096115
loss in epoch 100 iteration 5: 0.037555113434791565
loss in epoch 100 iteration 6: 0.02912236750125885
loss in epoch 100 iteration 7: 0.036445826292037964
loss in epoch 100 iteration 8: 0.03484683856368065
loss in epoch 100 iteration 9: 0.038278721272945404
loss in epoch 100 iteration 10: 0.03282540291547775
loss in epoch 100 iteration 11: 0.03264957293868065
loss in epoch 100 iteration 12: 0.03262866660952568
loss in epoch 100 iteration 13: 0.03754106163978577
loss in epoch 100 iteration 14: 0.03475888818502426
loss in epoch 100 iteration 15: 0.02977459877729416
loss in epoch 100 iteration 16: 0.03621908277273178
loss in epoch 100 iteration 17: 0.034107308834791183
Evaluating......................
Saved gate stats to log/gate_stats.csv
......................
Saved gate stats to log/gate_stats_valid.csv
epoch:100, time:552.61(s), valid (HR@5=0.8072, HR@10=0.8352, HR@20=0.8587, NDCG@5=0.7622, NDCG@10=0.7711, NDCG@20=0.7772), test (HR@5=0.7767, HR@10=0.8094, HR@20=0.8408, NDCG@5=0.7289, NDCG@10=0.7396, NDCG@20=0.7476)






3. 

python main.py --dataset=yelp --train_dir=default --category_method=None --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu 
average sequence length: 3.06
loss in epoch 100 iteration 0: 0.025772791355848312
loss in epoch 100 iteration 1: 0.016616372391581535
loss in epoch 100 iteration 2: 0.02982255071401596
loss in epoch 100 iteration 3: 0.017776209861040115
loss in epoch 100 iteration 4: 0.027343973517417908
loss in epoch 100 iteration 5: 0.01883605122566223
loss in epoch 100 iteration 6: 0.023530449718236923
loss in epoch 100 iteration 7: 0.0214543454349041
loss in epoch 100 iteration 8: 0.027392026036977768
loss in epoch 100 iteration 9: 0.0326024666428566
loss in epoch 100 iteration 10: 0.02225896716117859
loss in epoch 100 iteration 11: 0.021022669970989227
loss in epoch 100 iteration 12: 0.024315129965543747
loss in epoch 100 iteration 13: 0.021409787237644196
loss in epoch 100 iteration 14: 0.023343177512288094
loss in epoch 100 iteration 15: 0.026925399899482727
loss in epoch 100 iteration 16: 0.028882890939712524
loss in epoch 100 iteration 17: 0.024697497487068176
loss in epoch 100 iteration 18: 0.026421189308166504
loss in epoch 100 iteration 19: 0.02320394478738308
loss in epoch 100 iteration 20: 0.022132188081741333
loss in epoch 100 iteration 21: 0.01995440572500229
loss in epoch 100 iteration 22: 0.023959912359714508
loss in epoch 100 iteration 23: 0.029460269957780838
loss in epoch 100 iteration 24: 0.021722134202718735
loss in epoch 100 iteration 25: 0.022086845710873604
loss in epoch 100 iteration 26: 0.02354055643081665
loss in epoch 100 iteration 27: 0.026599906384944916
loss in epoch 100 iteration 28: 0.02431991696357727
loss in epoch 100 iteration 29: 0.020168554037809372
loss in epoch 100 iteration 30: 0.0264632236212492
loss in epoch 100 iteration 31: 0.02189757116138935
loss in epoch 100 iteration 32: 0.024933699518442154
loss in epoch 100 iteration 33: 0.022753164172172546
loss in epoch 100 iteration 34: 0.021872099488973618
loss in epoch 100 iteration 35: 0.029862092807888985
loss in epoch 100 iteration 36: 0.01988919824361801
loss in epoch 100 iteration 37: 0.024881141260266304
loss in epoch 100 iteration 38: 0.017175188288092613
loss in epoch 100 iteration 39: 0.02242688648402691
loss in epoch 100 iteration 40: 0.029403049498796463
loss in epoch 100 iteration 41: 0.02039054036140442
loss in epoch 100 iteration 42: 0.02058335579931736
loss in epoch 100 iteration 43: 0.017512381076812744
loss in epoch 100 iteration 44: 0.031310588121414185
loss in epoch 100 iteration 45: 0.022190775722265244
loss in epoch 100 iteration 46: 0.023523002862930298
loss in epoch 100 iteration 47: 0.014712685719132423
loss in epoch 100 iteration 48: 0.019662965089082718
loss in epoch 100 iteration 49: 0.019088927656412125
loss in epoch 100 iteration 50: 0.02629517763853073
loss in epoch 100 iteration 51: 0.021792234852910042
loss in epoch 100 iteration 52: 0.023982252925634384
loss in epoch 100 iteration 53: 0.031970176845788956
loss in epoch 100 iteration 54: 0.02179974690079689
loss in epoch 100 iteration 55: 0.018305936828255653
loss in epoch 100 iteration 56: 0.028970107436180115
loss in epoch 100 iteration 57: 0.020680192857980728
loss in epoch 100 iteration 58: 0.020894110202789307
loss in epoch 100 iteration 59: 0.021357379853725433
loss in epoch 100 iteration 60: 0.027501996606588364
loss in epoch 100 iteration 61: 0.028402792289853096
loss in epoch 100 iteration 62: 0.02873997762799263
loss in epoch 100 iteration 63: 0.020836660638451576
loss in epoch 100 iteration 64: 0.021463867276906967
loss in epoch 100 iteration 65: 0.027426959946751595
loss in epoch 100 iteration 66: 0.018543049693107605
loss in epoch 100 iteration 67: 0.023247551172971725
loss in epoch 100 iteration 68: 0.023086773231625557
loss in epoch 100 iteration 69: 0.022874852642416954
loss in epoch 100 iteration 70: 0.017621122300624847
loss in epoch 100 iteration 71: 0.023919235914945602
loss in epoch 100 iteration 72: 0.02746126428246498
loss in epoch 100 iteration 73: 0.027521003037691116
loss in epoch 100 iteration 74: 0.020367775112390518
loss in epoch 100 iteration 75: 0.020694389939308167
loss in epoch 100 iteration 76: 0.02730470523238182
loss in epoch 100 iteration 77: 0.027071258053183556
Evaluating....................................epoch:100, time:3396.39(s), valid (HR@5=0.2321, HR@10=0.2907, HR@20=0.3623, NDCG@5=0.1770, NDCG@10=0.1960, NDCG@20=0.2139), test (HR@5=0.1543, HR@10=0.2160, HR@20=0.3017, NDCG@5=0.1198, NDCG@10=0.1395, NDCG@20=0.1611)


python main.py --dataset=yelp --train_dir=default --category_method=add --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu 
loss in epoch 100 iteration 0: 0.017176121473312378
loss in epoch 100 iteration 1: 0.01918771117925644
loss in epoch 100 iteration 2: 0.013252422213554382
loss in epoch 100 iteration 3: 0.018230365589261055
loss in epoch 100 iteration 4: 0.012176454067230225
loss in epoch 100 iteration 5: 0.01074180006980896
loss in epoch 100 iteration 6: 0.016071703284978867
loss in epoch 100 iteration 7: 0.01801689714193344
loss in epoch 100 iteration 8: 0.010968158021569252
loss in epoch 100 iteration 9: 0.018902694806456566
loss in epoch 100 iteration 10: 0.017457105219364166
loss in epoch 100 iteration 11: 0.01979503221809864
loss in epoch 100 iteration 12: 0.012790165841579437
loss in epoch 100 iteration 13: 0.020259853452444077
loss in epoch 100 iteration 14: 0.014428561553359032
loss in epoch 100 iteration 15: 0.019599294289946556
loss in epoch 100 iteration 16: 0.017255116254091263
loss in epoch 100 iteration 17: 0.012994865886867046
loss in epoch 100 iteration 18: 0.01873593032360077
loss in epoch 100 iteration 19: 0.021681152284145355
loss in epoch 100 iteration 20: 0.019536878913640976
loss in epoch 100 iteration 21: 0.014021320268511772
loss in epoch 100 iteration 22: 0.03462649881839752
loss in epoch 100 iteration 23: 0.02136995829641819
loss in epoch 100 iteration 24: 0.025697877630591393
loss in epoch 100 iteration 25: 0.021774593740701675
loss in epoch 100 iteration 26: 0.022133544087409973
loss in epoch 100 iteration 27: 0.029947888106107712
loss in epoch 100 iteration 28: 0.021565519273281097
loss in epoch 100 iteration 29: 0.012161355465650558
loss in epoch 100 iteration 30: 0.011508314870297909
loss in epoch 100 iteration 31: 0.017917221412062645
loss in epoch 100 iteration 32: 0.021845102310180664
loss in epoch 100 iteration 33: 0.016581347212195396
loss in epoch 100 iteration 34: 0.023717712610960007
loss in epoch 100 iteration 35: 0.012221047654747963
loss in epoch 100 iteration 36: 0.030745729804039
loss in epoch 100 iteration 37: 0.029123585671186447
loss in epoch 100 iteration 38: 0.013512933626770973
loss in epoch 100 iteration 39: 0.023079782724380493
loss in epoch 100 iteration 40: 0.01811341382563114
loss in epoch 100 iteration 41: 0.008126012980937958
loss in epoch 100 iteration 42: 0.01800369843840599
loss in epoch 100 iteration 43: 0.016057709231972694
loss in epoch 100 iteration 44: 0.010749135166406631
loss in epoch 100 iteration 45: 0.023306861519813538
loss in epoch 100 iteration 46: 0.009580319747328758
loss in epoch 100 iteration 47: 0.010175611823797226
loss in epoch 100 iteration 48: 0.01452929899096489
loss in epoch 100 iteration 49: 0.01257273368537426
loss in epoch 100 iteration 50: 0.012166604399681091
loss in epoch 100 iteration 51: 0.01644713059067726
loss in epoch 100 iteration 52: 0.013062425889074802
loss in epoch 100 iteration 53: 0.009463869966566563
loss in epoch 100 iteration 54: 0.023389441892504692
loss in epoch 100 iteration 55: 0.015756309032440186
loss in epoch 100 iteration 56: 0.014903945848345757
loss in epoch 100 iteration 57: 0.021032843738794327
loss in epoch 100 iteration 58: 0.013898178935050964
loss in epoch 100 iteration 59: 0.024356212466955185
loss in epoch 100 iteration 60: 0.010309598408639431
loss in epoch 100 iteration 61: 0.01499584037810564
loss in epoch 100 iteration 62: 0.024711672216653824
loss in epoch 100 iteration 63: 0.01666099950671196
loss in epoch 100 iteration 64: 0.02184430882334709
loss in epoch 100 iteration 65: 0.013791315257549286
loss in epoch 100 iteration 66: 0.006939440965652466
loss in epoch 100 iteration 67: 0.012543059885501862
loss in epoch 100 iteration 68: 0.01396346278488636
loss in epoch 100 iteration 69: 0.018832281231880188
loss in epoch 100 iteration 70: 0.030787909403443336
loss in epoch 100 iteration 71: 0.006318617612123489
loss in epoch 100 iteration 72: 0.021041657775640488
loss in epoch 100 iteration 73: 0.0062635415233671665
loss in epoch 100 iteration 74: 0.01930352672934532
loss in epoch 100 iteration 75: 0.02713412418961525
loss in epoch 100 iteration 76: 0.013255000114440918
loss in epoch 100 iteration 77: 0.00875172857195139
Evaluating....................................epoch:100, time:7293.06(s), valid (HR@5=0.1898, HR@10=0.2531, HR@20=0.3456, NDCG@5=0.1413, NDCG@10=0.1618, NDCG@20=0.1852), test (HR@5=0.1492, HR@10=0.2099, HR@20=0.2958, NDCG@5=0.1089, NDCG@10=0.1282, NDCG@20=0.1498)


python main.py --dataset=yelp --train_dir=default --category_method=scalar --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu 
loss in epoch 100 iteration 0: 0.004638174548745155
loss in epoch 100 iteration 1: 0.004555406514555216
loss in epoch 100 iteration 2: 0.009460237808525562
loss in epoch 100 iteration 3: 0.0171213336288929
loss in epoch 100 iteration 4: 0.021624207496643066
loss in epoch 100 iteration 5: 0.00476390216499567
loss in epoch 100 iteration 6: 0.0033245619852095842
loss in epoch 100 iteration 7: 0.01117653213441372
loss in epoch 100 iteration 8: 0.002747996710240841
loss in epoch 100 iteration 9: 0.0021322607062757015
loss in epoch 100 iteration 10: 0.0017978225369006395
loss in epoch 100 iteration 11: 0.008761012926697731
loss in epoch 100 iteration 12: 0.0023485401179641485
loss in epoch 100 iteration 13: 0.00708381924778223
loss in epoch 100 iteration 14: 0.006665298715233803
loss in epoch 100 iteration 15: 0.004248130135238171
loss in epoch 100 iteration 16: 0.0051636844873428345
loss in epoch 100 iteration 17: 0.00865968782454729
loss in epoch 100 iteration 18: 0.0024295919574797153
loss in epoch 100 iteration 19: 0.010467125102877617
loss in epoch 100 iteration 20: 0.006286841817200184
loss in epoch 100 iteration 21: 0.0076764910481870174
loss in epoch 100 iteration 22: 0.003711255267262459
loss in epoch 100 iteration 23: 0.004213932901620865
loss in epoch 100 iteration 24: 0.006707260850816965
loss in epoch 100 iteration 25: 0.008389906957745552
loss in epoch 100 iteration 26: 0.009131863713264465
loss in epoch 100 iteration 27: 0.0029296986758708954
loss in epoch 100 iteration 28: 0.008556997403502464
loss in epoch 100 iteration 29: 0.00276277307420969
loss in epoch 100 iteration 30: 0.007281969301402569
loss in epoch 100 iteration 31: 0.01217666082084179
loss in epoch 100 iteration 32: 0.005397269502282143
loss in epoch 100 iteration 33: 0.0031654497142881155
loss in epoch 100 iteration 34: 0.0032048970460891724
loss in epoch 100 iteration 35: 0.0050803194753825665
loss in epoch 100 iteration 36: 0.015056366100907326
loss in epoch 100 iteration 37: 0.0028241989202797413
loss in epoch 100 iteration 38: 0.005254043266177177
loss in epoch 100 iteration 39: 0.004291469231247902
loss in epoch 100 iteration 40: 0.011764276772737503
loss in epoch 100 iteration 41: 0.003608603496104479
loss in epoch 100 iteration 42: 0.007497122511267662
loss in epoch 100 iteration 43: 0.004424349404871464
loss in epoch 100 iteration 44: 0.009371770545840263
loss in epoch 100 iteration 45: 0.005433457903563976
loss in epoch 100 iteration 46: 0.008753775618970394
loss in epoch 100 iteration 47: 0.006776846945285797
loss in epoch 100 iteration 48: 0.012396810576319695
loss in epoch 100 iteration 49: 0.008447231724858284
loss in epoch 100 iteration 50: 0.0030844726134091616
loss in epoch 100 iteration 51: 0.0034979162737727165
loss in epoch 100 iteration 52: 0.007106991019099951
loss in epoch 100 iteration 53: 0.008371243253350258
loss in epoch 100 iteration 54: 0.014359058812260628
loss in epoch 100 iteration 55: 0.011411231011152267
loss in epoch 100 iteration 56: 0.01236784178763628
loss in epoch 100 iteration 57: 0.011980145238339901
loss in epoch 100 iteration 58: 0.004018572624772787
loss in epoch 100 iteration 59: 0.009496650658547878
loss in epoch 100 iteration 60: 0.006645506247878075
loss in epoch 100 iteration 61: 0.0057695405557751656
loss in epoch 100 iteration 62: 0.01613815501332283
loss in epoch 100 iteration 63: 0.008760238997638226
loss in epoch 100 iteration 64: 0.006729701533913612
loss in epoch 100 iteration 65: 0.011596716940402985
loss in epoch 100 iteration 66: 0.011508869007229805
loss in epoch 100 iteration 67: 0.005512430798262358
loss in epoch 100 iteration 68: 0.005964999087154865
loss in epoch 100 iteration 69: 0.0018345364369452
loss in epoch 100 iteration 70: 0.009160188026726246
loss in epoch 100 iteration 71: 0.0067117782309651375
loss in epoch 100 iteration 72: 0.007196451537311077
loss in epoch 100 iteration 73: 0.010616680607199669
loss in epoch 100 iteration 74: 0.0019669951871037483
loss in epoch 100 iteration 75: 0.0036695818416774273
loss in epoch 100 iteration 76: 0.015813462436199188
loss in epoch 100 iteration 77: 0.009367719292640686
Evaluating....................................epoch:100, time:15247.04(s), valid (HR@5=0.2827, HR@10=0.3584, HR@20=0.4319, NDCG@5=0.2173, NDCG@10=0.2419, NDCG@20=0.2606), test (HR@5=0.2070, HR@10=0.2699, HR@20=0.3615, NDCG@5=0.1568, NDCG@10=0.1771, NDCG@20=0.2001)








python main.py --dataset=yelp --train_dir=default --category_method=concat --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu 
loss in epoch 100 iteration 0: 0.0045003462582826614
loss in epoch 100 iteration 1: 0.0021015037782490253
loss in epoch 100 iteration 2: 0.01383223570883274
loss in epoch 100 iteration 3: 0.0019462557975202799
loss in epoch 100 iteration 4: 0.004066293127834797
loss in epoch 100 iteration 5: 0.005890980828553438
loss in epoch 100 iteration 6: 0.020132841542363167
loss in epoch 100 iteration 7: 0.00627627968788147
loss in epoch 100 iteration 8: 0.011205465532839298
loss in epoch 100 iteration 9: 0.005638875998556614
loss in epoch 100 iteration 10: 0.002303265267983079
loss in epoch 100 iteration 11: 0.006377454847097397
loss in epoch 100 iteration 12: 0.009630748070776463
loss in epoch 100 iteration 13: 0.007621049415320158
loss in epoch 100 iteration 14: 0.012633835896849632
loss in epoch 100 iteration 15: 0.008472219109535217
loss in epoch 100 iteration 16: 0.0020812773145735264
loss in epoch 100 iteration 17: 0.0025957904290407896
loss in epoch 100 iteration 18: 0.02567986026406288
loss in epoch 100 iteration 19: 0.011310759000480175
loss in epoch 100 iteration 20: 0.014900664798915386
loss in epoch 100 iteration 21: 0.007957912981510162
loss in epoch 100 iteration 22: 0.006015527993440628
loss in epoch 100 iteration 23: 0.009713973850011826
loss in epoch 100 iteration 24: 0.009416045621037483
loss in epoch 100 iteration 25: 0.011486129835247993
loss in epoch 100 iteration 26: 0.008432887494564056
loss in epoch 100 iteration 27: 0.007005238905549049
loss in epoch 100 iteration 28: 0.003114189486950636
loss in epoch 100 iteration 29: 0.013400576077401638
loss in epoch 100 iteration 30: 0.00797620601952076
loss in epoch 100 iteration 31: 0.012109911069273949
loss in epoch 100 iteration 32: 0.0012900596484541893
loss in epoch 100 iteration 33: 0.005262158811092377
loss in epoch 100 iteration 34: 0.017977692186832428
loss in epoch 100 iteration 35: 0.005244924686849117
loss in epoch 100 iteration 36: 0.010161178186535835
loss in epoch 100 iteration 37: 0.005253852345049381
loss in epoch 100 iteration 38: 0.02155403420329094
loss in epoch 100 iteration 39: 0.015494510531425476
loss in epoch 100 iteration 40: 0.013084890320897102
loss in epoch 100 iteration 41: 0.00733681907877326
loss in epoch 100 iteration 42: 0.012904845178127289
loss in epoch 100 iteration 43: 0.010274522006511688
loss in epoch 100 iteration 44: 0.009349658153951168
loss in epoch 100 iteration 45: 0.008802052587270737
loss in epoch 100 iteration 46: 0.004474211018532515
loss in epoch 100 iteration 47: 0.011859867721796036
loss in epoch 100 iteration 48: 0.002367001725360751
loss in epoch 100 iteration 49: 0.01274924911558628
loss in epoch 100 iteration 50: 0.009935973212122917
loss in epoch 100 iteration 51: 0.015140770934522152
loss in epoch 100 iteration 52: 0.004363450687378645
loss in epoch 100 iteration 53: 0.009320901706814766
loss in epoch 100 iteration 54: 0.007642409764230251
loss in epoch 100 iteration 55: 0.003393774386495352
loss in epoch 100 iteration 56: 0.004632703959941864
loss in epoch 100 iteration 57: 0.005390394013375044
loss in epoch 100 iteration 58: 0.008336182683706284
loss in epoch 100 iteration 59: 0.0040506646037101746
loss in epoch 100 iteration 60: 0.007315013557672501
loss in epoch 100 iteration 61: 0.005048785358667374
loss in epoch 100 iteration 62: 0.008876013569533825
loss in epoch 100 iteration 63: 0.009450809098780155
loss in epoch 100 iteration 64: 0.010626838542521
loss in epoch 100 iteration 65: 0.005289418622851372
loss in epoch 100 iteration 66: 0.005249437410384417
loss in epoch 100 iteration 67: 0.006817432586103678
loss in epoch 100 iteration 68: 0.009965362027287483
loss in epoch 100 iteration 69: 0.013535358011722565
loss in epoch 100 iteration 70: 0.02156510204076767
loss in epoch 100 iteration 71: 0.005193465854972601
loss in epoch 100 iteration 72: 0.008807748556137085
loss in epoch 100 iteration 73: 0.004032060503959656
loss in epoch 100 iteration 74: 0.0029420210048556328
loss in epoch 100 iteration 75: 0.0021046081092208624
loss in epoch 100 iteration 76: 0.00368609931319952
loss in epoch 100 iteration 77: 0.0043975901789963245
Evaluating....................................epoch:100, time:6592.08(s), valid (HR@5=0.2314, HR@10=0.3073, HR@20=0.3859, NDCG@5=0.1785, NDCG@10=0.2029, NDCG@20=0.2228), test (HR@5=0.1844, HR@10=0.2436, HR@20=0.3182, NDCG@5=0.1369, NDCG@10=0.1557, NDCG@20=0.1745)



python main.py --dataset=yelp --train_dir=default --category_method=gate --num_epochs=100 --batch_size=256 --maxlen=200 --dropout_rate=0.2 --device=cpu 
average sequence length: 3.06
category_num: 885
epoch:73, time:3934.06(s), valid (HR@5=0.2740, HR@10=0.3475, HR@20=0.4232, NDCG@5=0.2172, NDCG@10=0.2408, NDCG@20=0.2598), test (HR@5=0.2133, HR@10=0.2893, HR@20=0.3928, NDCG@5=0.1639, NDCG@10=0.1885, NDCG@20=0.2143)
loss in epoch 100 iteration 0: 0.005606846883893013
loss in epoch 100 iteration 1: 0.008463209494948387
loss in epoch 100 iteration 2: 0.010627823881804943
loss in epoch 100 iteration 3: 0.008528229780495167
loss in epoch 100 iteration 4: 0.0036467439495027065
loss in epoch 100 iteration 5: 0.0066645946353673935
loss in epoch 100 iteration 6: 0.008506826125085354
loss in epoch 100 iteration 7: 0.0052106985822319984
loss in epoch 100 iteration 8: 0.02399076148867607
loss in epoch 100 iteration 9: 0.002914006821811199
loss in epoch 100 iteration 10: 0.006016391795128584
loss in epoch 100 iteration 11: 0.010972010903060436
loss in epoch 100 iteration 12: 0.005202991422265768
loss in epoch 100 iteration 13: 0.012124091386795044
loss in epoch 100 iteration 14: 0.004004751332104206
loss in epoch 100 iteration 15: 0.008122799918055534
loss in epoch 100 iteration 16: 0.010834772139787674
loss in epoch 100 iteration 17: 0.010932393372058868
loss in epoch 100 iteration 18: 0.005214144475758076
loss in epoch 100 iteration 19: 0.010987714864313602
loss in epoch 100 iteration 20: 0.011833271011710167
loss in epoch 100 iteration 21: 0.010753819718956947
loss in epoch 100 iteration 22: 0.014088042080402374
loss in epoch 100 iteration 23: 0.014780986122786999
loss in epoch 100 iteration 24: 0.00909450277686119
loss in epoch 100 iteration 25: 0.00870574451982975
loss in epoch 100 iteration 26: 0.018662240356206894
loss in epoch 100 iteration 27: 0.01595669612288475
loss in epoch 100 iteration 28: 0.006199218332767487
loss in epoch 100 iteration 29: 0.0045188539661467075
loss in epoch 100 iteration 30: 0.009151504375040531
loss in epoch 100 iteration 31: 0.005227992311120033
loss in epoch 100 iteration 32: 0.00323521438986063
loss in epoch 100 iteration 33: 0.002780616283416748
loss in epoch 100 iteration 34: 0.0022581671364605427
loss in epoch 100 iteration 35: 0.019357705488801003
loss in epoch 100 iteration 36: 0.0057005747221410275
loss in epoch 100 iteration 37: 0.007588647771626711
loss in epoch 100 iteration 38: 0.004913365002721548
loss in epoch 100 iteration 39: 0.004870707169175148
loss in epoch 100 iteration 40: 0.011693286709487438
loss in epoch 100 iteration 41: 0.014138455502688885
loss in epoch 100 iteration 42: 0.001989183947443962
loss in epoch 100 iteration 43: 0.002478770213201642
loss in epoch 100 iteration 44: 0.003917744383215904
loss in epoch 100 iteration 45: 0.0027987381909042597
loss in epoch 100 iteration 46: 0.004751222208142281
loss in epoch 100 iteration 47: 0.0035345256328582764
loss in epoch 100 iteration 48: 0.0013473365688696504
loss in epoch 100 iteration 49: 0.004151619970798492
loss in epoch 100 iteration 50: 0.005198904778808355
loss in epoch 100 iteration 51: 0.0040237861685454845
loss in epoch 100 iteration 52: 0.00874029379338026
loss in epoch 100 iteration 53: 0.009400902315974236
loss in epoch 100 iteration 54: 0.009516025893390179
loss in epoch 100 iteration 55: 0.008528928272426128
loss in epoch 100 iteration 56: 0.010113008320331573
loss in epoch 100 iteration 57: 0.010207030922174454
loss in epoch 100 iteration 58: 0.010357707738876343
loss in epoch 100 iteration 59: 0.0022911671549081802
loss in epoch 100 iteration 60: 0.005469239316880703
loss in epoch 100 iteration 61: 0.0038951989263296127
loss in epoch 100 iteration 62: 0.005414305254817009
loss in epoch 100 iteration 63: 0.007137139327824116
loss in epoch 100 iteration 64: 0.005199201870709658
loss in epoch 100 iteration 65: 0.003245687810704112
loss in epoch 100 iteration 66: 0.00602366728708148
loss in epoch 100 iteration 67: 0.01134190522134304
loss in epoch 100 iteration 68: 0.01602679304778576
loss in epoch 100 iteration 69: 0.010583842173218727
loss in epoch 100 iteration 70: 0.006310032680630684
loss in epoch 100 iteration 71: 0.005575012881308794
loss in epoch 100 iteration 72: 0.007995977997779846
loss in epoch 100 iteration 73: 0.02001735009253025
loss in epoch 100 iteration 74: 0.0055616763420403
loss in epoch 100 iteration 75: 0.005102014169096947
loss in epoch 100 iteration 76: 0.009962876327335835
loss in epoch 100 iteration 77: 0.008716389536857605
Evaluating..................
Saved gate stats to log/gate_stats.csv
..................
Saved gate stats to log/gate_stats_valid.csv
epoch:100, time:5218.97(s), valid (HR@5=0.2824, HR@10=0.3446, HR@20=0.4244, NDCG@5=0.2213, NDCG@10=0.2412, NDCG@20=0.2613), test (HR@5=0.2193, HR@10=0.3043, HR@20=0.4102, NDCG@5=0.1663, NDCG@10=0.1939, NDCG@20=0.2205)






```


