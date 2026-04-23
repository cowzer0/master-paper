import os
import time
import torch
import argparse
import copy  #251221 

from model import SASRec
from utils import *

def str2bool(s):
    if s not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s == 'true'

def fmt_metrics(m, ks):
    parts = [f'HR@{k}={m.get(f"HR@{k}",0):.4f}' for k in ks] + \
            [f'NDCG@{k}={m.get(f"NDCG@{k}",0):.4f}' for k in ks]
    return ', '.join(parts)

parser = argparse.ArgumentParser()
# parser.add_argument('--dataset', required=True)  # [기존] 251221 이전 코드
parser.add_argument('--dataset', default=None)  # [MyRec] 251221 추가, train_dataset 우선
parser.add_argument('--train_dir', default=None, type=str) # [SASRec] required=True
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=0.001, type=float)
parser.add_argument('--maxlen', default=200, type=int)
parser.add_argument('--hidden_units', default=50, type=int)
parser.add_argument('--num_blocks', default=2, type=int)
parser.add_argument('--num_epochs', default=200, type=int)  # [SASRec] default=1000
parser.add_argument('--num_heads', default=1, type=int)
parser.add_argument('--dropout_rate', default=0.2, type=float)
parser.add_argument('--cat_dropout', default=0.1, type=float)
parser.add_argument('--ctx_dropout', default=0.1, type=float)
parser.add_argument('--l2_emb', default=0.0, type=float)
parser.add_argument('--device', default='cpu', type=str)     # [SASRec] default='cuda'
parser.add_argument('--seed', default=None, type=int, help='Random seed for reproducibility')  ## [추가] multi-seed 실험용
parser.add_argument('--inference_only', default=False, type=str2bool)
parser.add_argument('--state_dict_path', default=None, type=str)
parser.add_argument('--norm_first', action='store_true', default=False)

# [MyRec]
parser.add_argument('--category_method', default='None', type=str,
                    choices=['None','add','scalar','concat','gate','uc_gate','bayes_gate'],
                    help='Category fusion: None or add/scalar/concat/gate/uc_gate/bayes_gate')
parser.add_argument('--context_method', default='None', type=str,
                    choices=['None','gate','bayes_gate'],
                    help='Temporal context fusion: None or gate/bayes_gate')

# Uncertainty-aware gate (uc_gate)
parser.add_argument('--category_uncertainty_path', default=None, type=str,
                    help="Path to 1-D category uncertainty vector U_c (len=category_num+1). "
                         "If not set and category_method=uc_gate, defaults to data/{dataset}_cat_uncertainty.txt")
parser.add_argument('--uc_beta_init', default=1.0, type=float,
                    help='Initial value for learnable scalar beta in uc_gate (beta is constrained > 0 via softplus).')

# Bayesian gate (bayes_gate)
parser.add_argument('--kl_beta', default=1e-3, type=float,
                    help='KL weight beta for bayes_gate (loss += kl_beta * KL).')
parser.add_argument('--results_dir', default='results', type=str,
                    help='Directory to save result JSON files.')

# [MyRec] 251221
parser.add_argument('--train_dataset', default=None, type=str)
parser.add_argument('--test_dataset',  default=None, type=str)


args = parser.parse_args()

if args.train_dataset is None and args.dataset is None:
    raise ValueError('--train_dataset 또는 --dataset 중 하나는 반드시 지정해야 합니다.')

if args.train_dataset is None:
    args.train_dataset = args.dataset
if args.test_dataset is None:
    args.test_dataset = args.dataset
print(f'train_dataset: {args.train_dataset}')
print(f'test_dataset: {args.test_dataset}')


if args.train_dir is None:
    args.train_dir = 'cat_' + args.category_method + '_ctx_' + args.context_method
    print(f'train_dir: {args.train_dir}')

if args.train_dataset is not None:
    log_root = f'log_train/{args.train_dataset}_to_{args.test_dataset}_{args.train_dir}'
else:
    log_root = f'log_train/{args.dataset}_{args.train_dir}'

os.makedirs(log_root, exist_ok=True)
with open(os.path.join(log_root, 'args.txt'), 'w') as f:
    f.write('\n'.join([str(k) + ',' + str(v) for k, v in sorted(vars(args).items(), key=lambda x: x[0])]))
f.close()


if __name__ == '__main__':

    ## [추가] seed 설정
    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        print(f'Seed set to {args.seed}')
    ## [추가 끝]

    if args.train_dataset is not None:
        u2i_index, i2u_index = build_index(args.train_dataset)

        dataset_train = data_partition(args.train_dataset)
        dataset_test  = data_partition(args.test_dataset)
        
        [user_train, user_valid, user_test, usernum_train, itemnum_train] = dataset_train
        [_, _, _, usernum_test, itemnum_test] = dataset_test
        
        # 교차-도시 대비: 임베딩 크기는 Union으로
        usernum_union = max(usernum_train, usernum_test)
        itemnum_union = max(itemnum_train, itemnum_test)


    else:
        u2i_index, i2u_index = build_index(args.dataset)

        # global dataset
        dataset = data_partition(args.dataset)
    
        [user_train, user_valid, user_test, usernum, itemnum] = dataset
    

    # SASRec + Temporal Context
    if args.context_method != 'None':
        if args.train_dataset is not None:
            [_, _, _, _, _, 
            hour_train, hour_valid, hour_test, 
            day_train, day_valid, day_test, 
            delt_train, delt_valid, delt_test] = data_partition_with_time_ctx(args.train_dataset)

            [_, _, _, _, _, 
            hour_train_t, hour_valid_t, hour_test_t, 
            day_train_t, day_valid_t, day_test_t, 
            delt_train_t, delt_valid_t, delt_test_t] = data_partition_with_time_ctx(args.test_dataset)

            #check 필요 (251229)
            time_ctx_train = {
                'hour': hour_train,
                'day': day_train,
                'delta': delt_train
            }
            time_ctx_valid = {
                'hour': hour_valid,
                'day': day_valid,
                'delta': delt_valid
            }
            time_ctx_test = {
                'hour': hour_test,
                'day': day_test,
                'delta': delt_test
            }

        else:
            [_, _, _, _, _, 
            hour_train, hour_valid, hour_test, 
            day_train, day_valid, day_test, 
            delt_train, delt_valid, delt_test] = data_partition_with_time_ctx(args.dataset)

            time_ctx_train = {
                'hour': hour_train,
                'day': day_train,
                'delta': delt_train
            }
            time_ctx_valid = {
                'hour': hour_valid,
                'day': day_valid,
                'delta': delt_valid
            }
            time_ctx_test = {
                'hour': hour_test,
                'day': day_test,
                'delta': delt_test
            }
    
    # num_batch = len(user_train) // args.batch_size # tail? + ((len(user_train) % args.batch_size) != 0)
    num_batch = (len(user_train) - 1) // args.batch_size + 1
    cc = 0.0
    for u in user_train:
        cc += len(user_train[u])
    print('average sequence length: %.2f' % (cc / len(user_train)))
    
    f = open(os.path.join(log_root, 'log.txt'), 'w')
    f.write('epoch (val_ndcg, val_hr) (test_ndcg, test_hr)\n')
    

    if args.train_dataset is not None:
        item_to_cat = None
        item_to_cat_test = None
        category_num = None
        category_uncertainty = None

        if args.category_method != 'None':
            item_to_cat      = np.loadtxt(f'data/{args.train_dataset}_item_to_cat.txt', dtype=np.int32)
            item_to_cat_test = np.loadtxt(f'data/{args.test_dataset}_item_to_cat.txt',  dtype=np.int32)
            category_num = int(max(item_to_cat.max(), item_to_cat_test.max()))
            print(f'category_num (union): {category_num}')

        if args.category_method == 'uc_gate':
            if args.category_uncertainty_path is None:
                args.category_uncertainty_path = f'data/{args.train_dataset}_cat_uncertainty.txt'
            if not os.path.exists(args.category_uncertainty_path):
                raise FileNotFoundError(
                    f"category_uncertainty_path not found: {args.category_uncertainty_path}\n"
                    f"Please create U_c file (1-D, len=category_num+1={category_num+1})."
                )
            if args.category_uncertainty_path.endswith('.npy'):
                category_uncertainty = np.load(args.category_uncertainty_path).astype(np.float32)
            else:
                category_uncertainty = np.loadtxt(args.category_uncertainty_path, dtype=np.float32)

    else:
        # SASRec + Category
        if args.category_method != 'None':
            item_to_cat = np.loadtxt(f'data/{args.dataset}_item_to_cat.txt', dtype=np.int32)
            category_num = int(item_to_cat.max())
            print(f'category_num: {category_num}')

        category_uncertainty = None
        if args.category_method == 'uc_gate':
            if args.category_uncertainty_path is None:
                args.category_uncertainty_path = f'data/{args.dataset}_cat_uncertainty.txt'
            if not os.path.exists(args.category_uncertainty_path):
                raise FileNotFoundError(
                    f"category_uncertainty_path not found: {args.category_uncertainty_path}\n"
                    f"Please create U_c file (1-D, len=category_num+1={category_num+1})."
                )
            if args.category_uncertainty_path.endswith('.npy'):
                category_uncertainty = np.load(args.category_uncertainty_path).astype(np.float32)
            else:
                category_uncertainty = np.loadtxt(args.category_uncertainty_path, dtype=np.float32)

    # SASRec 기존
    sampler = WarpSampler(
                User=user_train, 
                usernum=usernum_train if args.train_dataset is not None else usernum, 
                itemnum=itemnum_train if args.train_dataset is not None else itemnum, 
                batch_size=args.batch_size, 
                maxlen=args.maxlen, 
                n_workers=3, 
                category_method=args.category_method, 
                item_to_cat=item_to_cat if args.category_method != 'None' else None, 
                context_method=args.context_method, 
                TimeCtx=time_ctx_train if args.context_method != 'None' else None
                )
    model = SASRec(
                user_num=usernum_union if args.train_dataset is not None else usernum, 
                item_num=itemnum_union if args.train_dataset is not None else itemnum, 
                args=args,
                category_method=args.category_method,
                category_num=category_num if args.category_method != 'None' else None,
                context_method=args.context_method,
                category_uncertainty=category_uncertainty if args.category_method == 'uc_gate' else None
                ).to(args.device) # no ReLU activation in original SASRec implementation?
    
    # 가중치를 적절한 값으로 초기화(xavier_normal)
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except:
            pass # just ignore those failed init layers

    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0

    # this fails embedding init 'Embedding' object has no attribute 'dim'
    # model.apply(torch.nn.init.xavier_uniform_)
    
    model.train() # enable model training
    
    epoch_start_idx = 1
    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6:]
            epoch_start_idx = int(tail[:tail.find('.')]) + 1
        except: # in case your pytorch version is not 1.6 etc., pls debug by pdb if load weights failed
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            print('pdb enabled for your quick check, pls type exit() if you do not need it')
            import pdb; pdb.set_trace()
            
    # [MyRec] 평가지표 추가
    ks = (1, 5, 10, 20)
    if args.inference_only:
        model.eval()
        
        # t_test = evaluate(model=model, dataset=dataset, args=args, ks=ks, category_method=args.category_method)

        if args.train_dataset is not None:
            args_eval_test = copy.deepcopy(args)
            args_eval_test.dataset = args.test_dataset
            
        t_test = evaluate(
                    model=model, 
                    dataset=dataset_test if args.train_dataset is not None else dataset, 
                    args=args_eval_test if args.train_dataset is not None else args, 
                    ks=ks, 
                    category_method=args.category_method, 
                    item_to_cat=item_to_cat_test if args.category_method != 'None' else None, 
                    context_method=args.context_method,
                    collect_gate=True if (args.category_method != 'None') or (args.context_method != 'None') else False, 
                    gate_csv_path=f'log/gate_cat({args.category_method})_ctx({args.context_method}).csv'
                    )
        # print('test (NDCG@10: %.4f, HR@10: %.4f)' % (t_test[0], t_test[1]))
        
    
    # ce_criterion = torch.nn.CrossEntropyLoss()
    # https://github.com/NVIDIA/pix2pixHD/issues/9 how could an old bug appear again...
    bce_criterion = torch.nn.BCEWithLogitsLoss() # torch.nn.BCELoss()
    adam_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))


    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        if args.inference_only: break # just to decrease identition
        for step in range(num_batch): # tqdm(range(num_batch), total=num_batch, ncols=70, leave=False, unit='b'):
            
            # SASRec 기존
            if args.category_method == 'None': 
                # SASRec 기존
                if args.context_method == 'None':
                    u, seq, pos, neg = sampler.next_batch() # tuples to ndarray
                # SASRec + Temporal Context
                else:
                    u, seq, pos, neg, hours, days, delts = sampler.next_batch()
            else: 
                # SASRec + Category
                if args.context_method == 'None':
                    u, seq, pos, neg, cat_seq, pos_cat, neg_cat = sampler.next_batch() # tuples to ndarray
                # SASRec + Category + Temporal Context
                else:
                    u, seq, pos, neg, cat_seq, pos_cat, neg_cat, hours, days, delts = sampler.next_batch()
            u, seq, pos, neg = np.array(u), np.array(seq), np.array(pos), np.array(neg)
            
            # SASRec 기존
            if args.category_method == 'None':
                # SASRec 기존
                if args.context_method == 'None':
                    pos_logits, neg_logits, kl = model(u, seq, pos, neg)
                # SASRec + Temporal Context
                else:
                    ctx_seq = {'hour': np.array(hours), 'day': np.array(days), 'delta': np.array(delts)}
                    pos_logits, neg_logits, kl = model(u, seq, pos, neg, time_ctx=ctx_seq)
            else:
                # SASRec + Category
                if args.context_method == 'None':
                    pos_logits, neg_logits, kl = model(u, seq, pos, neg, cat_seq, pos_cat, neg_cat)
                # SASRec + Category + Temporal Context
                else:
                    ctx_seq = {'hour': np.array(hours), 'day': np.array(days), 'delta': np.array(delts)}
                    pos_logits, neg_logits, kl = model(u, seq, pos, neg, cat_seq, pos_cat, neg_cat, time_ctx=ctx_seq)
            
            pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(neg_logits.shape, device=args.device)
            # print("\neye ball check raw_logits:"); print(pos_logits); print(neg_logits) # check pos_logits > 0, neg_logits < 0
            adam_optimizer.zero_grad()
            indices = np.where(pos != 0)
            loss = bce_criterion(pos_logits[indices], pos_labels[indices])
            loss += bce_criterion(neg_logits[indices], neg_labels[indices])
            # torch.norm(param) returns the square root of the sum of squared weights (‖w‖₂), 
            # should be torch.norm(param)**2 or the way below which is faster.
            for param in model.item_emb.parameters(): loss += args.l2_emb * torch.sum(param ** 2)    
            # Bayesian gate KL regularization (kl is 0 for non-bayes methods)
            loss += args.kl_beta * kl
            loss.backward()
            adam_optimizer.step()
            if args.category_method == 'bayes_gate':
                # 디버깅용: KL이 실제로 들어오는지 확인 (non-bayes면 kl=0)
                try:
                    kl_val = float(kl.detach().cpu().item())
                except Exception:
                    kl_val = float(kl)
                print(f"loss in epoch {epoch} iteration {step}: {loss.item():.6f} (kl={kl_val:.6f})")  # expected 0.4~0.6 after init few epochs
            else:
                print("loss in epoch {} iteration {}: {}".format(epoch, step, loss.item())) # expected 0.4~0.6 after init few epochs

        if epoch % 20 == 0:
            model.eval()
            t1 = time.time() - t0
            T += t1
            print('Evaluating', end='')
            # t_test = evaluate(model, dataset, args, item_to_cat)

            if args.train_dataset is not None:
                args_eval_valid = copy.deepcopy(args)
                args_eval_valid.dataset = args.train_dataset 
                args_eval_test  = copy.deepcopy(args)
                args_eval_test.dataset = args.test_dataset 
            
            # SASRec 기존
            if args.category_method == 'None':
                # t_test = evaluate(model, dataset, args)
                # t_valid = evaluate_valid(model, dataset, args)
                t_test = evaluate(
                            model=model, 
                            dataset=dataset_test if args.train_dataset is not None else dataset, 
                            args=args_eval_test if args.train_dataset is not None else args, 
                            ks=ks, 
                            category_method=args.category_method, 
                            collect_gate=True, 
                            context_method=args.context_method)
                t_valid = evaluate_valid(
                            model=model, 
                            dataset=dataset_train if args.train_dataset is not None else dataset, 
                            args=args_eval_valid if args.train_dataset is not None else args, 
                            ks=ks, 
                            category_method=args.category_method, 
                            collect_gate=True, 
                            context_method=args.context_method)
            # SASRec + Category
            else: 
                t_test = evaluate(
                            model=model, 
                            dataset=dataset_test if args.train_dataset is not None else dataset, 
                            args=args_eval_test if args.train_dataset is not None else args, 
                            ks=ks, 
                            category_method=args.category_method, 
                            item_to_cat=item_to_cat_test if args.train_dataset is not None else item_to_cat, 
                            collect_gate=True, 
                            gate_csv_path='log/gate_stats.csv', 
                            context_method=args.context_method)
                t_valid = evaluate_valid(
                            model=model, 
                            dataset=dataset_train if args.train_dataset is not None else dataset, 
                            args=args_eval_valid if args.train_dataset is not None else args, 
                            ks=ks, 
                            category_method=args.category_method, 
                            item_to_cat=item_to_cat, 
                            collect_gate=True, 
                            gate_csv_path='log/gate_stats_valid.csv', 
                            context_method=args.context_method)
            # print('epoch:%d, time: %f(s), valid (NDCG@10: %.4f, HR@10: %.4f), test (NDCG@10: %.4f, HR@10: %.4f)'
            #         % (epoch, T, t_valid[0], t_valid[1], t_test[0], t_test[1]))
            print(f'epoch:{epoch}, time:{T:.2f}(s), valid ({fmt_metrics(t_valid, ks)}), test ({fmt_metrics(t_test, ks)})')


            # if t_valid[0] > best_val_ndcg or t_valid[1] > best_val_hr or t_test[0] > best_test_ndcg or t_test[1] > best_test_hr:
            #     best_val_ndcg = max(t_valid[0], best_val_ndcg)
            #     best_val_hr = max(t_valid[1], best_val_hr)
            #     best_test_ndcg = max(t_test[0], best_test_ndcg)
            #     best_test_hr = max(t_test[1], best_test_hr)
            #     folder = args.dataset + '_' + args.train_dir
            #     fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
            #     fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
            #     torch.save(model.state_dict(), os.path.join(folder, fname))

            # ks는 앞에서 만든 튜플(예: ks = tuple(int(x) for x in args.metrics_k.split(',') if x.strip()))
            primary_k = ks[0] if isinstance(ks, (list, tuple)) and len(ks) > 0 else 10

            val_ndcg  = t_valid.get(f'NDCG@{primary_k}', 0.0)
            val_hr    = t_valid.get(f'HR@{primary_k}', 0.0)
            test_ndcg = t_test.get(f'NDCG@{primary_k}', 0.0)
            test_hr   = t_test.get(f'HR@{primary_k}', 0.0)

            if (val_ndcg > best_val_ndcg) or (val_hr > best_val_hr) or (test_ndcg > best_test_ndcg) or (test_hr > best_test_hr):
                best_val_ndcg  = max(val_ndcg,  best_val_ndcg)
                best_val_hr    = max(val_hr,    best_val_hr)
                best_test_ndcg = max(test_ndcg, best_test_ndcg)
                best_test_hr   = max(test_hr,   best_test_hr)
                folder = log_root
                fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
                fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
                torch.save(model.state_dict(), os.path.join(folder, fname))

            f.write(str(epoch) + ' ' + str(t_valid) + ' ' + str(t_test) + '\n')
            f.flush()
            t0 = time.time()
            model.train()
    
        if epoch == args.num_epochs:
            folder = log_root
            fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
            fname = fname.format(args.num_epochs, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
            torch.save(model.state_dict(), os.path.join(folder, fname))
    
    f.close()
    sampler.close()

    ## [추가] 실험 결과 JSON 저장
    import json
    from datetime import datetime
    result_record = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'args': {k: v for k, v in vars(args).items()},
        'best_valid': {'NDCG': best_val_ndcg, 'HR': best_val_hr},
        'best_test': {'NDCG': best_test_ndcg, 'HR': best_test_hr},
        'final_valid': {k: round(v, 4) for k, v in t_valid.items()} if 't_valid' in dir() else {},
        'final_test': {k: round(v, 4) for k, v in t_test.items()} if 't_test' in dir() else {},
    }
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)
    seed_str = f'_seed{args.seed}' if args.seed is not None else ''
    result_fname = f'{results_dir}/{args.dataset}_cat{args.category_method}_ctx{args.context_method}{seed_str}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(result_fname, 'w') as rf:
        json.dump(result_record, rf, indent=2, ensure_ascii=False)
    print(f'Result saved: {result_fname}')
    ## [추가 끝]

    print("Done")
