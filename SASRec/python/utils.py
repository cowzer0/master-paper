import sys
import copy
import torch
import random
import os
import pandas as pd
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Queue

def build_index(dataset_name):

    ui_mat = np.loadtxt('data/%s.txt' % dataset_name, dtype=np.int32)

    n_users = ui_mat[:, 0].max()
    n_items = ui_mat[:, 1].max()

    u2i_index = [[] for _ in range(n_users + 1)]
    i2u_index = [[] for _ in range(n_items + 1)]

    for ui_pair in ui_mat:
        u2i_index[ui_pair[0]].append(ui_pair[1])
        i2u_index[ui_pair[1]].append(ui_pair[0])

    return u2i_index, i2u_index

# sampler for batch generation
def random_neq(l, r, s):
    t = np.random.randint(l, r)  # 사용자가 이미 방문한 아이템 제외
    while t in s:
        t = np.random.randint(l, r)
    return t  # 사용자가 이미 방문한 아이템 제외한 랜덤한 아이템 반환


def sample_function(user_train, usernum, itemnum, batch_size, maxlen, result_queue, SEED, 
                    category_method='None', item_to_cat=None, context_method='None', TimeCtx=None):
    def sample(uid):

        # uid = np.random.randint(1, usernum + 1)
        while len(user_train[uid]) <= 1: uid = np.random.randint(1, usernum + 1)

        seq = np.zeros([maxlen], dtype=np.int32)
        pos = np.zeros([maxlen], dtype=np.int32)
        neg = np.zeros([maxlen], dtype=np.int32)
        nxt = user_train[uid][-1]
        idx = maxlen - 1

        ts = set(user_train[uid])
        # 시간 컨텍스트 버퍼 준비
        if context_method != 'None':
            hours = np.zeros([maxlen], dtype=np.int32)
            days = np.zeros([maxlen], dtype=np.int32)
            delts = np.zeros([maxlen], dtype=np.float32)
            h_list = np.array(TimeCtx['hour'][uid], dtype=np.int32)
            d_list = np.array(TimeCtx['day'][uid], dtype=np.int32)
            dt_list= np.array(TimeCtx['delta'][uid], dtype=np.float32)

        for i_idx, i in enumerate(reversed(user_train[uid][:-1])):
            seq[idx] = i
            pos[idx] = nxt
            neg[idx] = random_neq(1, itemnum + 1, ts)          # Don't need "if nxt != 0"
            if context_method != 'None':
                src_idx = len(user_train[uid][:-1]) - 1 - i_idx
                hours[idx] = h_list[src_idx]
                days[idx] = d_list[src_idx]
                delts[idx] = dt_list[src_idx]
            nxt = i
            idx -= 1
            if idx == -1: break
        
        # 카테고리 시퀀스/라벨
        if category_method != 'None':
            cat_seq = item_to_cat[seq]
            pos_cat = item_to_cat[pos]
            neg_cat = item_to_cat[neg]
            if context_method != 'None':
                return (uid, seq, pos, neg, cat_seq, pos_cat, neg_cat, hours, days, delts)
            else:
                return (uid, seq, pos, neg, cat_seq, pos_cat, neg_cat)

        else:
            if context_method != 'None':
                return (uid, seq, pos, neg, hours, days, delts)
            else:
                return (uid, seq, pos, neg)


    np.random.seed(SEED)
    uids = np.arange(1, usernum+1, dtype=np.int32)
    counter = 0
    while True:
        if counter % usernum == 0:
            np.random.shuffle(uids)
        one_batch = []
        for i in range(batch_size):
            one_batch.append(sample(uids[counter % usernum]))
            counter += 1
        result_queue.put(zip(*one_batch))


class WarpSampler(object):
    def __init__(self, User, usernum, itemnum, batch_size=64, maxlen=10, n_workers=1, category_method='None', item_to_cat=None, context_method='None', TimeCtx=None):
        self.result_queue = Queue(maxsize=n_workers * 10)
        self.processors = []
        for i in range(n_workers):
            self.processors.append(
                Process(target=sample_function, args=(User,
                                                      usernum,
                                                      itemnum,
                                                      batch_size,
                                                      maxlen,
                                                      self.result_queue,
                                                      np.random.randint(2e9),
                                                      category_method,
                                                      item_to_cat,
                                                      context_method,
                                                      TimeCtx
                                                      )))
            self.processors[-1].daemon = True
            self.processors[-1].start()

    def next_batch(self):
        return self.result_queue.get()

    def close(self):
        for p in self.processors:
            p.terminate()
            p.join()


# train/val/test data generation
def data_partition(fname):
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    # assume user/item index starting from 1
    f = open('data/%s.txt' % fname, 'r')
    for line in f:
        u, i = line.rstrip().split(' ')
        u = int(u)
        i = int(i)
        usernum = max(u, usernum)
        itemnum = max(i, itemnum)
        User[u].append(i)

    for user in User:
        nfeedback = len(User[user])
        if nfeedback < 4:                          # To be rigorous, the training set needs at least two data points to learn
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])
    return [user_train, user_valid, user_test, usernum, itemnum]



# 시간 컨텍스트 파일(u i t_epoch hour day delta_hours)로부터 바로 파티션
def data_partition_with_time_ctx(fname):
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    Hour = defaultdict(list)
    Day = defaultdict(list)
    Delt = defaultdict(list)

    path = 'data/%s_time_ctx.txt' % fname
    if not os.path.exists(path):
        raise FileNotFoundError(f"not found: {path}")

    with open(path, 'r') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            u, i, t_epoch, hour, day, delta_h = parts[:6]
            u = int(u); i = int(i)
            usernum = max(u, usernum)
            itemnum = max(i, itemnum)
            User[u].append(i)
            Hour[u].append(int(hour))
            Day[u].append(int(day))
            Delt[u].append(float(delta_h))

    user_train, user_valid, user_test = {}, {}, {}
    hour_train, hour_valid, hour_test = {}, {}, {}
    day_train, day_valid, day_test = {}, {}, {}
    delt_train, delt_valid, delt_test = {}, {}, {}

    for user in User:
        n = len(User[user])
        if n < 4:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user]  = []
            hour_train[user] = Hour[user]
            hour_valid[user] = []
            hour_test[user]  = []
            day_train[user]  = Day[user]
            day_valid[user]  = []
            day_test[user]   = []
            delt_train[user] = Delt[user]
            delt_valid[user] = []
            delt_test[user]  = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = [User[user][-2]]
            user_test[user]  = [User[user][-1]]
            hour_train[user] = Hour[user][:-2]
            hour_valid[user] = [Hour[user][-2]]
            hour_test[user]  = [Hour[user][-1]]
            day_train[user]  = Day[user][:-2]
            day_valid[user]  = [Day[user][-2]]
            day_test[user]   = [Day[user][-1]]
            delt_train[user] = Delt[user][:-2]
            delt_valid[user] = [Delt[user][-2]]
            delt_test[user]  = [Delt[user][-1]]

    return [user_train, user_valid, user_test, usernum, itemnum,
            hour_train, hour_valid, hour_test,
            day_train, day_valid, day_test,
            delt_train, delt_valid, delt_test]

# # 타임스탬프 리스트 → (hour, day, delta_hours) 파생 유틸
# def _to_h_d_dt(ts_list):
#     hours, days, deltas = [], [], []
#     prev = None
#     for t in ts_list:
#         dt = datetime.fromtimestamp(int(t))
#         hours.append(dt.hour)
#         days.append(dt.weekday())
#         deltas.append(0.0 if prev is None else max(0.0, (t - prev) / 3600.0))
#         prev = t
#     return hours, days, deltas

# TODO: merge evaluate functions for test and val set
# evaluate on test set
def evaluate(model, dataset, args, 
            ks=(10,20,40), 
            category_method='None', item_to_cat=None, context_method='None', 
            collect_gate=False, gate_csv_path='log/gate.csv'):
    [train, valid, test, usernum, itemnum] = copy.deepcopy(dataset)

    if category_method != 'None':
        # 게이트 집계 버퍼
        cat_num = int(item_to_cat.max())
        gate_last_sum = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_cnt = np.zeros(cat_num + 1, dtype=np.int64)
        # 추가 누적 버퍼
        gate_last_sq_sum = np.zeros(cat_num + 1, dtype=np.float64)
        hr_by_cat = {f'HR@{k}': np.zeros(cat_num + 1, dtype=np.float64) for k in ks}
        prev_same_sum = np.zeros(cat_num + 1, dtype=np.int64)
        prev_exist_cnt = np.zeros(cat_num + 1, dtype=np.int64)
        prev_cat_freq_sum = np.zeros(cat_num + 1, dtype=np.float64)

        # cat+time 대비: i/u 컴포넌트 버퍼
        gate_last_sum_i = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_cnt_i = np.zeros(cat_num + 1, dtype=np.int64)
        gate_last_sq_sum_i = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_sum_u = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_cnt_u = np.zeros(cat_num + 1, dtype=np.int64)
        gate_last_sq_sum_u = np.zeros(cat_num + 1, dtype=np.float64)

    
    # 누적 버퍼
    # NDCG = 0.0
    # HT = 0.0
    # valid_user = 0.0
    metrics_sum = {f'HR@{k}':0.0 for k in ks}
    metrics_sum.update({f'NDCG@{k}':0.0 for k in ks})
    N = 0.0

    u_gate_sum, u_gate_sq_sum, u_gate_cnt = 0.0, 0.0, 0.0  # 251123 추가
    # 원시 행 저장 버퍼
    ctx_rows = []  # {'user':u,'hour':h,'day':d,'delta':dt,'gate_u_last_mean':s_u}
    ctx_rows_cate = []
    # context-only: 시간대/요일/간격구간 누적 버퍼
    u_hour_sum = np.zeros(24, dtype=np.float64)
    u_hour_sq_sum = np.zeros(24, dtype=np.float64)
    u_hour_cnt = np.zeros(24, dtype=np.int64)
    u_day_sum = np.zeros(7, dtype=np.float64)
    u_day_sq_sum = np.zeros(7, dtype=np.float64)
    u_day_cnt = np.zeros(7, dtype=np.int64)
    dt_bins = np.array([0.0, 1.0, 6.0, 24.0, 72.0, 168.0, float('inf')], dtype=np.float64)  # [0,1),[1,6),[6,24),[24,72),[72,168),[168,inf)
    nbins = len(dt_bins) - 1
    u_dt_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_sq_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_cnt = np.zeros(nbins, dtype=np.int64)
    # context-only: 시간대/요일/간격구간 누적 버퍼
    u_hour_sum = np.zeros(24, dtype=np.float64)
    u_hour_sq_sum = np.zeros(24, dtype=np.float64)
    u_hour_cnt = np.zeros(24, dtype=np.int64)
    u_day_sum = np.zeros(7, dtype=np.float64)
    u_day_sq_sum = np.zeros(7, dtype=np.float64)
    u_day_cnt = np.zeros(7, dtype=np.int64)
    dt_bins = np.array([0.0, 1.0, 6.0, 24.0, 72.0, 168.0, float('inf')], dtype=np.float64)  # [0,1),[1,6),[6,24),[24,72),[72,168),[168,inf)
    nbins = len(dt_bins) - 1
    u_dt_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_sq_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_cnt = np.zeros(nbins, dtype=np.int64)

    if context_method != 'None':
        [_, _, _, _, _, 
        hour_train, hour_valid, hour_test, 
        day_train, day_valid, day_test, 
        delt_train, delt_valid, delt_test] = data_partition_with_time_ctx(args.dataset)
        # time_ctx_train = {
        #     'hour': hour_train,
        #     'day': day_train,
        #     'delta': delt_train
        # }
        # time_ctx_valid = {
        #     'hour': hour_valid,
        #     'day': day_valid,
        #     'delta': delt_valid
        # }
        # time_ctx_test = {
        #     'hour': hour_test,
        #     'day': day_test,
        #     'delta': delt_test
        # }

    if usernum>10000:
        users = random.sample(range(1, usernum + 1), 10000)
    else:
        users = range(1, usernum + 1)

    for u in users:
        if len(train[u]) < 1 or len(test[u]) < 1: 
                continue

        # 시퀀스 구성
        cat_seq = None  # 카테고리 미사용 시 참조 에러 방지
        seq = np.zeros([args.maxlen], dtype=np.int32)
        if context_method != 'None':
            hours = np.zeros([args.maxlen], dtype=np.int32)
            days  = np.zeros([args.maxlen], dtype=np.int32)
            delts = np.zeros([args.maxlen], dtype=np.float32)
        idx = args.maxlen - 1
        seq[idx] = valid[u][0]
        if context_method != 'None':
            # valid 시점의 컨텍스트 사용
            hours[idx] = int(hour_valid[u][0]) if len(hour_valid[u])>0 else 0
            days[idx]  = int(day_valid[u][0])  if len(day_valid[u])>0 else 0
            delts[idx] = float(delt_valid[u][0]) if len(delt_valid[u])>0 else 0.0
        idx -= 1
        for i in reversed(train[u]):
            seq[idx] = i
            if context_method != 'None':
                pos_in_train = len(train[u]) - 1 - (args.maxlen - 2 - idx)
                if 0 <= pos_in_train < len(hour_train[u]):
                    hours[idx] = int(hour_train[u][pos_in_train])
                    days[idx]  = int(day_train[u][pos_in_train])
                    delts[idx] = float(delt_train[u][pos_in_train])
            idx -= 1
            if idx == -1: 
                break
        rated = set(train[u])
        rated.add(0)
        item_idx = [test[u][0]]
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated: 
                t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        
        if category_method != 'None':
            # 카테고리 구성
            cat_seq = item_to_cat[seq]
            cat_idx = item_to_cat[np.array(item_idx, dtype=np.int32)]

            # SASRec + Category + Time
            if context_method != 'None':
                ctx_seq = {'hour': np.array([hours]) if 'hours' in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'day':  np.array([days])  if 'days'  in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'delta':np.array([delts]) if 'delts' in locals() else np.zeros((1,args.maxlen),dtype=np.float32)}
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx, [cat_seq], cat_idx]],
                    time_ctx=ctx_seq,
                    collect_gate=collect_gate  #check 고민 (251229)
                )

            # SASRec + Category
            else:
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx, [cat_seq], cat_idx]],
                    collect_gate=collect_gate
                )
        
        else: 
            # SASRec + Time
            if context_method != 'None':
                ctx_seq = {'hour': np.array([hours]) if 'hours' in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'day':  np.array([days])  if 'days'  in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'delta':np.array([delts]) if 'delts' in locals() else np.zeros((1,args.maxlen),dtype=np.float32)}
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx]],
                    time_ctx=ctx_seq,
                    collect_gate=collect_gate  #check 고민 (251229)
                )
            # SASRec
            else:
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx]],
                    collect_gate=collect_gate
                )
        predictions = predictions[0] # - for 1st argsort DESC


        # # 게이트 요약(마지막 타임스텝, 차원평균)
        # if collect_gate and hasattr(model, '_last_gate'):
        #     # _last_gate: (B, T, d) 텐서
        #     g = model._last_gate
        #     if isinstance(g, torch.Tensor):
        #         g = g.detach().cpu().numpy()
        #     g_scalar_last = g.mean(axis=-1)[0, -1]  # (B,T)->(B,) -> 스칼라
        #     last_cat = int(cat_seq[-1])
        #     if last_cat >= 0:
        #         gate_last_sum[last_cat] += float(g_scalar_last)
        #         gate_last_cnt[last_cat] += 1

        # # 랭크 → HR/NDCG 누적
        # rank = predictions.argsort().argsort()[0].item()
        # for k in ks:
        #     metrics_sum[f'HR@{k}'] += 1.0 if rank < k else 0.0
        #     metrics_sum[f'NDCG@{k}'] += (1/np.log2(rank+2)) if rank < k else 0.0

        # 게이트 요약(마지막 타임스텝, 차원평균)
        if collect_gate and hasattr(model, '_last_gate'):
            # _last_gate: (B, T, d) 텐서
            g = model._last_gate

            gi, gc, gu = None, None, None

            if isinstance(g, (tuple, list)) and len(g) == 3:
                gi, gc, gu = g
            else:
                if (category_method in ['gate', 'uc_gate', 'bayes_gate']) and (context_method == 'None'):
                    gc = g
                elif (category_method == 'None') and (context_method != 'None'):
                    gu = g

            def _to_np(x):
                if x is None:
                    return None
                if isinstance(x, torch.Tensor):
                    return x.detach().cpu().numpy()
                return x            
            gi, gc, gu = _to_np(gi), _to_np(gc), _to_np(gu)

            def _last_scalar(x):
                return float(x.mean(axis=-1)[0, -1])

            # 마지막 비-제로 아이템의 카테고리
            nz_idx = np.where(seq != 0)[0]
            last_cat_nz = -1
            if (item_to_cat is not None) and (cat_seq is not None) and len(nz_idx) >= 1:
                last_idx = nz_idx[-1]
                last_cat_nz = int(cat_seq[last_idx])

            # 컴포넌트별 집계
            if (gi is not None) and (last_cat_nz >= 0):
                s = _last_scalar(gi)
                gate_last_sum_i[last_cat_nz] += s
                gate_last_sq_sum_i[last_cat_nz] += s ** 2
                gate_last_cnt_i[last_cat_nz] += 1
            if (gc is not None) and (last_cat_nz >= 0):
                s = _last_scalar(gc)
                gate_last_sum[last_cat_nz] += s
                gate_last_sq_sum[last_cat_nz] += s ** 2
                gate_last_cnt[last_cat_nz] += 1
                if (category_method in ['gate', 'uc_gate', 'bayes_gate']) and (context_method == 'None'):
                    ctx_rows_cate.append({
                        'user': int(u),
                        'category_id': int(last_cat_nz),
                        'gate_c_last_mean': float(s),
                    })
            if (gu is not None) and (last_cat_nz >= 0):
                s = _last_scalar(gu)
                gate_last_sum_u[last_cat_nz] += s
                gate_last_sq_sum_u[last_cat_nz] += s ** 2
                gate_last_cnt_u[last_cat_nz] += 1

            # context-only(u 게이트) 전체/그룹 누적
            if (category_method == 'None') and (context_method != 'None') and (gu is not None):
                s = _last_scalar(gu)
                u_gate_sum += s
                u_gate_sq_sum += s ** 2
                u_gate_cnt += 1
                # 그룹 기준: 마지막 비-제로 타임스텝의 hour/day/delta
                if len(nz_idx) >= 1:
                    last_idx2 = nz_idx[-1]
                    try:
                        h_val = int(hours[last_idx2]); d_val = int(days[last_idx2]); dt_val = float(delts[last_idx2])
                        if 0 <= h_val < 24:
                            u_hour_sum[h_val] += s
                            u_hour_sq_sum[h_val] += s ** 2
                            u_hour_cnt[h_val] += 1
                        if 0 <= d_val < 7:
                            u_day_sum[d_val] += s
                            u_day_sq_sum[d_val] += s ** 2
                            u_day_cnt[d_val] += 1
                        # delta bin
                        # find j such that dt_bins[j] <= dt_val < dt_bins[j+1]
                        j = None
                        for b in range(nbins):
                            if dt_bins[b] <= dt_val < dt_bins[b+1]:
                                j = b; break
                        if j is not None:
                            u_dt_sum[j] += s
                            u_dt_sq_sum[j] += s ** 2
                            u_dt_cnt[j] += 1
                        # 원시 행 저장
                        ctx_rows.append({
                            'user': int(u),
                            'hour': int(h_val),
                            'day': int(d_val),
                            'delta': float(dt_val),
                            'gate_u_last_mean': float(s),
                        })
                    except Exception:
                        pass

            # cat+time 포함: gu가 있으면 원시 행 저장(중복 저장 방지 위해 context-only와 분리)
            if (context_method != 'None') and (gu is not None):
                if len(nz_idx) >= 1:
                    last_idx2 = nz_idx[-1]
                    try:
                        h_val = int(hours[last_idx2]); d_val = int(days[last_idx2]); dt_val = float(delts[last_idx2])
                        s_u = _last_scalar(gu)
                        ctx_rows.append({
                            'user': int(u),
                            'hour': int(h_val),
                            'day': int(d_val),
                            'delta': float(dt_val),
                            'gate_u_last_mean': float(s_u),
                        })
                    except Exception:
                        pass

            # 직전 동일/과거 빈도(마지막 비-제로 기준) - 1회만
            if (last_cat_nz >= 0) and (cat_seq is not None):
                if len(nz_idx) >= 2:
                    prev_exist_cnt[last_cat_nz] += 1
                    prev_cat = int(cat_seq[nz_idx[-2]])
                    prev_same_sum[last_cat_nz] += int(prev_cat == last_cat_nz)
                prev_cat_freq_sum[last_cat_nz] += float(np.sum(cat_seq[nz_idx[:-1]] == last_cat_nz))

            ##### 삭제 (대체) (251105 22pm)
            # g_scalar_last = g.mean(axis=-1)[0, -1]  # (B,T)->(B,) -> 스칼라
            # last_cat = int(cat_seq[-1])
            # if last_cat >= 0:
            #     gate_last_sum[last_cat] += float(g_scalar_last)
            #     gate_last_sq_sum[last_cat] += float(g_scalar_last) ** 2
            #     gate_last_cnt[last_cat] += 1
            #     # 직전 동일/과거 빈도(마지막 비-제로 기준)
            #     nz_idx = np.where(seq != 0)[0]
            #     if len(nz_idx) >= 1:
            #         last_idx = nz_idx[-1]
            #         last_cat_nz = int(cat_seq[last_idx])
            #         if len(nz_idx) >= 2:
            #             prev_exist_cnt[last_cat_nz] += 1
            #             prev_cat = int(cat_seq[nz_idx[-2]])
            #             prev_same_sum[last_cat_nz] += int(prev_cat == last_cat_nz)
            #         prev_cat_freq_sum[last_cat_nz] += float(np.sum(cat_seq[nz_idx[:-1]] == last_cat_nz))


        # 랭크 → HR/NDCG 누적
        rank = predictions.argsort().argsort()[0].item()

        for k in ks:
            metrics_sum[f'HR@{k}'] += 1.0 if rank < k else 0.0
            metrics_sum[f'NDCG@{k}'] += (1/np.log2(rank+2)) if rank < k else 0.0

        if collect_gate and hasattr(model, '_last_gate') and (item_to_cat is not None) and (cat_seq is not None):
            # HR@K by last category (마지막 비-제로 카테고리 기준)
            nz_idx = np.where(seq != 0)[0]
            if len(nz_idx) >= 1:
                lc = int(cat_seq[nz_idx[-1]])
                if lc > 0:
                    for k in ks:
                        hr_by_cat[f'HR@{k}'][lc] += 1.0 if rank < k else 0.0

        N += 1.0
        if N % 100 == 0:
            print('.', end=""); sys.stdout.flush()

        # valid_user += 1

        # if rank < 10:
        #     NDCG += 1 / np.log2(rank + 2)
        #     HT += 1
        # if valid_user % 100 == 0:
        #     print('.', end="")
        #     sys.stdout.flush()

    # 평균 지표
    metrics = {m: (v / N if N>0 else 0.0) for m,v in metrics_sum.items()}

    # # 게이트 CSV 저장
    # if collect_gate:
    #     rows = []
    #     for c in range(1, cat_num+1):
    #         if gate_last_cnt[c] > 0:
    #             rows.append({
    #                 'category_id': c,
    #                 'count': int(gate_last_cnt[c]),
    #                 'gate_mean_last': gate_last_sum[c] / gate_last_cnt[c]
    #             })
    #     if len(rows) > 0:
    #         df = pd.DataFrame(rows).sort_values('gate_mean_last', ascending=False)
    #         os.makedirs(os.path.dirname(gate_csv_path), exist_ok=True)
    #         df.to_csv(gate_csv_path, index=False)
    #         print(f"\nSaved gate stats to {gate_csv_path}")
    
    # 게이트 CSV 저장
    if collect_gate:
        if (category_method != 'None') and ('cat_num' in locals()):
            rows = []
            for c in range(1, cat_num+1):
                if gate_last_cnt[c] > 0 or gate_last_cnt_i[c] > 0 or gate_last_cnt_u[c] > 0:
                    # c-컴포넌트
                    mean_c = (gate_last_sum[c] / gate_last_cnt[c]) if gate_last_cnt[c] > 0 else 0.0
                    var_c = max((gate_last_sq_sum[c] / max(gate_last_cnt[c],1)) - mean_c ** 2, 0.0)
                    std_c = float(np.sqrt(var_c))
                    # i/u-컴포넌트
                    mean_i = (gate_last_sum_i[c] / gate_last_cnt_i[c]) if gate_last_cnt_i[c] > 0 else 0.0
                    var_i = max((gate_last_sq_sum_i[c] / max(gate_last_cnt_i[c],1)) - mean_i ** 2, 0.0)
                    std_i = float(np.sqrt(var_i))

                    mean_u = (gate_last_sum_u[c] / gate_last_cnt_u[c]) if gate_last_cnt_u[c] > 0 else 0.0
                    var_u = max((gate_last_sq_sum_u[c] / max(gate_last_cnt_u[c],1)) - mean_u ** 2, 0.0)
                    std_u = float(np.sqrt(var_u))

                    row = {
                        'category_id': c,
                        'count': int(max(gate_last_cnt[c], gate_last_cnt_i[c], gate_last_cnt_u[c])),
                        'gate_mean_last': mean_c,           # (호환성: c)
                        'gate_std_last': std_c,              # (호환성: c)
                        'gate_i_mean_last': mean_i,
                        'gate_i_std_last': std_i,
                        'gate_u_mean_last': mean_u,
                        'gate_u_std_last': std_u,
                        'prev_same_ratio': float(prev_same_sum[c] / max(prev_exist_cnt[c], 1)),
                        'prev_cat_freq_mean': float(prev_cat_freq_sum[c] / max(gate_last_cnt[c], 1)),
                    }
                    for k in ks:
                        row[f'HR@{k}_by_last'] = float(hr_by_cat[f'HR@{k}'][c] / max(gate_last_cnt[c], 1))
                    rows.append(row)

            if len(rows) > 0:
                df = pd.DataFrame(rows).sort_values('gate_mean_last', ascending=False)
                os.makedirs(os.path.dirname(gate_csv_path), exist_ok=True)
                df.to_csv(gate_csv_path, index=False)
                print(f"\nSaved gate stats to {gate_csv_path}")
        else:
            # context-only: u-게이트 전체 + 시간대/요일/간격구간별 저장(세 파일)
            base_dir = os.path.dirname(gate_csv_path)
            base_name = os.path.splitext(os.path.basename(gate_csv_path))[0]
            os.makedirs(base_dir, exist_ok=True)

            # 전체
            mean_u = (u_gate_sum / max(u_gate_cnt, 1))
            var_u = max((u_gate_sq_sum / max(u_gate_cnt, 1)) - mean_u ** 2, 0.0)
            std_u = float(np.sqrt(var_u))
            df_all = pd.DataFrame([{
                'count': int(u_gate_cnt),
                'gate_u_mean_last': float(mean_u),
                'gate_u_std_last': float(std_u),
            }])
            df_all.to_csv(os.path.join(base_dir, f"{base_name}_overall.csv"), index=False)

            # 시간대
            rows_h = []
            for h in range(24):
                if u_hour_cnt[h] > 0:
                    mu = u_hour_sum[h] / u_hour_cnt[h]
                    var = max((u_hour_sq_sum[h] / u_hour_cnt[h]) - mu ** 2, 0.0)
                    rows_h.append({
                        'hour': h,
                        'count': int(u_hour_cnt[h]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_h:
                pd.DataFrame(rows_h).sort_values('hour').to_csv(
                    os.path.join(base_dir, f"{base_name}_hour.csv"), index=False)

            # 요일
            rows_d = []
            for d in range(7):
                if u_day_cnt[d] > 0:
                    mu = u_day_sum[d] / u_day_cnt[d]
                    var = max((u_day_sq_sum[d] / u_day_cnt[d]) - mu ** 2, 0.0)
                    rows_d.append({
                        'day': d,
                        'count': int(u_day_cnt[d]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_d:
                pd.DataFrame(rows_d).sort_values('day').to_csv(
                    os.path.join(base_dir, f"{base_name}_day.csv"), index=False)

            # 간격 구간
            rows_dt = []
            for j in range(nbins):
                if u_dt_cnt[j] > 0:
                    mu = u_dt_sum[j] / u_dt_cnt[j]
                    var = max((u_dt_sq_sum[j] / u_dt_cnt[j]) - mu ** 2, 0.0)
                    left = dt_bins[j]; right = dt_bins[j+1]
                    rows_dt.append({
                        'delta_bin_left': float(left),
                        'delta_bin_right': float(right),
                        'count': int(u_dt_cnt[j]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_dt:
                pd.DataFrame(rows_dt).to_csv(
                    os.path.join(base_dir, f"{base_name}_delta.csv"), index=False)
            print(f"\nSaved gate stats (overall/hour/day/delta) under {base_dir}")

        # 공통: 원시 행 저장
        try:
            base_dir2 = os.path.dirname(gate_csv_path)
            base_name2 = os.path.splitext(os.path.basename(gate_csv_path))[0]
            os.makedirs(base_dir2, exist_ok=True)
            if ctx_rows:
                pd.DataFrame(ctx_rows).to_csv(
                    os.path.join(base_dir2, f"{base_name2}_rows.csv"), index=False
                )
                print(f"Saved raw gate rows to {os.path.join(base_dir2, f'{base_name2}_rows.csv')}")
            if ctx_rows_cate:
                pd.DataFrame(ctx_rows_cate).to_csv(
                    os.path.join(base_dir2, f"{base_name2}_rows_cate.csv"), index=False
                )
                print(f"Saved raw gate rows (category) to {os.path.join(base_dir2, f'{base_name2}_rows_cate.csv')}")
        except Exception as e:
            print(f"failed to save raw gate rows: {e}")

    # return NDCG / valid_user, HT / valid_user
    return metrics



# evaluate on val set
def evaluate_valid(model, dataset, args, ks=(10,20,40), category_method='None', item_to_cat=None, collect_gate=False, gate_csv_path='log/gate_stats_valid.csv', context_method='None'):
    [train, valid, test, usernum, itemnum] = copy.deepcopy(dataset)

    if category_method != 'None':
        # 게이트 집계 버퍼
        cat_num = int(item_to_cat.max())
        gate_last_sum = np.zeros(cat_num + 1, dtype=np.float64)        
        gate_last_cnt = np.zeros(cat_num + 1, dtype=np.int64)          
        # 추가 누적 버퍼
        gate_last_sq_sum = np.zeros(cat_num + 1, dtype=np.float64)     
        hr_by_cat = {f'HR@{k}': np.zeros(cat_num + 1, dtype=np.float64) for k in ks}
        prev_same_sum = np.zeros(cat_num + 1, dtype=np.int64)
        prev_exist_cnt = np.zeros(cat_num + 1, dtype=np.int64)
        prev_cat_freq_sum = np.zeros(cat_num + 1, dtype=np.float64)

        # cat+time 대비 i/u 컴포넌트 버퍼
        gate_last_sum_i = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_cnt_i = np.zeros(cat_num + 1, dtype=np.int64)
        gate_last_sq_sum_i = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_sum_u = np.zeros(cat_num + 1, dtype=np.float64)
        gate_last_cnt_u = np.zeros(cat_num + 1, dtype=np.int64)
        gate_last_sq_sum_u = np.zeros(cat_num + 1, dtype=np.float64)

    # 누적 버퍼
    metrics_sum = {f'HR@{k}': 0.0 for k in ks}
    metrics_sum.update({f'NDCG@{k}': 0.0 for k in ks})
    N = 0.0

    u_gate_sum, u_gate_sq_sum, u_gate_cnt = 0.0, 0.0, 0.0  # 251123 추가
    # 원시 행 저장 버퍼
    ctx_rows = []
    ctx_rows_cate = []
    # context-only: 시간대/요일/간격구간 누적 버퍼
    u_hour_sum = np.zeros(24, dtype=np.float64)
    u_hour_sq_sum = np.zeros(24, dtype=np.float64)
    u_hour_cnt = np.zeros(24, dtype=np.int64)
    u_day_sum = np.zeros(7, dtype=np.float64)
    u_day_sq_sum = np.zeros(7, dtype=np.float64)
    u_day_cnt = np.zeros(7, dtype=np.int64)
    dt_bins = np.array([0.0, 1.0, 6.0, 24.0, 72.0, 168.0, float('inf')], dtype=np.float64)  # [0,1),[1,6),[6,24),[24,72),[72,168),[168,inf)
    nbins = len(dt_bins) - 1
    u_dt_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_sq_sum = np.zeros(nbins, dtype=np.float64)
    u_dt_cnt = np.zeros(nbins, dtype=np.int64)

    if context_method != 'None':
        [_, _, _, _, _, 
        hour_train, hour_valid, hour_test, 
        day_train, day_valid, day_test, 
        delt_train, delt_valid, delt_test] = data_partition_with_time_ctx(args.dataset)

    if usernum>10000:
        users = random.sample(range(1, usernum + 1), 10000)
    else:
        users = range(1, usernum + 1)
    
    for u in users:
        if len(train[u]) < 1 or len(valid[u]) < 1:
            continue

        # 시퀀스 구성
        cat_seq = None  # 카테고리 미사용 시 참조 에러 방지
        seq = np.zeros([args.maxlen], dtype=np.int32)
        if context_method != 'None':
            hours = np.zeros([args.maxlen], dtype=np.int32)
            days  = np.zeros([args.maxlen], dtype=np.int32)
            delts = np.zeros([args.maxlen], dtype=np.float32)
        idx = args.maxlen - 1
        for i in reversed(train[u]):
            seq[idx] = i
            if context_method != 'None':
                pos_in_train = len(train[u]) - 1 - (args.maxlen - 1 - idx)
                if 0 <= pos_in_train < len(hour_train[u]):
                    hours[idx] = int(hour_train[u][pos_in_train])
                    days[idx]  = int(day_train[u][pos_in_train])
                    delts[idx] = float(delt_train[u][pos_in_train])
            idx -= 1
            if idx == -1: break

        rated = set(train[u])
        rated.add(0)
        item_idx = [valid[u][0]]
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated: t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        if category_method != 'None':
            # 카테고리
            cat_seq = item_to_cat[seq]
            cat_idx = item_to_cat[np.array(item_idx, dtype=np.int32)]

            if context_method != 'None':
                ctx_seq = {'hour': np.array([hours]) if 'hours' in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'day':  np.array([days])  if 'days'  in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'delta':np.array([delts]) if 'delts' in locals() else np.zeros((1,args.maxlen),dtype=np.float32)}
                predictions = -model.predict(
                    np.array([seq]), np.array(item_idx), 
                    np.array([cat_seq]), np.array(cat_idx),
                    time_ctx=ctx_seq,
                    collect_gate=collect_gate  #check 고민 (251229)
                )
            # SASRec + Category
            else:
                predictions = -model.predict(
                    np.array([seq]), np.array(item_idx), 
                    np.array([cat_seq]), np.array(cat_idx),
                    collect_gate=collect_gate
                )
        else:
            # SASRec + Time
            if context_method != 'None':
                ctx_seq = {'hour': np.array([hours]) if 'hours' in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'day':  np.array([days])  if 'days'  in locals() else np.zeros((1,args.maxlen),dtype=np.int32),
                           'delta':np.array([delts]) if 'delts' in locals() else np.zeros((1,args.maxlen),dtype=np.float32)}
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx]],
                    time_ctx=ctx_seq,
                    collect_gate=collect_gate
                )
            # SASRec
            else:
                predictions = -model.predict(
                    *[np.array(x) for x in [[seq], item_idx]],
                    collect_gate=collect_gate
                )
        predictions = predictions[0]

        # # 게이트 요약(마지막 타임스텝, 차원평균)
        # if collect_gate and hasattr(model, '_last_gate'):
        #     g = model._last_gate
        #     if isinstance(g, torch.Tensor):
        #         g = g.detach().cpu().numpy()
        #     g_last_scalar = float(g[0, -1].mean())
        #     last_cat = int(cat_seq[-1])
        #     if last_cat > 0:
        #         gate_last_sum[last_cat] += g_last_scalar
        #         gate_last_cnt[last_cat] += 1

        # # 랭크 → HR/NDCG 누적
        # rank = predictions.argsort().argsort()[0].item()
        # for k in ks:
        #     if rank < k:
        #         metrics_sum[f'HR@{k}'] += 1.0
        #         metrics_sum[f'NDCG@{k}'] += 1.0 / np.log2(rank + 2)


        # 게이트 요약(마지막 타임스텝, 차원평균)
        if collect_gate and hasattr(model, '_last_gate'):
            g = model._last_gate

            gi, gc, gu = None, None, None

            if isinstance(g, (tuple, list)) and len(g) == 3:
                gi, gc, gu = g
            else:
                if (category_method in ['gate', 'uc_gate', 'bayes_gate']) and (context_method == 'None'):  # category gate only
                    gc = g
                elif (category_method == 'None') and (context_method != 'None'):  # context-only gate
                    gu = g
                else:
                    gc = g

            def _to_np(x):
                if x is None: return None
                if isinstance(x, torch.Tensor): x = x.detach().cpu().numpy()
                return x
            gi, gc, gu = _to_np(gi), _to_np(gc), _to_np(gu)

            def _last_scalar(x):
                return float(x.mean(axis=-1)[0, -1])

            nz_idx = np.where(seq != 0)[0]
            last_cat_nz = -1
            if (item_to_cat is not None) and (cat_seq is not None) and (len(nz_idx) >= 1):
                last_idx = nz_idx[-1]
                last_cat_nz = int(cat_seq[last_idx])

            if (gi is not None) and (last_cat_nz > 0):
                s = _last_scalar(gi)
                gate_last_sum_i[last_cat_nz] += s
                gate_last_sq_sum_i[last_cat_nz] += s ** 2
                gate_last_cnt_i[last_cat_nz] += 1
            if (gc is not None) and (last_cat_nz > 0):
                s = _last_scalar(gc)
                gate_last_sum[last_cat_nz] += s
                gate_last_sq_sum[last_cat_nz] += s ** 2
                gate_last_cnt[last_cat_nz] += 1
                if (category_method in ['gate', 'uc_gate', 'bayes_gate']) and (context_method == 'None'):
                    ctx_rows_cate.append({
                        'user': int(u),
                        'category_id': int(last_cat_nz),
                        'gate_c_last_mean': float(s),
                    })
            if (gu is not None) and (last_cat_nz > 0):
                s = _last_scalar(gu)
                gate_last_sum_u[last_cat_nz] += s
                gate_last_sq_sum_u[last_cat_nz] += s ** 2
                gate_last_cnt_u[last_cat_nz] += 1

            if (last_cat_nz > 0) and (cat_seq is not None):
                if len(nz_idx) >= 2:
                    prev_exist_cnt[last_cat_nz] += 1
                    prev_cat = int(cat_seq[nz_idx[-2]])
                    prev_same_sum[last_cat_nz] += int(prev_cat == last_cat_nz)
                prev_cat_freq_sum[last_cat_nz] += float(np.sum(cat_seq[nz_idx[:-1]] == last_cat_nz))

            # context-only(u 게이트) 전체/그룹 누적
            if (category_method == 'None') and (context_method != 'None') and (gu is not None):
                s = _last_scalar(gu)
                u_gate_sum += s
                u_gate_sq_sum += s ** 2
                u_gate_cnt += 1
                # 그룹 기준: 마지막 비-제로 타임스텝의 hour/day/delta
                if len(nz_idx) >= 1:
                    last_idx2 = nz_idx[-1]
                    try:
                        h_val = int(hours[last_idx2]); d_val = int(days[last_idx2]); dt_val = float(delts[last_idx2])
                        if 0 <= h_val < 24:
                            u_hour_sum[h_val] += s
                            u_hour_sq_sum[h_val] += s ** 2
                            u_hour_cnt[h_val] += 1
                        if 0 <= d_val < 7:
                            u_day_sum[d_val] += s
                            u_day_sq_sum[d_val] += s ** 2
                            u_day_cnt[d_val] += 1
                        # delta bin
                        j = None
                        for b in range(nbins):
                            if dt_bins[b] <= dt_val < dt_bins[b+1]:
                                j = b; break
                        if j is not None:
                            u_dt_sum[j] += s
                            u_dt_sq_sum[j] += s ** 2
                            u_dt_cnt[j] += 1
                        # 원시 행 저장
                        ctx_rows.append({
                            'user': int(u),
                            'hour': int(h_val),
                            'day': int(d_val),
                            'delta': float(dt_val),
                            'gate_u_last_mean': float(s),
                        })
                    except Exception:
                        pass

        # cat+time 포함: gu가 있으면 원시 행 저장
        if (context_method != 'None') and (gu is not None):
            if len(nz_idx) >= 1:
                last_idx2 = nz_idx[-1]
                try:
                    h_val = int(hours[last_idx2]); d_val = int(days[last_idx2]); dt_val = float(delts[last_idx2])
                    s_u = _last_scalar(gu)
                    ctx_rows.append({
                        'user': int(u),
                        'hour': int(h_val),
                        'day': int(d_val),
                        'delta': float(dt_val),
                        'gate_u_last_mean': float(s_u),
                    })
                except Exception:
                    pass

        # 랭크 → HR/NDCG 누적
        rank = predictions.argsort().argsort()[0].item()

        for k in ks:
            if rank < k:
                metrics_sum[f'HR@{k}'] += 1.0
                metrics_sum[f'NDCG@{k}'] += 1.0 / np.log2(rank + 2)

        if collect_gate and hasattr(model, '_last_gate') and (item_to_cat is not None) and (cat_seq is not None):
            # HR@K by last category (마지막 비-제로 카테고리 기준)
            nz_idx = np.where(seq != 0)[0]
            if len(nz_idx) >= 1:
                lc = int(cat_seq[nz_idx[-1]])
                if lc > 0:
                    for k in ks:
                        hr_by_cat[f'HR@{k}'][lc] += 1.0 if rank < k else 0.0


        N += 1.0
        if N % 100 == 0:
            print('.', end='', flush=True)

    # 평균 지표
    den = max(N, 1.0)
    metrics = {m: v / den for m, v in metrics_sum.items()}

    # # 게이트 CSV 저장
    # if collect_gate:
    #     rows = []
    #     for c in range(1, cat_num + 1):
    #         if gate_last_cnt[c] > 0:
    #             rows.append({
    #                 'category_id': c,
    #                 'count': int(gate_last_cnt[c]),
    #                 'gate_mean_last': gate_last_sum[c] / gate_last_cnt[c]
    #             })
    #     if rows:
    #         df = pd.DataFrame(rows).sort_values('gate_mean_last', ascending=False)
    #         os.makedirs(os.path.dirname(gate_csv_path), exist_ok=True)
    #         df.to_csv(gate_csv_path, index=False)
    #         print(f"\nSaved gate stats to {gate_csv_path}")

    # 게이트 CSV 저장
    if collect_gate:
        if (category_method != 'None') and ('cat_num' in locals()):
            rows = []
            for c in range(1, cat_num + 1):
                if gate_last_cnt[c] > 0 or gate_last_cnt_i[c] > 0 or gate_last_cnt_u[c] > 0:
                    mean_c = (gate_last_sum[c] / gate_last_cnt[c]) if gate_last_cnt[c] > 0 else 0.0
                    var_c = max((gate_last_sq_sum[c] / max(gate_last_cnt[c],1)) - mean_c ** 2, 0.0)
                    std_c = float(np.sqrt(var_c))
                    mean_i = (gate_last_sum_i[c] / gate_last_cnt_i[c]) if gate_last_cnt_i[c] > 0 else 0.0
                    var_i = max((gate_last_sq_sum_i[c] / max(gate_last_cnt_i[c],1)) - mean_i ** 2, 0.0)
                    std_i = float(np.sqrt(var_i))
                    mean_u = (gate_last_sum_u[c] / gate_last_cnt_u[c]) if gate_last_cnt_u[c] > 0 else 0.0
                    var_u = max((gate_last_sq_sum_u[c] / max(gate_last_cnt_u[c],1)) - mean_u ** 2, 0.0)
                    std_u = float(np.sqrt(var_u))

                    row = {
                        'category_id': c,
                        'count': int(max(gate_last_cnt[c], gate_last_cnt_i[c], gate_last_cnt_u[c])),
                        'gate_mean_last': mean_c,           # (호환성: c)
                        'gate_std_last': std_c,              # (호환성: c)
                        'gate_i_mean_last': mean_i,
                        'gate_i_std_last': std_i,
                        'gate_u_mean_last': mean_u,
                        'gate_u_std_last': std_u,
                        'prev_same_ratio': float(prev_same_sum[c] / max(prev_exist_cnt[c], 1)),
                        'prev_cat_freq_mean': float(prev_cat_freq_sum[c] / max(gate_last_cnt[c], 1))
                    }
                    for k in ks:
                        row[f'HR@{k}_by_last'] = float(hr_by_cat[f'HR@{k}'][c] / max(gate_last_cnt[c], 1))
                    rows.append(row)
            if rows:
                df = pd.DataFrame(rows).sort_values('gate_mean_last', ascending=False)
                os.makedirs(os.path.dirname(gate_csv_path), exist_ok=True)
                df.to_csv(gate_csv_path, index=False)
                print(f"\nSaved gate stats to {gate_csv_path}")
        else:
            # context-only: u-게이트 전체 + 시간대/요일/간격구간별 저장(세 파일)
            base_dir = os.path.dirname(gate_csv_path)
            base_name = os.path.splitext(os.path.basename(gate_csv_path))[0]
            os.makedirs(base_dir, exist_ok=True)

            # 전체
            mean_u = (u_gate_sum / max(u_gate_cnt, 1))
            var_u  = max((u_gate_sq_sum / max(u_gate_cnt, 1)) - mean_u ** 2, 0.0)
            std_u  = float(np.sqrt(var_u))
            df_all = pd.DataFrame([{
                'count': int(u_gate_cnt),
                'gate_u_mean_last': float(mean_u),
                'gate_u_std_last': float(std_u),
            }])
            df_all.to_csv(os.path.join(base_dir, f"{base_name}_overall.csv"), index=False)

            # 시간대
            rows_h = []
            for h in range(24):
                if u_hour_cnt[h] > 0:
                    mu = u_hour_sum[h] / u_hour_cnt[h]
                    var = max((u_hour_sq_sum[h] / u_hour_cnt[h]) - mu ** 2, 0.0)
                    rows_h.append({
                        'hour': h,
                        'count': int(u_hour_cnt[h]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_h:
                pd.DataFrame(rows_h).sort_values('hour').to_csv(
                    os.path.join(base_dir, f"{base_name}_hour.csv"), index=False)

            # 요일
            rows_d = []
            for d in range(7):
                if u_day_cnt[d] > 0:
                    mu = u_day_sum[d] / u_day_cnt[d]
                    var = max((u_day_sq_sum[d] / u_day_cnt[d]) - mu ** 2, 0.0)
                    rows_d.append({
                        'day': d,
                        'count': int(u_day_cnt[d]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_d:
                pd.DataFrame(rows_d).sort_values('day').to_csv(
                    os.path.join(base_dir, f"{base_name}_day.csv"), index=False)

            # 간격 구간
            rows_dt = []
            for j in range(nbins):
                if u_dt_cnt[j] > 0:
                    mu = u_dt_sum[j] / u_dt_cnt[j]
                    var = max((u_dt_sq_sum[j] / u_dt_cnt[j]) - mu ** 2, 0.0)
                    left = dt_bins[j]; right = dt_bins[j+1]
                    rows_dt.append({
                        'delta_bin_left': float(left),
                        'delta_bin_right': float(right),
                        'count': int(u_dt_cnt[j]),
                        'gate_u_mean_last': float(mu),
                        'gate_u_std_last': float(np.sqrt(var)),
                    })
            if rows_dt:
                pd.DataFrame(rows_dt).to_csv(
                    os.path.join(base_dir, f"{base_name}_delta.csv"), index=False)
            print(f"\nSaved gate stats (overall/hour/day/delta) under {base_dir}")

        # 공통: 원시 행 저장
        try:
            base_dir2 = os.path.dirname(gate_csv_path)
            base_name2 = os.path.splitext(os.path.basename(gate_csv_path))[0]
            os.makedirs(base_dir2, exist_ok=True)
            if ctx_rows:
                pd.DataFrame(ctx_rows).to_csv(
                    os.path.join(base_dir2, f"{base_name2}_rows.csv"), index=False
                )
                print(f"Saved raw gate rows to {os.path.join(base_dir2, f'{base_name2}_rows.csv')}")
            if ctx_rows_cate:
                pd.DataFrame(ctx_rows_cate).to_csv(
                    os.path.join(base_dir2, f"{base_name2}_rows_cate.csv"), index=False
                )
                print(f"Saved raw gate rows (category) to {os.path.join(base_dir2, f'{base_name2}_rows_cate.csv')}")
        except Exception as e:
            print(f"failed to save raw gate rows: {e}")

    return metrics



## MyRec -----
import logging
from datetime import datetime

def get_logger(name: str = "app", level: int = logging.INFO) -> logging.Logger:
    """간단한 콘솔 로거 생성 함수"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 중복 핸들러 방지
    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
