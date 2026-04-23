from load import *
import time
import random
from torch import optim
import torch.utils.data as data
from tqdm import tqdm
from models import *


def calculate_acc(prob, label):
    # log_prob (N, L), label (N), batch_size [*M]
    acc_train = [0, 0, 0, 0]
    for i, k in enumerate([1, 5, 10, 20]):
        # topk_batch (N, k)
        _, topk_predict_batch = torch.topk(prob, k=k)
        for j, topk_predict in enumerate(to_npy(topk_predict_batch)):
            # topk_predict (k)
            if to_npy(label)[j] in topk_predict:
                acc_train[i] += 1

    return np.array(acc_train)


## [추가] HR@K, NDCG@K 계산 함수 — SASRec과 동일한 sampled evaluation (GT + 100 negatives)
def calculate_metrics(prob, label, rated_set=None, num_neg=100):
    """HR@K, NDCG@K (K=5, 10, 20).
    rated_set: 1-indexed location IDs (user's visited items, to exclude from negatives).
               SASRec과 동일 프로토콜: GT 1개 + random negative 100개 = 101개 중 rank 계산.
    """
    # prob (N, L), label (N, 0-indexed)
    ks = [5, 10, 20]
    hr = np.zeros(len(ks))
    ndcg = np.zeros(len(ks))

    l_m = prob.shape[1]  # 전체 location 수
    label_np = to_npy(label)
    # rated → 0-indexed excluded set (1-indexed loc_id → 0-indexed prob index)
    excluded_0idx = {r - 1 for r in rated_set if r > 0} if rated_set else set()

    for j in range(prob.shape[0]):
        scores = to_npy(prob[j])   # (L,)
        gt = int(label_np[j])      # GT: 0-indexed

        # 100개 negative 샘플링 (GT 및 rated items 제외) — SASRec utils.py와 동일 방식
        excluded = excluded_0idx | {gt}
        negatives = []
        while len(negatives) < num_neg:
            t = random.randint(0, l_m - 1)
            if t not in excluded:
                negatives.append(t)

        # GT를 index 0에 배치 (SASRec 레이아웃과 동일)
        item_idx = [gt] + negatives
        scores_sampled = scores[item_idx]                          # (101,)
        rank = int((-scores_sampled).argsort().argsort()[0])       # GT rank among 101

        for i, k in enumerate(ks):
            if rank < k:
                hr[i] += 1
                ndcg[i] += 1.0 / np.log2(rank + 2)

    return hr, ndcg
## [추가 끝]


def sampling_prob(prob, label, num_neg):
    num_label, l_m = prob.shape[0], prob.shape[1]-1  # prob (N, L)
    label = label.view(-1)  # label (N)
    init_label = np.linspace(0, num_label-1, num_label)  # (N), [0 -- num_label-1]
    init_prob = torch.zeros(size=(num_label, num_neg+len(label)))  # (N, num_neg+num_label)

    random_ig = random.sample(range(1, l_m+1), num_neg)  # (num_neg) from (1 -- l_max)
    while len([lab for lab in label if lab in random_ig]) != 0:  # no intersection
        random_ig = random.sample(range(1, l_m+1), num_neg)

    global global_seed
    random.seed(global_seed)
    global_seed += 1

    # place the pos labels ahead and neg samples in the end
    for k in range(num_label):
        for i in range(num_neg + len(label)):
            if i < len(label):
                init_prob[k, i] = prob[k, label[i]]
            else:
                init_prob[k, i] = prob[k, random_ig[i-len(label)]]

    return torch.FloatTensor(init_prob), torch.LongTensor(init_label)  # (N, num_neg+num_label), (N)


class DataSet(data.Dataset):
    def __init__(self, traj, m1, v, label, length):
        # (NUM, M, 3), (NUM, M, M, 2), (L, L), (NUM, M), (NUM), (NUM)
        self.traj, self.mat1, self.vec, self.label, self.length = traj, m1, v, label, length

    def __getitem__(self, index):
        traj = self.traj[index].to(device)
        mats1 = self.mat1[index].to(device)
        vector = self.vec[index].to(device)
        label = self.label[index].to(device)
        length = self.length[index].to(device)
        return traj, mats1, vector, label, length

    def __len__(self):  # no use
        return len(self.traj)


class Trainer:
    def __init__(self, model, record, num_epoch=10, opt_state=None, kl_beta=1e-3):  ## [수정] kl_beta 추가
        # load other parameters
        self.model = model.to(device)
        self.records = record
        self.start_epoch = record['epoch'][-1] + 1 if load else 1  ## [수정] +1: 마지막 저장 epoch 다음부터 시작
        self.num_neg = 10
        self.interval = 1000
        self.batch_size = 1
        self.learning_rate = 3e-3
        self.num_epoch = num_epoch  ## [수정] 하드코딩 100 → 파라미터
        self.opt_state = opt_state  ## [추가] resume 시 optimizer state 복원용
        self.kl_beta = kl_beta      ## [추가] KL 가중치 (bayes_gate 전용, gate/None은 kl=0이므로 무해)
        self.threshold = np.mean(record['acc_valid'][-1]) if load else 0  # 0 if not update

        # (NUM, M, 3), (NUM, M, M, 2), (L, L), (NUM, M, M), (NUM, M), (NUM) i.e. [*M]
        self.traj, self.mat1, self.mat2s, self.mat2t, self.label, self.len = \
            trajs, mat1, mat2s, mat2t, labels, lens
        # nn.cross_entropy_loss counts target from 0 to C - 1, so we minus 1 here.
        self.dataset = DataSet(self.traj, self.mat1, self.mat2t, self.label-1, self.len)
        self.data_loader = data.DataLoader(dataset=self.dataset, batch_size=self.batch_size, shuffle=False)

    def train(self):
        # set optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=0)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=1)
        if self.opt_state is not None:  ## [추가] resume 시 optimizer state 복원
            optimizer.load_state_dict(self.opt_state)

        for t in range(self.num_epoch):
            # settings or validation and test
            valid_size, test_size = 0, 0
            acc_valid, acc_test = [0, 0, 0, 0], [0, 0, 0, 0]
            ## [추가] HR@K, NDCG@K (K=5,10,20) 누적 변수
            hr_valid, ndcg_valid = np.zeros(3), np.zeros(3)
            hr_test, ndcg_test = np.zeros(3), np.zeros(3)
            ## [추가 끝]

            bar = tqdm(total=part)
            for step, item in enumerate(self.data_loader):
                # get batch data, (N, M, 3), (N, M, M, 2), (N, M, M), (N, M), (N)
                person_input, person_m1, person_m2t, person_label, person_traj_len = item

                self.model.train()  ## [추가] user별 inner loop 시작 시 train mode 보장

                input_mask = torch.zeros((self.batch_size, max_len, 3), dtype=torch.long).to(device)
                m1_mask = torch.zeros((self.batch_size, max_len, max_len, 2), dtype=torch.float32).to(device)
                for mask_len in range(1, person_traj_len[0]+1):  # from 1 -> len
                    input_mask[:, :mask_len] = 1.
                    m1_mask[:, :mask_len, :mask_len] = 1.

                    train_input = person_input * input_mask
                    train_m1 = person_m1 * m1_mask
                    train_m2t = person_m2t[:, mask_len - 1]
                    train_label = person_label[:, mask_len - 1]  # (N)
                    train_len = torch.zeros(size=(self.batch_size,), dtype=torch.long).to(device) + mask_len

                    ## [수정] val/test는 eval mode로 실행 (bayes_gate: μ만 사용, dropout 비활성화)
                    if mask_len >= person_traj_len[0] - 1:
                        self.model.eval()
                    prob, kl = self.model(train_input, train_m1, self.mat2s, train_m2t, train_len)  # (N, L), scalar

                    if mask_len <= person_traj_len[0] - 2:  # only training
                        prob_sample, label_sample = sampling_prob(prob, train_label, self.num_neg)
                        loss_train = F.cross_entropy(prob_sample, label_sample) + self.kl_beta * kl  ## [수정] KL loss 추가
                        loss_train.backward()
                        optimizer.step()
                        optimizer.zero_grad()
                        scheduler.step()

                    elif mask_len == person_traj_len[0] - 1:  # only validation
                        valid_size += person_input.shape[0]
                        acc_valid += calculate_acc(prob, train_label)
                        ## [수정] SASRec 동일 프로토콜: rated set 전달 (1-indexed, 0=padding 제외)
                        rated = set(to_npy(person_input[0, :, 1]).tolist()) - {0}
                        h, n = calculate_metrics(prob, train_label, rated_set=rated)
                        hr_valid += h
                        ndcg_valid += n

                    elif mask_len == person_traj_len[0]:  # only test
                        test_size += person_input.shape[0]
                        acc_test += calculate_acc(prob, train_label)
                        rated = set(to_npy(person_input[0, :, 1]).tolist()) - {0}
                        h, n = calculate_metrics(prob, train_label, rated_set=rated)
                        hr_test += h
                        ndcg_test += n

                bar.update(self.batch_size)
            bar.close()

            acc_valid = np.array(acc_valid) / valid_size
            ## [수정] HR/NDCG 출력 추가
            hr_valid_avg = hr_valid / valid_size
            ndcg_valid_avg = ndcg_valid / valid_size
            print('epoch:{}, time:{:.0f}s, valid_acc:{}'.format(
                self.start_epoch + t, time.time() - start, acc_valid), flush=True)
            print('  valid HR@[5,10,20]:{}, NDCG@[5,10,20]:{}'.format(
                np.round(hr_valid_avg, 4), np.round(ndcg_valid_avg, 4)), flush=True)

            acc_test = np.array(acc_test) / test_size
            hr_test_avg = hr_test / test_size
            ndcg_test_avg = ndcg_test / test_size
            print('epoch:{}, time:{:.0f}s, test_acc:{}'.format(
                self.start_epoch + t, time.time() - start, acc_test), flush=True)
            print('  test  HR@[5,10,20]:{}, NDCG@[5,10,20]:{}'.format(
                np.round(hr_test_avg, 4), np.round(ndcg_test_avg, 4)), flush=True)
            ## [수정 끝]

            self.records['acc_valid'].append(acc_valid)
            self.records['acc_test'].append(acc_test)
            ## [추가] HR/NDCG records 저장
            self.records['hr_valid'] = self.records.get('hr_valid', []) + [hr_valid_avg.tolist()]
            self.records['ndcg_valid'] = self.records.get('ndcg_valid', []) + [ndcg_valid_avg.tolist()]
            self.records['hr_test'] = self.records.get('hr_test', []) + [hr_test_avg.tolist()]
            self.records['ndcg_test'] = self.records.get('ndcg_test', []) + [ndcg_test_avg.tolist()]
            ## [추가 끝]
            self.records['epoch'].append(self.start_epoch + t)

            ## [추가] epoch별 checkpoint 저장
            current_epoch = self.start_epoch + t
            ckpt = {'state_dict': self.model.state_dict(),
                    'optimizer': optimizer.state_dict(),  ## [추가] optimizer state 저장
                    'records': self.records,
                    'time': time.time() - start}
            torch.save(ckpt, 'checkpoint_stan_' + dname + '.pth')                          # 최신 (resume용)
            torch.save(ckpt, f'checkpoint_stan_{dname}_epoch{current_epoch}.pth')          # epoch별 보관
            ## [추가 끝]

            if self.threshold < np.mean(acc_valid):
                self.threshold = np.mean(acc_valid)
                # save the model
                torch.save(ckpt, 'best_stan_' + dname + '.pth')  ## [수정] 파일명 통일

    def inference(self):
        user_ids = []
        for t in range(self.num_epoch):
            # settings or validation and test
            valid_size, test_size = 0, 0
            acc_valid, acc_test = [0, 0, 0, 0], [0, 0, 0, 0]
            cum_valid, cum_test = [0, 0, 0, 0], [0, 0, 0, 0]

            for step, item in enumerate(self.data_loader):
                # get batch data, (N, M, 3), (N, M, M, 2), (N, M, M), (N, M), (N)
                person_input, person_m1, person_m2t, person_label, person_traj_len = item

                # first, try batch_size = 1 and mini_batch = 1

                input_mask = torch.zeros((self.batch_size, max_len, 3), dtype=torch.long).to(device)
                m1_mask = torch.zeros((self.batch_size, max_len, max_len, 2), dtype=torch.float32).to(device)
                for mask_len in range(1, person_traj_len[0] + 1):  # from 1 -> len
                    # if mask_len != person_traj_len[0]:
                    #     continue
                    input_mask[:, :mask_len] = 1.
                    m1_mask[:, :mask_len, :mask_len] = 1.

                    train_input = person_input * input_mask
                    train_m1 = person_m1 * m1_mask
                    train_m2t = person_m2t[:, mask_len - 1]
                    train_label = person_label[:, mask_len - 1]  # (N)
                    train_len = torch.zeros(size=(self.batch_size,), dtype=torch.long).to(device) + mask_len

                    prob, _ = self.model(train_input, train_m1, self.mat2s, train_m2t, train_len)  # (N, L)  ## [수정] tuple unpack

                    if mask_len <= person_traj_len[0] - 2:  # only training
                        continue

                    elif mask_len == person_traj_len[0] - 1:  # only validation
                        acc_valid = calculate_acc(prob, train_label)
                        cum_valid += calculate_acc(prob, train_label)

                    elif mask_len == person_traj_len[0]:  # only test
                        acc_test = calculate_acc(prob, train_label)
                        cum_test += calculate_acc(prob, train_label)

                print(step, acc_valid, acc_test)

                if acc_valid.sum() == 0 and acc_test.sum() == 0:
                    user_ids.append(step)


if __name__ == '__main__':
    ## [추가] argparse: --dataset, --num_epoch, --load, --category_method
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='NYC', type=str, help='Dataset name (NYC or TKY)')
    ap.add_argument('--num_epoch', default=5, type=int, help='Number of epochs to run this session')
    ap.add_argument('--load', action='store_true', help='Resume from checkpoint_stan_{dataset}.pth')
    ap.add_argument('--debug_users', default=None, type=int, help='Number of users for debug (None=all users)')
    ap.add_argument('--category_method', default='None',                                           ## [수정] 논문 Section 3.2~3.4 전체 방법 지원
                    choices=['None', 'add', 'weighted_add', 'linear', 'gate', 'bayes_gate'],
                    help='Category fusion method: None | add | weighted_add | linear | gate (GCF) | bayes_gate (U-GCF)')
    ap.add_argument('--kl_beta', default=1e-3, type=float,                                        ## [추가] KL 가중치
                    help='KL regularization weight for bayes_gate (default: 1e-3)')               ## [추가]
    ap.add_argument('--warmstart_path', default=None, type=str,                                   ## [추가] warm-start
                    help='Baseline checkpoint for warm-start (strict=False). '                    ## [추가]
                         'GCF/U-GCF 전용: backbone 가중치 로드, 새 gate 파라미터는 random init.')   ## [추가]
    args_cli = ap.parse_args()
    dname = args_cli.dataset
    ## [추가 끝]

    # load data
    file = open('./data/' + dname + '_data.pkl', 'rb')
    file_data = joblib.load(file)
    # tensor(NUM, M, 3), np(NUM, M, M, 2), np(L, L), np(NUM, M, M), tensor(NUM, M), np(NUM)
    [trajs, mat1, mat2s, mat2t, labels, lens, u_max, l_max] = file_data
    mat1, mat2s, mat2t, lens = torch.FloatTensor(mat1), torch.FloatTensor(mat2s).to(device), \
                               torch.FloatTensor(mat2t), torch.LongTensor(lens)

    ## [수정] k-core 필터링 적용 시 전체 유저 사용 가능.
    ## 원본 코드는 메모리 문제로 part=100이었으나, 필터링 후에는 전체 사용.
    part = args_cli.debug_users if args_cli.debug_users is not None else len(trajs)  ## [수정] --debug_users 지원
    ## [수정 끝]
    trajs, mat1, mat2t, labels, lens = \
        trajs[:part], mat1[:part], mat2t[:part], labels[:part], lens[:part]

    ex = mat1[:, :, :, 0].max(), mat1[:, :, :, 0].min(), mat1[:, :, :, 1].max(), mat1[:, :, :, 1].min()

    ## [추가] category_method 지원: item_to_cat 로드 (bayes_gate는 cat_uncertainty 불필요)
    import os
    itc_path = f'data/{dname}_item_to_cat.txt'
    item_to_cat = np.loadtxt(itc_path, dtype=np.int32) if os.path.exists(itc_path) else None
    ## [추가 끝]

    stan = Model(t_dim=hours+1, l_dim=l_max+1, u_dim=u_max+1, embed_dim=50, ex=ex, dropout=0,
                 category_method=args_cli.category_method,                           ## [추가]
                 c_dim=int(item_to_cat.max()) if item_to_cat is not None else None,  ## [추가]
                 item_to_cat=item_to_cat)                                            ## [수정] category_uncertainty 제거
    num_params = 0

    for name in stan.state_dict():
        print(name)

    for param in stan.parameters():
        num_params += param.numel()
    print('num of params', num_params)

    ## [추가] warm-start: baseline checkpoint에서 backbone 가중치 로드 (strict=False)
    ## LOAD=True(resume)와 동시 사용 불가 — warm-start는 처음 시작할 때만 적용
    if args_cli.warmstart_path and not args_cli.load:
        ws_ckpt = torch.load(args_cli.warmstart_path, map_location='cpu', weights_only=False)
        ws_sd = ws_ckpt.get('state_dict', ws_ckpt)
        missing_keys, unexpected_keys = stan.load_state_dict(ws_sd, strict=False)
        print(f'[Warmstart] loaded from: {args_cli.warmstart_path}')
        print(f'  new (GCF) keys not in baseline: {missing_keys}')
        if unexpected_keys:
            print(f'  unexpected keys (ignored): {unexpected_keys}')
    ## [추가 끝]

    load = args_cli.load  ## [수정] argparse로 제어

    if load:
        checkpoint = torch.load('checkpoint_stan_' + dname + '.pth', weights_only=False)  ## [수정] 경로 통일 / weights_only=False: records에 numpy 포함
        stan.load_state_dict(checkpoint['state_dict'])
        start = time.time() - checkpoint['time']
        records = checkpoint['records']
        opt_state = checkpoint.get('optimizer', None)  ## [추가] optimizer state 복원 (없으면 None)
    else:
        records = {'epoch': [], 'acc_valid': [], 'acc_test': []}
        start = time.time()
        opt_state = None  ## [추가]

    trainer = Trainer(stan, records, num_epoch=args_cli.num_epoch, opt_state=opt_state,  ## [수정]
                      kl_beta=args_cli.kl_beta)                                           ## [추가] kl_beta 전달
    trainer.train()
    # trainer.inference()

