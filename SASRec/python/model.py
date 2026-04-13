import numpy as np
import torch
import math
import torch.nn.functional as F


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        return outputs

# pls use the following self-made multihead attention layer
# in case your pytorch version is below 1.16 or for other reasons
# https://github.com/pmixer/TiSASRec.pytorch/blob/master/model.py

class SASRec(torch.nn.Module):
    # def __init__(self, user_num, item_num, args):
    def __init__(self, user_num, item_num, args, category_method='None', category_num=None, context_method='None', category_uncertainty=None):
        super(SASRec, self).__init__()

        self.user_num = user_num
        self.item_num = item_num

        self.category_method = category_method  # (str) None, add, scalar, concat, gate, uc_gate, bayes_gate
        self.context_method = context_method  # (str) None, gate, bayes_gate

        # Supported bayesian combinations:
        # - category_method='bayes_gate', context_method='None' (category-only U-GCF)
        # - category_method='None', context_method='bayes_gate' (time-only U-GCF)
        # - category_method='bayes_gate', context_method='bayes_gate' (category-temporal U-GCF)
        if self.context_method == 'bayes_gate' and self.category_method not in ['None', 'bayes_gate']:
            raise NotImplementedError(
                "context_method='bayes_gate' currently supports category_method in ['None', 'bayes_gate'] only."
            )
        if self.category_method == 'bayes_gate' and self.context_method not in ['None', 'bayes_gate']:
            raise NotImplementedError(
                "category_method='bayes_gate' currently supports context_method in ['None', 'bayes_gate'] only."
            )

        self.dev = args.device
        self.norm_first = args.norm_first

        # item embedding
        self.item_emb = torch.nn.Embedding(self.item_num+1, args.hidden_units, padding_idx=0)

        
        if self.category_method != 'None':
            if category_num is None:
                raise ValueError("category_num must be provided when category_method != 'None'")
            self.category_num = int(category_num)
            self.category_emb = torch.nn.Embedding(self.category_num+1, args.hidden_units, padding_idx=0)

        # uc_gate requires offline/precomputed category uncertainty U_c (len = category_num+1; 0 index is padding)
        if self.category_method == 'uc_gate':
            if category_uncertainty is None:
                raise ValueError("category_uncertainty must be provided when category_method == 'uc_gate'")
            cat_u = torch.as_tensor(category_uncertainty, dtype=torch.float32)
            if cat_u.dim() != 1:
                raise ValueError(f"category_uncertainty must be 1-D, got shape={tuple(cat_u.shape)}")
            if cat_u.numel() != (self.category_num + 1):
                raise ValueError(
                    f"category_uncertainty length mismatch: expected {self.category_num+1}, got {cat_u.numel()}"
                )
            self.register_buffer("cat_uncertainty", cat_u)
            beta_init = float(getattr(args, 'uc_beta_init', 1.0))
            self.uc_beta = torch.nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))

        if self.category_method == 'add':
            self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)  # 선택: 합 후 안정화

        # [추가1] 스칼라 블렌딩(learnable alpha)
        if self.category_method == 'scalar': 
            self.cat_scale = torch.nn.Parameter(torch.tensor(0.2))  # 학습 가능한 α
            self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)  # 선택: 합 후 안정화

        # [추가2] concat→projection
        elif self.category_method == 'concat': 
            self.fuse_proj = torch.nn.Linear(2*args.hidden_units, args.hidden_units)
            self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            # self.cat_dropout = torch.nn.Dropout(p=getattr(args, 'cat_dropout', 0.1)) # 251116 카테고리 드롭아웃 제거

        # [추가3] 게이트+정규화(+드롭아웃)
        elif self.category_method in ['gate', 'uc_gate']:
            self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            # self.cat_dropout = torch.nn.Dropout(p=getattr(args, 'cat_dropout', 0.1)) # 251116 카테고리 드롭아웃 제거

            # self.gate = torch.nn.Sequential(
            #     torch.nn.Linear(2*args.hidden_units, args.hidden_units),
            #     torch.nn.ReLU(),
            #     torch.nn.Linear(args.hidden_units, args.hidden_units),
            #     torch.nn.Sigmoid()
            # )

            # gate logits (pre-sigmoid). For 'gate': g=sigmoid(logits). For 'uc_gate': g=sigmoid(logits - beta*U_c)
            self.gate_cat_logits = torch.nn.Sequential(
                torch.nn.Linear(2*args.hidden_units, args.hidden_units),
                torch.nn.ReLU(),
                torch.nn.Linear(args.hidden_units, args.hidden_units)
            )

            if self.context_method == 'gate':
                self.ctx_proj  = torch.nn.Linear(5, args.hidden_units)  # [sin_h, cos_h, sin_d, cos_d, log1p(delta)]
                self.ctx_fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
                # self.ctx_dropout = torch.nn.Dropout(p=getattr(args, 'ctx_dropout', 0.1))  # 251116 시간 드롭아웃 제거
                self.gate_cat_time = torch.nn.Sequential(      
                    torch.nn.Linear(3*args.hidden_units, args.hidden_units),  # (B,T,3d) -> (B,T,d)
                    torch.nn.ReLU(),
                    torch.nn.Linear(args.hidden_units, 3*args.hidden_units)  # (B,T,d) -> (B,T,3d)
                )

        # [추가4] Bayesian gate (cat-only, seq-fusion 중심 최소 구현)
        elif self.category_method == 'bayes_gate':
            self.fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            # outputs 2d -> [mu, log_sigma]
            self.gate_cat_params = torch.nn.Sequential(
                torch.nn.Linear(2*args.hidden_units, args.hidden_units),
                torch.nn.ReLU(),
                torch.nn.Linear(args.hidden_units, 2*args.hidden_units)
            )
            # category-temporal U-GCF:
            # predict [mu, log_sigma] for 3-way logits (item/category/time) at each timestep.
            if self.context_method == 'bayes_gate':
                self.ctx_proj = torch.nn.Linear(5, args.hidden_units)  # [sin_h, cos_h, sin_d, cos_d, log1p(delta)]
                self.ctx_fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
                self.gate_cat_time_params = torch.nn.Sequential(
                    torch.nn.Linear(3 * args.hidden_units, args.hidden_units),
                    torch.nn.ReLU(),
                    torch.nn.Linear(args.hidden_units, 6)  # [mu_i,mu_c,mu_u, log_sigma_i,log_sigma_c,log_sigma_u]
                )

        if self.category_method == 'None' and self.context_method != 'None':
            self.ctx_proj  = torch.nn.Linear(5, args.hidden_units)  # [sin_h, cos_h, sin_d, cos_d, log1p(delta)]
            self.ctx_fuse_ln = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            # 카테고리 없이 시간만 게이팅
            if self.context_method == 'gate':
                self.gate_time = torch.nn.Sequential(
                    torch.nn.Linear(2*args.hidden_units, args.hidden_units),
                    torch.nn.ReLU(),
                    torch.nn.Linear(args.hidden_units, args.hidden_units),
                    torch.nn.Sigmoid()
                )
            elif self.context_method == 'bayes_gate':
                # outputs 2d -> [mu, log_sigma]
                self.gate_time_params = torch.nn.Sequential(
                    torch.nn.Linear(2*args.hidden_units, args.hidden_units),
                    torch.nn.ReLU(),
                    torch.nn.Linear(args.hidden_units, 2*args.hidden_units)
                )

                
        # position embedding
        self.pos_emb = torch.nn.Embedding(args.maxlen+1, args.hidden_units, padding_idx=0)

        # dropout
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)


        self.attention_layernorms = torch.nn.ModuleList() # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer =  torch.nn.MultiheadAttention(args.hidden_units,
                                                            args.num_heads,
                                                            args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

            # self.pos_sigmoid = torch.nn.Sigmoid()
            # self.neg_sigmoid = torch.nn.Sigmoid()

    # (A) category_method = 'gate' and context_method = 'None'
    # Cat-only gate: z = LN(g ⊙ e_item + (1-g) ⊙ e_cat)
    def _fuse_cat(self, e_item, e_cat, collect_gate=False):
        # e_cat = self.cat_dropout(e_cat) # 251116 카테고리 드롭아웃 제거
        logits = self.gate_cat_logits(torch.cat([e_item, e_cat], dim=-1))   # (B,T,d)
        g = torch.sigmoid(logits)  # (B,T,d) in (0,1)
        fused = self.fuse_ln(g * e_item + (1.0 - g) * e_cat)
        return (fused, g) if collect_gate else fused

    def _lookup_cat_uncertainty(self, cat_ids: torch.Tensor) -> torch.Tensor:
        # cat_ids: (B,T) or (B,I) or (I,)
        if not hasattr(self, 'cat_uncertainty'):
            raise RuntimeError("cat_uncertainty buffer is missing; only valid for category_method == 'uc_gate'")
        return self.cat_uncertainty[cat_ids].to(dtype=torch.float32)

    # (A-uc) category_method = 'uc_gate' and context_method = 'None'
    # Uncertainty-aware cat gate: g = sigmoid(s - beta * U_c)
    def _fuse_cat_uc(self, e_item, e_cat, cat_ids, collect_gate=False):
        logits = self.gate_cat_logits(torch.cat([e_item, e_cat], dim=-1))   # (B,T,d)
        cat_u = self._lookup_cat_uncertainty(cat_ids)                      # (B,T) or (B,I)
        beta = F.softplus(self.uc_beta)                                    # enforce beta > 0
        penalty = (beta * cat_u).unsqueeze(-1)                             # (B,T,1) -> broadcast
        g = torch.sigmoid(logits - penalty)                                # (B,T,d)
        fused = self.fuse_ln(g * e_item + (1.0 - g) * e_cat)
        return (fused, g) if collect_gate else fused

    # (A-bayes) category_method = 'bayes_gate' and context_method = 'None'
    # Bayesian cat gate:
    #   [mu, log_sigma] = MLP([e_item; e_cat])
    #   u = mu + sigma * eps  (train only, reparam), else u = mu
    #   g = sigmoid(u)
    #   KL(q(u|x)||N(0,1)) = 0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2))
    def _fuse_cat_bayes(self, e_item, e_cat, mask=None, collect_gate=False, compute_kl=False):
        params = self.gate_cat_params(torch.cat([e_item, e_cat], dim=-1))  # (B,T,2d)
        mu, log_sigma = torch.chunk(params, 2, dim=-1)                    # (B,T,d), (B,T,d)
        sigma = torch.exp(log_sigma)

        if self.training:
            eps = torch.randn_like(mu)
            u = mu + sigma * eps
        else:
            u = mu

        g = torch.sigmoid(u)                                              # (B,T,d)
        fused = self.fuse_ln(g * e_item + (1.0 - g) * e_cat)

        kl = None
        if compute_kl:
            # 0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2)), with log(sigma^2)=2*log_sigma
            kl_vec = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * log_sigma)  # (B,T,d)
            kl_pos = kl_vec.sum(dim=-1)                                         # (B,T)
            if mask is not None:
                m = mask.to(dtype=kl_pos.dtype)
                kl_pos = kl_pos * m
                denom = m.sum().clamp_min(1.0)
                kl = kl_pos.sum() / denom
            else:
                kl = kl_pos.mean()

        if collect_gate:
            return fused, g, kl
        return fused, None, kl

    # (B) category_method = 'None' and context_method = 'gate'
    # Time-only gate: z = LN(g ⊙ e_item + (1-g) ⊙ u_t)
    def _fuse_time(self, e_item, u_t, collect_gate=False):
        # u_t = self.ctx_dropout(u_t)  # 251116 시간 드롭아웃 제거
        g = self.gate_time(torch.cat([e_item, u_t], dim=-1))  # (B,T,d) in (0,1)
        fused = self.ctx_fuse_ln(g * e_item + (1.0 - g) * u_t)
        return (fused, g) if collect_gate else fused

    # (B-bayes) category_method = 'None' and context_method = 'bayes_gate'
    # Bayesian time gate:
    #   [mu, log_sigma] = MLP([e_item; u_t])
    #   u = mu + sigma * eps  (train only, reparam), else u = mu
    #   g = sigmoid(u)
    #   KL(q(u|x)||N(0,1)) = 0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2))
    def _fuse_time_bayes(self, e_item, u_t, mask=None, collect_gate=False, compute_kl=False):
        params = self.gate_time_params(torch.cat([e_item, u_t], dim=-1))  # (B,T,2d)
        mu, log_sigma = torch.chunk(params, 2, dim=-1)                    # (B,T,d), (B,T,d)
        sigma = torch.exp(log_sigma)

        if self.training:
            eps = torch.randn_like(mu)
            u = mu + sigma * eps
        else:
            u = mu

        g = torch.sigmoid(u)                                               # (B,T,d)
        fused = self.ctx_fuse_ln(g * e_item + (1.0 - g) * u_t)

        kl = None
        if compute_kl:
            kl_vec = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * log_sigma)  # (B,T,d)
            kl_pos = kl_vec.sum(dim=-1)                                         # (B,T)
            if mask is not None:
                m = mask.to(dtype=kl_pos.dtype)
                kl_pos = kl_pos * m
                denom = m.sum().clamp_min(1.0)
                kl = kl_pos.sum() / denom
            else:
                kl = kl_pos.mean()

        if collect_gate:
            return fused, g, kl
        return fused, None, kl


    # (C) category_method = 'gate' and context_method = 'gate'
    # Cat+Time 3-simplex: z = LN(w_i * e_item + w_c * e_cat + w_u * u_t)
    def _fuse_cat_time(self, e_item, e_cat, u_t, collect_gate=False):
        # e_cat = self.cat_dropout(e_cat) # 251116 카테고리 드롭아웃 제거
        # u_t = self.ctx_dropout(u_t)  # 251116 시간 드롭아웃 제거
        gate_in = torch.cat([e_item, e_cat, u_t], dim=-1)            # (B,T,3d)
        logits  = self.gate_cat_time(gate_in)                        # (B,T,3d)
        B,T,d = e_item.shape
        w = torch.softmax(logits.view(B,T,3,d), dim=2)               # (B,T,3,d)

        w_i, w_c, w_u = w[:, :, 0, :], w[:, :, 1, :], w[:, :, 2, :]
        fused = self.fuse_ln(w_i * e_item + w_c * e_cat + w_u * u_t)
        # if collect_gate:
        #     self._last_gate = w_c  # 카테고리 가중치 저장
        # return fused
        return (fused, w_i, w_c, w_u) if collect_gate else fused

    # (C-uc) category_method = 'uc_gate' and context_method = 'gate'
    # Uncertainty-aware Cat+Time simplex: subtract beta*U_c from category logits before softmax
    def _fuse_cat_time_uc(self, e_item, e_cat, u_t, cat_ids, collect_gate=False):
        gate_in = torch.cat([e_item, e_cat, u_t], dim=-1)                  # (B,T,3d)
        logits  = self.gate_cat_time(gate_in)                              # (B,T,3d)
        B, T, d = e_item.shape
        logits3 = logits.view(B, T, 3, d)                                  # (B,T,3,d)
        cat_u = self._lookup_cat_uncertainty(cat_ids)                      # (B,T)
        beta = F.softplus(self.uc_beta)                                    # beta > 0
        logits3[:, :, 1, :] = logits3[:, :, 1, :] - (beta * cat_u).unsqueeze(-1)
        w = torch.softmax(logits3, dim=2)                                  # (B,T,3,d)
        w_i, w_c, w_u = w[:, :, 0, :], w[:, :, 1, :], w[:, :, 2, :]
        fused = self.fuse_ln(w_i * e_item + w_c * e_cat + w_u * u_t)
        return (fused, w_i, w_c, w_u) if collect_gate else fused

    # (C-bayes) category_method = 'bayes_gate' and context_method = 'bayes_gate'
    # Category-Temporal U-GCF:
    #   [mu, log_sigma] = MLP([e_item; e_cat; u_t]), shape (B,T,6) with 3-way logits
    #   u = mu + sigma * eps (train), else u = mu
    #   w = softmax(u), z = LN(w_i*e_item + w_c*e_cat + w_u*u_t)
    #   KL(q(u|x)||N(0,I)) averaged on valid positions
    def _fuse_cat_time_bayes(self, e_item, e_cat, u_t, mask=None, collect_gate=False, compute_kl=False):
        params = self.gate_cat_time_params(torch.cat([e_item, e_cat, u_t], dim=-1))  # (B,T,6)
        mu, log_sigma = torch.chunk(params, 2, dim=-1)                                 # (B,T,3), (B,T,3)
        sigma = torch.exp(log_sigma)

        if self.training:
            eps = torch.randn_like(mu)
            logits = mu + sigma * eps
        else:
            logits = mu

        w = torch.softmax(logits, dim=-1)  # (B,T,3)
        w_i = w[:, :, 0:1]                 # (B,T,1)
        w_c = w[:, :, 1:2]                 # (B,T,1)
        w_u = w[:, :, 2:3]                 # (B,T,1)
        fused = self.fuse_ln(w_i * e_item + w_c * e_cat + w_u * u_t)

        kl = None
        if compute_kl:
            # KL per time-step across the 3 logits:
            # 0.5 * sum_j (mu_j^2 + sigma_j^2 - 1 - 2*log_sigma_j)
            kl_pos = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * log_sigma).sum(dim=-1)  # (B,T)
            if mask is not None:
                m = mask.to(dtype=kl_pos.dtype)
                kl_pos = kl_pos * m
                denom = m.sum().clamp_min(1.0)
                kl = kl_pos.sum() / denom
            else:
                kl = kl_pos.mean()

        if collect_gate:
            return fused, (w_i, w_c, w_u), kl
        return fused, None, kl
        



    # # (C) 카테고리+시간 3-심플렉스(소프트맥스)
    # def _fuse_cat_time_simplex(self, e_item, e_cat, u_t, collect_gate=False):
    #     # e_cat = self.cat_dropout(e_cat) # 251116 카테고리 드롭아웃 제거   
    #     gate_in = torch.cat([e_item, e_cat, u_t], dim=-1)            # (B,T,3d)
    #     logits  = self.gate_cat_time(gate_in)                        # (B,T,3d)
    #     B,T,d = e_item.shape
    #     w = torch.softmax(logits.view(B,T,3,d), dim=2)               # (B,T,3,d)

    #     # (선택) 시간 비중 상한 적용 후 나머지 재정규화
    #     if getattr(self, 'alpha_u_max', None) is not None:
    #         w_u = torch.clamp(w[:, :, 2, :], max=self.alpha_u_max)   # (B,T,d)
    #         denom = (w[:, :, 0, :] + w[:, :, 1, :] + 1e-8)
    #         scale = (1.0 - w_u) / denom
    #         w_i = w[:, :, 0, :] * scale
    #         w_c = w[:, :, 1, :] * scale
    #     else:
    #         w_i, w_c, w_u = w[:, :, 0, :], w[:, :, 1, :], w[:, :, 2, :]

    #     fused = self.fuse_ln(w_i * e_item + w_c * e_cat + w_u * u_t)
    #     if collect_gate:
    #         self._last_gate = w_c  # 카테고리 가중치 저장
    #     return fused


    # ============================== 여기부터 수정 이어서 ==============================
    def _fuse_embeddings(self, item_emb, cat_emb=None, cat_ids=None, time_ctx=None, collect_gate=False, seq_mask=None):
        
        if self.category_method == 'None':
            # SASRec
            if (self.context_method == 'None' or (self.context_method != 'None' and time_ctx is None)):
                return item_emb

            # SASRec + Time
            elif (self.context_method != 'None' and time_ctx is not None):
                feats = self._build_ctx_features(time_ctx)          # (B,T,5)
                u_t = self.ctx_proj(feats)                        # (B,T,d)
                if self.context_method == 'gate':
                    if collect_gate:
                        fused, gate = self._fuse_time(item_emb, u_t, collect_gate=True)
                        self._last_gate = gate
                        return fused
                    else:
                        fused = self._fuse_time(item_emb, u_t, collect_gate=False)
                        return fused
                elif self.context_method == 'bayes_gate':
                    fused, gate, kl = self._fuse_time_bayes(
                        item_emb, u_t,
                        mask=seq_mask,
                        collect_gate=collect_gate,
                        compute_kl=bool(self.training)
                    )
                    if collect_gate and (gate is not None):
                        self._last_gate = gate
                    if (kl is not None) and self.training:
                        self._last_kl = kl
                    return fused
                else:
                    raise NotImplementedError(f"Unsupported context_method: {self.context_method}")

        
        elif self.category_method == 'add':
            # return item_emb + cat_emb
            return self.fuse_ln(item_emb + cat_emb)  # 251116 추가: LN 추가

        elif self.category_method == 'scalar':
            return self.fuse_ln(item_emb + self.cat_scale * cat_emb)

        elif self.category_method == 'concat':
            # cat_emb = self.cat_dropout(cat_emb)  # 251116 카테고리 드롭아웃 제거
            fused = self.fuse_proj(torch.cat([item_emb, cat_emb], dim=-1))
            return self.fuse_ln(fused)

        elif self.category_method == 'gate':
            if (self.context_method == 'None' or (self.context_method == 'gate' and time_ctx is None)):
                # SASRec + Category
                if collect_gate:
                    fused, g = self._fuse_cat(item_emb, cat_emb, collect_gate=True)
                    self._last_gate = g
                    return fused
                else:
                    fused = self._fuse_cat(item_emb, cat_emb, collect_gate=False)
                    return fused

            elif (self.context_method == 'gate' and time_ctx is not None):
                # SASRec + Category + Time
                feats = self._build_ctx_features(time_ctx)          # (B,T,5)
                u_t = self.ctx_proj(feats)                        # (B,T,d)
                if collect_gate:
                    fused, w_i, w_c, w_u = self._fuse_cat_time(item_emb, cat_emb, u_t, collect_gate=collect_gate)
                    self._last_gate = (w_i, w_c, w_u)
                    return fused
                else:
                    fused = self._fuse_cat_time(item_emb, cat_emb, u_t, collect_gate=False)
                    return fused

        elif self.category_method == 'uc_gate':
            if cat_ids is None:
                raise ValueError("cat_ids must be provided when category_method == 'uc_gate'")
            if (self.context_method == 'None' or (self.context_method == 'gate' and time_ctx is None)):
                if collect_gate:
                    fused, g = self._fuse_cat_uc(item_emb, cat_emb, cat_ids=cat_ids, collect_gate=True)
                    self._last_gate = g
                    return fused
                else:
                    return self._fuse_cat_uc(item_emb, cat_emb, cat_ids=cat_ids, collect_gate=False)

            elif (self.context_method == 'gate' and time_ctx is not None):
                feats = self._build_ctx_features(time_ctx)          # (B,T,5)
                u_t = self.ctx_proj(feats)                        # (B,T,d)
                if collect_gate:
                    fused, w_i, w_c, w_u = self._fuse_cat_time_uc(item_emb, cat_emb, u_t, cat_ids=cat_ids, collect_gate=True)
                    self._last_gate = (w_i, w_c, w_u)
                    return fused
                else:
                    return self._fuse_cat_time_uc(item_emb, cat_emb, u_t, cat_ids=cat_ids, collect_gate=False)

        elif self.category_method == 'bayes_gate':
            # pos/neg/predict 후보 융합은 항상 deterministic: u=mu, g=sigmoid(mu)
            # (샘플링+KL은 log2feats()의 시퀀스 입력에서만 수행)
            if cat_emb is None:
                raise ValueError("cat_emb must be provided when category_method == 'bayes_gate'")
            if (self.context_method == 'None' or (self.context_method == 'bayes_gate' and time_ctx is None)):
                params = self.gate_cat_params(torch.cat([item_emb, cat_emb], dim=-1))  # (..., 2d)
                mu, _log_sigma = torch.chunk(params, 2, dim=-1)                        # (..., d), (..., d)
                g = torch.sigmoid(mu)                                                  # (..., d)
                fused = self.fuse_ln(g * item_emb + (1.0 - g) * cat_emb)
                if collect_gate:
                    self._last_gate = g
                return fused

            elif (self.context_method == 'bayes_gate' and time_ctx is not None):
                feats = self._build_ctx_features(time_ctx)         # (B,T,5)
                u_t = self.ctx_proj(feats)                         # (B,T,d)
                fused, gates, kl = self._fuse_cat_time_bayes(
                    item_emb, cat_emb, u_t,
                    mask=seq_mask,
                    collect_gate=collect_gate,
                    compute_kl=bool(self.training)
                )
                if collect_gate and (gates is not None):
                    self._last_gate = gates
                if (kl is not None) and self.training:
                    self._last_kl = kl
                return fused

            else:
                raise NotImplementedError(f"Unsupported context_method for bayes_gate category: {self.context_method}")


    def _build_ctx_features(self, time_ctx):
        # time_ctx: dict with 'hour','day','delta' (B,T)
        hour = torch.as_tensor(time_ctx['hour'], device=self.dev, dtype=torch.float32)
        day  = torch.as_tensor(time_ctx['day'],  device=self.dev, dtype=torch.float32)
        delt = torch.as_tensor(time_ctx['delta'],device=self.dev, dtype=torch.float32)
        h = hour * (2.0 * math.pi / 24.0)
        d = day  * (2.0 * math.pi / 7.0)
        feats = torch.stack([
            torch.sin(h), torch.cos(h),
            torch.sin(d), torch.cos(d),
            torch.log1p(delt)
        ], dim=-1)  # (B,T,5)
        return feats


    # def _ctx_params(self, time_ctx):
    #     feats = self._build_ctx_features(time_ctx)
    #     x = self.ctx_proj(feats)
    #     gb = self.ctx_mlp(x)

    #     if self.context_method == 'film':
    #         gamma, beta = torch.chunk(gb, 2, dim=-1)
    #         return gamma, beta
    #     else:
    #         g = torch.sigmoid(gb)
    #         return g, None

    def log2feats(self, log_seqs, cat_seqs=None, collect_gate=False, time_ctx=None): 
        # ==============================
        # ① Item embedding
        # ==============================
        item_ids = torch.LongTensor(log_seqs).to(self.dev)
        item_emb = self.item_emb(item_ids)
        item_emb *= self.item_emb.embedding_dim ** 0.5

        # ==============================
        # ② Category embedding
        # ==============================
        cat_emb = None
        cat_ids = None
        if self.category_method != 'None':
            cat_ids = torch.LongTensor(cat_seqs).to(self.dev)
            cat_emb = self.category_emb(cat_ids)
            cat_emb *= self.category_emb.embedding_dim ** 0.5  # 필요시 활성화 가능

        # KL cache (bayes_gate에서만 사용)
        self._last_kl = torch.zeros((), device=self.dev)

        # ==============================
        # ③ Category fusion (원본 유지)
        # ==============================
        if self.category_method == 'None':  
            # SASRec
            if self.context_method == 'None':
                seqs = self._fuse_embeddings(item_emb)

            # SASRec + Time
            elif self.context_method in ['gate', 'bayes_gate']:
                pad_mask = (item_ids != 0)  # (B,T)
                seqs = self._fuse_embeddings(item_emb, time_ctx=time_ctx, collect_gate=collect_gate, seq_mask=pad_mask)

        elif self.category_method == 'bayes_gate':
            if cat_emb is None:
                raise ValueError("cat_seqs must be provided when category_method == 'bayes_gate'")
            if self.context_method == 'None':
                pad_mask = (item_ids != 0)  # (B,T)
                fused, g, kl = self._fuse_cat_bayes(
                    item_emb, cat_emb,
                    mask=pad_mask,
                    collect_gate=collect_gate,
                    compute_kl=bool(self.training)
                )
                if collect_gate and (g is not None):
                    self._last_gate = g
                if (kl is not None) and self.training:
                    self._last_kl = kl
                seqs = fused
            elif self.context_method == 'bayes_gate':
                pad_mask = (item_ids != 0)  # (B,T)
                seqs = self._fuse_embeddings(
                    item_emb,
                    cat_emb=cat_emb,
                    time_ctx=time_ctx,
                    collect_gate=collect_gate,
                    seq_mask=pad_mask
                )
            else:
                raise NotImplementedError(f"Unsupported context_method for bayes_gate category: {self.context_method}")

        elif self.category_method in ['add', 'scalar', 'concat', 'gate', 'uc_gate']:
            if self.context_method == 'None':
                seqs = self._fuse_embeddings(item_emb, cat_emb=cat_emb, cat_ids=cat_ids, collect_gate=collect_gate)
            elif self.context_method == 'gate':
                seqs = self._fuse_embeddings(item_emb, cat_emb=cat_emb, cat_ids=cat_ids, time_ctx=time_ctx, collect_gate=collect_gate)



        # position embedding
        poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])
        poss *= (log_seqs != 0)
        seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))
        seqs = self.emb_dropout(seqs)

        tl = seqs.shape[1] # time dim len for enforce causality
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)
            if self.norm_first:
                x = self.attention_layernorms[i](seqs)
                mha_outputs, _ = self.attention_layers[i](x, x, x,
                                                attn_mask=attention_mask)
                seqs = seqs + mha_outputs
                seqs = torch.transpose(seqs, 0, 1)
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                mha_outputs, _ = self.attention_layers[i](seqs, seqs, seqs,
                                                attn_mask=attention_mask)
                seqs = self.attention_layernorms[i](seqs + mha_outputs)
                seqs = torch.transpose(seqs, 0, 1)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        return log_feats

    # def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, cat_seqs=None, pos_cat_seqs=None, neg_cat_seqs=None, time_ctx=None): # for training        
        
    #     log_feats = self.log2feats(log_seqs, cat_seqs, time_ctx=time_ctx) # user_ids hasn't been used yet

    #     if self.category_method == 'None':
    #         pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
    #         neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

    #     elif self.category_method in ['add', 'scalar', 'gate', 'concat']:
    #         pos_i = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
    #         pos_c = self.category_emb(torch.LongTensor(pos_cat_seqs).to(self.dev))
    #         neg_i = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))
    #         neg_c = self.category_emb(torch.LongTensor(neg_cat_seqs).to(self.dev))

    #         # pos/neg 융합
    #         pos_embs = self._fuse_embeddings(pos_i, pos_c)
    #         neg_embs = self._fuse_embeddings(neg_i, neg_c)

    #     pos_logits = (log_feats * pos_embs).sum(dim=-1)
    #     neg_logits = (log_feats * neg_embs).sum(dim=-1)

    #     # pos_pred = self.pos_sigmoid(pos_logits)
    #     # neg_pred = self.neg_sigmoid(neg_logits)

    #     return pos_logits, neg_logits # pos_pred, neg_pred


    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, cat_seqs=None, pos_cat_seqs=None, neg_cat_seqs=None, time_ctx=None): # for training        
        

        # 1) 쿼리(시퀀스) 표현
        log_feats = self.log2feats(log_seqs, cat_seqs, time_ctx=time_ctx) # user_ids hasn't been used yet
        kl = getattr(self, '_last_kl', None)
        if kl is None:
            kl = torch.zeros((), device=self.dev)

        # 2) pos/neg 아이템 임베딩 (√d 스케일 통일)
        pos_i = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_i = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))
        pos_i *= self.item_emb.embedding_dim ** 0.5
        neg_i *= self.item_emb.embedding_dim ** 0.5

        if self.category_method == 'None':
            pos_embs = self._fuse_embeddings(pos_i)
            neg_embs = self._fuse_embeddings(neg_i)

        else:
            pos_c = self.category_emb(torch.LongTensor(pos_cat_seqs).to(self.dev))
            neg_c = self.category_emb(torch.LongTensor(neg_cat_seqs).to(self.dev))
            pos_c *= self.category_emb.embedding_dim ** 0.5
            neg_c *= self.category_emb.embedding_dim ** 0.5
            if self.category_method == 'uc_gate':
                pos_cat_ids = torch.LongTensor(pos_cat_seqs).to(self.dev)
                neg_cat_ids = torch.LongTensor(neg_cat_seqs).to(self.dev)
                pos_embs = self._fuse_embeddings(pos_i, cat_emb=pos_c, cat_ids=pos_cat_ids)
                neg_embs = self._fuse_embeddings(neg_i, cat_emb=neg_c, cat_ids=neg_cat_ids)
            else:
                pos_embs = self._fuse_embeddings(pos_i, cat_emb=pos_c)
                neg_embs = self._fuse_embeddings(neg_i, cat_emb=neg_c)

        # 3) 로짓
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        # pos_pred = self.pos_sigmoid(pos_logits)
        # neg_pred = self.neg_sigmoid(neg_logits)

        return pos_logits, neg_logits, kl # pos_pred, neg_pred


    def predict(self, log_seqs, item_indices, cat_seqs=None, cat_indices=None, time_ctx=None, collect_gate=False): # for inference
        
        # 1) 쿼리(시퀀스) 표현
        log_feats = self.log2feats(log_seqs, cat_seqs, time_ctx=time_ctx, collect_gate=collect_gate) # user_ids hasn't been used yet
        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste

        item_emb = self.item_emb(torch.LongTensor(item_indices).to(self.dev))  # (B,I,d) or (I,d)
        item_emb *= self.item_emb.embedding_dim ** 0.5

        # 2) 후보 아이템 임베딩 (√d 스케일 통일)
        if self.category_method == 'None':
            seqs = self._fuse_embeddings(item_emb)  # SASRec
                
        else:
            cat_ids = torch.LongTensor(cat_indices).to(self.dev)
            cat_emb = self.category_emb(cat_ids)
            cat_emb *= self.category_emb.embedding_dim ** 0.5
            if self.category_method == 'uc_gate':
                seqs = self._fuse_embeddings(item_emb, cat_emb=cat_emb, cat_ids=cat_ids)
            else:
                seqs = self._fuse_embeddings(item_emb, cat_emb=cat_emb)

        logits = seqs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)

        # preds = self.pos_sigmoid(logits) # rank same item list for different users

        return logits # preds # (U, I)
