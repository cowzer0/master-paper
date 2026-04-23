from layers import *


class Model(nn.Module):
    def __init__(self, t_dim, l_dim, u_dim, embed_dim, ex, dropout=0.1,
                 category_method='None', c_dim=None,    ## [추가] GCF 파라미터
                 item_to_cat=None):                      ## [수정] category_uncertainty 제거 (bayes_gate는 불필요)
        super(Model, self).__init__()
        emb_t = nn.Embedding(t_dim, embed_dim, padding_idx=0)
        emb_l = nn.Embedding(l_dim, embed_dim, padding_idx=0)
        emb_u = nn.Embedding(u_dim, embed_dim, padding_idx=0)
        emb_su = nn.Embedding(2, embed_dim, padding_idx=0)
        emb_sl = nn.Embedding(2, embed_dim, padding_idx=0)
        emb_tu = nn.Embedding(2, embed_dim, padding_idx=0)
        emb_tl = nn.Embedding(2, embed_dim, padding_idx=0)
        embed_layers = emb_t, emb_l, emb_u, emb_su, emb_sl, emb_tu, emb_tl

        self.MultiEmbed = MultiEmbed(ex, embed_dim, embed_layers)
        self.SelfAttn = SelfAttn(embed_dim, embed_dim)
        self.Embed = Embed(ex, embed_dim, l_dim-1, embed_layers)
        self.Attn = Attn(emb_l, l_dim-1)

        ## [추가] Category fusion 모듈
        ## category_method: 'None' | 'add' | 'weighted_add' | 'linear' | 'gate' | 'bayes_gate'
        ## 논문 Section 3.2~3.4, SASRec model.py 'add'/'scalar'/'concat'/'gate'/'bayes_gate'와 대응
        self.category_method = category_method
        if category_method != 'None':
            assert c_dim is not None and item_to_cat is not None, \
                "c_dim and item_to_cat are required when category_method != 'None'"
            self.emb_c = nn.Embedding(c_dim + 1, embed_dim, padding_idx=0)
            self.fuse_ln = nn.LayerNorm(embed_dim, eps=1e-8)
            # item_to_cat: int array (l_dim,), 0=padding → register as buffer for device sync
            self.register_buffer('item_to_cat', torch.tensor(item_to_cat, dtype=torch.long))

        if category_method == 'weighted_add':
            # Weighted Add (논문 Eq. 2): LN(e_item + α * e_cat), α 학습 가능, init=0
            # SASRec model.py 'scalar'와 동일 (초기값만 0으로 설정 — 처음엔 baseline과 동일)
            self.alpha = nn.Parameter(torch.zeros(1))
        elif category_method == 'linear':
            # Linear (논문 Eq. 3): LN(W[e_item; e_cat] + b), W ∈ R^{d×2d}
            # SASRec model.py 'concat'와 동일
            self.fuse_linear = nn.Linear(2 * embed_dim, embed_dim)
        elif category_method == 'gate':
            # GCF (논문 Section 3.3): g = σ(MLP([e_item; e_cat])), LN(g*e_item + (1-g)*e_cat)
            self.gate_cat_logits = nn.Sequential(
                nn.Linear(2 * embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim),
            )
        elif category_method == 'bayes_gate':
            # U-GCF (논문 Section 3.4): [μ, log_σ] = MLP([e_item; e_cat]), reparam trick + KL
            self.gate_cat_params = nn.Sequential(
                nn.Linear(2 * embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, 2 * embed_dim),
            )
        ## [추가 끝]

    def forward(self, traj, mat1, mat2, vec, traj_len):
        # long(N, M, [u, l, t]), float(N, M, M, 2), float(L, L), float(N, M), long(N)
        joint, delta = self.MultiEmbed(traj, mat1, traj_len)  # (N, M, emb), (N, M, M, emb)

        ## [추가] GCF fusion: MultiEmbed 출력 직후 category context 융합
        kl = torch.tensor(0.0, device=joint.device)
        if self.category_method != 'None':
            loc_ids = traj[:, :, 1]                        # (N, M) — STAN location IDs
            cat_ids = self.item_to_cat[loc_ids]             # (N, M) — category IDs
            cat_emb = self.emb_c(cat_ids)                  # (N, M, emb)
            joint, kl = self._apply_fuse(joint, cat_emb)  # (N, M, emb), scalar
        ## [추가 끝]

        self_attn = self.SelfAttn(joint, delta, traj_len)  # (N, M, emb)
        self_delta = self.Embed(traj[:, :, 1], mat2, vec, traj_len)  # (N, M, L, emb)
        output = self.Attn(self_attn, self_delta, traj_len)  # (N, L)
        return output, kl  ## [수정] 항상 (output, kl) 반환 — category_method='None'이면 kl=0

    def _apply_fuse(self, e_item, e_cat):
        """category_method에 따라 fusion 적용 — 모든 method 통합.
        Returns: (fused: (N,M,emb), kl: scalar)
        """
        zero = torch.tensor(0.0, device=e_item.device)

        if self.category_method == 'add':
            # 논문 Eq. 1: LN(e_item + e_cat)
            return self.fuse_ln(e_item + e_cat), zero

        elif self.category_method == 'weighted_add':
            # 논문 Eq. 2: LN(e_item + α * e_cat)
            return self.fuse_ln(e_item + self.alpha * e_cat), zero

        elif self.category_method == 'linear':
            # 논문 Eq. 3: LN(W[e_item; e_cat] + b)
            return self.fuse_ln(self.fuse_linear(torch.cat([e_item, e_cat], dim=-1))), zero

        elif self.category_method == 'gate':
            # 논문 Section 3.3 GCF: g = σ(MLP([e_item; e_cat]))
            logits = self.gate_cat_logits(torch.cat([e_item, e_cat], dim=-1))  # (N,M,emb)
            g = torch.sigmoid(logits)
            return self.fuse_ln(g * e_item + (1.0 - g) * e_cat), zero

        elif self.category_method == 'bayes_gate':
            # 논문 Section 3.4 U-GCF: [μ, log_σ] = MLP([e_item; e_cat])
            params = self.gate_cat_params(torch.cat([e_item, e_cat], dim=-1))  # (N,M,2*emb)
            mu, log_sigma = torch.chunk(params, 2, dim=-1)                      # each (N,M,emb)
            # clamp(-4,4): exp overflow 방지 (500명 실험에서 ep5+ collapse 확인)
            sigma = torch.exp(log_sigma.clamp(-4, 4))
            if self.training:
                u = mu + sigma * torch.randn_like(mu)                          # reparameterization
            else:
                u = mu                                                          # deterministic at inference
            g = torch.sigmoid(u)
            fused = self.fuse_ln(g * e_item + (1.0 - g) * e_cat)
            # KL(N(μ,σ²)||N(0,I)) = 0.5*(μ²+σ²-1-2log_σ)
            kl = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * log_sigma.clamp(-4, 4)).mean()
            return fused, kl

        return e_item, zero
    ## [추가 끝]
