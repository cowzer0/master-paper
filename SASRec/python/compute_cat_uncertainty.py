import argparse
import os
from typing import Optional

import numpy as np
import torch


def load_item_emb_from_state_dict(state_dict_path: str, emb_key: str = "item_emb.weight") -> torch.Tensor:
    ## [수정] emb_key 파라미터 추가 (STAN은 "MultiEmbed.emb_l.weight" 사용)
    sd = torch.load(state_dict_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if not isinstance(sd, dict):
        raise ValueError("Unsupported checkpoint format: expected a state_dict-like dict.")
    if emb_key not in sd:
        raise KeyError(f"Missing '{emb_key}' in checkpoint. Available keys example: {list(sd.keys())[:5]}")
    w = sd[emb_key]
    if not isinstance(w, torch.Tensor):
        w = torch.as_tensor(w)
    return w.detach().cpu()


def compute_cat_uncertainty(item_emb: torch.Tensor, item_to_cat: np.ndarray, category_num: int) -> np.ndarray:
    """
    U_c = mean_{i in I_c} || e_i - mu_c ||^2
    Returns: np.ndarray of shape (category_num+1,), with U_0 = 0 (padding).
    """
    if item_emb.dim() != 2:
        raise ValueError(f"item_emb must be 2-D, got shape={tuple(item_emb.shape)}")
    item_num = int(item_to_cat.shape[0] - 1)
    if item_emb.shape[0] < item_num + 1:
        raise ValueError(
            f"item_emb rows too small: need at least {item_num+1}, got {item_emb.shape[0]}"
        )

    # slice to mapping length (handles union-sized embeddings)
    E = item_emb[: item_num + 1]  # (item_num+1, d)
    cat_u = np.zeros(category_num + 1, dtype=np.float32)

    # pre-group item ids by category
    for c in range(1, category_num + 1):
        ids = np.where(item_to_cat == c)[0]
        ids = ids[ids != 0]  # exclude padding
        if ids.size == 0:
            cat_u[c] = 0.0
            continue
        e = E[torch.as_tensor(ids, dtype=torch.long)]  # (n, d)
        mu = e.mean(dim=0, keepdim=True)               # (1, d)
        u = ((e - mu) ** 2).sum(dim=1).mean()          # scalar
        cat_u[c] = float(u.item())
    return cat_u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, type=str, help="Dataset name (used to locate data/{dataset}_item_to_cat.txt)")
    ap.add_argument("--state_dict_path", required=True, type=str, help="Path to trained model .pth (state_dict)")
    ap.add_argument("--output_path", default=None, type=str, help="Output path. Default: data/{dataset}_cat_uncertainty.txt")
    ap.add_argument("--category_num", default=None, type=int, help="Override category_num. Default: max(item_to_cat).")
    ap.add_argument("--emb_key", default="item_emb.weight", type=str,  ## [추가] STAN은 "MultiEmbed.emb_l.weight"
                    help="State dict key for item embedding. SASRec: 'item_emb.weight', STAN: 'MultiEmbed.emb_l.weight'")
    ap.add_argument("--item_to_cat_path", default=None, type=str,  ## [추가] 경로 직접 지정 (기본: data/{dataset}_item_to_cat.txt)
                    help="Override path to item_to_cat.txt")
    args = ap.parse_args()

    itc_path = args.item_to_cat_path or f"data/{args.dataset}_item_to_cat.txt"  ## [수정]
    if not os.path.exists(itc_path):
        raise FileNotFoundError(f"not found: {itc_path}")
    item_to_cat = np.loadtxt(itc_path, dtype=np.int32)
    cat_num = int(args.category_num) if args.category_num is not None else int(item_to_cat.max())

    item_emb = load_item_emb_from_state_dict(args.state_dict_path, emb_key=args.emb_key)  ## [수정]
    cat_u = compute_cat_uncertainty(item_emb=item_emb, item_to_cat=item_to_cat, category_num=cat_num)

    out = args.output_path or f"data/{args.dataset}_cat_uncertainty.txt"
    np.savetxt(out, cat_u, fmt="%.8f")
    print(f"saved: {out} (len={cat_u.shape[0]}, cat_num={cat_num})")


if __name__ == "__main__":
    main()

