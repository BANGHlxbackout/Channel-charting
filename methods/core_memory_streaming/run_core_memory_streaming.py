from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
STREAM_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(STREAM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_dichasus import load_rev2_dataset    # pyright: ignore[reportImplicitRelativeImport]
from common_metrics import evaluate_and_save, write_json    # pyright: ignore[reportImplicitRelativeImport]
from utils.nn_models import SiameseModel, evaluate  
from utils.parameter import Parameter 


def cosine_sim(X: torch.Tensor, Y: torch.Tensor | None = None, zero_diag: bool = False) -> torch.Tensor:
    norm_X = torch.linalg.norm(X, dim=-1, keepdim=True)
    if Y is None:
        cs = torch.abs(torch.conj(X) @ X.T) / (norm_X * norm_X.T)
    else:
        cs = torch.abs(torch.conj(X) @ Y.T) / (norm_X * torch.linalg.norm(Y, dim=-1, keepdim=True).T)
    if zero_diag:
        idx = torch.arange(min(X.shape[0], X.shape[0] if Y is None else Y.shape[0]), device=X.device)
        cs[idx, idx] = 0.0
    return cs


def curate_core_memory_sims(X_all: torch.Tensor, buf_len: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bufd_UEs = np.arange(0, buf_len, dtype=np.int64)
    bufd_X = X_all[:buf_len].clone()
    cos_sims = cosine_sim(bufd_X, zero_diag=True)
    vals, _ = torch.max(cos_sims, dim=0)
    max_cos_sim, idx_del_t = torch.max(vals, dim=0)
    idx_del = int(idx_del_t.item())

    for kk in range(buf_len, len(X_all)):
        x = X_all[kk]
        cur_cos_sim = torch.max(cosine_sim(bufd_X, x[None, :]))
        if cur_cos_sim < max_cos_sim:
            bufd_X = torch.cat((bufd_X[:idx_del], bufd_X[idx_del + 1 :], x[None, :]), dim=0)
            bufd_UEs = np.append(np.delete(bufd_UEs, idx_del), kk)
            cos_sims = cosine_sim(bufd_X, zero_diag=True)
            max_cos_sim = torch.max(cos_sims)
            row, col = divmod(int(torch.argmax(cos_sims).item()), cos_sims.shape[1])
            idx_del = row if int(rng.integers(0, 2)) == 0 else col
    return bufd_UEs


def compute_adp_matrix(csi_sub: np.ndarray) -> np.ndarray:
    n = csi_sub.shape[0]
    adp = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        h = csi_sub[i]
        w = csi_sub[i:]
        dotproducts = np.abs(np.einsum("bmt,lbmt->lbt", np.conj(h), w, optimize="optimal")) ** 2
        norms = np.real(
            np.einsum("bmt,bmt->bt", h, np.conj(h), optimize="optimal")
            * np.einsum("lbmt,lbmt->lbt", w, np.conj(w), optimize="optimal")
        )
        d = np.sum(np.maximum(1.0 - dotproducts / np.maximum(norms, 1e-12), 0.0), axis=(1, 2))
        adp[i, i:] = d
        adp[i:, i] = d
    np.fill_diagonal(adp, 0.0)
    return adp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--subset-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--buf-len", type=int, default=1000)
    parser.add_argument("--num-epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--n-neighbors", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = load_rev2_dataset(args.data_dir, expected_samples=20851)

    H_flat_t = torch.from_numpy(data.h_flat.reshape(len(data.h_flat), -1))
    X_all = (torch.abs(H_flat_t) / torch.linalg.norm(H_flat_t, dim=-1, keepdim=True)).float()

    tr_UEs = curate_core_memory_sims(X_all, buf_len=args.buf_len, seed=args.seed)
    adp = compute_adp_matrix(data.h_by_array[tr_UEs])

    nbrs = NearestNeighbors(n_neighbors=args.n_neighbors, metric="precomputed", n_jobs=-1).fit(adp)
    nbg = kneighbors_graph(nbrs, args.n_neighbors, metric="precomputed", mode="distance")
    D_geo = dijkstra(nbg, directed=False).astype(np.float32)
    D = torch.from_numpy(D_geo)

    ap_pos = np.array([[2.675, -13.897, 1.56], [-11.25, -9.689, 1.534], [-1.531, -15.059, 1.577], [-12.684, -4.483, 1.79]])
    par = Parameter(ap_pos)
    par.set_training_params(
        W=13, in_features=X_all.shape[1], hidden_features=(256, 128, 64, 32, 16), out_features=2,
        lr=args.lr, use_scheduler=1, scheduler_param=200, num_epochs=args.num_epochs, batch_size=args.batch_size,
    )

    model = SiameseModel(device, par)
    loss_per_epoch = model.train(X_all[tr_UEs], D)
    Y_all = evaluate(model, X_all).detach().cpu().numpy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.network.state_dict(), args.out_dir / "model.pt")
    np.save(args.out_dir / "core_memory_indices.npy", tr_UEs)
    write_json(args.out_dir / "history.json", {
        "method": "核心记忆流式图谱", "seed": args.seed, "buf_len": args.buf_len,
        "final_loss": float(loss_per_epoch[-1]), "elapsed_s": float(time.time() - t0),
    })

    result = evaluate_and_save(
        method="核心记忆流式图谱",
        reference=data.ue_pos,
        embedding=Y_all,
        out_dir=args.out_dir,
        seed=args.seed,
        subset_path=args.subset_path,
        indices=data.indices,
        extra_metadata={"buf_len": args.buf_len, "final_loss": float(loss_per_epoch[-1]), "elapsed_s": float(time.time() - t0)},
    )
    print(f"[done] 核心记忆流式图谱 seed={args.seed}: CT={result['ct']:.4f}, TW={result['tw']:.4f}, "
          f"KS={result['ks']:.4f}, Mean={result['mean_m']:.4f}m, P95={result['p95_m']:.4f}m", flush=True)


if __name__ == "__main__":
    main()
