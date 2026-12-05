"""Headless CLI runner for ChronoChart (IPIN 2026) on the DICHASUS rev2 20,851 benchmark."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CHRONO_ROOT = Path(__file__).resolve().parent
CHRONO_SRC = CHRONO_ROOT / "src"
for p in (str(REPO_ROOT), str(CHRONO_ROOT), str(CHRONO_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_dichasus import load_rev2_dataset, resolve_rev2_dir  # pyright: ignore[reportImplicitRelativeImport]
from common_metrics import evaluate_and_save, write_json  # pyright: ignore[reportImplicitRelativeImport]


def predict_all_embeddings(model, csi_by_array: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    """Run deterministic mask-free inference over all N samples in original chronological order."""
    import torch

    model.eval()
    prev_mask = getattr(model, "mask_ratio", 0.0)
    model.mask_ratio = 0.0
    outputs: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for start in range(0, len(csi_by_array), batch_size):
                stop = min(start + batch_size, len(csi_by_array))
                xb = torch.from_numpy(np.asarray(csi_by_array[start:stop], dtype=np.complex64)).to(device)
                tb = torch.zeros((len(xb), 1), dtype=torch.float32, device=device)
                idx_b = torch.arange(start, stop, dtype=torch.long, device=device)
                res = model(xb, tb, idx_b)
                outputs.append(res.embeddings_2d.detach().cpu().numpy())
    finally:
        model.mask_ratio = prev_mask
    return np.concatenate(outputs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChronoChart on unified DICHASUS rev2 cache.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Shared rev2 cache directory.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--subset-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--expect-samples", type=int, default=20851)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--mode", choices=["NashMTL", "upgrad", "pcgrad"], default="NashMTL")
    parser.add_argument("--k", type=int, default=40, help="ChronoChart temporal neighborhood K (preset=40).")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--val-check-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--infer-batch-size", type=int, default=512)
    args = parser.parse_args()

    resolved_data_dir = resolve_rev2_dir(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ROOT_DIR"] = str(args.out_dir / "lightning_root")
    os.environ["DICHASUS_REV2_DIR"] = str(resolved_data_dir)
    os.environ["CHRONO_EXPECT_SAMPLES"] = str(args.expect_samples if args.max_samples is None else 0)
    if args.max_samples is not None:
        os.environ["CHRONO_MAX_SAMPLES"] = str(args.max_samples)
    else:
        os.environ.pop("CHRONO_MAX_SAMPLES", None)

    import torch
    from lightning import Trainer
    from lightning.pytorch import seed_everything
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from src.localization.config.paths import PathConfig  # pyright: ignore[reportImplicitRelativeImport]
    from src.localization.config.presets import config_dichasus  # pyright: ignore[reportImplicitRelativeImport]
    from src.localization.training.trainer import TripletLearningModule  # pyright: ignore[reportImplicitRelativeImport]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "ChronoChart upstream trainer requires CUDA (fused Adam & cuda tensors); run on Colab GPU."
        )

    t0 = time.time()
    torch.backends.cudnn.benchmark = True
    seed_everything(args.seed, workers=True)
    torch.cuda.reset_peak_memory_stats()

    config = deepcopy(config_dichasus)
    config.path_config = PathConfig(root_dir=Path(os.environ["ROOT_DIR"]))
    config.K = args.k
    config.deterministic = True
    config.seed = args.seed
    config.max_epochs = args.max_epochs
    config.val_check_interval = args.val_check_interval
    config.train_batch_size = args.batch_size
    config.val_batch_size = args.batch_size
    config.num_workers = args.num_workers
    config.aggregator_name = "UPGrad" if args.mode == "upgrad" else ("PCGrad" if args.mode == "pcgrad" else "NashMTL")

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Only save final epoch weights (save_last=True, no GT-based best checkpoint selection).
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        save_last=True,
        save_top_k=0,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = Trainer(
        max_epochs=config.max_epochs,
        accelerator="gpu",
        check_val_every_n_epoch=config.val_check_interval,
        log_every_n_steps=20,
        callbacks=[lr_monitor, checkpoint_callback],
        num_sanity_val_steps=0,
        deterministic=config.deterministic,
        default_root_dir=config.path_config.root_dir,
        enable_progress_bar=True,
    )

    module = TripletLearningModule(config)
    module.setup("fit")
    module.setup("validate")
    trainer.fit(module)

    last_ckpt = ckpt_dir / "last.ckpt"
    trainer.save_checkpoint(last_ckpt)
    state_path = args.out_dir / "model_last.pt"
    torch.save(module.model.state_dict(), state_path)

    expected = args.expect_samples if (args.expect_samples > 0 and args.max_samples is None) else None
    rev2 = load_rev2_dataset(resolved_data_dir, expected_samples=expected)
    n = len(rev2.h_by_array) if args.max_samples is None else min(len(rev2.h_by_array), args.max_samples)
    csi_all = rev2.h_by_array[:n]
    pos_all = rev2.ue_pos[:n]
    node_indices = rev2.indices[:n]

    device = next(module.model.parameters()).device
    embedding = predict_all_embeddings(module.model, csi_all, device=device, batch_size=args.infer_batch_size)
    if len(embedding) != n:
        raise RuntimeError(f"expected {n} ChronoChart embeddings, got {len(embedding)}")

    peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    converged = bool(np.all(np.isfinite(embedding)))

    logged_metrics = {
        k: float(v.detach().cpu().item()) if hasattr(v, "detach") else float(v)
        for k, v in trainer.callback_metrics.items()
        if isinstance(v, (int, float)) or (hasattr(v, "numel") and v.numel() == 1)
    }
    write_json(
        args.out_dir / "history.json",
        {
            "method": "ChronoChart",
            "mode": args.mode,
            "seed": int(args.seed),
            "max_epochs": int(args.max_epochs),
            "K": int(args.k),
            "converged": converged,
            "final_callback_metrics": logged_metrics,
            "peak_gpu_mb": peak_gpu_mb,
            "elapsed_s": float(time.time() - t0),
        },
    )

    result = evaluate_and_save(
        method="ChronoChart",
        reference=pos_all,
        embedding=embedding,
        out_dir=args.out_dir,
        seed=args.seed,
        subset_path=args.subset_path,
        indices=node_indices,
        extra_metadata={
            "paper": "ChronoChart: Setup-Agnostic Channel Charting for Label-Free Indoor Localization",
            "mode": args.mode,
            "K": int(args.k),
            "max_epochs": int(args.max_epochs),
            "batch_size": int(args.batch_size),
            "converged": converged,
            "checkpoint": str(last_ckpt),
            "state_dict": str(state_path),
            "peak_gpu_mb": peak_gpu_mb,
            "elapsed_s": float(time.time() - t0),
            "protocol_note": "Evaluated on unified DICHASUS rev2 shard(4,0) N=20,851 (distinct from paper rev1 full-dataset 15-run median).",
        },
    )
    print(
        f"[done] ChronoChart seed={args.seed}: CT={result['ct']:.4f}, TW={result['tw']:.4f}, "
        f"KS={result['ks']:.4f}, Mean={result['mean_m']:.4f}m, P95={result['p95_m']:.4f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
