"""Unified PyTorch Trainer (v0.3.1) supporting CUDA AMP, Apple Silicon MPS, and CPU."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from lcvt.data.schema import MultiNicheDataset, collate_clonal_samples
from lcvt.losses import LCVTLoss
from lcvt.metrics import evaluate_batch_metrics, evaluate_per_sample_metrics
from lcvt.models.lcvt_model import LCVTModel


class ColabTrainer:
    """Trains and evaluates LCVT on CUDA / CPU cleanly with deterministic reproducibility."""

    def __init__(
        self,
        model: LCVTModel,
        loss_fn: LCVTLoss,
        checkpoint_dir: Path,
        experiment_name: str = "lcvt_main",
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        enable_phylo_loss: bool = True,
        device_override: Optional[str] = None,
    ) -> None:
        if device_override is not None:
            self.device = torch.device(device_override)
            self.amp_dtype = None
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.device = torch.device("cpu")
            self.amp_dtype = None

        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.enable_phylo_loss = enable_phylo_loss
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.checkpoint_dir / f"{experiment_name}_latest.pt"

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        self.use_grad_scaler = self.amp_dtype == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_grad_scaler)
        self.start_epoch = 0

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]) -> None:
        tmp = self.ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "metrics": metrics,
                "config": self.model.cfg,
            },
            tmp,
        )
        tmp.replace(self.ckpt_path)

    def fit(
        self,
        train_ds: MultiNicheDataset,
        val_ds: Optional[MultiNicheDataset] = None,
        epochs: int = 30,
        batch_size: int = 24,
        resume: bool = False,
        save_every: int = 10,
        seed: int = 42,
    ) -> List[Dict[str, float]]:
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collate_clonal_samples,
        )
        history: List[Dict[str, float]] = []

        for epoch in range(self.start_epoch, epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for raw_batch in loader:
                batch = {k: v.to(self.device) for k, v in raw_batch.items()}
                self.optimizer.zero_grad(set_to_none=True)

                if self.amp_dtype is not None and self.device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
                        out = self.model(batch)
                        losses = self.loss_fn(out, batch, enable_phylo_loss=self.enable_phylo_loss)
                    if self.use_grad_scaler:
                        self.scaler.scale(losses["loss_total"]).backward()
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        losses["loss_total"].backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                        self.optimizer.step()
                else:
                    out = self.model(batch)
                    losses = self.loss_fn(out, batch, enable_phylo_loss=self.enable_phylo_loss)
                    losses["loss_total"].backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                    self.optimizer.step()

                epoch_loss += float(losses["loss_total"].item())
                n_batches += 1

            record: Dict[str, float] = {"epoch": float(epoch), "train_loss": round(epoch_loss / max(1, n_batches), 4)}
            if val_ds is not None and ((epoch + 1) % save_every == 0 or epoch == epochs - 1):
                val_metrics = self.evaluate(val_ds, batch_size=32)
                record.update(val_metrics)
                self.save_checkpoint(epoch, record)
            history.append(record)
        return history

    @torch.no_grad()
    def predict_dataset(
        self, dataset: MultiNicheDataset, batch_size: int = 32
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        self.model.eval()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_clonal_samples)
        merged_out: Dict[str, List[torch.Tensor]] = {}
        merged_batch: Dict[str, List[torch.Tensor]] = {}

        for raw_batch in loader:
            batch = {k: v.to(self.device) for k, v in raw_batch.items()}
            out = self.model(batch)
            for k in ("pred_ccf_eval", "pred_ccf_t1", "pred_cells_t1", "risk_score"):
                if k in out:
                    merged_out.setdefault(k, []).append(out[k].detach().cpu())
            for k in ("ccf_t0", "ccf_t1", "cells_t0", "cells_t1", "phylo_adj", "coords_t0", "event_time", "event_observed", "ctdna_obs_t1", "has_ctdna", "niche_id"):
                if k in batch:
                    merged_batch.setdefault(k, []).append(batch[k].detach().cpu())

        def _safe_cat(tensors: List[torch.Tensor]) -> torch.Tensor:
            if len(tensors) == 1 or tensors[0].ndim < 2:
                return torch.cat(tensors, dim=0)
            if len({t.shape[1] for t in tensors}) == 1:
                return torch.cat(tensors, dim=0)
            max_n = max(t.shape[1] for t in tensors)
            padded = []
            for t in tensors:
                if t.shape[1] == max_n:
                    padded.append(t)
                else:
                    rep = torch.arange(max_n - t.shape[1]) % t.shape[1]
                    padded.append(torch.cat([t, t[:, rep]], dim=1))
            return torch.cat(padded, dim=0)

        return (
            {k: _safe_cat(v) for k, v in merged_out.items()},
            {k: _safe_cat(v) for k, v in merged_batch.items()},
        )

    @torch.no_grad()
    def evaluate(self, dataset: MultiNicheDataset, batch_size: int = 32) -> Dict[str, float]:
        cat_out, cat_batch = self.predict_dataset(dataset, batch_size=batch_size)
        return evaluate_batch_metrics(cat_out, cat_batch)

    @torch.no_grad()
    def evaluate_detailed(
        self, dataset: MultiNicheDataset, batch_size: int = 32
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        cat_out, cat_batch = self.predict_dataset(dataset, batch_size=batch_size)
        return evaluate_batch_metrics(cat_out, cat_batch), evaluate_per_sample_metrics(cat_out, cat_batch)
