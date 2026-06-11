"""
Visualize the anomaly-score distribution of a trained model on the target data.

Loads a saved checkpoint (e.g. output/<exp>/best.pth), scores every target
sample (live + spoof) with the SAME score used at evaluation time
(spoof_score + alpha * mle_score), min-max normalizes the scores to [0, 1],
and plots two overlaid histograms:

    x-axis : normalized score
    y-axis : number of samples

Live samples should cluster near 0; spoof samples spread toward 1.

Usage
-----
    python -m tools.visualize_score_dist --both  --exp_dir output/INN_OCI_to_M_20260610_160911
    python -m tools.visualize_score_dist --ckpt path/to/best.pth --config path/to/cfg.yaml
    python -m tools.visualize_score_dist --exp_dir <dir> --target M --alpha 0.001
"""
import argparse
import glob
import os

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataloader import FASDataset
from models.model import CNC_FAS


def parse_args():
    p = argparse.ArgumentParser(description="Score-distribution visualizer")
    p.add_argument("--exp_dir", type=str, default=None,
                   help="Experiment folder containing the checkpoint and saved <src>_to_<tgt>.yaml")
    p.add_argument("--ckpt", type=str, default=None,
                   help="Checkpoint path (default: <exp_dir>/best.pth)")
    p.add_argument("--config", type=str, default=None,
                   help="Config yaml (default: the *.yaml inside --exp_dir)")
    p.add_argument("--target", type=str, default=None,
                   help="Override target protocol (e.g. M, C, I, O)")
    p.add_argument("--alpha", type=float, default=0.001,
                   help="MLE weight in final score (must match evaluation)")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--bins", type=int, default=50)
    p.add_argument("--both", action="store_true",
                   help="Plot Stage-1 (best_stage1.pth) and final (best.pth) side by side. "
                        "Requires --exp_dir.")
    p.add_argument("--out", type=str, default=None,
                   help="Output PNG path (default: <exp_dir>/score_distribution.png)")
    return p.parse_args()


def resolve_paths(args):
    """Resolve checkpoint, config, and output paths from --exp_dir / explicit flags."""
    ckpt = args.ckpt
    config = args.config
    out = args.out

    if args.exp_dir is not None:
        if ckpt is None:
            ckpt = os.path.join(args.exp_dir, "best.pth")
        if config is None:
            yamls = sorted(glob.glob(os.path.join(args.exp_dir, "*.yaml")))
            if not yamls:
                raise FileNotFoundError(f"No *.yaml config found in {args.exp_dir}")
            config = yamls[0]
        if out is None:
            out = os.path.join(args.exp_dir, "score_distribution.png")

    if ckpt is None or config is None:
        raise ValueError("Provide --exp_dir, or both --ckpt and --config.")
    if out is None:
        out = os.path.join(os.path.dirname(ckpt) or ".", "score_distribution.png")
    return ckpt, config, out


def build_model_cfg(cfg, state_dict, device):
    """
    Reconstruct the model config that matches the checkpoint. The two-stage
    prompt learner is detected from the parameter names/shapes in the saved
    weights, so the script works for legacy, Stage-1, and Stage-2 models.
    """
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["device"] = device
    # Loaded weights override initialization, so disable ctx_init to keep
    # context lengths driven purely by n_ctx1/n_ctx2 (avoids ctx_init resizing).
    model_cfg["ctx_init"] = ""
    ts = cfg.get("two_stage", {})

    if "prompt_learner.ctx2" in state_dict:          # Stage 2
        model_cfg["stage"] = 2
        model_cfg["n_ctx1"] = state_dict["prompt_learner.ctx1"].shape[1]
        model_cfg["n_ctx2"] = state_dict["prompt_learner.ctx2"].shape[1]
        model_cfg["stage2_classnames"] = ts.get("stage2_classnames", ["live face", "spoof face"])
    elif "prompt_learner.ctx1" in state_dict:        # Stage 1
        model_cfg["stage"] = 1
        model_cfg["n_ctx1"] = state_dict["prompt_learner.ctx1"].shape[1]
        model_cfg["stage1_classnames"] = ts.get("stage1_classnames", ["face", "spoof face"])
    # else: legacy single-stage (PromptLearner); leave stage unset (0)
    return model_cfg


def load_and_score(ckpt_path, cfg, target, device, batch_size, alpha):
    """
    Build the model for `ckpt_path`, score the target live+spoof samples, and
    return a result dict with min-max normalized scores split by class.
    """
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model_cfg = build_model_cfg(cfg, state_dict, device)
    stage = model_cfg.get("stage", 0)

    model = CNC_FAS(model_cfg).float()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[warn] {os.path.basename(ckpt_path)}: missing keys {missing}")
    if unexpected:
        print(f"[warn] {os.path.basename(ckpt_path)}: unexpected keys {unexpected}")
    model.to(device)

    val_set = FASDataset(root_dir=cfg["dataset"]["test_path"], protocol=target)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=cfg["dataset"].get("num_workers", 4),
                            pin_memory=True)

    scores, labels = compute_scores(model, val_loader, device, alpha)
    norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    live, spoof = norm[labels == 0], norm[labels == 1]
    auc = roc_auc_score(labels, scores) if (len(live) and len(spoof)) else float("nan")

    print(f"[{os.path.basename(ckpt_path)}] stage={stage} n={len(norm)} "
          f"live(mean={live.mean():.3f},std={live.std():.3f}) "
          f"spoof(mean={spoof.mean():.3f},std={spoof.std():.3f}) AUC={auc*100:.2f}")
    return {"live": live, "spoof": spoof, "auc": auc, "stage": stage,
            "name": os.path.basename(ckpt_path)}


def plot_on_ax(ax, res, bins_edges, title):
    """Draw one model's live/spoof histogram onto a matplotlib axis."""
    live, spoof = res["live"], res["spoof"]
    if len(live):
        ax.hist(live, bins=bins_edges, alpha=0.6, color="#2ca02c",
                label=f"Live (n={len(live)})", edgecolor="white", linewidth=0.3)
        ax.axvline(live.mean(), color="#1a661a", linestyle="--", linewidth=1.2)
    if len(spoof):
        ax.hist(spoof, bins=bins_edges, alpha=0.6, color="#d62728",
                label=f"Spoof (n={len(spoof)})", edgecolor="white", linewidth=0.3)
        ax.axvline(spoof.mean(), color="#8a1a1a", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Normalized anomaly score")
    ax.set_ylabel("Number of samples")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", alpha=0.25)


@torch.no_grad()
def compute_scores(model, loader, device, alpha):
    """Replicates tools/evaluate.py scoring; returns (scores, labels) arrays."""
    model.eval()
    all_scores, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        out = model(images)

        spoof_score = out["spoof_score"].squeeze()
        mle_score = -out["log_post"]

        B = images.shape[0]
        if mle_score.dim() > 0 and mle_score.shape[0] != B:
            mle_score = mle_score.view(B, -1).mean(dim=1).squeeze()

        final_score = spoof_score + alpha * mle_score
        all_scores.append(np.atleast_1d(final_score.cpu().numpy()))
        all_labels.append(np.atleast_1d(labels.numpy()))

    return np.concatenate(all_scores), np.concatenate(all_labels)


def main():
    args = parse_args()
    ckpt_path, config_path, out_path = resolve_paths(args)
    device = args.device if torch.cuda.is_available() else "cpu"

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    target = args.target if args.target is not None else cfg["dataset"]["target"]
    src = cfg["dataset"].get("source", "?")
    bins = np.linspace(0, 1, args.bins + 1)

    print(f"Config     : {config_path}")
    print(f"Device     : {device}")
    print(f"Target     : {target}")

    if args.both:
        # ---- Stage-1 (best_stage1.pth) vs final (best.pth), side by side ----
        if args.exp_dir is None:
            raise ValueError("--both requires --exp_dir.")
        s1_path = os.path.join(args.exp_dir, "best_stage1.pth")
        s2_path = os.path.join(args.exp_dir, "best.pth")
        for pth in (s1_path, s2_path):
            if not os.path.exists(pth):
                raise FileNotFoundError(f"Missing checkpoint for --both: {pth}")
        if args.out is None:
            out_path = os.path.join(args.exp_dir, "score_distribution_both.png")

        res1 = load_and_score(s1_path, cfg, target, device, args.batch_size, args.alpha)
        res2 = load_and_score(s2_path, cfg, target, device, args.batch_size, args.alpha)

        ymax = max(np.histogram(np.concatenate([r["live"], r["spoof"]]), bins=bins)[0].max()
                   for r in (res1, res2))
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        plot_on_ax(axes[0], res1, bins,
                   f"Stage 1: best_stage1.pth (stage {res1['stage']}, AUC={res1['auc']*100:.2f})")
        plot_on_ax(axes[1], res2, bins,
                   f"Final: best.pth (stage {res2['stage']}, AUC={res2['auc']*100:.2f})")
        for ax in axes:
            ax.set_ylim(0, ymax * 1.08)
        fig.suptitle(f"Score distribution on target '{target}'  ({src}→{target})", fontsize=13)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"Saved figure to: {out_path}")
    else:
        # ---- Single checkpoint ----
        print(f"Checkpoint : {ckpt_path}")
        res = load_and_score(ckpt_path, cfg, target, device, args.batch_size, args.alpha)
        plt.figure(figsize=(9, 5.5))
        plot_on_ax(plt.gca(), res, bins,
                   f"Score distribution on target '{target}'  "
                   f"({src}→{target}, stage {res['stage']}, AUC={res['auc']*100:.2f})")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()
