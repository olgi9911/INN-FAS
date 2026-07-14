#!/usr/bin/env python
"""
t-SNE of the TEST set comparing the best Stage-1 model against the best Stage-2
model of a two-stage run.

The two-stage curriculum first trains a coarse "faceness" Stage 1
(`best_stage1.pth`) and then a residual "liveness" Stage 2 (`best.pth`). This
module loads both best-by-AUC checkpoints, runs the target/test set through
each, and draws a side-by-side t-SNE (live vs spoof) so the Stage-1 -> Stage-2
gain in class separation — the point of the two-stage design — is visible at a
glance. Each panel is titled with the model's target AUC/HTER.

Two per-image representations are available (`--feat`):
    proj  -> the CLIP-aligned projected CLS token, concatenated across the
             feature layers. The discriminative embedding the normality loss
             optimizes; live/spoof form distinct clusters. (default)
    zseq  -> the post-INN flow latent z_seq, pooled by `--pool`. The flow is
             trained live-only and Gaussianizes everything, so it reads as a
             1-D manifold rather than clusters; kept for reference.

It only READS the two checkpoints; no model is ever saved. train.py imports
`render_two_stage_figures` to drop a figure at the end of every run.

Usage:
    python tools/tsne_inn.py --exp_dir output-tg/INN_OCI_to_M_20260611_103751
    python tools/tsne_inn.py --exp_dir <dir> --feat zseq --pool cls
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve

from dataloader import FASDataset
from models.model import CNC_FAS
from train import make_stage_cfg
from utils.statistic import Find_Optimal_Cutoff, get_HTER_at_thr

# Label convention (dataloader): 0 = live/real, 1 = spoof/fake.
# live = blue, spoof = orange — the canonical colorblind-safe categorical pair.
CLASS_STYLE = {
    0: ("Live",  "#2a78d6"),
    1: ("Spoof", "#eb6834"),
}

# The two best-by-AUC checkpoints a two-stage run keeps, in curriculum order.
STAGE_PLAN = [
    (1, "best_stage1.pth", "Stage 1 — Coarse Faceness Anchoring"),
    (2, "best.pth",        "Stage 2 — Residual Liveness Prompting"),
]


def load_exp_config(exp_dir):
    """Loads the single `<src>_to_<tgt>.yaml` config saved inside a run dir."""
    ymls = sorted(glob.glob(os.path.join(exp_dir, "*.yaml")))
    if not ymls:
        raise FileNotFoundError(f"No config .yaml found in {exp_dir}")
    if len(ymls) > 1:
        print(f"[warn] multiple .yaml in {exp_dir}; using {os.path.basename(ymls[0])}")
    with open(ymls[0], "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model_cfg(cfg, stage, device):
    """
    Reconstructs the model-section config for a given `stage` of a two-stage run.

    `train.make_stage_cfg` injects the same curriculum params (stage /
    n_ctx1 / n_ctx2 / classnames) that were used at train time, so the built
    model matches the checkpoint's parameter shapes exactly.
    """
    stage_cfg = make_stage_cfg(cfg, stage=stage, total_epochs=cfg["train"]["epochs"])
    model_cfg = dict(stage_cfg["model"])
    model_cfg["device"] = device
    return model_cfg


def build_test_loader(cfg):
    """Target/test-domain loader — mirrors the val_loader built in train.main()."""
    test_set = FASDataset(
        root_dir=cfg["dataset"]["test_path"],
        protocol=cfg["dataset"]["target"],
    )
    return DataLoader(
        test_set,
        batch_size=cfg["train"].get("batch_size", 32),
        shuffle=False,
        num_workers=cfg["dataset"].get("num_workers", 4),
        pin_memory=True,
    )


def load_model(model_cfg, ckpt_path, device):
    """Builds a CNC_FAS at `model_cfg` and loads `ckpt_path` (read-only)."""
    model = CNC_FAS(model_cfg).float().to(device)
    state = torch.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"    [warn] {len(missing)} missing keys (e.g. {missing[:3]})")
    if unexpected:
        print(f"    [warn] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})")
    return model.eval()


@torch.no_grad()
def extract_features(model, loader, device, feats, pool="cls", alpha=0.001):
    """
    Runs the test set ONCE and returns (feats_dict, labels [M], scores [M]),
    where feats_dict maps each requested feature name to an [M, C] array.

    `feats` is any subset of {"proj", "zseq"} (see the module docstring).
    `pool` (zseq only) reduces z_seq [B, seq_len, C] to one vector per image:
        cls -> CLS token, patch -> mean patch token, all -> mean over sequence.
    `scores` is the same final anomaly score used in tools/evaluate.py, so the
    per-panel AUC/HTER matches the training-time metric.
    """
    feats = list(feats)
    buffers = {f: [] for f in feats}
    labels, scores = [], []

    for images, lbl in loader:
        images = images.to(device)
        out = model(images)
        B = images.shape[0]

        if "proj" in feats:
            # Per-layer trained projector on the frozen-CLIP sequence, L2-norm,
            # take CLS, concat over layers -> [B, embed_dim * L].
            parts = []
            for i, projector in enumerate(model.layer_projectors):
                seq = model.hooks[model.feat_layers[i]].permute(1, 0, 2)  # [B, N, width]
                p = torch.nn.functional.normalize(projector(seq), dim=-1)
                parts.append(p[:, 0])
            buffers["proj"].append(torch.cat(parts, dim=-1).float().cpu().numpy())

        if "zseq" in feats:
            z = out["z_seq"]                   # [B, seq_len, C]
            if pool == "cls":
                v = z[:, 0]
            elif pool == "patch":
                v = z[:, 1:].mean(dim=1)
            else:  # "all"
                v = z.mean(dim=1)
            buffers["zseq"].append(v.float().cpu().numpy())

        # Final score = spoof_score + alpha * mle_score  (see tools/evaluate.py).
        spoof_score = out["spoof_score"].squeeze()
        mle_score = -out["log_post"]
        if mle_score.dim() > 0 and mle_score.shape[0] != B:
            mle_score = mle_score.view(B, -1).mean(dim=1).squeeze()
        final_score = spoof_score + alpha * mle_score
        scores.append(np.atleast_1d(final_score.cpu().numpy()))
        labels.append(lbl.numpy())

    feats_dict = {f: np.concatenate(buffers[f]) for f in feats}
    return feats_dict, np.concatenate(labels), np.concatenate(scores)


def compute_metrics(labels, scores):
    """AUC + HTER at the ROC-optimal threshold (matches tools/evaluate.py)."""
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    opt_thr, _ = Find_Optimal_Cutoff(tpr, fpr, thr)
    hter, _, _ = get_HTER_at_thr(scores, labels, opt_thr)
    return auc, hter


def run_tsne(feats, perplexity, seed):
    """2-D t-SNE embedding, perplexity clamped to a valid range for n samples."""
    n = feats.shape[0]
    perp = float(max(5, min(perplexity, (n - 1) // 3)))
    tsne = TSNE(n_components=2, perplexity=perp, init="pca",
                learning_rate="auto", random_state=seed)
    return tsne.fit_transform(feats)


def scatter_panel(ax, emb, labels, title):
    """Draws one t-SNE panel, live vs spoof, into `ax`."""
    for cls_val, (name, color) in CLASS_STYLE.items():
        m = labels == cls_val
        if not m.any():
            continue
        ax.scatter(emb[m, 0], emb[m, 1], s=10, c=color, label=name,
                   alpha=0.6, linewidths=0.0)
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#c3c2b7")
    ax.legend(loc="best", frameon=False, fontsize=10, markerscale=1.4)


def collect_stage_data(cfg, loader, ckpts, device, feats, pool="cls"):
    """
    Loads each stage's best checkpoint ONCE and returns (stage_data, src, tgt).

    `ckpts` is [stage1_ckpt_path, stage2_ckpt_path]. `stage_data` is a list of
    dicts {title, feats, labels, auc, hter}, one per stage, so a figure can be
    drawn per feature without re-running the models.
    """
    stage_data = []
    for (stage, _fn, title), ckpt in zip(STAGE_PLAN, ckpts):
        print(f"[t-SNE] Stage {stage}: loading {ckpt}")
        model_cfg = build_model_cfg(cfg, stage=stage, device=device)
        model = load_model(model_cfg, ckpt, device)

        fdict, labels, scores = extract_features(model, loader, device, feats, pool)
        auc, hter = compute_metrics(labels, scores)
        n_live = int((labels == 0).sum())
        n_spoof = int((labels == 1).sum())
        print(f"    live={n_live} spoof={n_spoof}  AUC={auc*100:.2f}  HTER={hter*100:.2f}")

        stage_data.append(dict(title=title, feats=fdict, labels=labels,
                               auc=auc, hter=hter))
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    src = cfg["dataset"].get("source", "?")
    tgt = cfg["dataset"].get("target", "?")
    return stage_data, src, tgt


def draw_two_stage_figure(stage_data, src, tgt, feat, pool, out,
                          perplexity=30.0, seed=42):
    """Renders the side-by-side Stage-1 vs Stage-2 t-SNE for one feature."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, sd in zip(axes, stage_data):
        emb = run_tsne(sd["feats"][feat], perplexity, seed)
        title = f"{sd['title']}\nAUC {sd['auc']*100:.2f}   HTER {sd['hter']*100:.2f}"
        scatter_panel(ax, emb, sd["labels"], title)
    fig.suptitle(f"t-SNE of live vs spoof — two-stage curriculum ({src} → {tgt})",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def render_two_stage_figures(cfg, loader, stage1_ckpt, stage2_ckpt, device,
                             feats=("proj", "zseq"), pool="cls",
                             perplexity=30.0, seed=42, out_dir=None):
    """
    End-to-end entry point used by train.py: load both best checkpoints, extract
    every requested feature in a single pass per stage, and write one t-SNE
    figure per feature. No model is saved. Returns the list of figure paths.
    """
    feats = list(feats)
    stage_data, src, tgt = collect_stage_data(
        cfg, loader, [stage1_ckpt, stage2_ckpt], device, feats, pool)

    out_dir = out_dir or cfg.get("exp_save_path") or os.path.dirname(stage2_ckpt) or "."
    paths = []
    for feat in feats:
        tag = feat if feat == "proj" else f"zseq-{pool}"
        out = os.path.join(out_dir, f"tsne_two_stage_{tag}.png")
        draw_two_stage_figure(stage_data, src, tgt, feat, pool, out, perplexity, seed)
        paths.append(out)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp_dir", required=True,
                        help="Run dir with the config .yaml and best_stage1.pth / best.pth")
    parser.add_argument("--feat", default="proj", choices=["proj", "zseq"],
                        help="Per-image representation to embed (default: proj)")
    parser.add_argument("--pool", default="cls", choices=["cls", "patch", "all"],
                        help="For --feat zseq: how to reduce z_seq to one vector (default: cls)")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None,
                        help="Output image path (default: <exp_dir>/tsne_two_stage_<tag>.png)")
    args = parser.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    ckpts = []
    for _stage, fn, _t in STAGE_PLAN:
        p = os.path.join(exp_dir, fn)
        if not os.path.isfile(p):
            sys.exit(f"Missing checkpoint {p}. Expected best_stage1.pth and best.pth "
                     f"from a two-stage run.")
        ckpts.append(p)

    cfg = load_exp_config(exp_dir)
    if not cfg.get("two_stage", {}).get("enabled", False):
        print("[warn] config two_stage.enabled is not true; building stage models anyway.")
    loader = build_test_loader(cfg)

    stage_data, src, tgt = collect_stage_data(
        cfg, loader, ckpts, args.device, [args.feat], args.pool)

    tag = args.feat if args.feat == "proj" else f"zseq-{args.pool}"
    out = args.out or os.path.join(exp_dir, f"tsne_two_stage_{tag}.png")
    draw_two_stage_figure(stage_data, src, tgt, args.feat, args.pool, out,
                          args.perplexity, args.seed)
    print(f"Saved t-SNE figure -> {out}")


if __name__ == "__main__":
    main()
