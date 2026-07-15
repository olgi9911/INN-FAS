import copy
import math
import os
import yaml
import sys
import time
from utils.logger import Logger
# Import your config loader
from utils.config import load_config
# Import your trainer
from trainers.cnc import CNCTrainer
from dataloader import FASDataset
from torch.utils.data import DataLoader

def fmt_loss(v, width=5, decimals=3):
    for d in range(decimals, -1, -1):
        s = f"{v:.{d}f}"
        if len(s) <= width:
            return s.rjust(width)
    return f"{v:.0e}".rjust(width)

def get_time_str(start_time):
    """Formats elapsed time as 'X min Y sec'"""
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    return f"{minutes} min {seconds} sec"

def print_header(title="CNC-FAS Model Training"):
    """Prints the table header"""
    print("-" * 132)
    print(f"{' ' * 43}** Starting {title}! **")
    print("-" * 132)
    # Valid: APCER, BPCER, HTER, AUC
    # Train: LR, Distill, Const, MLE, ZS, Pull, Patch, Total
    h_epoch = "| epoch |"
    h_valid = f" { 'VALID':^26} |"
    h_train = f" { 'Train':^58} |"
    h_best  = f" {'Current Best':^14} |"
    h_time  = f" {'time':^13} |"
    print(h_epoch + h_valid + h_train + h_best + h_time)

    sub_valid = "APCER  BPCER   HTER    AUC"
    sub_train = "   lr     L_dis  L_con  L_mle  L_zs  L_pull L_pat  L_tot"
    sub_best  = " HTER     AUC "
    print(f"|       | {sub_valid} | {sub_train} | {sub_best} |               |")
    print("-" * 132)


def build_train_loader(cfg, use_rotation_aug):
    """Builds the source-domain training dataset/loader for a given augmentation regime."""
    train_set = FASDataset(
        root_dir=cfg['dataset']['root_path'],
        protocol=cfg['dataset']['source'],
        live_only=True,
        use_rotation_aug=use_rotation_aug,
        rotation_root=cfg['dataset'].get('rotation_root', None),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg['train']['batch_size'],
        shuffle=True,
        num_workers=cfg['dataset']['num_workers'],
        pin_memory=True,
    )
    return train_set, train_loader


def run_stage(cfg, val_loader, exp_save_path, *, stage, total_epochs,
              use_rotation_aug, photo_ceiling, photo_warmup,
              best_filename, stage1_ckpt=None, title="CNC-FAS Model Training"):
    """
    Runs one training stage to completion. Saves the single best-by-AUC
    checkpoint (overwriting) to `exp_save_path/best_filename` and returns its
    path. When `stage1_ckpt` is given (Stage 2), the Stage-1 [V1] tokens are
    loaded and frozen via the trainer hand-off before training.
    """
    train_set, train_loader = build_train_loader(cfg, use_rotation_aug)

    trainer = CNCTrainer(cfg)
    if stage1_ckpt is not None:
        trainer.load_stage1_checkpoint(stage1_ckpt)
        print(f"[Stage {stage}] Loaded & froze Stage-1 [V1] from {stage1_ckpt}")

    if photo_ceiling > 0:
        print(f"[Stage {stage}] Photometric aug: ceiling={photo_ceiling:.2f}, "
              f"warmup={photo_warmup} epochs, cosine ramp")
    aug_desc = "rotation+photometric" if use_rotation_aug else "OFF"
    print(f"[Stage {stage}] Augmentation: {aug_desc} | epochs: {total_epochs}")

    best_hter = float('inf')
    best_auc = -1.0
    best_path = os.path.join(exp_save_path, best_filename)
    start_time = time.time()

    print_header(title=title)

    for epoch in range(1, total_epochs + 1):
        if photo_ceiling > 0 and epoch > photo_warmup:
            progress = (epoch - photo_warmup) / max(total_epochs - photo_warmup, 1)
            train_set.photo_intensity = photo_ceiling * 0.5 * (1 - math.cos(math.pi * progress))
        else:
            train_set.photo_intensity = 0.0

        loss_dict = trainer.train_epoch(train_loader, epoch)

        if epoch % cfg['train']['eval_every'] == 0 or epoch == total_epochs:
            metrics = trainer.evaluate(val_loader)

            # Save the single best-by-AUC model for this stage (overwrite).
            if metrics['AUC'] > best_auc:
                best_auc = metrics['AUC']
                best_hter = metrics['HTER']
                trainer.save_model(best_path)

            current_lr = trainer.optimizer.param_groups[0]['lr']
            valid_str = f"{metrics['APCER']*100:5.2f}  {metrics['BPCER']*100:5.2f}  {metrics['HTER']*100:5.2f}  {metrics['AUC']*100:5.2f}"

            l_cons = loss_dict['cls_enc'] + 0.1 * loss_dict['cls_dec']
            fl = fmt_loss
            train_str = (
                f"{current_lr:.6f}  {fl(loss_dict['distill'])}  {fl(l_cons)}  "
                f"{fl(loss_dict['mle'])}  {fl(loss_dict.get('zs', 0.0))}  "
                f"{fl(loss_dict.get('pull', 0.0))}  {fl(loss_dict.get('patch', 0.0))}  "
                f"{fl(loss_dict['loss'])}"
            )

            best_str = f"{best_hter*100:5.2f}    {best_auc*100:5.2f}"
            time_str = get_time_str(start_time)

            print(f"|  {epoch:2d}   | {valid_str} | {train_str} | {best_str} | {time_str:^13} |")

    print(f"[Stage {stage}] Best AUC={best_auc*100:.2f} (HTER={best_hter*100:.2f}) "
          f"saved to {best_path}")
    return best_path


def make_stage_cfg(cfg, stage, total_epochs):
    """Builds a per-stage config: injects the two-stage model params and epoch count."""
    ts = cfg.get('two_stage', {})
    stage_cfg = copy.deepcopy(cfg)
    stage_cfg['train']['epochs'] = total_epochs

    # Two-stage prompt-learner params live in the model section.
    m = stage_cfg.setdefault('model', {})
    m['stage'] = stage
    m['n_ctx1'] = ts.get('n_ctx1', m.get('n_ctx', 12))
    m['n_ctx2'] = ts.get('n_ctx2', 8)
    if 'stage1_classnames' in ts:
        m['stage1_classnames'] = ts['stage1_classnames']
    if 'stage2_classnames' in ts:
        m['stage2_classnames'] = ts['stage2_classnames']

    # Patch-level liveness consistency only applies to Stage 2.
    stage_cfg['lambda_patch'] = ts.get('lambda_patch', 0.5) if stage == 2 else 0.0
    return stage_cfg


def finalize_two_stage(cfg, val_loader, exp_save_path, stage1_ckpt, stage2_ckpt):
    """
    End-of-run hook for a two-stage curriculum:

      1. Renders the Stage-1 vs Stage-2 t-SNE (one figure per `tsne.feats`) from
         the two best-by-AUC checkpoints, showing the two-stage separation gain.
      2. Unless `--save_ckpt` was passed, deletes best_stage1.pth and best.pth
         to save disk — but only after a figure was produced, so a render error
         never destroys the checkpoints (re-run tools/tsne_inn.py by hand then).

    The `tsne` config section is optional:
        tsne:
          enabled: true            # default true
          feats: [proj, zseq]      # which representations to plot
          pool: cls                # z_seq pooling for the zseq figure
    """
    tsne_cfg = cfg.get('tsne', {})
    device = cfg.get('train', {}).get('device', 'cuda')
    rendered = []
    if tsne_cfg.get('enabled', True):
        feats = tsne_cfg.get('feats', ['proj', 'zseq'])
        pool = tsne_cfg.get('pool', 'cls')
        try:
            from tools.tsne_inn import render_two_stage_figures
            rendered = render_two_stage_figures(
                cfg, val_loader, stage1_ckpt, stage2_ckpt, device,
                feats=feats, pool=pool, out_dir=exp_save_path,
            )
            for p in rendered:
                print(f"[t-SNE] saved {p}")
        except Exception as e:
            print(f"[t-SNE] visualization failed ({type(e).__name__}: {e}); "
                  f"keeping checkpoints so it can be re-run.")

    # Disk cleanup. save_ckpt is a store_true CLI flag (default False), so the
    # default is to NOT keep the ~600MB checkpoints once the figure exists.
    if cfg.get('train', {}).get('save_ckpt', False):
        return
    if not rendered:
        print("[cleanup] no t-SNE figure produced; keeping checkpoints.")
        return
    for p in (stage1_ckpt, stage2_ckpt):
        try:
            if p and os.path.exists(p):
                os.remove(p)
                print(f"[cleanup] removed checkpoint {p}")
        except OSError as e:
            print(f"[cleanup] could not remove {p}: {e}")


def main():
    # 1. Load Config (Merging args + yaml + generating exp name)
    cfg = load_config()

    # 2. Setup Directories: output_dir / experiment_name /
    root_output_dir = cfg['train']['output_dir']
    exp_name = cfg['name']
    exp_save_path = os.path.join(root_output_dir, exp_name)
    os.makedirs(exp_save_path, exist_ok=True)
    cfg['exp_save_path'] = exp_save_path

    # 3. Save Current Config
    cfg_filename = f"{cfg['dataset']['source']}_to_{cfg['dataset']['target']}.yaml"
    cfg_save_path = os.path.join(exp_save_path, cfg_filename)
    with open(cfg_save_path, 'w', encoding='utf-8') as file:
        yaml.dump(cfg, file, allow_unicode=True, default_flow_style=False)
    print(f"Config saved to: {cfg_save_path}")

    # 4. Logging
    log_filename = f"{cfg['dataset']['source']}_to_{cfg['dataset']['target']}_log.txt"
    log_save_path = os.path.join(exp_save_path, log_filename)
    sys.stdout = Logger()
    sys.stdout.open(log_save_path)
    print(f"Logging to: {log_save_path}")
    print("-" * 30)

    # 5. Validation data (shared across stages)
    print(f"Loading Target: {cfg['dataset']['target']}")
    val_set = FASDataset(
        root_dir=cfg['dataset']['test_path'],
        protocol=cfg['dataset']['target'],
        unseen=cfg['dataset'].get('unseen', None)
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg['train']['batch_size'],
        shuffle=False,
        num_workers=cfg['dataset']['num_workers'],
        pin_memory=True,
    )

    print(f"Loading Source: {cfg['dataset']['source']}")

    ts = cfg.get('two_stage', {})
    photo_cfg = cfg.get('photometric_aug', {})

    if ts.get('enabled', False):
        # ============================================================
        # Two-stage coarse-to-fine curriculum (Stage 1 -> Stage 2)
        # ============================================================
        stage1_epochs = int(ts.get('stage1_epochs', 15))
        stage2_epochs = int(ts.get('stage2_epochs', cfg['train']['epochs']))

        # ---- Stage 1: Coarse Faceness Anchoring (augmentation OFF) ----
        cfg1 = make_stage_cfg(cfg, stage=1, total_epochs=stage1_epochs)
        stage1_ckpt = run_stage(
            cfg1, val_loader, exp_save_path,
            stage=1, total_epochs=stage1_epochs,
            use_rotation_aug=False, photo_ceiling=0.0, photo_warmup=0,
            best_filename="best_stage1.pth",
            title="Stage 1 — Coarse Faceness Anchoring",
        )

        # ---- Stage 2: Residual Liveness Prompting (full dual augmentation) ----
        cfg2 = make_stage_cfg(cfg, stage=2, total_epochs=stage2_epochs)
        stage2_ckpt = run_stage(
            cfg2, val_loader, exp_save_path,
            stage=2, total_epochs=stage2_epochs,
            use_rotation_aug=cfg['dataset'].get('use_rotation_aug', True),
            photo_ceiling=photo_cfg.get('ceiling', 0.0),
            photo_warmup=photo_cfg.get('warmup_epochs', 0),
            best_filename="best.pth",
            stage1_ckpt=stage1_ckpt,
            title="Stage 2 — Residual Liveness Prompting",
        )

        # ---- Post-run: draw the Stage-1 vs Stage-2 t-SNE, then (by default)
        # drop the two large checkpoints so runs don't accumulate on disk. ----
        finalize_two_stage(cfg, val_loader, exp_save_path, stage1_ckpt, stage2_ckpt)
    else:
        # ============================================================
        # Legacy single-stage training (best-by-AUC checkpoint)
        # ============================================================
        run_stage(
            cfg, val_loader, exp_save_path,
            stage=int(cfg.get('model', {}).get('stage', 0)),
            total_epochs=cfg['train']['epochs'],
            use_rotation_aug=cfg['dataset'].get('use_rotation_aug', False),
            photo_ceiling=photo_cfg.get('ceiling', 0.0),
            photo_warmup=photo_cfg.get('warmup_epochs', 0),
            best_filename="best.pth",
        )


if __name__ == "__main__":
    main()
