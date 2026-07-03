import math
import torch
import torch.nn as nn
from torch.nn import functional as F
import tqdm
import os

from models.model import CNC_FAS
from tools.evaluate import evaluate

class CNCTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        # Handle nested config structure: Use 'train' section for device/lr, or fallback to root
        self.train_cfg = cfg.get('train', cfg) 
        self.device = self.train_cfg.get('device', 'cuda')
        
        self.build_model()
        
    def build_model(self):
        print(f"Building CNC-FAS Model...")

        model_cfg = self.cfg.get('model', {}).copy()
        model_cfg['device'] = self.device

        self.model = CNC_FAS(model_cfg)

        prec = self.train_cfg.get('precision', 'fp32')
        if prec == 'fp32' or prec == 'amp':
            self.model.float()
        elif prec == 'fp16':
            self.model.half()

        self.model.to(self.device)

        # Two-stage curriculum: in Stage 2 the Stage-1 faceness tokens [V1]
        # (prompt_learner.ctx1) are frozen before the optimizer is built so
        # they are excluded from the parameter groups. The CLIP encoder is
        # frozen in the model regardless. Stage 0 == legacy single-stage.
        self.stage = int(model_cfg.get('stage', 0))
        if self.stage == 2 and hasattr(self.model.prompt_learner, 'ctx1'):
            self.model.prompt_learner.ctx1.requires_grad_(False)
            print("Stage 2: froze Stage-1 [V1] tokens (prompt_learner.ctx1)")

        # 4. Optimizer Setup
        # We optimize: Prompts, Fusion, INN, Decoder, AND Layer Projectors.
        # Frozen parameters (e.g. Stage-1 [V1] in Stage 2) are filtered out.
        params = list(self.model.prompt_learner.parameters()) + \
                 list(self.model.fusion.parameters()) + \
                 list(self.model.inn.parameters()) + \
                 list(self.model.decoder.parameters()) + \
                 list(self.model.layer_projectors.parameters())
        params = [p for p in params if p.requires_grad]

        lr = self.train_cfg.get('lr', 0.002)
        print(f"Optimizer LR: {lr}")

        opt_cfg = self.cfg.get('optimizer', {})
        opt_type = opt_cfg.get('type', 'sgd').lower()
        weight_decay = float(opt_cfg.get('weight_decay', 5e-4))
        print(f"Initializing Optimizer: {opt_type.upper()} | LR: {lr} | WD: {weight_decay}")

        # 3. Initialize based on type
        if opt_type == 'adam':
            self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        elif opt_type == 'adamw':
            self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        elif opt_type == 'sgd':
            self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=self.train_cfg.get('epochs', 20)
        )
        
        self.scaler = torch.amp.GradScaler('cuda') if prec == 'amp' else None

        # Load URD MLE Weighting
        self.lambda_mle = self.cfg.get('lambda_mle', 0.01)

        # If we want to use the mixture log_prob in the loss
        self.lambda_mixture = self.cfg.get('lambda_mixture', 0.1)

        # Weight for the rotation pull-together constraint (live ↔ rotated).
        # Computed in the post-INN latent space to push the model toward
        # capturing low-level structure shared across rotations.
        self.lambda_pull = self.cfg.get('lambda_pull', 0.1)

        # Zero-shot CLIP distillation weight. The trained spoof_score is
        # constrained to rank training samples the same way as CLIP's
        # zero-shot text-image cosine gap does — anchors the pipeline to
        # CLIP's pretrained alignment rather than drifting into a
        # CIM-specific manifold. 0.0 disables.
        self.lambda_zs_distill = self.cfg.get('lambda_zs_distill', 0.0)

        # Patch-level liveness consistency weight (Stage 2). Pulls every patch
        # latent z^p toward the sample's mean patch latent z_bar by minimizing
        # (1 - cos(z^p, z_bar)) averaged over patches, encouraging a spatially
        # consistent liveness representation. Applied only in Stage 2.
        self.lambda_patch = self.cfg.get('lambda_patch', 0.0)

    def load_stage1_checkpoint(self, path):
        """
        Stage-1 -> Stage-2 hand-off. Loads the shared modules (fusion, INN,
        decoder, layer projectors) from the Stage-1 best checkpoint as a warm
        start, copies the learned [V1] faceness tokens into the Stage-2 prompt
        learner, and keeps [V1] frozen. The prompt buffers differ between
        stages (different classnames / ctx length), so they are skipped.
        """
        sd = torch.load(path, map_location=self.device, weights_only=True)
        # Load everything except the prompt learner (shapes/buffers differ).
        shared = {k: v for k, v in sd.items() if not k.startswith('prompt_learner.')}
        missing, unexpected = self.model.load_state_dict(shared, strict=False)
        # Copy the frozen Stage-1 [V1] tokens.
        if 'prompt_learner.ctx1' in sd:
            self.model.prompt_learner.ctx1.data.copy_(
                sd['prompt_learner.ctx1'].to(self.device)
            )
        else:
            print(f"Warning: 'prompt_learner.ctx1' not found in {path}; [V1] left at init.")
        self.model.prompt_learner.ctx1.requires_grad_(False)

    def compute_loss(self, output, label, num_pairs=0):
        """
        CNC Loss Logic.

        When `num_pairs > 0`, the batch is assumed to be of the form
            [live_0, ..., live_{num_pairs-1}, rot_0, ..., rot_{num_pairs-1}]
        (i.e. live samples followed by their rotated counterparts, concatenated
        along the batch axis). The post-INN latent `z_seq` is split into the
        two halves and an MSE pull-together loss is added between them.
        """
        layer_logits = output["layer_logits"] # List of {enc, dec}
        maps = output["anomaly_maps"]         # [B, L, H, W]
        # router_logits = output["router_logits"]
        log_prior = output["log_prior"]
        # log_prior_main = output["log_prior_main"]
        # log_prior_mixture = output["log_prior_mixture"]
        log_post = output["log_post"]
        
        # ======================================================================
        # 1. Distillation Loss (Reconstruction)
        # ======================================================================
        loss_distill = maps.mean()
        
        # ======================================================================
        # 2. Normality Constraint (Classification)
        # ======================================================================
        # Pushes features towards the "Live" text embedding and away from "Spoof"
        loss_cls_enc = torch.tensor(0.0, device=maps.device)
        loss_cls_dec = torch.tensor(0.0, device=maps.device)
        
        for item in layer_logits:
            loss_cls_enc += F.cross_entropy(item["enc"], label)
            loss_cls_dec += F.cross_entropy(item["dec"], label)
        
        loss_constraint = loss_cls_enc # + 0.1 * loss_cls_dec
        
        # ======================================================================
        # 3. URD Density Estimation Loss (MLE)
        # ======================================================================
        # router_probs = F.softmax(router_logits, dim=1)
        # importance = router_probs.sum(dim=0)
        # std_imp = torch.std(importance)
        # mean_imp = importance.mean() + 1e-6
        # loss_moe = (std_imp / mean_imp) ** 2

        # loss_mle = -torch.mean(log_prior) - torch.mean(log_post)
        # log_det_J_forward = log_post - log_prior_main  # URD inverse J → HGAD forward J conversion

        constant = (self.model.vit_width / 2) * math.log(2 * math.pi)
        # loss_main = -torch.mean(log_post) + constant #/ self.model.vit_width
        # loss_main = -torch.mean(log_post)
        # loss_mixture   = -torch.mean(log_prior_mixture + log_det_J_forward.detach()) #/ self.model.vit_width
        # loss_mle  = loss_main + self.lambda_mixture * loss_mixture
        loss_mle = -torch.mean(log_post) + constant
                
        loss_mle /= self.model.vit_width
        
        # ======================================================================
        # 3b. Zero-shot CLIP Distillation
        # ======================================================================
        # Live-only training has only one true label, so absolute-value
        # distillation isn't meaningful. Instead, standardize both signals
        # within the batch and MSE on the result — this maximizes the
        # rank/correlation between trained spoof_score and the zero-shot
        # clip_zs_score teacher, regardless of their different scales.
        if self.lambda_zs_distill > 0 and "clip_zs_score" in output:
            spoof_score   = output["spoof_score"]
            clip_zs_score = output["clip_zs_score"].detach()
            if spoof_score.numel() > 1:
                s_std = (spoof_score - spoof_score.mean()) / (spoof_score.std() + 1e-6)
                t_std = (clip_zs_score - clip_zs_score.mean()) / (clip_zs_score.std() + 1e-6)
                loss_zs = F.mse_loss(s_std, t_std)
            else:
                loss_zs = torch.tensor(0.0, device=maps.device)
        else:
            loss_zs = torch.tensor(0.0, device=maps.device)

        # ======================================================================
        # 4. Rotation Pull-Together Constraint (post-INN)
        # ======================================================================
        # Pulls the INN latent of an original live sample toward the INN latent
        # of its rotated counterpart, encouraging the contraction mapping to
        # capture low-level structure that is invariant to large rotations.
        if num_pairs > 0 and "z_seq" in output:
            z_seq = output["z_seq"]                  # [2*P, N, C]
            z_orig = z_seq[:num_pairs]               # [P, N, C]
            z_rot = z_seq[num_pairs:2 * num_pairs]   # [P, N, C]
            loss_pull = F.mse_loss(z_orig, z_rot)
        else:
            loss_pull = torch.tensor(0.0, device=maps.device)

        # ======================================================================
        # 5. Patch-Level Liveness Consistency (Stage 2)
        # ======================================================================
        # L_patch = (1/N) * sum_p (1 - cos(z^p, z_bar)), where z^p is the p-th
        # patch latent and z_bar is the per-sample mean patch latent. Pulls the
        # patch latents toward their common centroid so liveness is encoded
        # consistently across the spatial grid. Stage 2 only.
        if self.stage == 2 and self.lambda_patch > 0 and "z_seq" in output:
            z_patch = output["z_seq"][:, 1:, :]                   # [B, N, C] (drop CLS)
            z_bar = z_patch.mean(dim=1, keepdim=True)             # [B, 1, C]
            cos_p = F.cosine_similarity(z_patch, z_bar, dim=-1)   # [B, N]
            loss_patch = (1.0 - cos_p).mean()
        else:
            loss_patch = torch.tensor(0.0, device=maps.device)

        # ======================================================================
        # Total Loss
        # ======================================================================
        total_loss = (
            loss_distill
            + loss_constraint
            + self.lambda_mle * loss_mle
            + self.lambda_pull * loss_pull
            + self.lambda_zs_distill * loss_zs
            + self.lambda_patch * loss_patch
        )

        return total_loss, {
            "loss": total_loss.item(),
            "distill": loss_distill.item(),
            "cls_enc": loss_cls_enc.item(),
            "cls_dec": loss_cls_dec.item(),
            # "moe": loss_moe.item()
            "mle": loss_mle.item(),
            "pull": loss_pull.item(),
            "zs": loss_zs.item(),
            "patch": loss_patch.item(),
        }

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        
        meters = {
            "loss": 0.0,
            "distill": 0.0,
            "cls_enc": 0.0,
            "cls_dec": 0.0,
            # "moe": 0.0
            "mle": 0.0,
            "pull": 0.0,
            "zs": 0.0,
            "patch": 0.0,
        }
        # pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

        for batch in train_loader:
            # Two batch formats are supported:
            #   - (imgs, labels): legacy single-image-per-item.
            #   - (imgs, rot_imgs, labels): rotation-augmented mode; the live
            #     and rotated images are stacked on the batch axis so all
            #     existing losses apply identically to both halves (1:1 ratio).
            if len(batch) == 3:
                imgs, rot_imgs, labels = batch
                imgs = imgs.to(self.device, non_blocking=True)
                rot_imgs = rot_imgs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                num_pairs = imgs.shape[0]
                imgs = torch.cat([imgs, rot_imgs], dim=0)
                labels = torch.cat([labels, labels], dim=0)
            else:
                imgs, labels = batch
                imgs = imgs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                num_pairs = 0

            with torch.amp.autocast("cuda", enabled=self.scaler is not None):
                output = self.model(imgs)
                loss, loss_dict = self.compute_loss(output, labels, num_pairs=num_pairs)
                
            self.optimizer.zero_grad()
                
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
                
            for k, v in loss_dict.items():
                meters[k] += v
            
        self.scheduler.step()
        
        # Calculate averages
        num_batches = len(train_loader)
        for k in meters:
            meters[k] /= num_batches
            
        return meters # Return dictionary instead of scalar
    
    def evaluate(self, val_loader):
        return evaluate(val_loader, self.model, self.device)

    def save_model(self, path):
        # Ensure directory exists before saving
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
            
        torch.save(self.model.state_dict(), path)