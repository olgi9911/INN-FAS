import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from flow_net.denet import denoise_net


# =================================================================================
# 1. Helper Modules
# =================================================================================

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class ResidualAttentionBlock(nn.Module):
    """Standard ViT Block used for Decoder."""
    def __init__(self, d_model, n_head=8):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        attn_out, _ = self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x))
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x

class Decoder(nn.Module):
    """
    Simple Decoder composed of 3 Residual Attention Blocks.
    Reconstructs features in reverse order (Deep -> Shallow).
    """
    def __init__(self, dim, num_layers=3):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualAttentionBlock(dim) for _ in range(num_layers)
        ])

    def forward(self, x):
        # x: Bottleneck feature from MoE [B, N, Dim]
        reconstructions = []
        current_feat = x
        
        # Process sequentially: 
        # MoE -> Block3 -> Rec3 -> Block2 -> Rec2 -> Block1 -> Rec1
        for block in self.blocks:
            current_feat = block(current_feat)
            reconstructions.append(current_feat)
            
        # Reverse order: Deepest -> Shallowest
        return reconstructions[::-1]

class Projector(nn.Module):
    """
    Layer-specific projector.
    Applies LayerNorm -> Projection to map Visual features (768) to Text space (512).
    """
    def __init__(self, width, output_dim):
        super().__init__()
        scale = width ** -0.5
        self.ln = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x):
        # Applies to the entire sequence (CLS + Patches)
        x = self.ln(x)
        x = x @ self.proj
        return x

class MultiLayerFusion(nn.Module):
    """Concatenates and projects features."""
    def __init__(self, input_dim, output_dim, num_layers):
        super().__init__()
        self.proj = nn.Linear(input_dim * num_layers, output_dim)
        self.ln = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, features):
        # features: List of [B, Seq_Len, C]
        # Concatenate features from different layers
        x = torch.cat(features, dim=-1) # [B, Seq_Len, C*L]
        x = self.proj(x)
        x = self.ln(x)
        x = self.dropout(x)
        return x

class NormalityPromotion(nn.Module):
    def forward(self, visual_feat, text_live, text_spoof):
        # visual_feat: [B, N, C]
        alpha = torch.einsum('bnc,c->bn', visual_feat, text_live)
        beta = torch.einsum('bnc,c->bn', visual_feat, text_spoof)
        
        psi = 0.5 * (1 + torch.tanh(alpha - beta))
        
        norm = torch.norm(visual_feat, dim=-1, keepdim=True) + 1e-6
        lam = 1.0 / norm
        
        f_star = visual_feat + (lam * psi.unsqueeze(-1)) * visual_feat
        return f_star

class GatedMixtureOfExperts(nn.Module):
    def __init__(self, dim, num_experts=5, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [B, N, C]
        B, N, C = x.shape
        x_flat = x.view(-1, C)
        
        logits = self.router(x_flat)
        top_k_logits, indices = logits.topk(self.top_k, dim=1)
        weights = F.softmax(top_k_logits, dim=1)
        
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_indices = indices[:, k]
            expert_weights = weights[:, k].unsqueeze(1)
            for e_idx in range(self.num_experts):
                mask = (expert_indices == e_idx)
                if mask.any():
                    output[mask] += self.experts[e_idx](x_flat[mask]) * expert_weights[mask]
                    
        return output.view(B, N, C), logits

# =================================================================================
# 2. Prompt Learner
# =================================================================================

class PromptLearner(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.num_layers = len(cfg['feature_layers'])
        classnames = ["face", "spoof face"]
        n_ctx = cfg.get('n_ctx', 12)
        ctx_init = cfg.get('ctx_init', "")
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            ctx_vectors = ctx_vectors.unsqueeze(0).unsqueeze(0).expand(self.num_layers, len(classnames), -1, -1)
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(self.num_layers, len(classnames), n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        # print(f'CNC-FAS: Initializing layer-specific prompts (n_ctx={n_ctx})')
        self.ctx = nn.Parameter(ctx_vectors) 
        
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :]) 
        self.tokenized_prompts = tokenized_prompts

    def forward(self):
        prefix = self.token_prefix.unsqueeze(0).expand(self.num_layers, -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(self.num_layers, -1, -1, -1)
        return torch.cat([prefix, self.ctx, suffix], dim=2)


class TwoStagePromptLearner(nn.Module):
    """
    Coarse-to-fine prompt learner for the two-stage curriculum.

    Stage 1 — Coarse Faceness Anchoring:
        prompt = [V1...] <classname>            classnames = ["face", "spoof face"]
        Only V1 (`self.ctx1`) is learnable. V1 captures the shared, coarse
        "faceness" concept.

    Stage 2 — Residual Liveness Prompting:
        prompt = [V1*] [V2...] <classname>      classnames = ["live face", "spoof face"]
        V1 (`self.ctx1`) is loaded from Stage 1 and FROZEN; V2 (`self.ctx2`)
        is newly learnable and encodes the liveness residual. A separate
        faceness prompt [V1*] face is exposed (`forward_faceness`) so the
        trainer can regularize the liveness direction (t_live - t_spoof) to
        be orthogonal to the frozen faceness embedding.

    Context vectors are shared across the two classes (only the classname
    token differs) and are layer-specific (granularity-aware), matching the
    rest of the framework.
    """
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.num_layers = len(cfg['feature_layers'])
        self.stage = int(cfg.get('stage', 1))
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if self.stage == 1:
            self.classnames = cfg.get('stage1_classnames', ["face", "spoof face"])
        else:
            self.classnames = cfg.get('stage2_classnames', ["live face", "spoof face"])
        n_cls = len(self.classnames)

        # ---- V1: shared, layer-specific faceness context ----
        ctx_init = cfg.get('ctx_init', "")
        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx1 = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                emb = clip_model.token_embedding(prompt).type(dtype)
            ctx1_vectors = emb[0, 1:1 + n_ctx1, :]                       # [n_ctx1, dim]
            ctx1_vectors = ctx1_vectors.unsqueeze(0).expand(self.num_layers, -1, -1).clone()
        else:
            n_ctx1 = int(cfg.get('n_ctx1', cfg.get('n_ctx', 12)))
            ctx1_vectors = torch.empty(self.num_layers, n_ctx1, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx1_vectors, std=0.02)
        self.n_ctx1 = n_ctx1
        self.ctx1 = nn.Parameter(ctx1_vectors)                           # [L, n_ctx1, dim]

        # ---- V2: liveness-residual context (Stage 2 only) ----
        if self.stage == 2:
            n_ctx2 = int(cfg.get('n_ctx2', 8))
            ctx2_vectors = torch.empty(self.num_layers, n_ctx2, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx2_vectors, std=0.02)
            self.n_ctx2 = n_ctx2
            self.ctx2 = nn.Parameter(ctx2_vectors)                       # [L, n_ctx2, dim]
            self.n_ctx = n_ctx1 + n_ctx2
        else:
            self.n_ctx2 = 0
            self.n_ctx = n_ctx1

        # ---- token prefix/suffix for the contrast classnames ----
        prompt_prefix = " ".join(["X"] * self.n_ctx)
        prompts = [prompt_prefix + " " + name + "." for name in self.classnames]
        tokenized = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            emb = clip_model.token_embedding(tokenized).type(dtype)
        self.register_buffer("token_prefix", emb[:, :1, :])              # [n_cls, 1, dim] (SOS)
        self.register_buffer("token_suffix", emb[:, 1 + self.n_ctx:, :]) # [n_cls, *, dim]
        self.tokenized_prompts = tokenized

        # ---- faceness prompt [V1] face (Stage 2 only) for orthogonality ----
        if self.stage == 2:
            face_prefix_str = " ".join(["X"] * self.n_ctx1)
            face_prompt = face_prefix_str + " " + "face" + "."
            face_tok = clip.tokenize(face_prompt)                        # [1, 77]
            with torch.no_grad():
                f_emb = clip_model.token_embedding(face_tok).type(dtype)
            self.register_buffer("face_prefix", f_emb[:, :1, :])              # [1, 1, dim]
            self.register_buffer("face_suffix", f_emb[:, 1 + self.n_ctx1:, :])# [1, *, dim]
            self.face_tokenized = face_tok

    def _assemble(self, prefix, ctx, suffix):
        # prefix: [n_cls, 1, dim]; ctx: [L, n_cls, n_ctx, dim]; suffix: [n_cls, s, dim]
        L = self.num_layers
        prefix = prefix.unsqueeze(0).expand(L, -1, -1, -1)
        suffix = suffix.unsqueeze(0).expand(L, -1, -1, -1)
        return torch.cat([prefix, ctx, suffix], dim=2)                   # [L, n_cls, total, dim]

    def forward(self):
        n_cls = len(self.classnames)
        if self.stage == 2:
            ctx = torch.cat([self.ctx1, self.ctx2], dim=1)               # [L, n_ctx, dim]
        else:
            ctx = self.ctx1
        ctx = ctx.unsqueeze(1).expand(-1, n_cls, -1, -1)                 # [L, n_cls, n_ctx, dim]
        return self._assemble(self.token_prefix, ctx, self.token_suffix)

    def forward_faceness(self):
        """Faceness prompt [V1] face -> ([L, 1, total, dim], tokenized). Stage 2 only."""
        if self.stage != 2:
            return None, None
        ctx = self.ctx1.unsqueeze(1)                                     # [L, 1, n_ctx1, dim]
        prompts = self._assemble(self.face_prefix, ctx, self.face_suffix)
        return prompts, self.face_tokenized

# =================================================================================
# 3. Main Model
# =================================================================================

class CNC_FAS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # self.device = cfg.get('device', 'cpu')
        
        print(f"Loading CLIP: {cfg['backbone']}")
        clip_model, _ = clip.load(cfg['backbone'], device='cpu')
        self.clip_visual = clip_model.visual.float()
        self.dtype = clip_model.dtype
        
        self.vit_width = self.clip_visual.transformer.width 
        self.embed_dim = self.clip_visual.output_dim
        self.feat_layers = cfg['feature_layers']
        
        # 1. Prompt Learner & Text Encoder
        # `stage` in {1, 2} selects the two-stage coarse-to-fine prompt learner;
        # any other value (default 0) keeps the legacy single-stage learner.
        self.stage = int(cfg.get('stage', 0))
        if self.stage in (1, 2):
            self.prompt_learner = TwoStagePromptLearner(cfg, clip_model)
        else:
            self.prompt_learner = PromptLearner(cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)
        self.fnp = NormalityPromotion()
        
        # 2. Main Architecture (at ViT Width)
        self.fusion = MultiLayerFusion(self.vit_width, self.vit_width, len(self.feat_layers))
        # self.moe = GatedMixtureOfExperts(self.vit_width, num_experts=5, top_k=2)

        self.inn = denoise_net(self.vit_width, cfg.get('flow_blocks', 3))

        self.decoder = Decoder(self.vit_width, num_layers=len(self.feat_layers))
        
        # 3. Separate Projectors for EACH layer in `feature_layers`
        # Using the simplified CLIP projector (LN + Proj)
        self.layer_projectors = nn.ModuleList([
            Projector(self.vit_width, self.embed_dim)
            for _ in range(len(self.feat_layers))
        ])

        # Freeze CLIP parameters
        for p in self.clip_visual.parameters(): p.requires_grad = False
        for p in self.text_encoder.parameters(): p.requires_grad = False

        # Zero-shot CLIP head: precompute text embeddings for fixed
        # natural-language prompts. Used to produce a teacher signal
        # (clip_zs_score) that anchors the trained pipeline to CLIP's
        # pretrained text-image alignment via the distillation loss.
        live_prompts  = cfg.get('zs_live_prompts',
                                ["a photo of a real human face"])
        spoof_prompts = cfg.get('zs_spoof_prompts',
                                ["a photo of a printed face on paper"])
        with torch.no_grad():
            live_tok  = clip.tokenize(live_prompts)
            spoof_tok = clip.tokenize(spoof_prompts)
            live_emb  = F.normalize(clip_model.encode_text(live_tok).float(),  dim=-1)
            spoof_emb = F.normalize(clip_model.encode_text(spoof_tok).float(), dim=-1)
            live_emb  = F.normalize(live_emb.mean(0, keepdim=True),  dim=-1)
            spoof_emb = F.normalize(spoof_emb.mean(0, keepdim=True), dim=-1)
        self.register_buffer("zs_live_text",  live_emb)   # (1, 512)
        self.register_buffer("zs_spoof_text", spoof_emb)  # (1, 512)

        self.hooks = {}
        for idx in self.feat_layers:
            self.clip_visual.transformer.resblocks[idx].register_forward_hook(
                lambda m, i, o, idx=idx: self.hooks.update({idx: o})
            )

    def forward(self, image):
        self.hooks = {}
        with torch.no_grad():
            # Capture CLIP's final 512-dim image embedding (text-aligned)
            # while running the same forward pass that populates the hooks.
            clip_final = self.clip_visual(image).float()
            clip_final = F.normalize(clip_final, dim=-1)
            # Zero-shot spoof score: higher = more spoof-like. Detached by
            # construction (inside no_grad); used as a teacher in training.
            sim_live  = (clip_final @ self.zs_live_text.T).squeeze(-1)
            sim_spoof = (clip_final @ self.zs_spoof_text.T).squeeze(-1)
            clip_zs_score = sim_spoof - sim_live
        
        B = image.shape[0]
        # Collect sequences (CLS + Patches) from all hooked layers
        raw_sequences = [] 
        for idx in self.feat_layers:
            # hook output: [Seq_Len, B, Width] -> Permute to [B, Seq_Len, Width]
            seq = self.hooks[idx].permute(1, 0, 2)
            raw_sequences.append(seq)
            
        seq_len = raw_sequences[0].shape[1]
        grid_h = int((seq_len - 1)**0.5)

        # --- A. Text Features ---
        prompts = self.prompt_learner() 
        tokenized = self.prompt_learner.tokenized_prompts
        L = len(self.feat_layers)
        
        text_features = self.text_encoder(
            prompts.view(-1, prompts.shape[2], prompts.shape[3]),
            tokenized.repeat(L, 1)
        )
        text_features = F.normalize(text_features, dim=-1).view(L, 2, -1)

        # Stage-2 faceness embedding t_face = enc([V1*] face), used by the
        # liveness-residual orthogonality regularizer. Frozen V1 + frozen text
        # encoder => effectively constant; the trainer detaches it regardless.
        t_face = None
        if getattr(self.prompt_learner, "stage", 0) == 2:
            face_prompts, face_tok = self.prompt_learner.forward_faceness()
            face_feat = self.text_encoder(
                face_prompts.view(-1, face_prompts.shape[2], face_prompts.shape[3]),
                face_tok.repeat(L, 1)
            )
            t_face = F.normalize(face_feat, dim=-1).view(L, -1)   # [L, dim]

        # --- B. Fusion & Contraction Mapping ---
        # Fusing the ENTIRE sequence (CLS included)
        fused_seq = self.fusion(raw_sequences)
        # moe_seq, router_logits = self.moe(fused_seq)

        z_flat, log_prior, log_post = self.inn(fused_seq.view(-1, self.vit_width))
        # z_flat, log_prior_main, log_prior_mixture, log_post = self.inn(fused_seq.view(-1, self.vit_width))
        z_seq = z_flat.view(B, seq_len, self.vit_width)
        
        # --- C. Reconstruction ---
        # Decoder produces 3 layers of reconstructed [CLS + Patches]
        rec_sequences = self.decoder(z_seq)

        # --- D. Loss Components ---
        layer_maps = []
        layer_logits = []

        for i in range(L):
            # 1. Project the ENTIRE sequence using THIS layer's projector
            projector = self.layer_projectors[i]
            
            # Projects [B, N, 768] -> [B, N, 512]
            enc_feat_proj = projector(raw_sequences[i])
            rec_feat_proj = projector(rec_sequences[i])
            
            enc_feat = F.normalize(enc_feat_proj, dim=-1)
            rec_feat = F.normalize(rec_feat_proj, dim=-1)
            
            # 2. Split CLS (0) and Patches (1:)
            enc_cls = enc_feat[:, 0, :]
            enc_patches = enc_feat[:, 1:, :]
            
            rec_cls = rec_feat[:, 0, :]
            rec_patches = rec_feat[:, 1:, :]
            
            t_live = text_features[i, 0]
            t_spoof = text_features[i, 1]
            
            # 3. Normality Logits (For THIS layer's CLS token)
            logits_enc = torch.stack([
                torch.matmul(enc_cls, t_live),
                torch.matmul(enc_cls, t_spoof)
            ], dim=1) / 0.07
            
            logits_dec = torch.stack([
                torch.matmul(rec_cls, t_live),
                torch.matmul(rec_cls, t_spoof)
            ], dim=1) / 0.07
            
            layer_logits.append({"enc": logits_enc, "dec": logits_dec})
            
            # 4. Anomaly Map (FNP on Patches)
            target_star = self.fnp(enc_patches, t_live, t_spoof)
            pred_star = self.fnp(rec_patches, t_live, t_spoof)
            
            sim = F.cosine_similarity(target_star, pred_star, dim=-1)
            sim_map = sim.view(B, grid_h, grid_h)
            layer_maps.append(1.0 - sim_map)

        # Aggregation
        stacked_maps = torch.stack(layer_maps, dim=1)
        # Define spoof score as the max pixel score of the stacked maps summed over layers
        spoof_score = stacked_maps.view(B, L, -1).mean(dim=-1).max(dim=-1).values
        # avg_map = stacked_maps.mean(dim=1)
        # spoof_score = avg_map.view(B, -1).max(dim=-1).values

        final_map = F.interpolate(
            stacked_maps.mean(dim=1).unsqueeze(1), 
            size=image.shape[-2:], 
            mode='bilinear', align_corners=False
        )
        # spoof_score = final_map.view(B, -1).mean(dim=1)
        
        return {
            "layer_logits": layer_logits,
            "anomaly_maps": stacked_maps,
            "spoof_score": spoof_score,
            # "router_logits": router_logits,
            "log_prior": log_prior,
            # "log_prior_main": log_prior_main,
            # "log_prior_mixture": log_prior_mixture,
            "log_post": log_post,
            "final_map": final_map,
            # INN latent (post-contraction) sequence — used for the rotation
            # pull-together constraint when training with rotated samples.
            "z_seq": z_seq,
            # Zero-shot CLIP score — teacher signal for distillation loss.
            "clip_zs_score": clip_zs_score,
            # Per-layer text embeddings [L, 2, dim] (live, spoof) and the
            # Stage-2 faceness embedding t_face [L, dim] (None outside Stage 2),
            # consumed by the liveness-residual orthogonality loss.
            "text_features": text_features,
            "t_face": t_face,
        }