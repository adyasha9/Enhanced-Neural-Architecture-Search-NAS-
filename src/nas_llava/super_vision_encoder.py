
import torch
import torch.nn as nn
import torch.nn.functional as F
from .search_space import MixedOp, SuperPatchEmbed, CandidateLayer, Identity, MixedPooling

class SuperVisionEncoder(nn.Module):
    def __init__(self, 
                 img_size=224, 
                 patch_sizes=[8, 14, 16], 
                 in_chans=3, 
                 max_embed_dim=512, 
                 embed_dims=[256, 384, 512],
                 depth_candidates=[4, 6, 8, 10], 
                 num_heads_candidates=[4, 6, 8, 12],
                 mlp_ratio_candidates=[2, 3, 4],
                 output_dim=1024):
        super().__init__()
        
        self.max_embed_dim = max_embed_dim
        self.output_dim = output_dim
        self.embed_dims = embed_dims
        self.patch_sizes = patch_sizes
        
        # --- Architecture Parameters (Alphas) ---
        # 1. Patch Size Alpha
        self.alpha_patch = nn.Parameter(1e-3 * torch.randn(len(patch_sizes)))
        
        # 2. Embed Dim Alpha (Global)
        self.alpha_embed = nn.Parameter(1e-3 * torch.randn(len(embed_dims)))
        
        # 3. Layer Ops Alphas
        # Cartesian product of Heads x MLP_Ratio + Identity
        self.layer_ops_configs = []
        for h in num_heads_candidates:
            for m in mlp_ratio_candidates:
                self.layer_ops_configs.append({'num_heads': h, 'mlp_ratio': m})
        
        # We have max(depth_candidates) layers total (10)
        self.max_layers = max(depth_candidates)
        # Each layer has choices: len(configs) + 1 (Identity)
        self.num_layer_ops = len(self.layer_ops_configs) + 1
        self.alpha_layers = nn.Parameter(1e-3 * torch.randn(self.max_layers, self.num_layer_ops))
        
        # 4. Pooling Alpha
        # "none", "linear", "attention"
        self.alpha_pooling = nn.Parameter(1e-3 * torch.randn(3))
        
        # --- Layers (Weights Theta) ---
        self.patch_embed = SuperPatchEmbed(img_size, patch_sizes, max_embed_dim)
        
        # Positional Embedding (Max resolution)
        min_patch = min(patch_sizes)
        num_patches = (img_size // min_patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, max_embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, max_embed_dim))
        
        self.blocks = nn.ModuleList()
        for i in range(self.max_layers):
            ops = []
            # Add functional candidates
            for cfg in self.layer_ops_configs:
                ops.append(CandidateLayer(max_embed_dim, cfg['num_heads'], cfg['mlp_ratio']))
            # Add Identity (for depth search)
            ops.append(Identity())
            
            self.blocks.append(MixedOp(ops))
            
        self.norm = nn.LayerNorm(max_embed_dim)
        
        # Pooling Layer
        self.pooling = MixedPooling(max_embed_dim)
        
        # Final Projection (mostly for Linear pooling or dimension matching)
        if max_embed_dim != output_dim:
            self.final_proj = nn.Linear(max_embed_dim, output_dim)
        else:
            self.final_proj = nn.Identity()

    def get_alphas(self):
        """Return all architecture parameters."""
        return {
            'patch': self.alpha_patch,
            'embed': self.alpha_embed,
            'layers': self.alpha_layers,
            'pooling': self.alpha_pooling
        }
    
    def get_weight_params(self):
        """Return all model weights (theta), excluding alphas."""
        for n, p in self.named_parameters():
             if "alpha" not in n:
                 yield p
                 
    def arch_parameters(self):
        """Compatible list return for optimizer."""
        return [self.alpha_patch, self.alpha_embed, self.alpha_layers, self.alpha_pooling]

    def forward_features(self, x):
        """
        Main forward pass returning visual tokens.
        """
        # 1. Alphas -> Weights
        # Use Gumbel Softmax with hard=True for efficient local search (GDAS)
        # This forces selection of 1 path per forward pass, saving massive memory/compute.
        tau = 1.0
        weights_patch = F.gumbel_softmax(self.alpha_patch, tau=tau, hard=True, dim=-1)
        weights_embed = F.gumbel_softmax(self.alpha_embed, tau=tau, hard=True, dim=-1)
        weights_layers = F.gumbel_softmax(self.alpha_layers, tau=tau, hard=True, dim=-1) # (L, Ops)
        
        # 2. Patch Embed
        x = self.patch_embed(x, weights_patch)
        
        # 3. Add Pos Embed
        B, N, C = x.shape
        # Add pos embed (truncated to N)
        # Note: SuperPatchEmbed ensures N corresponds to min_patch grid if interpolated?
        # Actually SuperPatchEmbed interpolates TO target_size (min_patch grid).
        # So N is constant max tokens.
        x = x + self.pos_embed[:, :N]
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 4. Apply Channel Masking (Embed Dim Search)
        mask = torch.zeros(self.max_embed_dim, device=x.device)
        for w, d in zip(weights_embed, self.embed_dims):
            mask[:d] += w
        
        # Apply mask to input
        x = x * mask.view(1, 1, -1)
        
        # 5. Blocks
        for i, block in enumerate(self.blocks):
            layer_weights = weights_layers[i]
            x = block(x, layer_weights)
            # Re-apply mask to clean up any "leakage" into zeroed channels
            x = x * mask.view(1, 1, -1)

        x = self.norm(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        
        # 6. Mixed Pooling
        weights_pooling = F.gumbel_softmax(self.alpha_pooling, tau=1.0, hard=True, dim=-1)
        x = self.pooling(x, weights_pooling)
        
        # 7. Final Projection
        x = self.final_proj(x)
        
        return x
