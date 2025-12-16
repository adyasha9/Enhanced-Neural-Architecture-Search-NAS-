
import torch
import torch.nn as nn
import torch.nn.functional as F
from .search_space import MixedOp, SuperPatchEmbed, CandidateLayer, Identity

class SuperVisionTransformer(nn.Module):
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
        self.depth_candidates = depth_candidates # Not explicitly used if we use Identity-based depth search
        
        # --- Architecture Parameters ---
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
        
        # --- Layers ---
        self.patch_embed = SuperPatchEmbed(img_size, patch_sizes, max_embed_dim)
        
        # Class Token & Positional Embedding
        # We use the finest resolution (patch=8 -> 28x28=784 tokens)
        num_patches = (img_size // min(patch_sizes)) ** 2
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
        
        # Final Projection to match LLaVA requirements (if max_embed_dim != output_dim)
        if max_embed_dim != output_dim:
            self.final_proj = nn.Linear(max_embed_dim, output_dim)
        else:
            self.final_proj = nn.Identity()

    def get_alphas(self):
        return [self.alpha_patch, self.alpha_embed, self.alpha_layers]
    
    def model_weights(self):
        # Return all parameters except alphas
        # In PyTorch, named_parameters includes everything.
        # We need to filter.
        for n, p in self.named_parameters():
             if "alpha" not in n:
                 yield p
                 
    def arch_parameters(self):
        return [self.alpha_patch, self.alpha_embed, self.alpha_layers]

    def forward(self, x):
        # 1. Softmax Alphas
        weights_patch = F.softmax(self.alpha_patch, dim=-1)
        weights_embed = F.softmax(self.alpha_embed, dim=-1)
        weights_layers = F.softmax(self.alpha_layers, dim=-1)
        
        # 2. Patch Embed
        x = self.patch_embed(x, weights_patch)
        
        # 3. Add Pos Embed
        B, N, C = x.shape
        # Interpolate pos_embed if needed (if N changed due to non-max patch size usage? 
        # But SuperPatchEmbed interpolates to MAX grid, so N is constant)
        x = x + self.pos_embed[:, :N]
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 4. Apply Channel Masking based on alpha_embed
        # We create a soft mask.
        # Mask for dim k: 1s up to k, 0s after.
        # global_mask = sum(w_k * mask_k)
        mask = torch.zeros(self.max_embed_dim, device=x.device)
        for w, d in zip(weights_embed, self.embed_dims):
            mask[:d] += w
        
        # Apply mask to input (broadcasting)
        x = x * mask.view(1, 1, -1)
        
        # 5. Blocks
        for i, block in enumerate(self.blocks):
            # Apply layer-specific mix
            layer_weights = weights_layers[i]
            x = block(x, layer_weights)
            
            # Re-apply channel mask after each block to ensure consistency?
            # Or assume the block preserves the zeros?
            # CandidateLayer (Attn+MLP) with purely linear/elementwise ops and no bias in zeroed channels 
            # should preserve zeros. LayerNorm might shift zeros if center=True.
            # We strictly should re-mask.
            x = x * mask.view(1, 1, -1)

        x = self.norm(x)
        
        # Final projection
        x = self.final_proj(x)
        
        return x

