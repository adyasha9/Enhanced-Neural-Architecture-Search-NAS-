
import torch
import torch.nn as nn
from .search_space import Attention, Mlp

class DiscreteVisionTransformer(nn.Module):
    """
    Constructs a static ViT based on the search results.
    """
    def __init__(self, arch_config, img_size=224, output_dim=1024):
        super().__init__()
        
        self.patch_size = arch_config['patch_size']
        self.embed_dim = arch_config['embed_dim']
        layer_configs = arch_config['layers']
        
        # Patch Embed
        self.patch_embed = nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        num_patches = (img_size // self.patch_size) ** 2
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        
        self.blocks = nn.ModuleList()
        for cfg in layer_configs:
            if cfg == 'Identity':
                continue # Skip this layer
            
            # cfg is dict {'num_heads': h, 'mlp_ratio': m}
            block = nn.ModuleList([
                nn.LayerNorm(self.embed_dim),
                Attention(self.embed_dim, num_heads=cfg['num_heads'], qkv_bias=True),
                nn.LayerNorm(self.embed_dim),
                Mlp(self.embed_dim, hidden_features=int(self.embed_dim * cfg['mlp_ratio']))
            ])
            self.blocks.append(block)
            
        self.norm = nn.LayerNorm(self.embed_dim)
        
        if self.embed_dim != output_dim:
            self.final_proj = nn.Linear(self.embed_dim, output_dim)
        else:
            self.final_proj = nn.Identity()
            
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x) # (B, C, H, W)
        x = x.flatten(2).transpose(1, 2) # (B, N, C)
        
        x = x + self.pos_embed[:, 1:] # Add pos embed to patch tokens
        
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        for norm1, attn, norm2, mlp in self.blocks:
            x = x + attn(norm1(x))
            x = x + mlp(norm2(x))
            
        x = self.norm(x)
        x = self.final_proj(x)
        return x
