
import torch
import torch.nn as nn
from .search_space import Attention, Mlp, MixedPooling

def extract_architecture_config(supernet):
    """
    Extracts the discrete architecture configuration from the trained SuperVisionEncoder.
    Returns a dict.
    """
    alphas = supernet.get_alphas()
    
    # 1. Patch Size
    idx_patch = torch.argmax(alphas['patch']).item()
    best_patch = supernet.patch_sizes[idx_patch]
    
    # 2. Embed Dim
    idx_embed = torch.argmax(alphas['embed']).item()
    best_embed = supernet.embed_dims[idx_embed]
    
    # 3. Layers
    best_layers = []
    active_layer_count = 0
    
    layer_alphas = alphas['layers'] # (MaxLayers, NumOps)
    
    for i in range(len(layer_alphas)):
        # Check if Identity is the best
        # Identity is last index
        best_op_idx = torch.argmax(layer_alphas[i]).item()
        
        # Check if it is the Identity Op
        if best_op_idx == len(supernet.layer_ops_configs):
            best_layers.append('Identity')
        else:
            cfg = supernet.layer_ops_configs[best_op_idx]
            best_layers.append(cfg)
            active_layer_count += 1
            
    # 4. Pooling
    idx_pool = torch.argmax(alphas['pooling']).item()
    pooling_names = supernet.pooling.candidate_names
    best_pooling = pooling_names[idx_pool]
    
    return {
        'patch_size': best_patch,
        'embed_dim': best_embed,
        'layers': best_layers,
        'depth': active_layer_count, # Actual blocks
        'pooling': best_pooling
    }

def build_final_model(config):
    """
    Constructs a normal ViT-like encoder from the config.
    """
    return DiscreteVisionEncoder(config)

class DiscreteVisionEncoder(nn.Module):
    def __init__(self, arch_config):
        super().__init__()
        
        self.patch_size = arch_config['patch_size']
        self.embed_dim = arch_config['embed_dim']
        layer_configs = arch_config['layers']
        self.pooling_type = arch_config.get('pooling', 'none')
        
        # Assumptions: standard image size 224
        img_size = 224
        
        self.patch_embed = nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        num_patches = (img_size // self.patch_size) ** 2
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        
        self.blocks = nn.ModuleList()
        for cfg in layer_configs:
            if cfg == 'Identity':
                continue
            
            # cfg is dict {'num_heads': h, 'mlp_ratio': m}
            block = nn.ModuleList([
                nn.LayerNorm(self.embed_dim),
                Attention(self.embed_dim, num_heads=cfg['num_heads'], qkv_bias=True),
                nn.LayerNorm(self.embed_dim),
                Mlp(self.embed_dim, hidden_features=int(self.embed_dim * cfg['mlp_ratio']))
            ])
            self.blocks.append(block)
            
        self.norm = nn.LayerNorm(self.embed_dim)
        
        # Pooling
        if self.pooling_type == 'linear':
            self.pool_head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(1),
                nn.Linear(self.embed_dim, self.embed_dim)
            )
        elif self.pooling_type == 'attention':
             # Re-implement Attention Pooling discrete
             # Or import from search_space but make it non-mixed?
             # For now use a simpler independent implementation or copy.
             self.pool_head = DiscreteAttentionPooling(self.embed_dim)
        else:
            self.pool_head = nn.Identity()

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x) 
        x = x.flatten(2).transpose(1, 2)
        
        x = x + self.pos_embed[:, 1:] # pos embed matches patch count for this specific patch size
        
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        for norm1, attn, norm2, mlp in self.blocks:
            x = x + attn(norm1(x))
            x = x + mlp(norm2(x))
            
        x = self.norm(x)
        
        # Pooling
        if self.pooling_type == 'linear':
             x_t = x.transpose(1, 2)
             x = self.pool_head(x_t)
             x = x.unsqueeze(1) # (B, 1, C) to keep dimension?
        elif self.pooling_type == 'attention':
             x = self.pool_head(x)
             
        return x

class DiscreteAttentionPooling(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q = self.query.expand(B, -1, -1)
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q_h = q.reshape(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q_h @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        return self.proj(x)
