
import torch
import torch.nn as nn
import torch.nn.functional as F

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x

class Zero(nn.Module):
    def __init__(self, stride):
        super(Zero, self).__init__()
        self.stride = stride

    def forward(self, x):
        if self.stride == 1:
            return x.mul(0.)
        return x[:, :, ::self.stride, ::self.stride].mul(0.)

class MixedOp(nn.Module):
    """
    Mixed Operation that computes a weighted sum of candidate operations.
    """
    def __init__(self, ops):
        super(MixedOp, self).__init__()
        self.ops = nn.ModuleList(ops)

    def forward(self, x, weights):
        """
        weights: Softmaxed or Gumbel-Softmaxed weights.
        If weights are 'hard' (one-hot), we only execute the active op for efficiency.
        """
        # Check if weights are one-hot (hard Gumbel)
        # We assume if max val is 1.0 (or close), it's sampled.
        if not self.training:
           # Inference: pick best
           idx = torch.argmax(weights)
           return self.ops[idx](x)
           
        # GDAS / Sampling check
        # If sum of squared weights is ~1 and max is ~1, it's likely hard.
        with torch.no_grad():
            is_hard = (weights.max() > 0.99)
            
        if is_hard:
            # Optimisation: Only run the non-zero branch
            idx = torch.argmax(weights)
            # We still need to multiply by weight[idx] to keep the graph connected if weight was computed
            # with Gumbel Softmax (straight-through).
            # If weight[idx] is exactly 1.0 and requires_grad, it flows.
            # But usually y_hard = one_hot. y_soft = softmax. 
            # y = (y_hard - y_soft).detach() + y_soft
            # So y is one-hot but gradients flow through y_soft.
            return weights[idx] * self.ops[idx](x)
            
        return sum(w * op(x) for w, op in zip(weights, self.ops))

class MixedPooling(nn.Module):
    """
    Searchable Pooling Layer.
    Candidates: ["none", "linear", "attention"]
    Usually applied at the END of the vision encoder to aggregate tokens.
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Candidate 1: None (Flatten/Mean handled externally? Or just return sequence?)
        # Requirement says: "Pooling: None, Linear, Attention"
        # Super-network should output visual tokens.
        # If pooling is "none", we output (B, N, C).
        # If pooling is "linear", we output (B, 1, C)? Or (B, K, C)?
        # Usually LLaVA expects a sequence of tokens. 
        # "Pooling" in this context might mean "Token Aggregation" or "Downsampling".
        # Let's assume it means "Feature Aggregation" to a specific size or just global pooling?
        # BUT LLaVA needs tokens. 
        # "Linear" usually means mapping (B, N, C) -> (B, M, C) via linear projection?
        # Or (B, N*C) -> Linear -> (B, C)? 
        # Given "None" is an option, it likely implies preserving the sequence.
        # "Attention" likely means "Attention Pooling" (like Perceiver Resampler).
        # "Linear" might mean MeanPool + Linear?
        
        # Let's interpret:
        # 1. "None": Return all tokens (Identity-like, but maybe slicing CLS if present)
        # 2. "Linear": Global Average Pool -> Linear -> (B, 1, C)  (Or similar)
        # 3. "Attention": Q-Former style or AttnPool -> (B, K, C)
        
        # Wait, LLaVA needs a grid of tokens usually. 
        # If Pooling is applied, it reduces token count.
        
        # Let's implement generic modules and allow checking output shape.
        
        self.candidates = nn.ModuleList()
        self.candidate_names = ["none", "linear", "attention"]
        
        # 1. NONE: Just Identity (or maybe remove CLS if we follow ViT-CLS convention)
        self.candidates.append(Identity())
        
        # 2. LINEAR: Mean Pool -> Linear -> Expand? 
        # Or maybe it's "Linear Projection" of the whole sequence?
        # Let's assume Global Average Pooling -> Linear -> 1 Token.
        self.linear = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), # (B, C, 1)
            nn.Flatten(1),           # (B, C)
            nn.Linear(embed_dim, embed_dim)
        )
        self.candidates.append(self.linear)
        
        # 3. ATTENTION: Multihead Attention Pooling (params: query)
        self.attn_pool = AttentionPooling(embed_dim)
        self.candidates.append(self.attn_pool)

    def forward(self, x, weights):
        # x: (B, N, C)
        
        # Problem: Outputs have different shapes (sequence lengths).
        # None -> N tokens
        # Linear -> 1 token
        # Attention -> 1 token (usually)
        # Can we sum them? Only if shapes match.
        # Implication: If shapes differ, we can't do naive DARTS weighted sum of TENSORS.
        # We must align them or use Gumbel-Softmax to pick ONE during forward pass?
        # Or we project "Linear" and "Attention" results back to N tokens? (Broadcasting?)
        
        # Requirement: "Super-network should accept input images and output a sequence of visual tokens."
        # If we output 1 token vs N tokens, downstream LLaVA breaks.
        # BUT differentiable search usually requires fixed tensor shapes for summation.
        # UNLESS we treat "None" as "Keep all N" and others as "Reduce to 1".
        # If we sum them: result = w1*N_tokens + w2*1_token(broadcasted).
        # Result is N tokens, where each token is mixed with the global pool.
        
        outputs = []
        
        # 1. None (Identity) -> (B, N, C)
        out_none = self.candidates[0](x)
        outputs.append(weights[0] * out_none)
        
        # 2. Linear -> (B, 1, C)
        # x is (B, N, C). Permute for pooling.
        x_t = x.transpose(1, 2) # (B, C, N)
        out_lin = self.candidates[1][0](x_t) # (B, C, 1)
        out_lin = self.candidates[1][1](out_lin) # (B, C)
        out_lin = self.candidates[1][2](out_lin) # (B, C)
        # Broadcast to N?
        out_lin = out_lin.unsqueeze(1).expand(-1, x.shape[1], -1) 
        outputs.append(weights[1] * out_lin)
        
        # 3. Attention -> (B, 1, C)
        out_attn = self.candidates[2](x) # (B, 1, C)
        # Broadcast to N
        out_attn = out_attn.expand(-1, x.shape[1], -1)
        outputs.append(weights[2] * out_attn)
        
        return sum(outputs)

class AttentionPooling(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Query is a learnable parameter
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q = self.query.expand(B, -1, -1) # (B, 1, C)
        
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        # q: (B, 1, C) -> (B, Heads, 1, D)
        q_h = q.reshape(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        attn = (q_h @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        return self.proj(x)

class SuperPatchEmbed(nn.Module):
    """
    Searchable Patch Embedding Layer.
    Candidates: Patch Sizes {8, 14, 16}
    """
    def __init__(self, img_size=224, patch_sizes=[8, 14, 16], embed_dim=512):
        super().__init__()
        self.img_size = img_size
        self.patch_sizes = patch_sizes
        self.embed_dim = embed_dim
        
        self.projs = nn.ModuleList([
            nn.Conv2d(3, embed_dim, kernel_size=p, stride=p) 
            for p in patch_sizes
        ])
        
        # Target resolution (H, W) for the internal supernet representation
        # Using the finest resolution (smallest patch)
        min_patch = min(patch_sizes)
        self.target_size = (img_size // min_patch, img_size // min_patch)

    def forward(self, x, weights):
        outputs = []
        for w, proj in zip(weights, self.projs):
            if w == 0:
                continue
            
            # (B, C, Hp, Wp)
            out = proj(x) 
            
            # Interpolate to target size if necessary
            if out.shape[-2:] != self.target_size:
                out = F.interpolate(out, size=self.target_size, mode='bilinear', align_corners=False)
            
            # Flatten to (B, N, C) -> (B, H*W, C)
            out = out.flatten(2).transpose(1, 2)
            outputs.append(w * out)
            
        return sum(outputs)

class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        
        # Helper to handle non-divisible dims (e.g. 512 dim, 6 heads)
        if dim % num_heads != 0:
            self.head_dim = (dim // num_heads) + 1
            self.inner_dim = self.head_dim * num_heads
            self.pad = True
        else:
            self.head_dim = dim // num_heads
            self.inner_dim = dim
            self.pad = False
            
        self.scale = self.head_dim ** -0.5

        # We project from Input Dim -> Inner Dim * 3
        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.inner_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        # qkv: (B, N, 3*inner_dim)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, self.inner_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class CandidateLayer(nn.Module):
    """
    A single candidate layer with fixed configuration.
    Used inside MixedOp.
    Wraps Attention + MLP.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=True, attn_drop=attn_drop, proj_drop=drop)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=drop)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
