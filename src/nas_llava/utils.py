
import torch

class EfficiencyEstimator:
    def __init__(self, supernet):
        self.supernet = supernet
        
    def get_layer_cost(self, dim, num_heads, mlp_ratio, num_tokens):
        # Basic FLOPs estimation for ViT Block
        # Attn: 4 N C^2 + 2 N^2 C
        flops_attn = 4 * num_tokens * (dim**2) + 2 * (num_tokens**2) * dim
        # MLP: 2 N r C^2
        flops_mlp = 2 * num_tokens * mlp_ratio * (dim**2)
        
        # Params:
        # Attn: 3 C^2 (qkv) + C^2 (proj) = 4 C^2
        params_attn = 4 * (dim**2) 
        # MLP: C * rC + rC * C = 2 r C^2
        params_mlp = 2 * mlp_ratio * (dim**2)
        
        return flops_attn + flops_mlp, params_attn + params_mlp

    def get_pooling_cost(self, dim, num_tokens):
        # Estimate cost for pooling layers
        # 1. None: 0
        # 2. Linear: C*C (linear) + small overhead
        # 3. Attention: 4 C^2 (kv + proj) + query param (trivial)
        
        # We return dict for each candidate
        # Candidates: [None, Linear, Attention]
        
        # None
        c0 = (0.0, 0.0)
        
        # Linear
        # Params: C*C + C (bias)
        # Flops: N*C*C (if applied before avg pool?) 
        # Our impl: AdaptiveAvgPool(1) -> Linear. 
        # Flops: C (pooling) + C*C (linear)
        # But this is negligible compared to N*C*C.
        # Let's count Linear: C^2
        c1 = (dim**2, dim**2)
        
        # Attention
        # Params: 4 C^2
        # Flops: 1 token query. 
        # Attn map: 1 * Heads * N. 
        # V agg: 1 * Heads * N * D.
        # Projections: N*C*2C (KV generation) + 1*C*C (Proj).
        # KV gen dominates: 2 N C^2.
        c2 = (2 * num_tokens * (dim**2), 4 * (dim**2))
        
        return [c0, c1, c2]

    def get_supernet_cost(self, alphas_dict):
        """
        Differentiable Cost Estimation.
        alphas_dict: { 'patch': ..., 'embed': ..., 'layers': ..., 'pooling': ... }
        Expected to be SOFTMAXED appropriately.
        """
        alphas_patch = alphas_dict['patch']
        alphas_embed = alphas_dict['embed']
        alphas_layers = alphas_dict['layers']
        alphas_pooling = alphas_dict.get('pooling', None)
        
        # 1. Effective N (tokens)
        token_counts = torch.tensor([(224//p)**2 for p in self.supernet.patch_sizes], device=alphas_patch.device, dtype=torch.float32)
        expected_tokens = torch.sum(alphas_patch * token_counts)
        
        # 2. Effective Dim (C)
        dims = torch.tensor(self.supernet.embed_dims, device=alphas_embed.device, dtype=torch.float32)
        expected_dim = torch.sum(alphas_embed * dims)
        
        total_flops = 0
        total_params = 0 
        
        # Patch Embed cost?
        # Conv2d: C_out * C_in * K * K * (H_out * W_out)
        # Negligible? Let's skip for simplicity or add approximate.
        
        # Layers
        for i, alpha_layer in enumerate(alphas_layers):
            # alpha_layer: [op1, op2, ..., Identity]
            
            layer_flops = 0
            layer_params = 0
            
            # Iterate through ops (excluding Identity handled implicitly as 0 cost if we loop correctly)
            # layer_ops_configs matches indices 0..len-1. Last is Identity.
            
            for j, config in enumerate(self.supernet.layer_ops_configs):
                # Calculate cost for this CONFIG (h, m) with EXPECTED C and N
                # Note: This is an approximation. True expected value is sum(p(c,n)*cost(c,n)).
                # We use cost(E[C], E[N]).
                
                f, p = self.get_layer_cost(expected_dim, config['num_heads'], config['mlp_ratio'], expected_tokens)
                
                # Weight by alpha of this op
                w = alpha_layer[j]
                layer_flops += w * f
                layer_params += w * p
                
            total_flops += layer_flops
            total_params += layer_params
            
        # Pooling
        if alphas_pooling is not None:
            # pooling costs depend on expected_dim and expected_tokens
            pool_costs = self.get_pooling_cost(expected_dim, expected_tokens) # [(f,p), (f,p), (f,p)]
            
            for k, (f, p) in enumerate(pool_costs):
                total_flops += alphas_pooling[k] * f
                total_params += alphas_pooling[k] * p
                
        # Latency Proxy
        # Linear proxy: Latency ~ k1 * FLOPs + k2 * LayerCount
        # Or just use FLOPs as latency proxy?
        # User asked for explicit Latency term.
        # Without a lookup table (LUT), we can't do differentiable latency easily.
        # We will assume Latency is proportional to FLOPs for differentiability roughly.
        expected_latency = total_flops / 1e9 * 10 # Dummy scale factor: 10ms per GFLOP?
        
        return {
            'flops': total_flops,
            'params': total_params,
            'tokens': expected_tokens,
            'latency': expected_latency
        }
