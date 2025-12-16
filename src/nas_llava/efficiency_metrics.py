
import torch
import torch.nn as nn
import time
import numpy as np

def count_parameters_in_MB(model):
    """
    Returns the number of parameters in the model in MegaBytes (assuming float32).
    Actually returns Count in Millions (M).
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

def estimate_flops(model, input_shape=(1, 3, 224, 224)):
    """
    Estimates FLOPs for the given model and input shape.
    Since this is a SuperNetwork, simply running it might execute ALL paths
    if strict = True, or we might need to rely on the Analytical Estimator in utils.py.
    
    However, the requirement asks for a general utility.
    For a dynamic SuperNet, standard profilers (fvcore/thop) might get confused or measure the full supernet graph.
    
    Strategies:
    1. If model has `current_config` or similar, use it.
    2. If it's the SuperNet, we might need to rely on the analytical estimator we built in utils.py.
    
    Here, we assume 'model' could be the final discrete model OR we delegate to the analytical estimator.
    """
    # Placeholder for standard profiling if applicable
    # relying on utils.py for SuperNet DARTS estimation.
    # This might be used for the FINAL model.
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input = torch.randn(input_shape).to(next(model.parameters()).device)
        flops = FlopCountAnalysis(model, dummy_input).total()
        return flops / 1e9 # GFLOPs
    except ImportError:
        # Fallback approximation for ViT
        # Just return 0 if fvcore not installed, or use simple math if possible
        return 0.0

def estimate_latency(model, input_tensor, trials=20, warmup=10):
    """
    Measures inference latency using CUDA events if available.
    """
    model.eval()
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
            
    if device.type == 'cuda':
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        timings = []
        with torch.no_grad():
            for _ in range(trials):
                start.record()
                _ = model(input_tensor)
                end.record()
                torch.cuda.synchronize()
                timings.append(start.elapsed_time(end)) # ms
        
        return np.mean(timings)
    else:
        # CPU timing
        timings = []
        with torch.no_grad():
            for _ in range(trials):
                start = time.time()
                _ = model(input_tensor)
                end = time.time()
                timings.append((end - start) * 1000) # ms
        
        return np.mean(timings)

def count_tokens(patch_size, img_size=224):
    """
    Returns the number of patch tokens.
    """
    return (img_size // patch_size) ** 2
