
import torch
import torch.nn.functional as F
import numpy as np
import cv2

def generate_saliency_map(model, image):
    """
    Computes Vanilla Gradients (Saliency Map).
    image: (1, 3, H, W) tensor
    """
    model.eval()
    image.requires_grad_()
    
    # Forward pass
    output = model(image)
    
    # We need a scalar loss to backprop from. 
    # If output is features (B, N, C), we can take mean magnitude?
    # Or if we have a target class, but here we perform unsupervised/feature-level saliency usually.
    # Metric: L1 norm of the features?
    score = output.norm()
    
    score.backward()
    
    saliency, _ = torch.max(image.grad.data.abs(), dim=1)
    saliency = saliency.reshape(image.shape[2], image.shape[3])
    
    # Normalize
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    
    return saliency.cpu().numpy()

def generate_gradcam(model, image, target_layer=None):
    """
    Simulates Grad-CAM for ViT (which is tricky without CNN feature maps).
    For ViT, we usually visualize Attention Rollout or attention weights.
    However, if we strictly want "GradCAM-like" visualizations on the last layer tokens:
    
    We hook the output of the last norm layer before pooling?
    """
    # Placeholder for simple Attention Map visualization if model supports it
    # Getting true GradCAM on ViT is complex.
    # We'll implement a simple Attention Rollout approximation or just Saliency for now if complexity is high.
    # User asked for "generate_gradcam".
    
    # Strategy: 
    # 1. Capture gradients and activations at the last Block's LayerNorm (or similar).
    # 2. Compute weights = global_avg_pool(grads)
    # 3. Weighted combination of activations.
    
    # But ViT activations are (B, N, C). "Spatial" map is (H_grid, W_grid).
    # We can reshape N to HxW.
    
    activations = []
    gradients = []
    
    def diff_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())
        
    def fwd_hook(module, input, output):
        activations.append(output.detach())
        
    # Hook the last block's norm1 (or similar)
    if hasattr(model, 'blocks'):
        target_layer = model.blocks[-1][-1].fc2 # Last MLP layer? Or Norm?
        # Let's target the last LayerNorm of the last block
        # Blocks structure: [Norm1, Attn, Norm2, MLP] (in DiscreteVisionEncoder)
        # Check structure: list of list? No, ModuleList of ModuleList.
        # block = model.blocks[-1] (ModuleList)
        # block[0] is Norm1. block[2] is Norm2.
        
        # We hook block[-1].norm1? Or norm2?
        # Let's hook the Model's FINAL norm: model.norm
        target_layer = model.norm
    
    handle_f = target_layer.register_forward_hook(fwd_hook)
    handle_b = target_layer.register_full_backward_hook(diff_hook)
    
    output = model(image)
    model.zero_grad()
    score = output.norm()
    score.backward()
    
    handle_f.remove()
    handle_b.remove()
    
    if not activations or not gradients:
        return np.zeros((image.shape[2], image.shape[3]))
        
    # Acts: (B, N, C)
    # Grads: (B, N, C)
    acts = activations[0][0] # (N, C)
    grads = gradients[0][0]  # (N, C)
    
    weights = torch.mean(grads, dim=0) # (C,)
    cam = (acts @ weights).relu() # (N,)
    
    # Reshape N to Grid
    # N includes Cls token?
    # discrete model: [CLS, ...patches...]
    patch_cam = cam[1:]
    N_patch = len(patch_cam)
    grid_size = int(np.sqrt(N_patch))
    
    cam_img = patch_cam.reshape(grid_size, grid_size).cpu().numpy()
    
    # Resize to image size
    cam_img = cv2.resize(cam_img, (image.shape[3], image.shape[2]))
    
    # Normalize
    cam_img = (cam_img - cam_img.min()) / (cam_img.max() - cam_img.min() + 1e-8)
    
    return cam_img

def compare_with_baseline(image, baseline_model, searched_model):
    """
    Returns side-by-side saliency maps.
    """
    map1 = generate_saliency_map(baseline_model, image)
    map2 = generate_saliency_map(searched_model, image)
    
    return map1, map2
