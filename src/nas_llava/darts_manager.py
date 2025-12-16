
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import EfficiencyEstimator

class DARTSManager:
    """
    Handles the bi-level optimization for DARTS.
    """
    def __init__(self, supernet, optimizer_model, optimizer_arch, config):
        self.supernet = supernet
        self.optimizer_model = optimizer_model
        self.optimizer_arch = optimizer_arch
        self.efficiency_estimator = EfficiencyEstimator(supernet)
        
        self.lambdas = config # dict of lambda_flops, lambda_latency, etc.
        self.grad_clip = 5.0 # Default clip

    def compute_loss(self, vqa_loss, alphas_dict):
        """
        L_total = L_vqa + sum(lambda_i * log(Metric_i + 1))
        """
        # Get differentiable estimates
        # We need to pass all alphas.
        costs = self.efficiency_estimator.get_supernet_cost(alphas_dict)
        
        # costs is dict: {'flops': ..., 'params': ..., 'tokens': ..., 'latency': ...}
        # Note: Latency is hard to make differentiable without a lookup table. 
        # utils.py needs to handle this. For now we assume linear combination proxy.
        
        total_loss = vqa_loss
        
        efficiency_loss = 0
        loss_components = {}
        
        for key, val in costs.items():
            lambda_key = f'lambda_{key}'
            if lambda_key in self.lambdas and self.lambdas[lambda_key] > 0:
                # Log scaling: log(val + 1)
                # Ensure val is in reasonable scale. 
                # FLOPs usually 1e9. log(1e9) ~ 20. 
                # Tokens ~ 200. log(200) ~ 5.
                # Params ~ 100M. log(1e8) ~ 18.
                
                # If we use log, we don't need to normalize as much, but magnitudes differ.
                term = torch.log(val + 1)
                weighted_term = self.lambdas[lambda_key] * term
                efficiency_loss += weighted_term
                loss_components[key] = val.item()
                loss_components[f'{key}_term'] = weighted_term.item()
        
        total_loss = total_loss + efficiency_loss
        
        return total_loss, loss_components

    def step_weights(self, images, targets, forward_fn):
        """
        Step A: Update model weights using training data.
        """
        self.optimizer_model.zero_grad()
        
        # Forward pass (using current alphas implicitly)
        vqa_loss = forward_fn(images, self.supernet)
        
        vqa_loss.backward()
        
        # Gradient Clipping
        nn.utils.clip_grad_norm_(self.supernet.get_weight_params(), self.grad_clip)
        
        self.optimizer_model.step()
        
        return vqa_loss.item()
        
    def step_arch(self, images, targets, forward_fn):
        """
        Step B: Update architecture alphas using validation data.
        """
        self.optimizer_arch.zero_grad()
        
        # 1. Calculate Task Loss
        vqa_loss = forward_fn(images, self.supernet)
        
        # 2. Calculate Efficiency Loss
        # We use SOFTMAX probabilities for expected cost estimation to reduce variance
        # and ensure smooth gradients for the penalty term.
        alphas = self.supernet.get_alphas()
        alphas_soft = {
            k: F.softmax(v, dim=-1) for k, v in alphas.items()
        }
        
        total_loss, metrics = self.compute_loss(vqa_loss, alphas_soft)
        
        total_loss.backward()
        
        # Gradient Clipping for Alphas
        nn.utils.clip_grad_norm_(self.supernet.arch_parameters(), self.grad_clip)
        
        self.optimizer_arch.step()
        
        return total_loss.item(), metrics
