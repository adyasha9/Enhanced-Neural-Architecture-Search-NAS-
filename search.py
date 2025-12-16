
import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from nas_llava.super_vision_encoder import SuperVisionEncoder
from nas_llava.darts_manager import DARTSManager
from nas_llava.extract_final_architecture import extract_architecture_config
from nas_llava.data import MockVQADataset, VQADataset

# Try importing wandb
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--no-wandb', action='store_true', help='Disable Weights & Biases logging')
    return parser.parse_args()

class DummyLLaVAModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.head = nn.Linear(input_dim, 100) 
        for p in self.head.parameters():
            p.requires_grad = False
            
    def forward(self, x):
        # x: (B, N, C) or (B, 1, C) depending on pooling
        if x.dim() == 3:
            x = x.mean(dim=1)
        return self.head(x)

def main():
    args = get_args()
    
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Init Data
    if args.debug:
        print("Debug mode: Using Mock Dataset")
        train_dataset = MockVQADataset(length=50)
        val_dataset = MockVQADataset(length=50)
    else:
        try:
            train_dataset = VQADataset(config['dataset']['train_ann'], config['dataset']['img_dir'])
            val_dataset = VQADataset(config['dataset']['val_ann'], config['dataset']['img_dir'])
        except Exception:
            print("Real dataset not found. Falling back to Mock Dataset.")
            train_dataset = MockVQADataset(length=100)
            val_dataset = MockVQADataset(length=50)
            
    train_loader = DataLoader(train_dataset, batch_size=config['search']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['search']['batch_size'], shuffle=True)
    
    # 2. Init Supernet (New SuperVisionEncoder)
    supernet = SuperVisionEncoder(img_size=config['search']['img_size'])
    supernet.to(device)
    
    # 3. Init Optimizers
    # Optimizer for Model Weights (theta)
    optimizer_model = optim.AdamW(
        supernet.get_weight_params(), 
        lr=config['search']['lr_model'], 
        weight_decay=config['search']['weight_decay']
    )
    
    # Optimizer for Arch Alphas
    optimizer_arch = optim.Adam(
        supernet.arch_parameters(), # [patch, embed, layers, pooling]
        lr=config['search']['lr_arch'], 
        betas=(0.5, 0.999), 
        weight_decay=1e-3
    )
    
    # 4. Init DARTS Manager
    darts_manager = DARTSManager(
        supernet, 
        optimizer_model, 
        optimizer_arch, 
        config=config['search']['lambdas']
    )
    
    # 5. Dummy Frozen Head
    # SuperVisionEncoder output_dim matches config (default 1024)
    dummy_llava = DummyLLaVAModel(input_dim=1024).to(device)
    dummy_criterion = nn.CrossEntropyLoss()
    
    def forward_fn_simulation(images, model):
        # model is supernet
        features = model(images)
        logits = dummy_llava(features)
        
        B = images.shape[0]
        # Mock targets
        targets = torch.randint(0, 100, (B,), device=images.device)
        return dummy_criterion(logits, targets)
    
    # 6. Search Loop
    use_wandb = HAS_WANDB and not args.no_wandb
    if use_wandb:
        try:
            wandb.init(project=config['wandb']['project'], config=config, mode="disabled" if args.debug else "online")
        except Exception as e:
            print(f"W&B Init Failed: {e}. Continuing without logging.")
            use_wandb = False
    
    # For Dashboard Logging
    logs = []
        
    from tqdm import tqdm
    print("Starting DARTS Search...")
    val_iter = iter(val_loader)

    for epoch in range(config['search']['epochs']):
        
        supernet.train()
        avg_loss = 0
        steps = 0
        
        # Wrap loader with tqdm
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            images = batch['image'].to(device)
            
            # 1. Update Alphas (Step B) on Val Data
            try:
                val_batch = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                val_batch = next(val_iter)
            
            val_images = val_batch['image'].to(device)
            
            arch_loss, metrics = darts_manager.step_arch(val_images, None, forward_fn_simulation)
            
            # 2. Update Weights (Step A) on Train Data
            w_loss = darts_manager.step_weights(images, None, forward_fn_simulation)
            
            avg_loss += w_loss
            steps += 1
            
            # Update pbar description
            pbar.set_postfix({'loss': w_loss, 'arch_loss': arch_loss})
        
        avg_train_loss = avg_loss / steps
        print(f"Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Arch Loss={arch_loss:.4f}")
        print(f"Metrics: {metrics}")
        
        # Log entry
        log_entry = {
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'arch_loss': arch_loss,
            **metrics
        }
        logs.append(log_entry)
        
        # Append to JSON lines file
        with open('search_logs.json', 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
        
        if use_wandb:
            wandb.log(log_entry)
            
    print("Search Complete.")
    best_arch = extract_architecture_config(supernet)
    print("Best Architecture:", best_arch)
    
    # Save best arch
    with open('best_arch.json', 'w') as f:
        json.dump(best_arch, f, indent=2)

if __name__ == "__main__":
    main()
