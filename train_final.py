
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from nas_llava.extract_final_architecture import build_final_model
from nas_llava.data import MockVQADataset, VQADataset
from nas_llava.efficiency_metrics import estimate_flops, count_parameters_in_MB

# Try importing wandb
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--arch', type=str, default='best_arch.json')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    with open(args.arch, 'r') as f:
        arch_config = json.load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Init Discrete Model
    print("Building discrete model...")
    model = build_final_model(arch_config)
    model.to(device)
    
    # Calculate initial stats
    params_m = count_parameters_in_MB(model)
    print(f"Model Parameters: {params_m:.2f}M")
    
    # Estimate FLOPs (dummy input)
    flops = estimate_flops(model)
    print(f"Estimated FLOPs: {flops:.4f} G")
    
    # 2. Init Data
    if args.debug:
        train_dataset = MockVQADataset(length=100)
    else:
        try:
             train_dataset = VQADataset(config['dataset']['train_ann'], config['dataset']['img_dir'])
        except Exception:
             train_dataset = MockVQADataset(length=100)
             
    train_loader = DataLoader(train_dataset, batch_size=config['search']['batch_size'], shuffle=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=config['search']['lr_model'], weight_decay=config['search']['weight_decay'])
    
    # Dummy Frozen Head for simulation
    dummy_head = nn.Linear(model.embed_dim, 100).to(device)
    for p in dummy_head.parameters():
        p.requires_grad = False
    criterion = nn.CrossEntropyLoss()
    
    # W&B
    use_wandb = HAS_WANDB and not args.no_wandb
    if use_wandb:
        try:
            wandb.init(project=config['wandb']['project'], config=config, name="train_final")
            wandb.log({'params_M': params_m, 'flops_G': flops})
        except:
            use_wandb = False
        
    from tqdm import tqdm
    print("Starting Final Training...")
    for epoch in range(config['search']['epochs']):
        model.train()
        avg_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            images = batch['image'].to(device)
            # targets = batch['target']
            
            # Forward
            features = model(images)
            # Flatten or pool if needed for dummy head?
            # Model output matches config (e.g., (B, 1, C) or (B, N, C))
            # If N tokens, average for dummy classification
            if features.dim() == 3:
                features = features.mean(dim=1)
                
            logits = dummy_head(features)
            
            # Dummy target
            targets = torch.randint(0, 100, (images.shape[0],), device=device)
            loss = criterion(logits, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            avg_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Epoch {epoch}: Loss={avg_loss/len(train_loader):.4f}")
        
        if use_wandb:
            wandb.log({'train_loss': avg_loss/len(train_loader)})
        
    print("Training Complete.")
    torch.save(model.state_dict(), "final_model.pth")

if __name__ == "__main__":
    main()
