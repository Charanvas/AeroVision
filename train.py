import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import os
import time
from tqdm import tqdm
import numpy as np
from config import Config
from dataset import get_dataloaders
from model import create_model
from gwo_optimizer import GreyWolfOptimizer, params_to_dict
from utils import AverageMeter, accuracy, save_checkpoint, load_checkpoint
from torch.utils.tensorboard import SummaryWriter

def train_epoch(model, train_loader, optimizer, scaler, device, epoch, config, writer=None):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        # Learning rate warmup
        if epoch <= config.WARMUP_EPOCHS:
            warmup_factor = min(1.0, (epoch - 1 + batch_idx / len(train_loader)) / config.WARMUP_EPOCHS)
            current_lr = config.LEARNING_RATE * max(0.1, warmup_factor)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        
        # Mixed precision training
        if config.MIXED_PRECISION:
            with autocast():
                logits, embeddings, loss = model(images, labels)
        else:
            logits, embeddings, loss = model(images, labels)
        
        # Check for NaN or Inf
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[WARNING] Invalid loss at batch {batch_idx}, skipping...")
            continue
        
        # Calculate accuracy
        topk = (1, min(5, config.NUM_CLASSES))
        acc_results = accuracy(logits, labels, topk=topk)
        acc1 = acc_results[0]
        acc5 = acc_results[1] if len(acc_results) > 1 else acc_results[0]
        
        # Update meters
        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))
        top5.update(acc5.item(), images.size(0))
        
        # Backward pass
        optimizer.zero_grad()
        
        if config.MIXED_PRECISION:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc1': f'{top1.avg:.2f}%',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
        })
        
        # Log to tensorboard
        if writer and batch_idx % config.LOG_FREQUENCY == 0:
            global_step = epoch * len(train_loader) + batch_idx
            writer.add_scalar('Train/Loss', losses.avg, global_step)
            writer.add_scalar('Train/Acc1', top1.avg, global_step)
            writer.add_scalar('Train/Acc5', top5.avg, global_step)
    
    return losses.avg, top1.avg, top5.avg

def validate(model, val_loader, device, config):
    """Validate the model"""
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validation', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            if config.MIXED_PRECISION:
                with autocast():
                    logits, embeddings, loss = model(images, labels)
            else:
                logits, embeddings, loss = model(images, labels)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            
            topk = (1, min(5, config.NUM_CLASSES))
            acc_results = accuracy(logits, labels, topk=topk)
            acc1 = acc_results[0]
            acc5 = acc_results[1] if len(acc_results) > 1 else acc_results[0]
            
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))
    
    return losses.avg, top1.avg, top5.avg

def train_with_params(config, params_dict=None, num_epochs=None, return_model=False):
    """Train model with given parameters - WITH GUARANTEED CHECKPOINT SAVING"""
    
    # Update config if params provided
    if params_dict:
        for key, value in params_dict.items():
            setattr(config, key.upper(), value)
    
    # Override epochs if specified
    actual_epochs = num_epochs if num_epochs else config.NUM_EPOCHS
    
    print(f"\n[INFO] Training Configuration:")
    print(f"  - Learning Rate: {config.LEARNING_RATE:.2e}")
    print(f"  - Weight Decay: {config.WEIGHT_DECAY:.2e}")
    print(f"  - Epochs: {actual_epochs}")
    print(f"  - Batch Size: {config.BATCH_SIZE}")
    
    # ENSURE CHECKPOINT DIRECTORY EXISTS
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    print(f"  - Checkpoint Dir: {config.CHECKPOINT_DIR}")
    
    # Set device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"  - Device: {device}")
    
    # Get dataloaders
    if not hasattr(train_with_params, 'loaders_cache'):
        print("\n[INFO] Loading data...")
        train_loader, val_loader, test_loader, class_to_idx = get_dataloaders(config)
        train_with_params.loaders_cache = (train_loader, val_loader, test_loader, class_to_idx)
    else:
        train_loader, val_loader, test_loader, class_to_idx = train_with_params.loaders_cache
        print("\n[INFO] Using cached dataloaders")
    
    # Create model
    print("\n[INFO] Creating model...")
    model = create_model(config)
    model = model.to(device)
    
    # Create optimizer
    if config.OPTIMIZER == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY
        )
    
    # Create scheduler
    if config.SCHEDULER == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=actual_epochs,
            eta_min=config.MIN_LR
        )
    else:
        scheduler = None
    
    # Mixed precision scaler
    scaler = GradScaler() if config.MIXED_PRECISION else None
    
    # Tensorboard writer
    writer = SummaryWriter(os.path.join(config.LOG_DIR, config.run_name))
    
    # Training loop
    best_acc = 0.0
    best_loss = float('inf')
    
    print("\n" + "="*70)
    print("STARTING TRAINING WITH CHECKPOINT SAVING ENABLED")
    print("="*70)
    
    for epoch in range(1, actual_epochs + 1):
        epoch_start_time = time.time()
        
        try:
            # Train
            train_loss, train_acc1, train_acc5 = train_epoch(
                model, train_loader, optimizer, scaler, device, epoch, config, writer
            )
            
            # Validate
            val_loss, val_acc1, val_acc5 = validate(model, val_loader, device, config)
            
            # Update scheduler
            if scheduler:
                scheduler.step()
            
            # Log epoch results
            epoch_time = time.time() - epoch_start_time
            print(f"\nEpoch {epoch}/{actual_epochs} Summary:")
            print(f"  Train Loss={train_loss:.4f}, Train Acc={train_acc1:.2f}%")
            print(f"  Val Loss={val_loss:.4f}, Val Acc={val_acc1:.2f}%")
            print(f"  Time: {epoch_time:.1f}s")
            
            # Tensorboard logging
            writer.add_scalar('Val/Loss', val_loss, epoch)
            writer.add_scalar('Val/Acc1', val_acc1, epoch)
            writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
            
            # Check if this is the best model
            is_best = val_acc1 > best_acc
            if is_best:
                best_acc = val_acc1
                best_loss = val_loss
                print(f"  ★ NEW BEST MODEL! Acc: {best_acc:.2f}%")
            
            # SAVE CHECKPOINT EVERY EPOCH
            checkpoint_path = os.path.join(
                config.CHECKPOINT_DIR, 
                f'checkpoint_epoch_{epoch}.pth'
            )
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'train_loss': train_loss,
                'train_acc': train_acc1,
                'val_loss': val_loss,
                'val_acc': val_acc1,
                'best_acc': best_acc,
                'config': config,
                'class_to_idx': class_to_idx,
            }
            
            torch.save(checkpoint, checkpoint_path)
            size_mb = os.path.getsize(checkpoint_path) / (1024*1024)
            print(f"  ✓ SAVED: {checkpoint_path} ({size_mb:.1f} MB)")
            
            # Save best model separately
            if is_best:
                best_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
                torch.save(checkpoint, best_path)
                size_mb = os.path.getsize(best_path) / (1024*1024)
                print(f"  ✓ SAVED BEST: {best_path} ({size_mb:.1f} MB)")
            
            # Save latest model (for resuming)
            latest_path = os.path.join(config.CHECKPOINT_DIR, 'latest_model.pth')
            torch.save(checkpoint, latest_path)
            
        except Exception as e:
            print(f"\n[ERROR] Training failed at epoch {epoch}: {e}")
            import traceback
            traceback.print_exc()
            
            # SAVE EMERGENCY CHECKPOINT EVEN ON FAILURE
            emergency_path = os.path.join(config.CHECKPOINT_DIR, f'emergency_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'error': str(e)
            }, emergency_path)
            print(f"  ✓ EMERGENCY SAVE: {emergency_path}")
            
            return float('inf'), 0.0
    
    # Close writer
    writer.close()
    
    # Final save
    final_path = os.path.join(config.CHECKPOINT_DIR, 'final_model.pth')
    torch.save({
        'epoch': actual_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'final_val_acc': val_acc1,
        'final_val_loss': val_loss,
        'config': config,
        'class_to_idx': class_to_idx,
    }, final_path)
    size_mb = os.path.getsize(final_path) / (1024*1024)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Best Val Acc: {best_acc:.2f}%")
    print(f"Best Val Loss: {best_loss:.4f}")
    print(f"\n✓ FINAL MODEL SAVED: {final_path} ({size_mb:.1f} MB)")
    
    # List all saved checkpoints
    print("\n✓ ALL SAVED CHECKPOINTS:")
    for f in sorted(os.listdir(config.CHECKPOINT_DIR)):
        if f.endswith('.pth'):
            path = os.path.join(config.CHECKPOINT_DIR, f)
            size_mb = os.path.getsize(path) / (1024*1024)
            print(f"  - {f} ({size_mb:.1f} MB)")
    
    if return_model:
        return best_loss, best_acc, model
    
    return best_loss, best_acc

def main():
    # Load configuration
    config = Config()
    config.display()
    
    if config.USE_GWO:
        print("\n[INFO] Using Grey Wolf Optimizer")
        print("[WARNING] GWO will save checkpoints for final training only")
        
        estimated_time = (config.GWO_POPULATION_SIZE * config.GWO_MAX_ITERATIONS * 
                         config.GWO_EPOCHS_PER_EVAL * 3) / 60
        print(f"[INFO] Estimated GWO time: ~{estimated_time:.0f} minutes")
        
        bounds = []
        if 'learning_rate' in config.GWO_PARAMS:
            bounds.append((config.LR_MIN, config.LR_MAX))
        if 'weight_decay' in config.GWO_PARAMS:
            bounds.append((config.WD_MIN, config.WD_MAX))
        
        def objective_fn(params):
            params_dict = params_to_dict(params, config)
            val_loss, val_acc = train_with_params(
                config, 
                params_dict, 
                num_epochs=config.GWO_EPOCHS_PER_EVAL,
                return_model=False
            )
            torch.cuda.empty_cache()
            return val_loss
        
        gwo = GreyWolfOptimizer(
            objective_function=objective_fn,
            bounds=bounds,
            population_size=config.GWO_POPULATION_SIZE,
            max_iterations=config.GWO_MAX_ITERATIONS,
            verbose=True
        )
        
        best_params, best_score, convergence = gwo.optimize()
        
        print("\n" + "="*70)
        print("TRAINING FINAL MODEL WITH BEST PARAMETERS")
        print("="*70)
        best_params_dict = params_to_dict(best_params, config)
        print(f"Best parameters: {best_params_dict}")
        
        train_with_params.loaders_cache = None
        train_with_params(config, best_params_dict, num_epochs=config.NUM_EPOCHS)
        
        import pickle
        gwo_results = {
            'best_params': best_params,
            'best_score': best_score,
            'convergence': convergence,
            'history': gwo.history
        }
        results_path = os.path.join(config.CHECKPOINT_DIR, 'gwo_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump(gwo_results, f)
        print(f"\n[INFO] GWO results saved to {results_path}")
    
    else:
        print("\n[INFO] Training without GWO")
        train_with_params(config, None)
    
    # FINAL VERIFICATION
    print("\n" + "="*70)
    print("VERIFYING SAVED MODELS")
    print("="*70)
    if os.path.exists(config.CHECKPOINT_DIR):
        files = [f for f in os.listdir(config.CHECKPOINT_DIR) if f.endswith('.pth')]
        if files:
            print(f"✓ Found {len(files)} model file(s):")
            for f in files:
                path = os.path.join(config.CHECKPOINT_DIR, f)
                size_mb = os.path.getsize(path) / (1024*1024)
                print(f"  ✓ {f} ({size_mb:.1f} MB)")
        else:
            print("✗ NO MODEL FILES FOUND!")
    else:
        print(f"✗ Checkpoint directory doesn't exist: {config.CHECKPOINT_DIR}")

if __name__ == "__main__":
    main()