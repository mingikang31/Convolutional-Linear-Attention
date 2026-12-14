import torch 
import torch.nn as nn 
import torch.optim as optim 
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
import torch.profiler 
import torch.distributed as dist # Data Parallel
from tqdm import tqdm
from torch.nn.utils import clip_grad_norm_

import os 
import time

import wandb

def calculate_segmentation_metrics(predictions, targets, threshold=0.5):
    # Binary Predictions
    predictions = (predictions > threshold).float()

    # Calculate intersection and union
    intersection = (predictions * targets).sum(dim=(1, 2, 3))
    union = predictions.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - intersection
    iou = intersection / (union + 1e-6)

    # Dice 
    dice = 2 * intersection / (predictions.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6)

    # Pixel Accuracy 
    correct = (predictions == targets).float().sum(dim=(1, 2, 3))
    total = targets.numel() / targets.size(0)  # Total pixels per image
    pixel_accuracy = correct / total

    return {
        "iou": iou.mean().item(),
        "dice": dice.mean().item(),
        "pixel_accuracy": pixel_accuracy.mean().item()
    }


def Train_Eval_CUB200(args, model, train_loader, test_loader):


    criterion = nn.BinaryCrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    
    device = args.device 
    model.to(device)
    criterion.to(device) 

    scaler = GradScaler() if args.use_amp else None
    
    
    for epoch in tqdm(range(args.epochs)):

        # Training 
        model.train() 
        train_running_loss = 0.0

        for images, segmentations in train_loader:
            images, segmentations = images.to(device), segmentations.to(device)
            optimizer.zero_grad()

            # Mixed Precision Training 
            if args.use_amp:
                with autocast(device_type=device):
                    outputs = model(images)
                    loss_value = criterion(outputs, segmentations)
                scaler.scale(loss_value).backward()

                if args.clip_grad_norm: 
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), max_norm=args.clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images) 
                loss = criterion(outputs, segmentations)
                loss.backward()
                if args.clip_grad_norm:
                    clip_grad_norm_(model.parameters(), max_norm=args.clip_grad_norm)
                optimizer.step()
            
            train_running_loss += loss_value.item()

        # Evaluation
        model.eval() 
        with torch.no_grad():
            eval_running_loss = 0.0
            for images, segmentations in test_loader: 
                images, segmentations = images.to(device), segmentations.to(device)

                if args.use_amp:
                    with autocast(device_type=device):
                        outputs = model(images)
                        loss_value = criterion(outputs, segmentations)
                else:
                    outputs = model(images)
                    loss_value = criterion(outputs, segmentations)

                eval_running_loss += loss_value.item()
        
        # Loss and Metrics Logging
        train_loss = train_running_loss / len(train_loader)
        eval_loss = eval_running_loss / len(test_loader)

        metrics = calculate_segmentation_metrics(outputs, segmentations)

        wandb.log(
                    {
                        "Original Image": wandb.Image(images[0].cpu().numpy().transpose(1, 2, 0)),
                        "Model Output": wandb.Image(outputs[0].cpu().numpy().squeeze(), caption="Model Output"),
                        "Ground Truth": wandb.Image(segmentations[0].cpu().numpy().squeeze(), caption="Ground Truth"),
                        "Train Loss": train_loss,
                        "Eval Loss": eval_loss,
                        "IoU": metrics["iou"],
                        "Dice": metrics["dice"],
                        "Pixel Accuracy": metrics["pixel_accuracy"]
                    }
                )
        
    return model

    
     