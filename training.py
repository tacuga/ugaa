import argparse
import os
import shutil
from datetime import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt
from monai.bundle import ConfigParser
import wandb
from monai.data import decollate_batch
from monai.metrics import DiceMetric
from torch import nn
from monai.networks.nets import SegResNet
import torch.nn.functional as F
from monai.utils import set_determinism

class UGAA_Module(nn.Module):
    def __init__(self, feature_channels):
        super().__init__()
        self.attn_gate = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 1, kernel_size=1),
            nn.Sigmoid() 
        )

    def forward(self, features, prior_map, confidence_map):
        target_size = features.shape[2:]
        p_down = F.interpolate(prior_map, size=target_size, mode='trilinear', align_corners=False)
        c_down = F.interpolate(confidence_map, size=target_size, mode='trilinear', align_corners=False)
        aux_input = torch.cat([p_down, c_down], dim=1)
        attention = self.attn_gate(aux_input)
        effective_attention = attention * c_down
        out = features * (1 + effective_attention)
        return out

class AnatomyGuidedSegResNet(SegResNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        num_down_blocks = len(self.blocks_down)
        bottleneck_channels = self.init_filters * (2 ** (num_down_blocks - 1))
        self.ugaa = UGAA_Module(feature_channels=bottleneck_channels)

    def forward(self, x, prior=None, confidence=None):
        if prior is None and confidence is None and x.shape[1] > self.in_channels:
            image = x[:, :self.in_channels, ...]
            prior = x[:, self.in_channels:self.in_channels+1, ...]
            confidence = x[:, self.in_channels+1:self.in_channels+2, ...]
            x = image
        x_enc, down_x = self.encode(x)
        down_x.reverse()
        if prior is not None and confidence is not None:
            x_enc = self.ugaa(x_enc, prior, confidence)
        x = self.decode(x_enc, down_x)
        return x

def run_training(args):
    set_determinism(seed=123)
    
    # config setup
    overrides = {}
    if args.dataset_dir:
        overrides["bundle_root"] = args.dataset_dir
    if args.max_epochs:
        overrides["train::trainer::max_epochs"] = args.max_epochs
    if args.lr:
        overrides["displayable_configs::init_LR"] = args.lr
    if args.file_pattern:
        overrides["file_pattern"] = args.file_pattern
    if args.image_folder:
        overrides["image_folder"] = args.image_folder
    if args.device:
        overrides["device_name"] = args.device

    config = ConfigParser()
    config.read_config(os.path.join("configs", args.config_file))
    
    if args.no_aug:
        config.config["train"]["random_transforms"] = []

    if overrides:
        config.update(overrides)


    wandb.login(key="")

    aug_tag = "NoAug" if args.no_aug else "Aug"
    run_name = f"{args.run_name}-{aug_tag}_{datetime.now().strftime('%m%d_%H%M')}"
    
    wandb.init(
        project="project_name",
        name=run_name,
        config=config.get_parsed_content("displayable_configs"),
        reinit=True
    )

    device = config.get_parsed_content("train::trainer::device")
    train_loader = config.get_parsed_content("train::dataloader")
    val_loader = config.get_parsed_content("validate::dataloader")
    sliding_window_inference = config.get_parsed_content("validate::inferer")
    val_postprocess = config.get_parsed_content("validate::postprocessing")
    loss_function = config.get_parsed_content("train::trainer::loss_function")
    
    base_net_config = config.get_parsed_content("train::trainer::network")
    
    if args.use_prior:
        model = AnatomyGuidedSegResNet(
            spatial_dims=base_net_config.spatial_dims,
            init_filters=base_net_config.init_filters,
            in_channels=base_net_config.in_channels,
            out_channels=2, 
            dropout_prob=base_net_config.dropout_prob,
            blocks_down=base_net_config.blocks_down,
            blocks_up=base_net_config.blocks_up
        ).to(device)
    else:
        model = base_net_config.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr or 1e-4)
    
    # Use config epochs
    max_epochs = config.get_parsed_content("train::trainer::max_epochs")
    
    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer, 
        total_iters=max_epochs, 
        power=0.9
    )
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    
    root_dir = config.get_parsed_content("bundle_root")
    run_dir = os.path.join(root_dir, "models", run_name)
    os.makedirs(run_dir, exist_ok=True)

    val_interval = config.get_parsed_content("val_interval")
    best_metric = -1

    for epoch in range(max_epochs):
        print("-" * 10)
        print(f"epoch {epoch + 1}/{max_epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        
        for batch_data in train_loader:
            step += 1
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            optimizer.zero_grad()

            if args.use_prior:
                prior = batch_data["prior"].to(device)
                confidence = batch_data["confidence"].to(device)
                inputs_combined = torch.cat([inputs, prior, confidence], dim=1)
                outputs = sliding_window_inference(inputs_combined, network=model)
            else:
                outputs = sliding_window_inference(inputs, network=model)

            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            print(f"{step}/{len(train_loader)}, loss: {loss.item():.4f}", end="\r")

        epoch_loss /= step
        wandb.log({"train/loss_epoch": epoch_loss})

        # validate
        if (epoch + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                for val_idx, val_data in enumerate(val_loader):
                    val_inputs = val_data["image"].to(device)
                    val_labels = val_data["label"].to(device)
                    
                    if args.use_prior:
                        val_prior = val_data["prior"].to(device)
                        val_conf = val_data["confidence"].to(device)
                        val_inputs_combined = torch.cat([val_inputs, val_prior, val_conf], dim=1)
                        val_outputs_raw = sliding_window_inference(val_inputs_combined, model)
                    else:
                        val_outputs_raw = sliding_window_inference(val_inputs, model)
                    
                    val_data_list = [
                        {"pred": p, "label": l} 
                        for p, l in zip(decollate_batch(val_outputs_raw), decollate_batch(val_labels))
                    ]
                    val_processed = [val_postprocess(d) for d in val_data_list]
                    val_outputs_processed = [d["pred"] for d in val_processed]
                    val_labels_processed = [d["label"] for d in val_processed]
                    
                    dice_metric(y_pred=val_outputs_processed, y=val_labels_processed)
       
                metric = dice_metric.aggregate().item()
                dice_metric.reset()
                wandb.log({"val/dice_metric": metric})
                
                if metric > best_metric:
                    best_metric = metric
                    print(os.path.join(run_dir, "best_metric_model.pth"))
                    torch.save(model.state_dict(), os.path.join(run_dir, "best_metric_model.pth"))
                    print(f"new best model: {metric:.4f}")

        scheduler.step()
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, required=True)
    parser.add_argument("--use_prior", action="store_true")
    parser.add_argument("--no_aug", action="store_true", help="Disable random augmentations")
    
    parser.add_argument("--wandb_key", type=str, default="")
    parser.add_argument("--prior_alpha", type=float, default=1.0)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--run_name", type=str, default="Run")
    parser.add_argument("--file_pattern", type=str, default="*.npy")
    parser.add_argument("--image_folder", type=str, default="volume")
    parser.add_argument("--device", type=str, default="cuda:0")
    
    args = parser.parse_args()
    run_training(args)
    