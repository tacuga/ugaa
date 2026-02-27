import argparse
import os
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F

from monai.bundle import ConfigParser
from monai.data import decollate_batch,Dataset,DataLoader
from monai.metrics import DiceMetric, HausdorffDistanceMetric, MeanIoU
from monai.networks.nets import SegResNet
from monai.inferers import sliding_window_inference

import csv

class UGAA_Module(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_gate = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.features_before = None
        self.features_after = None
        self.attention_map = None

    def forward(self, features, prior_map, confidence_map):
        self.features_before = features.detach()
        target_size = features.shape[2:]
        prior = F.interpolate(prior_map, size=target_size, mode="trilinear", align_corners=False)
        conf  = F.interpolate(confidence_map, size=target_size, mode="trilinear", align_corners=False)

        aux = torch.cat([prior, conf], dim=1)
        attention = self.attn_gate(aux)
        self.attention_map = attention.detach()

        effective_attention = attention * conf
        out = features * (1.0 + effective_attention)
        self.features_after = out.detach()
        return out

class AnatomyGuidedSegResNet(SegResNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ugaa = UGAA_Module()

    def forward(self, x, prior=None, confidence=None):
        if prior is None and confidence is None and x.shape[1] > self.in_channels:
            image = x[:, :self.in_channels]
            prior = x[:, self.in_channels:self.in_channels + 1]
            confidence = x[:, self.in_channels + 1:self.in_channels + 2]
            x = image

        x_enc, down_x = self.encode(x)
        down_x.reverse()

        if prior is not None and confidence is not None:
            x_enc = self.ugaa(x_enc, prior, confidence)

        return self.decode(x_enc, down_x)

def run_inference(args):
    # --- Config Setup ---
    config = ConfigParser()
    config.read_config(os.path.join("configs",f"{args.config_file}.json"))
    

    if args.dataset_dir: config.update({"dataset_dir": args.dataset_dir})
    if args.file_pattern: config.update({"file_pattern": args.file_pattern})
    if args.image_folder: config.update({"image_folder": args.image_folder})
    if args.device: config.update({"device_name": args.device})
    device = torch.device(args.device)

    data_list = config.get_parsed_content("test::dataset::data")
    

    pre_transforms = config.get_parsed_content("validate::preprocessing")
    
    val_ds = Dataset(data=data_list, transform=pre_transforms)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=4, shuffle=False)
    
    post_process = config.get_parsed_content("validate::postprocessing")
    base_net_config = config.get_parsed_content("train::trainer::network")

    if args.use_prior:
            
        model = AnatomyGuidedSegResNet(
            spatial_dims=base_net_config.spatial_dims,
            init_filters=base_net_config.init_filters,
            in_channels=base_net_config.in_channels,
            out_channels=2,
            dropout_prob=base_net_config.dropout_prob,
            blocks_down=base_net_config.blocks_down,
            blocks_up=base_net_config.blocks_up,
        ).to(device)
    else:
        model = base_net_config.to(device)

    print(f"loading weights: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    #metrics
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    iou_metric = MeanIoU(include_background=False, reduction="mean")
    hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean")

    save_dir = None
    
    #saving path
    save_path = "csv_inference_results" 
    os.makedirs(save_path, exist_ok=True)
    csv_path = os.path.join(save_path, f"{args.name}_per_case_metrics.csv")
    
    if args.save_preds:
        save_dir = os.path.join(os.path.dirname(args.model_path), "predictions_npy")
        os.makedirs(save_dir, exist_ok=True)
        print(f"saving in {save_dir}")
        if args.use_prior:
            os.makedirs(os.path.join(save_dir, "features"), exist_ok=True)


    
    per_case_rows = []  # will store dicts for CSV
    
    dices,ious,hd = [],[],[]
    roi = config.get_parsed_content("validate::inferer").roi_size
    sw_bs = config.get_parsed_content("validate::inferer").sw_batch_size
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)
            batch["image"] = inputs
            batch["label"] = labels

            if args.use_prior:
                prior = batch["prior"].to(device)
                confidence = batch["confidence"].to(device)
                batch["prior"] = prior
                batch["confidence"] = confidence
                if args.over_conf:
                    confidence = torch.ones_like(prior)
                    #prior = torch.zeros_like(prior)
                elif args.zero_conf:
                    confidence = torch.zeros_like(prior)

                x = torch.cat([inputs, prior, confidence], dim=1)
            else:
                x = inputs

            preds = sliding_window_inference(x, roi, sw_bs, model)
            batch["pred"] = preds

            raw_list = decollate_batch(batch)
            
            post_list = [post_process(d) for d in raw_list]

            val_outputs = [d["pred"].cpu() for d in post_list]
            val_labels  = [d["label"].cpu() for d in post_list]

            # global
            dice_metric = DiceMetric(include_background=False, reduction="mean")
            iou_metric  = MeanIoU(include_background=False, reduction="mean")
            hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean")

            # for each case
            dice_case = DiceMetric(include_background=False, reduction="none")
            iou_case  = MeanIoU(include_background=False, reduction="none")
            hd95_case = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="none")


            dice_metric(val_outputs, val_labels)
            iou_metric(val_outputs, val_labels)
            hd95_metric(val_outputs, val_labels)

            dice_case(val_outputs, val_labels)
            iou_case(val_outputs, val_labels)
            hd95_case(val_outputs, val_labels)

            dice_vals = dice_case.aggregate()
            iou_vals  = iou_case.aggregate()
            hd_vals   = hd95_case.aggregate()

            dice_case.reset()
            iou_case.reset()
            hd95_case.reset()

            for j, post_d in enumerate(post_list):
                raw_d = raw_list[j]
                case_id = raw_d.get("case_id", f"sample_{i}_{j}")

                dices.append(float(dice_vals[j].item()))
                ious.append(float(iou_vals[j].item()))
                hd.append(float(hd_vals[j].item()))
                
                per_case_rows.append({
                    "case_id": case_id,
                    "dsc": float(dice_vals[j].item()),
                    "jsc": float(iou_vals[j].item()),
                    "hd95": float(hd_vals[j].item())
                })


            if args.save_preds:
                for idx, post_d in enumerate(post_list):
                    raw_d = raw_list[idx]
                    fname = raw_d.get("case_id", f"sample_{i}_{idx}")

                    # saving segmentations
                    pred_np = post_d["pred"].cpu().numpy() 
                    seg = np.argmax(pred_np, axis=0).astype(np.uint8)

                    np.save(
                        os.path.join(save_dir, f"{fname}_seg.npy"),
                        seg
                    )


                    img = post_d["image"].cpu().numpy()
                    img = img[0]                      

                    np.save(
                        os.path.join(save_dir, f"{fname}_img.npy"),
                        img
                    )

                    print(
                        f"Saved {fname}: img {img.shape}, seg {seg.shape}"
                    )


            print(f"Sample {i+1}/{len(val_loader)} processed", end="\r")

    # saving csv
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "dsc", "jsc", "hd95"]
        )
        writer.writeheader()
        for row in per_case_rows:
            writer.writerow(row)

    print(f"metrics saved to {csv_path}")
    
    print(np.mean(dices))
    print(np.mean(ious))
    print(np.mean(hd))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, required=False)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--use_prior", action="store_true")
    parser.add_argument("--over_conf", action="store_true")
    parser.add_argument("--zero_conf", action="store_true")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--file_pattern", type=str, default="*.npy")
    parser.add_argument("--image_folder", type=str, default="volumes")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_preds", action="store_true")
    parser.add_argument("--name", type=str, required=True)

    args = parser.parse_args()
    run_inference(args)
        