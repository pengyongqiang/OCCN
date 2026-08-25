import argparse

import json
import os
from pathlib import Path
import torch

import numpy as np
from itertools import chain

from tqdm import tqdm, trange

import models.full_models as full_models
from models.features import MultimodalFeatures
from models.dataset import get_data_loader
from models.feature_transfer_nets import FeatureProjectionMLP, FeatureProjectionMLP_big

OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", Path(__file__).resolve().parent.parent)).resolve()
WORKSPACE_ROOT = OCCN_ROOT
full_models._DINO_CKPT = Path(os.environ.get("DINO_CKPT", OCCN_ROOT / "pretrained" / "dino_vitbase8_pretrain.pth"))
full_models._POINTMAE_CKPT = Path(os.environ.get("POINTMAE_CKPT", OCCN_ROOT / "pretrained" / "pointmae_pretrain.pth"))


def set_seeds(sid=115):
    np.random.seed(sid)

    torch.manual_seed(sid)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(sid)
        torch.cuda.manual_seed_all(sid)


def train_crossmodal_maps(args):

    set_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_name = f'{args.class_name}_{args.epochs_no}ep_{args.batch_size}bs'
    train_indices = None
    if args.train_indices_file:
        # MIIAD training can use split-specific normal subsets. The split file
        # may be a raw index list or the {"indices": [...]} format.
        with open(args.train_indices_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        train_indices = payload["indices"] if isinstance(payload, dict) and "indices" in payload else payload

    # Dataloader.
    train_loader = get_data_loader(
        "train",
        class_name=args.class_name,
        img_size=224,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        shuffle=True,
        max_items=args.max_train_items,
        indices=train_indices,
    )
    
    # Frozen RGB and 3D feature extractors.
    feature_extractor = MultimodalFeatures()

    # Lightweight bidirectional feature-level normal mappings.
    CFM_2Dto3D = FeatureProjectionMLP(in_features = 768, out_features = 1152)
    CFM_3Dto2D = FeatureProjectionMLP(in_features = 1152, out_features = 768)

    optimizer = torch.optim.Adam(params = chain(CFM_2Dto3D.parameters(), CFM_3Dto2D.parameters()))

    CFM_2Dto3D.to(device), CFM_3Dto2D.to(device)

    metric = torch.nn.CosineSimilarity(dim = -1, eps = 1e-06)

    for epoch in trange(args.epochs_no, desc = f'Training cross-modal normality maps.'):

        epoch_cos_sim_3Dto2D, epoch_cos_sim_2Dto3D = [], []

        # ------------ [Training Loop] ------------ #
        # * Return (rgb_img, organized_pc, depth_map_3channel), global_label.
        for (rgb, pc, _), _ in tqdm(train_loader, desc = f'Extracting feature from class: {args.class_name}.'):
            rgb, pc = rgb.to(device), pc.to(device)

            # Make cross-modal maps trainable.
            CFM_2Dto3D.train(), CFM_3Dto2D.train()

            if args.batch_size == 1:
                rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
            else:
                rgb_patches = []
                xyz_patches = []

                for i in range(rgb.shape[0]):
                    rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb[i].unsqueeze(dim=0), pc[i].unsqueeze(dim=0))

                    rgb_patches.append(rgb_patch)
                    xyz_patches.append(xyz_patch)

                rgb_patch = torch.stack(rgb_patches, dim=0)
                xyz_patch = torch.stack(xyz_patches, dim=0)
            
            # Predictions.
            rgb_feat_pred = CFM_3Dto2D(xyz_patch)
            xyz_feat_pred = CFM_2Dto3D(rgb_patch)

            # Invalid 3D tokens correspond to empty projected regions and should
            # not supervise either mapping direction.
            xyz_mask = (xyz_patch.sum(axis = -1)  == 0)
            
            loss_2Dto3D = 1 - metric(xyz_feat_pred[~xyz_mask], xyz_patch[~xyz_mask]).mean()
            loss_3Dto2D = 1 - metric(rgb_feat_pred[~xyz_mask], rgb_patch[~xyz_mask]).mean()
            
            cos_sim_3Dto2D, cos_sim_2Dto3D = 1 - loss_3Dto2D.cpu(), 1 - loss_2Dto3D.cpu()

            epoch_cos_sim_3Dto2D.append(cos_sim_3Dto2D), epoch_cos_sim_2Dto3D.append(cos_sim_2Dto3D)

            if torch.isnan(loss_3Dto2D) or torch.isinf(loss_3Dto2D) or torch.isnan(loss_2Dto3D) or torch.isinf(loss_2Dto3D):
                exit()

            # Optimization.
            if not torch.isnan(loss_3Dto2D) and not torch.isinf(loss_3Dto2D) and not torch.isnan(loss_2Dto3D) and not torch.isinf(loss_2Dto3D):
                
                optimizer.zero_grad()

                loss_3Dto2D.backward(), loss_2Dto3D.backward()

                optimizer.step()

    # Model saving.
    directory = f'{args.checkpoint_savepath}/{args.class_name}'

    if not os.path.exists(directory):
        os.makedirs(directory)

    torch.save(CFM_2Dto3D.state_dict(), os.path.join(directory, 'CFM_2Dto3D_' + model_name + '.pth'))
    torch.save(CFM_3Dto2D.state_dict(), os.path.join(directory, 'CFM_3Dto2D_' + model_name + '.pth'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Train OCCN cross-modal normality maps on a dataset.')

    parser.add_argument('--dataset_path', default = './datasets/mvtec3d', type = str, 
                        help = 'Dataset path.')

    parser.add_argument('--checkpoint_savepath', default = str(OCCN_ROOT / 'checkpoints' / 'mvtec3d_0pct_50ep'), type = str, 
                        help = 'Where to save the model checkpoints.')
    
    parser.add_argument('--class_name', default = None, type = str, choices = ["bagel", "cable_gland", "carrot", "cookie", "dowel", "foam", "peach", "potato", "rope", "tire",
                                                                               'CandyCane', 'ChocolateCookie', 'ChocolatePraline', 'Confetto', 'GummyBear', 'HazelnutTruffle', 'LicoriceSandwich', 'Lollipop', 'Marshmallow', 'PeppermintCandy'],
                        help = 'Category name.')
    
    parser.add_argument('--epochs_no', default = 50, type = int,
                        help = 'Number of epochs used to train the cross-modal maps.')

    parser.add_argument('--batch_size', default = 4, type = int,
                        help = 'Batch dimension. Usually 16 is around the max.')
    parser.add_argument('--max_train_items', default = None, type = int,
                        help = 'Optional cap on normal training images for controlled experiments.')
    parser.add_argument('--train_indices_file', default = None, type = str,
                        help = 'Optional JSON list or {"indices": [...]} selecting training samples.')
    parser.add_argument('--seed', default = 115, type = int,
                        help = 'Optimization seed. Released mapping checkpoints use seed 115; MIIAD split/evaluation seed is 42.')
    
    args = parser.parse_args()
    train_crossmodal_maps(args)
