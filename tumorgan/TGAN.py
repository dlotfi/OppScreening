import random
from typing import Sequence
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.metrics import compute_dice
from torch import nn

from utils import Config, set_requires_grad
from .utils import get_predefined_texture, synthesize_tumor, vol_gaussian_blur, compute_dice_loss, compute_bce_loss


class TGAN(nn.Module):
    def __init__(self, cfg, logger,
                 netG, netD, netSeg,
                 gen_organs: Sequence[int],
                 mask_mapping: Sequence[int] | None = None,
                 seg_mapping: Sequence[int] | None = None,
                 seg_multi_label: bool = False,
                 qc_threshold: float = 0.7,
                 seg_disc_loss: str = 'L1'):
        super(TGAN, self).__init__()
        self.cfg = Config(cfg)
        self.logger = logger
        self.mask_mapping = mask_mapping
        self.seg_mapping = seg_mapping
        self.seg_multi_label = seg_multi_label
        self.qc_threshold = qc_threshold
        self.gen_organs = gen_organs
        self.seg_disc_loss = seg_disc_loss

        # Generator
        self.netG = netG
        self.model_infererG = partial(
            sliding_window_inference,
            roi_size=self.cfg.eval.sw_patch_size,
            sw_batch_size=self.cfg.eval.sw_batch_size,
            predictor=self.netG,
            overlap=self.cfg.eval.sw_overlap,
        )

        # Discriminator
        self.netD = netD

        # Segmentation-based Discriminator
        self.netSeg = netSeg
        if self.netSeg is not None:
            self.netSeg.eval()
            # freeze netSeg parameters
            set_requires_grad(self.netSeg, False)
            # unwrap from DDP if needed - frozen models don't need gradient sync
            self.netSeg = self.netSeg.module if hasattr(self.netSeg, 'module') else self.netSeg

            def _predictor(x):
                return self._adapt_seg_probs(self.netSeg(x))

            self.model_infererSeg = partial(
                sliding_window_inference,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=_predictor,
                overlap=self.cfg.eval.sw_overlap,
            )

        # defined by CVPR 2023 paper
        self.textures = []
        # sigma_as = [3, 6, 9, 12, 15]
        # sigma_bs = [4, 7]
        sigma_as = [3]
        sigma_bs = [4]
        predefined_texture_shape = tuple(self.cfg.preprocess.predefined_texture_shape or (420, 300, 320))
        self.logger.info("Begin generate predefined texture.")
        for sigma_a in sigma_as:
            for sigma_b in sigma_bs:
                texture = get_predefined_texture(predefined_texture_shape, sigma_a, sigma_b)
                self.textures.append(texture)
        self.logger.info("All predefined texture have generated.")

    def forward(self, image, label, mode):
        label = self._adapt_mask(label)

        if mode == "losses_G":
            self.netG.train()
            self.netD.eval()
            # Freeze discriminator
            # set_requires_grad(self.netD, False)

            # 1. Generate difference
            difference = self.netG(image)
            # difference = F.sigmoid(difference)
            difference = F.tanh(difference)

            # fake_label: organ 1, real tumor 2, fake tumor 3
            fake_image, fake_label = self._synthesize(image, label, difference)

            # 2. Discriminator: fake_tumor or real_tumor
            fake_loss = self._compute_fake_loss(fake_image, fake_label, mode)

            # 3. Segmentation for Discriminator
            seg_loss, seg_logits = self._compute_discri_loss(fake_image, fake_label)

            with torch.no_grad():
                # Calculate Dice ACC of the generated tumors for monitoring
                dices_acc = self._compute_dices_acc(seg_logits, fake_label)
                # Calculate per-sample proportions of the generated tumors for monitoring
                proportions = self._turing_test(image, label, fake_image, fake_label, seg_logits)[2]

            return fake_loss, seg_loss, dices_acc, proportions

        if mode == "losses_D":
            self.netD.train()
            self.netG.eval()
            # Unfreeze discriminator
            # set_requires_grad(self.netD, True)

            # 1. Generate fake tumor, without gradients
            with torch.no_grad():
                difference = self.netG(image)
                # difference = F.sigmoid(difference)
                difference = F.tanh(difference)
                fake_image, fake_label = self._synthesize(image, label, difference)

            loss_D = self._compute_fake_loss(fake_image, fake_label, mode)
            return loss_D

        if mode == "generate":
            self.netG.eval()
            with torch.no_grad():
                difference = self.model_infererG(image)
                # difference = F.sigmoid(difference)
                difference = F.tanh(difference)
                # fake_label: organ 1, real tumor 2, fake tumor 3
                fake_image, fake_label = self._synthesize(image, label, difference)

                # If only generating synthetic tumors without quality control
                if self.model_infererSeg is None:
                    return fake_image, fake_label, None, None, None, None, None

                # We want to merge the segmentation results to select the tumors that passing the Turing test
                seg_logits = self.model_infererSeg(fake_image)
                new_image, new_label, proportions, qc_passed = self._turing_test(
                    image, label, fake_image, fake_label, seg_logits)

                # Calculate Dice ACC of the generated tumors for monitoring
                dices_acc = self._compute_dices_acc(seg_logits, fake_label)

            # fake_label: organ 1, real tumor 2, fake tumor 3
            # new_label: liver: 1, liver tumor: 2, pancreas: 3, pancreas tumor: 4, kidney: 5, kidney tumor: 6
            return fake_image, fake_label, new_image, new_label, dices_acc, proportions, qc_passed

        raise ValueError(f"Unsupported mode: {mode}")

    def combine_synthetic_mask(self, syn_mask, mask):
        """
        Combine synthetic tumor mask to real segmentation mask.
        Args:
            syn_mask: Tensor of shape (B, 1, X, Y, Z), synthetic mask from TGAN.
                liver 1, liver tumor 2, pancreas 3, pancreas tumor 4, kidney 5, kidney tumor 6
            mask: Tensor of shape (B, C, X, Y, Z), real segmentation mask from data-loader (C=1 if not multi-label)
        Returns:
            syn_mask_adapted: Tensor of shape (B, C, X, Y, Z), combined mask with tumors added
        """
        syn_mask_adapted = mask.clone()
        seg_mapping_tensor = torch.tensor(self.seg_mapping, device=mask.device)

        # Process each tumor type (2: liver tumor, 4: pancreas tumor, 6: kidney tumor)
        for tumor_label in [2, 4, 6]:
            # Find which channel(s) in the segmentation mask correspond to this tumor type
            tumor_channel_indices = torch.where(seg_mapping_tensor == tumor_label)[0]

            if len(tumor_channel_indices) == 0:
                # This tumor type is not in the segmentation mapping, skip it
                continue

            # Currently only support one channel per tumor type
            assert len(tumor_channel_indices) == 1, \
                f"Currently only one channel per tumor type is supported. Found {len(tumor_channel_indices)} " + \
                f"channels for tumor label {tumor_label}."

            tumor_channel_idx = tumor_channel_indices.item()

            # Create a mask for this specific tumor type from syn_mask
            tumor_mask = (syn_mask[:, 0, ...] == tumor_label)

            if self.seg_multi_label:
                # For multi-label, set the corresponding channel to 1 where tumors are present
                # Broadcasting will expand the scalar 1.0 to match the shape
                syn_mask_adapted[:, tumor_channel_idx, ...] = torch.where(
                    tumor_mask, 1, syn_mask_adapted[:, tumor_channel_idx, ...])
            else:
                # For single-channel, set the mask value to tumor_channel_idx where tumors are present
                syn_mask_adapted[:, 0, ...] = torch.where(
                    tumor_mask, tumor_channel_idx, syn_mask_adapted[:, 0, ...])

        return syn_mask_adapted

    def _synthesize(self, image, label, difference=None):
        """
        Synthesize tumors for a batch of images and labels.
        Args:
            image (torch.Tensor): The original ct volume of shape (B, 1, X, Y, Z)
            label (torch.Tensor): The original mask volume of shape (B, 1, X, Y, Z)
                7-class labels: liver 1, liver tumor 2, pancreas 3, pancreas tumor 4, kidney 5, kidney tumor 6
            difference (torch.Tensor): The intensity difference for tumor synthesis of shape (B, 1, X, Y, Z), optional
        Returns:
            new_images (torch.Tensor): The modified ct volume of shape (B, 1, X, Y, Z) with synthesized tumors
            new_labels(torch.Tensor): The modified mask volume of shape (B, 1, X, Y, Z) with synthesized tumor labels added.
                4-class labels: organ 1, real tumor 2, fake tumor 3
        """
        b, _, x, y, z = label.size()
        new_images, new_labels = [], []
        for i in range(b):
            img = image[i, 0, :, :, :].clone()
            # _trans_label converts 7-class label to 3-class label (organ 1, tumor 2)
            lab = self._trans_label(label[i, 0, :, :, :].clone())
            # diff = difference[i, 0, :, :, :] if difference is not None else None
            if difference is not None:
                difference = self._trans_diff(difference, label)
                diff = difference[i, 0, :, :, :]
                diff = vol_gaussian_blur(diff)
            else:
                diff = None

            # random select tumor types
            tumor_types = ['tiny', 'small', 'medium', 'large']
            tumor_prob = [0.25, 0.25, 0.25, 0.25]
            tumor_prob = np.array(tumor_prob)
            tumor_type = np.random.choice(tumor_types, p=tumor_prob.ravel())

            texture = random.choice(self.textures)
            img, lab = synthesize_tumor(volume_scan=img, mask_scan=lab, tumor_type=tumor_type, texture=texture, num_tumor=1, difference=diff)
            # lab: organ 1, real tumor 2, fake tumor 3

            new_images.append(img.unsqueeze(0).unsqueeze(0))
            new_labels.append(lab.unsqueeze(0).unsqueeze(0))

        new_images = torch.concat(new_images, dim=0).to(device=image.device)
        new_labels = torch.concat(new_labels, dim=0).to(device=label.device)

        return new_images, new_labels

    def _compute_fake_loss(self, fake_image, fake_label, mode='losses_G'):
        logits = self.netD(fake_image)
        logits = F.softmax(logits, dim=1)
        # 3 channels: 0, background. 1, real tumor. 2, fake tumor
        real_tumor_logit = logits[:, 1, :, :, :].unsqueeze(1)
        fake_tumor_logit = logits[:, 2, :, :, :].unsqueeze(1)

        fake_tumor_mask = fake_label.clone()
        fake_tumor_mask[fake_label != 3] = 0
        fake_tumor_mask[fake_label == 3] = 1

        real_tumor_mask = fake_label.clone()
        real_tumor_mask[fake_label != 2] = 0
        real_tumor_mask[fake_label == 2] = 1

        if mode == 'losses_G':
            # we want the real_tumor_logit to 1 when fake tumor: recognize fake tumor as real tumor
            loss = (real_tumor_logit * fake_tumor_mask).sum() / (fake_tumor_mask.sum() + 1e-6)
            # loss = - torch.log(loss + 1e-6)
            loss = (1 - loss)

        else:
            # mode == 'losses_D'
            # we want the fake_tumor_logit to 1 when fake tumor
            loss_fake = (fake_tumor_logit * fake_tumor_mask).sum() / (fake_tumor_mask.sum() + 1e-6)
            # loss_fake = - torch.log(loss_fake + 1e-6)
            loss_fake = 1 - loss_fake

            # we want the real_tumor_logit to 1 when real tumor
            loss_real = (real_tumor_logit * real_tumor_mask).sum() / (real_tumor_mask.sum() + 1e-6)
            # loss_real = - torch.log(loss_real + 1e-6)
            loss_real = 1 - loss_real

            loss = (loss_real + loss_fake)/2
            loss = loss

        return loss

    def _compute_discri_loss(self, fake_image, fake_label):
        # disciminate with seg
        seg_logits = self.netSeg(fake_image)
        # actually seg_logits is seg_probs, but I didn't change the name to keep consistent with the original code
        seg_logits = self._adapt_seg_probs(seg_logits)

        # Fake tumor mask
        fake_tumor_mask = fake_label.clone()
        fake_tumor_mask[fake_label != 3] = 0
        fake_tumor_mask[fake_label == 3] = 1

        # All tumor mask (real + fake)
        all_tumor_mask = fake_label.clone()
        all_tumor_mask[fake_label < 2] = 0
        all_tumor_mask[fake_label >= 2] = 1

        # compute seg loss
        # label: liver: 1, liver tumor: 2, pancreas: 3, pancreas tumor: 4, kidney: 5, kidney tumor: 6
        tumor_logit = seg_logits[:, 2, :, :, :] + seg_logits[:, 4, :, :, :] + seg_logits[:, 6, :, :, :]
        tumor_logit = tumor_logit.unsqueeze(1)

        # Select loss based on self.seg_disc_loss
        seg_dic_loss = self.seg_disc_loss.lower()
        if seg_dic_loss == 'l1':  # Original L1-style loss
            loss = (tumor_logit * fake_tumor_mask).sum() / (fake_tumor_mask.sum() + 1e-6)
            # loss = - torch.log(loss + 1e-6)
            loss = 1 - loss
        elif seg_dic_loss == 'dice':  # DICE loss
            loss = compute_dice_loss(tumor_logit, all_tumor_mask)
        elif seg_dic_loss == 'bce+dice':  # BCE + DICE loss
            bce_loss = compute_bce_loss(tumor_logit, all_tumor_mask)
            dice_loss = compute_dice_loss(tumor_logit, all_tumor_mask)
            loss = bce_loss + dice_loss
        else:
            raise ValueError(f"Unknown seg_disc_loss type: {self.seg_disc_loss}")

        return loss, seg_logits

    @staticmethod
    @torch.no_grad()
    def _compute_dices_acc(logits, fake_label):
        # seg logits 7 channels: 0: background, 1: liver, 2: liver tumor, 3: pancreas, 4: pancreas tumor, 5: kidney, 6: kidney tumor
        # fake label: organ 1, real tumor 2, fake tumor 3
        segs = logits.argmax(1, keepdim=True)
        segs = TGAN._trans_label(segs)
        # segs: background 0, organ 1, tumor 2

        # # tumor label
        tumor_label = fake_label.clone()
        # tumor_label[fake_label != 3] = 0
        # tumor_label[fake_label == 3] = 2
        tumor_label[fake_label < 2] = 0
        tumor_label[fake_label >= 2] = 2
        # tumor_label: background 0, tumor 2

        # compute_dice can handle single-channel class indices directly if num_classes is provided.
        # The classes are background (0), organ (1), and tumor (2).
        # With include_background=False, the output is for organ (index 0) and tumor (index 1).
        # Handle cases where both prediction and ground truth for a class are empty.
        # compute_dice with ignore_empty=False returns 1.0 in this case, which is desired.
        acc = compute_dice(
            y_pred=segs,
            y=tumor_label,
            include_background=False,
            ignore_empty=False,
            num_classes=3,
        )

        # We return the dice for the tumor class (index 1) for each image in the batch.
        return acc[:, 1]

    @torch.no_grad()
    def _turing_test(self, image, label, fake_image, fake_label, seg_logits):
        # seg logits 7 channels: 0: background, 1: liver, 2: liver tumor, 3: pancreas, 4: pancreas tumor, 5: kidney, 6: kidney tumor
        # seg -> organ/tumor prediction
        pred = seg_logits.argmax(1, keepdim=True)
        pred = TGAN._trans_label(pred)

        pred_tumor = (pred == 2)
        fake_tumor_mask = (fake_label == 3)

        # per-sample proportions
        b = fake_label.size(0)
        pass_volume = (fake_tumor_mask & pred_tumor).flatten(1).sum(dim=1).float()
        fake_volume = fake_tumor_mask.flatten(1).sum(dim=1).float().clamp_min(1e-6)
        proportions = pass_volume / fake_volume  # shape: (B,)

        # The fake tumors that passed the Turing test !!!
        qc_passed = proportions > self.qc_threshold
        pass_mask = qc_passed.view(b, 1, 1, 1, 1)

        trans_back_label = self._trans_label_back(label, fake_label)
        new_image = torch.where(pass_mask, fake_image, image)
        new_label = torch.where(pass_mask, trans_back_label, label)
        return new_image, new_label, proportions, qc_passed

    @staticmethod
    def _trans_label(label):
        # label: liver: 1, liver tumor: 2, pancreas: 3, pancreas tumor: 4, kidney: 5, kidney tumor: 6
        trans_label = label.clone()
        trans_label[label == 3] = 1
        trans_label[label == 5] = 1

        trans_label[label == 4] = 2
        trans_label[label == 6] = 2
        # trans_label: organ 1, tumor 2
        return trans_label

    @staticmethod
    def _trans_label_back(label, fake_label):
        # if class is 3, normal. if class is 7, as follows:
        # label: liver: 1, liver tumor: 2, pancreas: 3, pancreas tumor: 4, kidney: 5, kidney tumor: 6
        # fake_label: organ 1, real tumor 2, fake tumor 3
        # we want to trans the fake tumor to real tumor
        trans_label = label.clone()

        # fake tumor mask, if fake tumor mask, label add 1 --> from organ to tumor, e.g., kidney 5 --> kidney tumor 6
        fake_tumor_mask = fake_label.clone()
        fake_tumor_mask[fake_label == 3] = 1
        fake_tumor_mask[fake_label != 3] = 0

        trans_label = trans_label + 1
        output_label = trans_label * fake_tumor_mask + label * (1 - fake_tumor_mask)
        # label: liver: 1, liver tumor: 2, pancreas: 3, pancreas tumor: 4, kidney: 5, kidney tumor: 6
        return output_label

    def _trans_diff(self, difference, label):
        # Select what kind of tumors for generation: liver, panc, or kidney
        label_one_hot = TGAN._one_hot(label, nclass=7)
        lab = torch.concat([label_one_hot[:, idx, :, :, :].unsqueeze(1) for idx in self.gen_organs], dim=1)
        diff = (difference*lab).sum(1, keepdim=True)  # shape (B, 1, X, Y, Z)
        return diff

    @staticmethod
    def _one_hot(label, nclass=7):
        b, _, x, y, z = label.size()
        label_cp = label.clone()

        label_cp[label > nclass] = nclass
        label_cp = label_cp.view(b, 1, x*y*z)

        mask = torch.zeros(b, nclass+1, x*y*z).to(label.device)
        mask = mask.scatter_(1, label_cp.long(), 1).view(b, nclass+1, x, y, z).float()
        return mask[:, :-1, :, :, :]

    def _adapt_seg_probs(self, seg_logits):
        """
        Map logits to TGAN's 7-channel probabilities, ignore all non-tumor classes:
        0: background, 1: liver, 2: liver tumor, 3: pancreas, 4: pancreas tumor, 5: kidney, 6: kidney tumor

        Returns:
        - Tensor of shape (B, 7, ...), dtype=torch.float.
        """
        seg_probs = torch.sigmoid(seg_logits) if self.seg_multi_label else torch.softmax(seg_logits, dim=1)

        if self.seg_mapping is None:
            return seg_probs

        assert seg_probs.size(1) == len(self.seg_mapping), "Length of mapping must equal number of channels"
        assert any(t in self.seg_mapping for t in [2, 4, 6]), "Mapping must include at least one tumor target (2, 4, or 6)"

        b, _, *sp = seg_probs.shape

        # Collect indices per tumor target
        tumor_targets = {2: [], 4: [], 6: []}
        for i, target in enumerate(self.seg_mapping):
            if target in tumor_targets:
                tumor_targets[target].append(i)

        zeros = seg_probs.new_zeros((b, *sp))
        channels = []

        for t in range(7):
            idxs = tumor_targets.get(t, [])
            if len(idxs) == 0:
                channels.append(zeros)
                continue
            src = seg_probs[:, idxs, ...]  # (B, K, *sp)
            if self.seg_multi_label:
                # Union probability across mapped channels: 1 - ∏(1 - p)
                channels.append(1.0 - torch.prod((1.0 - src).clamp_min(1e-6), dim=1))
            else:
                # Sum probabilities from softmax classes that map to this target
                channels.append(src.sum(dim=1))

        out = torch.stack(channels, dim=1)  # (B, 7, *sp)
        return out

    def _adapt_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Convert mask from data-loader to TGAN's single-channel 7-class labels:
        0: background, 1: liver, 2: liver tumor, 3: pancreas, 4: pancreas tumor, 5: kidney, 6: kidney tumor

        Modes:
        - Single-channel (C == 1): treat values as source class ids; use mask_mapping as a lookup table.
        - Multi-label (C > 1): each channel i maps to a target class id; later channels override earlier ones on overlap.

        Returns:
        - Tensor of shape (B, 1, ...), dtype=torch.uint8.
        """
        if self.mask_mapping is None:
            return mask

        b, c, *sp = mask.shape
        out = torch.zeros((b, 1, *sp), device=mask.device, dtype=torch.uint8)

        # Single-channel: integer class ids -> direct lookup with clamping
        if c == 1:
            src_ids = mask[:, 0].to(dtype=torch.uint8)
            lookup_table = torch.as_tensor(self.mask_mapping, device=mask.device, dtype=torch.uint8)
            src_ids = src_ids.clamp(min=0, max=lookup_table.numel() - 1)
            out[:, 0] = lookup_table[src_ids]
            return out

        # Multi-label: one channel per source class
        assert c == len(self.mask_mapping), "Length of mask_mapping must equal number of channels for multi-label input"

        # Binarize channels for robust indexing
        is_float = mask.dtype.is_floating_point
        bin_mask = (mask > 0.5) if is_float else mask.bool()

        # Get unique, sorted, non-negative target labels to process them in order
        unique_targets = sorted([label for label in set(self.mask_mapping) if label >= 0])

        for target in unique_targets:
            # Find all source channel indices that map to the current target label
            src_indices = [i for i, target_label in enumerate(self.mask_mapping) if target_label == target]
            if not src_indices:
                continue
            # Combine masks from all corresponding source channels using a logical OR
            combined_mask = bin_mask[:, src_indices].any(dim=1)
            # Apply the target label. Later target labels will override earlier ones.
            out[:, 0][combined_mask] = int(target)

        return out

    def load_weights(self, weights):
        """
        Load a checkpoint into TGAN by remapping keys between:
          - 'module.net{G|D|Seg}.*'  (top-level DDP on TGAN)
          - 'net{G|D|Seg}.module.*'  (inner DDP on submodules)
          - 'net{G|D|Seg}.*'         (no DDP anywhere)
        """
        # 1) Extract a flat state_dict
        source_state_dict = weights["state_dict"] if "state_dict" in weights else weights

        # 2) Inspect current model layout
        target_keys = list(self.state_dict().keys())
        has_top_level_ddp = any(k.startswith("module.") for k in target_keys)
        has_inner_ddp = {
            "netG": any(k.startswith("netG.module.") or k.startswith("module.netG.module.") for k in target_keys),
            "netD": any(k.startswith("netD.module.") or k.startswith("module.netD.module.") for k in target_keys),
            "netSeg": any(k.startswith("netSeg.module.") or k.startswith("module.netSeg.module.") for k in target_keys),
        }

        def strip_top_level_module_prefix(key: str) -> str:
            # Remove leading 'module.' if present in the checkpoint key
            return key[7:] if key.startswith("module.") else key

        def align_inner_ddp_prefix(key: str, submodule: str) -> str:
            # Ensure inner '.module.' presence matches the current model for a given submodule
            with_inner = f"{submodule}.module."
            without_inner = f"{submodule}."
            if has_inner_ddp[submodule]:
                if key.startswith(without_inner) and not key.startswith(with_inner):
                    return with_inner + key[len(without_inner):]
            else:
                if key.startswith(with_inner):
                    return without_inner + key[len(with_inner):]
            return key

        # 3) Remap keys to current model layout
        remapped_state_dict = {}
        for key, value in source_state_dict.items():
            new_key = strip_top_level_module_prefix(key)

            # Keep only submodules belonging to TGAN
            if not (new_key.startswith("netG.") or new_key.startswith("netD.") or new_key.startswith("netSeg.")):
                continue

            new_key = align_inner_ddp_prefix(new_key, "netG")
            new_key = align_inner_ddp_prefix(new_key, "netD")
            new_key = align_inner_ddp_prefix(new_key, "netSeg")

            # Re-add top-level 'module.' if current TGAN is wrapped by DDP
            if has_top_level_ddp and not new_key.startswith("module."):
                new_key = "module." + new_key

            remapped_state_dict[new_key] = value

        # 4) Handle UNet3D-like output channel mismatch for netG
        netG_module = self.netG.module if hasattr(self.netG, 'module') else self.netG
        if hasattr(netG_module, 'out_tr'):
            current_model_state_dict = self.state_dict()
            netG_prefix = "netG."
            if has_top_level_ddp:
                netG_prefix = "module." + netG_prefix
            if has_inner_ddp["netG"]:
                netG_prefix += "module."

            final_conv_keys = [f"{netG_prefix}out_tr.final_conv.weight", f"{netG_prefix}out_tr.final_conv.bias"]

            for key in final_conv_keys:
                if key in remapped_state_dict and key in current_model_state_dict:
                    source_tensor = remapped_state_dict[key]
                    target_tensor = current_model_state_dict[key]
                    if source_tensor.shape != target_tensor.shape:
                        self.logger.warn(f"Shape mismatch for {key}: source {source_tensor.shape}, "
                                         f"target {target_tensor.shape}. Copying matching channels.")

                        s_channels = source_tensor.shape[0]
                        t_channels = target_tensor.shape[0]
                        min_channels = min(s_channels, t_channels)

                        with torch.no_grad():
                            new_tensor = target_tensor.clone()
                            new_tensor[:min_channels] = source_tensor[:min_channels]

                        remapped_state_dict[key] = new_tensor

        # 5) Load with strict=False to handle mismatches gracefully
        missing_keys, unexpected_keys = self.load_state_dict(remapped_state_dict, strict=False)
        self.logger.warn("Could not load model in strict mode." +
                         f" Missing keys: {missing_keys}" if missing_keys else "" +
                         f" Unexpected keys: {unexpected_keys}" if unexpected_keys else "")
