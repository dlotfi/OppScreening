import os

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.transforms import SaveImaged, AsDiscrete
from monai.data import decollate_batch

from data import get_eval_loader
from engine import DefaultEvaluator, DiceScoreMetric


class SegEvaluator(DefaultEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            DiceScoreMetric(name="Dice", category_names=category_names, include_background=True)
        ]

    def _predict_patch(self, inputs):
        # Inputs are volume patches of shape: (B*b, C, h, w, d)
        # where b = sliding window batch size, C = number of input channels, and h, w, d = patch dimensions
        logits = self.model(inputs)  # Shape: (B*b, N, h, w, d), N = num_classes
        return logits

    def _save_batch_results(self, batch_data, volume_logits):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)

        # Post-processing for saving: convert to discrete masks and move to CPU
        post_pred = AsDiscrete(argmax=True, to_onehot=None)

        batch_size = len(batch_data['image'])

        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)

            # Process and save prediction
            pred_tensor = post_pred(volume_logits[i])
            pred_meta = {**meta_dict_img, "key": "pred"}
            save_dict_pred = {"pred": pred_tensor, "pred_meta_dict": pred_meta}

            saver = SaveImaged(
                keys=["pred"],
                meta_keys=None,
                meta_key_postfix="meta_dict",
                output_postfix="",
                output_dir=output_dir,
                output_ext=".nii.gz",
                separate_folder=False,
                print_log=False,
                resample=False,
                mode='nearest',  # Use nearest for segmentation masks
            )
            saver(save_dict_pred)

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluates a batch of 3D CT volumes.

        Args:
            batch_data (dict): Dictionary containing 'image', 'label', and 'mask' keys.
        """
        images = batch_data['image'].to(self.device)  # Shape: (B, C, H, W, D)
        labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)  # Shape: (B, 1, H, W, D)
        # masks = labels.view(-1, 1, 1, 1, 1) * masks  # Shape: (B, 1, H, W, D)

        # Post-processing for metric calculation
        # For Dice metric, we need class indices or one-hot.
        post_pred = AsDiscrete(argmax=True, to_onehot=self.cfg.model.num_classes)

        with torch.amp.autocast(self.device.type):
            # Perform sliding window inference to get the segmentation mask for the entire volume
            volume_logits = sliding_window_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self._predict_patch,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Use Gaussian weighting for smoother predictions
            )  # Shape: (B, N, H, W, D), where N = number of classes

            for metric in self.metrics:
                if metric.require_binarized_pred:
                    volume_preds = torch.stack([
                        post_pred(logit)
                        for logit in decollate_batch(volume_logits)
                    ])
                    metric.accumulate(volume_preds, masks)
                else:
                    volume_probs = F.softmax(volume_logits, dim=1)
                    metric.accumulate(volume_probs, masks)

        if self.output_results:
            # Decollate for saving individual files
            volume_logits_decollated = decollate_batch(volume_logits)
            self._save_batch_results(batch_data, volume_logits_decollated)
