import os

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.transforms import SaveImaged, AsDiscrete
from monai.data import decollate_batch

from data import get_eval_loader
from engine import DefaultEvaluator, DiceScoreMetric
from utils import name_with_key_formatter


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

    def _save_batch_results(self, batch_data, volume_probs):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)

        # Post-processing for saving: convert to discrete masks and move to CPU
        post_pred = AsDiscrete(argmax=True, to_onehot=self.cfg.model.num_classes)

        batch_size = len(batch_data['image'])
        num_classes = volume_probs.size(1)
        category_names = self.eval_loader.category_names
        assert num_classes == len(category_names), \
            f"Number of classes ({num_classes}) does not match number of categories ({len(category_names)})"

        saver_keys = [f"pred_{c}" for c in range(1, num_classes)]
        saver = SaveImaged(
            keys=saver_keys,
            meta_keys=None,
            meta_key_postfix="meta_dict",
            output_postfix="",
            output_dir=output_dir,
            output_ext=".nii.gz",
            output_name_formatter=name_with_key_formatter,
            separate_folder=False,
            print_log=False,
            mode='nearest'
        )

        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)
            # Get all predicted class masks except background (index 0)
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            pred_tensor = torch.Tensor(post_pred(volume_probs[i])[1:])
            # Create a dictionary with all class predictions and their meta dicts
            sample_dict = {}
            for c, cat_name in enumerate(category_names[1:], start=1):
                sample_dict[f"pred_{c}"] = pred_tensor[c - 1:c]
                sample_dict[f"pred_{c}_meta_dict"] = {**meta_dict_img, "key": f"{cat_name}_pred"}
            saver(sample_dict)

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluates a batch of 3D CT volumes.

        Args:
            batch_data (dict): Dictionary containing 'image', 'label', and 'mask' keys.
        """
        images = batch_data['image'].to(self.device)  # Shape: (B, C, H, W, D)
        # labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)  # Shape: (B, 1, H, W, D)

        # Post-processing for metric calculation
        # For Dice metric, we need class indices or one-hot.
        post_pred = AsDiscrete(argmax=True, to_onehot=self.cfg.model.num_classes)

        with torch.amp.autocast(self.device.type):
            volume_logits = sliding_window_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self.model,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Use Gaussian weighting for smoother predictions
            )  # Shape: (B, N, H, W, D), where N = number of classes
            volume_probs = F.softmax(volume_logits, dim=1)

            for metric in self.metrics:
                if metric.require_binarized_pred:
                    volume_preds = torch.stack([
                        post_pred(probs)
                        for probs in decollate_batch(volume_probs)
                    ])
                    metric.accumulate(volume_preds, masks)
                else:
                    metric.accumulate(volume_probs, masks)

        if self.output_results:
            self._save_batch_results(batch_data, volume_probs)
