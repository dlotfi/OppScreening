import os
from functools import partial

import pandas as pd
import torch
import torch.nn.functional as F
from monai.transforms import SaveImaged, Transform

from data import ShenzhenEvalDataLoader, get_shenzhen_categories
from engine import DefaultEvaluator, AUROCMetric, ConfMatMetric
from patch_aggregator import PatchAggregator
from utils import sliding_patch_inference, get_filename_from_meta


class Evaluator(DefaultEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        self.patch_aggregator = PatchAggregator(cfg.eval.patch_aggregator)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return ShenzhenEvalDataLoader(cfg, logger, debug, split="TEST", keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg):
        category_names = get_shenzhen_categories(cfg.dataset.categories, cfg.eval.binary_category)
        return [
            # Using patch-level f1-score macro average as main metric (for model selection)
            ConfMatMetric(name="Patch_ConfMat", category_names=category_names, value_avg="macro",
                          metric_name=["f1_score", "precision", "recall", "accuracy"]),
            AUROCMetric(name="Patch_AUROC", category_names=category_names),
            ConfMatMetric(name="ConfMat", category_names=category_names,
                          metric_name=["f1_score", "precision", "recall", "accuracy"]),
            AUROCMetric(name="AUROC", category_names=category_names),
        ]

    def _get_patch_label(self, inputs, labels):
        # Assuming inputs are binary masks of shape: (B*b, 1, h, w, d) and labels are binary labels of shape: (B)
        # where b = sliding window batch size, and h, w, d = patch dimensions
        input_volume = inputs[0].numel()
        all_except_batch = tuple(range(1, inputs.dim()))
        p_labels = torch.gt(
            inputs.sum(dim=all_except_batch) / input_volume, self.cfg.eval.sw_patch_fg_threshold)  # Shape: (B*b)
        p_labels = p_labels.view(labels.size(0), -1) * labels  # Shape: (B, b)
        return p_labels.view(-1)  # Shape: (B*b)

    def _predict_patch(self, inputs):
        # Assuming inputs are volume patches of shape: (B*b, C, h, w, d)
        # where b = sliding window batch size, C = number of input channels, and h, w, d = patch dimensions
        logits = self.model(inputs)
        return logits  # Shape: (B*b, N)

    def _save_batch_results(self, batch_data, patch_labels, patch_probs, volume_probs):
        category_names = get_shenzhen_categories(
            self.cfg.dataset.categories, self.cfg.eval.binary_category)

        def custom_name_formatter(metadict: dict, saver: Transform):
            subject = get_filename_from_meta(metadict)
            key_name = metadict["key"]
            return {"subject": f"{subject}", "idx": key_name}

        output_dir = os.path.join(self.cfg.run_dir, "results")
        csv_path = os.path.join(output_dir, 'volume_preds.csv')
        num_classes = volume_probs.size(-1)
        assert num_classes == len(category_names), \
            f"Number of classes ({num_classes}) does not match number of category names ({len(category_names)})"

        # Convert to regular Tensors (no embedded meta).
        patch_labels = torch.Tensor(patch_labels)
        patch_probs = torch.Tensor(patch_probs)

        # Dynamically create separate keys for each label and probability channel
        saver_keys = []
        for c in range(num_classes):
            saver_keys.append(f"label_{c}")
            saver_keys.append(f"prob_{c}")

        saver = SaveImaged(
            keys=saver_keys,
            meta_keys=None,
            meta_key_postfix="meta_dict",
            output_postfix="",
            output_dir=output_dir,
            output_ext=".nii.gz",
            output_name_formatter=custom_name_formatter,
            separate_folder=False,
            print_log=False,
        )

        batch_size = patch_labels.shape[0]
        rows = []

        for i in range(batch_size):
            meta_dict = dict(batch_data['image'][i].meta)
            sample_dict = {}
            for c, cat_name in enumerate(category_names):
                # Create a separate meta for each channel
                label_meta = {**meta_dict, "key": f"{cat_name}_label"}
                prob_meta = {**meta_dict, "key": f"{cat_name}_prob"}
                sample_dict[f"label_{c}"] = patch_labels[i][..., c]
                sample_dict[f"label_{c}_meta_dict"] = label_meta
                sample_dict[f"prob_{c}"] = patch_probs[i][..., c]
                sample_dict[f"prob_{c}_meta_dict"] = prob_meta
            saver(sample_dict)
            filename = os.path.basename(get_filename_from_meta(meta_dict))
            rows.append([filename] + volume_probs[i].tolist())

        columns = ["File Name"] + category_names
        pd.DataFrame(rows, columns=columns).to_csv(
            csv_path, index=False, mode='a', header=not os.path.exists(csv_path))

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluates a batch of 3D CT volumes.

        Args:
            batch_data (dict): Dictionary containing 'image' and 'label' keys.
        """
        images = batch_data['image'].to(self.device)  # Shape: (B, C, H, W, D)
        labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)  # Shape: (B, 1, H, W, D)

        with torch.amp.autocast(self.device.type):
            # Perform sliding window inference to find the label of each patch
            patch_labels = sliding_patch_inference(
                inputs=masks,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=partial(self._get_patch_label, labels=labels),
                overlap=self.cfg.eval.sw_overlap
            ).squeeze(-1)  # Shape: (B, H_p, W_p, D_p), where H_p, W_p, D_p = number of patches in each dimension
            # Perform sliding window inference to find model prediction for each patch
            patch_logits = sliding_patch_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self._predict_patch,
                overlap=self.cfg.eval.sw_overlap
            )  # Shape: (B, H_p, W_p, D_p, N), where N = number of classes

            # Convert logits to probabilities using softmax
            patch_probs = F.softmax(patch_logits, dim=-1)  # Shape: (B, H_p, W_p, D_p, N)
            if self.cfg.eval.binary_category and patch_probs.size(1) > 2:
                # Keep normal probability (index 0) and sum all abnormal probabilities (index 1+)
                abnormal_probs = torch.sum(patch_probs[..., 1:], dim=-1, keepdim=True)  # Sum abnormal classes
                normal_probs = patch_probs[..., 0:1]  # Keep normal class probability
                # Combine into binary probabilities [normal, abnormal]
                patch_probs = torch.cat([normal_probs, abnormal_probs], dim=-1)  # Shape: (B, H_p, W_p, D_p, 2)

            num_classes = patch_probs.size(-1)

            # Get patch class predictions and patch_labels in one-hot format
            patch_preds = torch.argmax(patch_probs, dim=-1)  # Shape: (B, H_p, W_p, D_p)
            patch_preds = F.one_hot(patch_preds, num_classes=num_classes)  # Shape: (B, H_p, W_p, D_p, N)
            patch_labels = F.one_hot(patch_labels, num_classes=num_classes)  # Shape: (B, H_p, W_p, D_p, N)

            volume_probs = self.patch_aggregator.get_volume_probs(patch_probs)  # Shape: (B, N)
            volume_preds = torch.argmax(volume_probs, dim=1)  # Shape: (B)
            volume_preds = F.one_hot(volume_preds, num_classes=num_classes)  # Shape: (B, N)
            labels = F.one_hot(labels, num_classes=num_classes)  # Shape: (B, N)

            for metric in self.metrics:
                if metric.name.startswith("Patch"):
                    # Compute patch-level metrics
                    if metric.require_binarized_pred:
                        metric.accumulate(patch_preds.view(-1, num_classes), patch_labels.view(-1, num_classes))
                    else:
                        metric.accumulate(patch_probs.view(-1, num_classes), patch_labels.view(-1, num_classes))
                else:
                    # Compute volume-level metrics
                    if metric.require_binarized_pred:
                        metric.accumulate(volume_preds, labels)
                    else:
                        metric.accumulate(volume_probs, labels)
        if self.output_results:
            self._save_batch_results(batch_data, patch_labels, patch_probs, volume_probs)
