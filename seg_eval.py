import os

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.transforms import SaveImaged, AsDiscrete
from monai.data import decollate_batch

from data import get_eval_loader
from engine import DefaultEvaluator, DiceScoreMetric, ConfMatMetric, AUROCMetric, parse_args_and_launch
from prob_aggregator import ProbabilityAggregator
from utils import name_with_key_formatter, get_filename_from_meta, load_config
import pandas as pd


class SegEvaluator(DefaultEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        self.prob_aggregator = ProbabilityAggregator(cfg.eval.prob_aggregator)
        self.category_names = self.eval_loader.category_names
        self.multi_label = cfg.eval.multi_label_segmentation
        self.num_classes = self.cfg.model.num_classes
        # Expand single-logit binary model to 2 classes internally
        if self.num_classes == 1:
            self.num_classes = 2
        assert self.num_classes == len(self.category_names["SEG"]), \
            f"Number of classes ({self.num_classes}) does not match number of segmentation category names ({len(self.category_names['SEG'])})"
        assert not self.multi_label or cfg.eval.binary_category, \
            "Multi-Label evaluator only supports binary category classification."
        if self.multi_label:
            self.post_pred_transform = AsDiscrete(threshold=self.cfg.eval.threshold)
            self.skip_saving_channels = [] # Save all channels
        else:
            self.post_pred_transform = AsDiscrete(argmax=True, to_onehot=self.num_classes)
            self.skip_saving_channels = [0]  # Skip background by default

    def _logits_to_seg_probs(self, volume_logits):
        if self.multi_label:
            return torch.sigmoid(volume_logits)
        elif self.cfg.model.num_classes == 1:
            prob_pos = torch.sigmoid(volume_logits)
            prob_neg = 1 - prob_pos
            return torch.cat([prob_neg, prob_pos], dim=1)
        else:
            return F.softmax(volume_logits, dim=1)

    def _seg_probs_to_cls_probs(self, volume_probs_seg):
        if self.multi_label:
            # Aggregate only target ROI into binary classification distribution
            target_class_index = self.cfg.eval.target_class_index
            target_probs = volume_probs_seg[:, target_class_index:target_class_index + 1]
            volume_probs_seg = torch.cat([1 - target_probs, target_probs], dim=1)  # (B,2,H,W,D)

        return self.prob_aggregator.get_aggregated_probs(
            volume_probs_seg.permute(0, 2, 3, 4, 1)
        )

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            DiceScoreMetric(name="Dice", category_names=category_names["SEG"]),
            ConfMatMetric(name="ConfMat", category_names=category_names["CLS"],
                          metric_name=["f1_score", "precision", "recall", "accuracy"]),
            AUROCMetric(name="AUROC", category_names=category_names["CLS"]),
        ]

    def _save_batch_results(self, batch_data, volume_probs_seg, volume_preds_seg, volume_probs_cls,
                            save_extra_keys=('image', 'mask')):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, 'volume_preds.csv')
        save_extra_keys = [key for key in save_extra_keys or [] if key in batch_data]
        batch_size = len(batch_data['image'])

        saver_keys = []
        for c in range(self.num_classes):
            if c in self.skip_saving_channels:
                continue
            saver_keys.extend([f"prob_{c}", f"pred_{c}"])
        saver_keys.extend(save_extra_keys)

        saver = SaveImaged(
            keys=saver_keys,
            meta_keys=None,
            meta_key_postfix="meta_dict",
            output_postfix="",
            output_dir=output_dir,
            output_ext=".nii.gz",
            output_name_formatter=name_with_key_formatter,
            separate_folder=False,
            print_log=False
        )

        rows = []
        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            probs_i = torch.Tensor(volume_probs_seg[i])
            preds_i = torch.Tensor(volume_preds_seg[i])

            sample_dict = {}
            for c in range(self.num_classes):
                if c in self.skip_saving_channels:
                    continue
                cat_name = self.category_names["SEG"][c]
                sample_dict[f"prob_{c}"] = probs_i[c:c + 1]
                sample_dict[f"prob_{c}_meta_dict"] = {**meta_dict_img, "key": f"{cat_name}_prob"}
                sample_dict[f"pred_{c}"] = preds_i[c:c + 1]
                sample_dict[f"pred_{c}_meta_dict"] = {**meta_dict_img, "key": f"{cat_name}_pred"}

            for key in save_extra_keys:
                sample_dict[key] = torch.Tensor(batch_data[key][i])
                sample_dict[f"{key}_meta_dict"] = {**meta_dict_img, "key": key}

            saver(sample_dict)
            filename = os.path.basename(get_filename_from_meta(meta_dict_img))
            rows.append([filename] + volume_probs_cls[i].tolist())

        columns = ["File Name"] + self.category_names["CLS"]
        pd.DataFrame(rows, columns=columns).to_csv(
            csv_path, index=False, mode='a', header=not os.path.exists(csv_path))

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

        num_cls_classes = len(self.category_names["CLS"])

        with torch.amp.autocast(self.device.type):
            volume_logits = sliding_window_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self.model,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Use Gaussian weighting for smoother predictions
            )  # Shape: (B, N, H, W, D), where N = number of classes

            volume_probs_seg = self._logits_to_seg_probs(volume_logits)
            volume_probs_cls = self._seg_probs_to_cls_probs(volume_probs_seg)

            volume_preds_cls = torch.argmax(volume_probs_cls, dim=1)
            volume_preds_cls = F.one_hot(volume_preds_cls, num_classes=num_cls_classes)
            labels_one_hot = F.one_hot(labels, num_classes=num_cls_classes)

            volume_preds_seg = torch.stack([
                self.post_pred_transform(probs)
                for probs in decollate_batch(volume_probs_seg)
            ])

            for metric in self.metrics:
                if isinstance(metric, DiceScoreMetric):
                    if metric.require_binarized_pred:
                        metric.accumulate(volume_preds_seg, masks)
                    else:
                        metric.accumulate(volume_probs_seg, masks)
                elif isinstance(metric, (ConfMatMetric, AUROCMetric)):
                    if metric.require_binarized_pred:
                        metric.accumulate(volume_preds_cls, labels_one_hot)
                    else:
                        metric.accumulate(volume_probs_cls, labels_one_hot)

            if self.output_results:
                self._save_batch_results(batch_data, volume_probs_seg, volume_preds_seg, volume_probs_cls)


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SegEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
