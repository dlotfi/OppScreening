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

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            DiceScoreMetric(name="Dice", category_names=category_names, include_background=True),
            ConfMatMetric(name="ConfMat", category_names=category_names,
                          metric_name=["f1_score", "precision", "recall", "accuracy"]),
            AUROCMetric(name="AUROC", category_names=category_names),
        ]

    def _save_batch_results(self, batch_data, volume_probs_seg, volume_probs_cls,
                            save_extra_keys=('image', 'mask')):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, 'volume_preds.csv')
        save_extra_keys = [key for key in save_extra_keys or [] if key in batch_data]

        num_classes = self.cfg.model.num_classes
        num_classes = 2 if num_classes == 1 else num_classes

        # Post-processing for saving: convert to discrete masks and move to CPU
        post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)

        batch_size = len(batch_data['image'])
        category_names = self.eval_loader.category_names
        assert num_classes == len(category_names), \
            f"Number of classes ({num_classes}) does not match number of categories ({len(category_names)})"

        saver_keys = []
        for c in range(1, num_classes):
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
            # Get all predicted class predictions except background (index 0)
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            prob_tensor = torch.Tensor(volume_probs_seg[i][1:])
            pred_tensor = torch.Tensor(post_pred(volume_probs_seg[i])[1:])

            # Create a dictionary with all class predictions and their meta dicts
            sample_dict = {}
            for c, cat_name in enumerate(category_names[1:], start=1):
                # Soft mask (probabilities)
                sample_dict[f"prob_{c}"] = prob_tensor[c - 1:c]
                sample_dict[f"prob_{c}_meta_dict"] = {
                    **meta_dict_img,
                    "key": f"{cat_name}_prob"
                }
                # Hard mask (predictions)
                sample_dict[f"pred_{c}"] = pred_tensor[c - 1:c]
                sample_dict[f"pred_{c}_meta_dict"] = {
                    **meta_dict_img,
                    "key": f"{cat_name}_pred"
                }

            for key in save_extra_keys:
                sample_dict[key] = torch.Tensor(batch_data[key][i])
                sample_dict[f"{key}_meta_dict"] = {
                    **meta_dict_img,
                    "key": key
                }

            saver(sample_dict)

            filename = os.path.basename(get_filename_from_meta(meta_dict_img))
            rows.append([filename] + volume_probs_cls[i].tolist())

        columns = ["File Name"] + category_names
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

        num_classes = self.cfg.model.num_classes
        num_classes = 2 if num_classes == 1 else num_classes

        # Post-processing for metric calculation
        # For Dice metric, we need class indices or one-hot.
        post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)

        with torch.amp.autocast(self.device.type):
            volume_logits = sliding_window_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self.model,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Use Gaussian weighting for smoother predictions
            )  # Shape: (B, N, H, W, D), where N = number of classes

            if self.cfg.model.num_classes == 1:
                # Binary classification with single logit output.
                # Apply sigmoid and construct 2-channel probabilities.
                prob_pos = torch.sigmoid(volume_logits)
                prob_neg = 1 - prob_pos
                volume_probs_seg = torch.cat([prob_neg, prob_pos], dim=1)
            else:
                volume_probs_seg = F.softmax(volume_logits, dim=1)

            # Get volume-level classification predictions
            volume_probs_cls = self.prob_aggregator.get_aggregated_probs(
                volume_probs_seg.permute(0, 2, 3, 4, 1))
            volume_preds_cls = torch.argmax(volume_probs_cls, dim=1)
            volume_preds_cls = F.one_hot(volume_preds_cls, num_classes=num_classes)
            labels_one_hot = F.one_hot(labels, num_classes=num_classes)

            for metric in self.metrics:
                if isinstance(metric, DiceScoreMetric):
                    if metric.require_binarized_pred:
                        volume_preds_seg = torch.stack([
                            post_pred(probs)
                            for probs in decollate_batch(volume_probs_seg)
                        ])
                        metric.accumulate(volume_preds_seg, masks)
                    else:
                        metric.accumulate(volume_probs_seg, masks)
                elif isinstance(metric, (ConfMatMetric, AUROCMetric)):
                    if metric.require_binarized_pred:
                        metric.accumulate(volume_preds_cls, labels_one_hot)
                    else:
                        metric.accumulate(volume_probs_cls, labels_one_hot)

            if self.output_results:
                self._save_batch_results(batch_data, volume_probs_seg, volume_probs_cls)


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SegEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
