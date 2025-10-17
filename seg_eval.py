import os
import sys

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.transforms import SaveImaged, AsDiscrete
from monai.data import decollate_batch

from data import get_eval_loader
from engine import DefaultEvaluator, parse_args_and_launch
from metrics import DiceScoreMetric, ConfMatMetric, AUROCMetric
from prob_aggregator import ProbabilityAggregator
from utils import name_with_key_formatter, get_filename_from_meta, load_config, ensure_sequence
import pandas as pd


class SegEvaluator(DefaultEvaluator):
    def __init__(self, cfg, only_predict: bool = False, **kwargs):
        super().__init__(cfg, **kwargs)
        self.only_predict = only_predict
        self.prob_aggregator = ProbabilityAggregator(cfg.eval.prob_aggregator)
        self.category_names = self.eval_loader.category_names
        self.num_classes = self.cfg.model.num_classes
        # Expand single-logit binary model to 2 classes internally
        if self.num_classes == 1:
            self.num_classes = 2
        assert self.num_classes == len(self.category_names["SEG"]), \
            f"Number of classes ({self.num_classes}) does not match number of segmentation category names ({len(self.category_names['SEG'])})"
        self.post_pred_transform = AsDiscrete(argmax=True, to_onehot=self.num_classes)
        self.skip_saving_classes = ensure_sequence(self.cfg.eval.skip_saving_classes)
        # If only predicting, drop all metrics to avoid any aggregation work
        if self.only_predict:
            self.metrics = []

    def _logits_to_seg_probs(self, volume_logits):
        if self.cfg.model.num_classes == 1:
            prob_pos = torch.sigmoid(volume_logits)
            prob_neg = 1 - prob_pos
            return torch.cat([prob_neg, prob_pos], dim=1)
        return F.softmax(volume_logits, dim=1)

    def _seg_probs_to_cls_probs(self, volume_probs_seg):
        return self.prob_aggregator.get_aggregated_probs(
            volume_probs_seg.permute(0, 2, 3, 4, 1)
        )

    @classmethod
    def build_eval_loader(cls, cfg, logger, device, debug):
        return get_eval_loader(cfg, logger, device, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            DiceScoreMetric(name="Dice", category_names=category_names["SEG"]),
            ConfMatMetric(name="ConfMat", category_names=category_names["CLS"],
                          metric_name=["f1_score", "precision", "recall", "accuracy"]),
            AUROCMetric(name="AUROC", category_names=category_names["CLS"]),
        ]

    def _save_batch_results(self, batch_data, volume_probs_seg, volume_preds_seg, volume_probs_cls):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, 'volume_preds.csv')
        batch_size = len(batch_data['image'])

        # Only access/save ground-truth mask when available and not in only-predict mode
        has_mask = (not self.only_predict) and ("mask" in batch_data)
        is_single_channel_mask = batch_data['mask'][0].shape[0] == 1 if has_mask else False

        # Prepare keys for saving
        saver_keys = ["image"]
        if has_mask and is_single_channel_mask:
            saver_keys.append("mask")
        for c in range(self.num_classes):
            if c in self.skip_saving_classes:
                continue
            saver_keys.extend([f"prob_{c}", f"pred_{c}"])
            if has_mask and not is_single_channel_mask:
                saver_keys.append(f"mask_{c}")

        saver = SaveImaged(
            keys=saver_keys,
            meta_keys=None,
            meta_key_postfix="meta_dict",
            output_postfix="",
            output_dir=output_dir,
            output_ext=".nii.gz",
            output_name_formatter=name_with_key_formatter,
            data_root_dir=self.cfg.dataset.data_dir,
            separate_folder=False,
            print_log=False
        )

        rows = []
        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            probs_i = torch.Tensor(volume_probs_seg[i])
            preds_i = torch.Tensor(volume_preds_seg[i])
            image_i = torch.Tensor(batch_data["image"][i])
            if has_mask:
                mask_i = torch.Tensor(batch_data['mask'][i])  # (C_or_1, ...)

            sample_dict = {
                "image": image_i,
                "image_meta_dict": {**meta_dict_img, "key": "image"}
            }
            if has_mask and is_single_channel_mask:
                sample_dict["mask"] = mask_i
                sample_dict["mask_meta_dict"] = {**meta_dict_img, "key": "mask"}

            for c in range(self.num_classes):
                if c in self.skip_saving_classes:
                    continue
                cat_name = self.category_names["SEG"][c]
                sample_dict[f"prob_{c}"] = probs_i[c:c + 1]
                sample_dict[f"prob_{c}_meta_dict"] = {**meta_dict_img, "key": f"prob_{cat_name}"}
                sample_dict[f"pred_{c}"] = preds_i[c:c + 1]
                sample_dict[f"pred_{c}_meta_dict"] = {**meta_dict_img, "key": f"pred_{cat_name}"}
                if has_mask and not is_single_channel_mask:
                    mask_c = mask_i[c:c + 1].to(torch.uint8)
                    sample_dict[f"mask_{c}"] = mask_c
                    sample_dict[f"mask_{c}_meta_dict"] = {**meta_dict_img, "key": f"mask_{cat_name}"}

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

            volume_preds_seg = torch.stack([
                self.post_pred_transform(probs)
                for probs in decollate_batch(volume_probs_seg)
            ])

        # Save predictions if requested
        if self.output_results:
            self._save_batch_results(batch_data, volume_probs_seg, volume_preds_seg, volume_probs_cls)

        # If only predicting, skip all metric computations
        if self.only_predict:
            return

        labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)  # Shape: (B, 1, H, W, D)

        num_cls_classes = len(self.category_names["CLS"])

        volume_preds_cls = torch.argmax(volume_probs_cls, dim=1)
        volume_preds_cls = F.one_hot(volume_preds_cls, num_classes=num_cls_classes)
        labels_one_hot = F.one_hot(labels, num_classes=num_cls_classes)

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


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SegEvaluator(
        cfg, debug=args.debug, output_results=True, ckpt_path=args.ckpt_path,
        only_predict=args.only_predict, no_progress=args.no_progress)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


def seg_eval_additional_args(parser):
    parser.add_argument(
        "--only-predict",
        action="store_true",
        help="If set, only perform prediction and save results without computing metrics."
    )

if __name__ == "__main__":
    parse_args_and_launch(main, seg_eval_additional_args)  # pragma: no cover
