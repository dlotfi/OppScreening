import cc3d
import fastremap
import numpy as np
import torch
import torch.nn.functional as F
import monai.transforms as mt
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch

from engine import DiceScoreMetric, ConfMatMetric, AUROCMetric, parse_args_and_launch
from seg_eval import SegEvaluator
from utils import load_config


class SuPreMEvaluator(SegEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        self.target_class_index = cfg.eval.target_class_index
        self.num_instances = cfg.eval.num_instances or 1
        self.instance_area_least = cfg.eval.instance_area_least or 100

    def _post_process(self, mask):
        """
        Post-process the mask tensor to extract the top-k largest connected components for each channel.
        """
        processed_channels = []
        npy_mask = mask.cpu().numpy()
        for i in range(mask.shape[0]):
            # Extract the top-k largest connected components
            out_mask_channel = self.extract_topk_largest_candidates(
                npy_mask[i], self.num_instances, self.instance_area_least)
            # Convert back to tensor and append
            processed_channels.append(
                torch.tensor(out_mask_channel, dtype=torch.uint8, device=mask.device))
        # Stack the processed channels
        return torch.stack(processed_channels, dim=0)

    @staticmethod
    def extract_topk_largest_candidates(npy_mask, organ_num, area_least=0):
        ## npy_mask: w, h, d
        ## organ_num: the maximum number of connected component
        out_mask = np.zeros(npy_mask.shape, np.uint8)
        t_mask = npy_mask.copy()
        SuPreMEvaluator.keep_topk_largest_connected_object(
            t_mask, organ_num, area_least, out_mask, 1)

        return out_mask

    @staticmethod
    def keep_topk_largest_connected_object(npy_mask, k, area_least, out_mask, out_label):
        labels_out = cc3d.connected_components(npy_mask, connectivity=26)
        areas = {}
        for label, extracted in cc3d.each(labels_out, binary=True, in_place=True):
            areas[label] = fastremap.foreground(extracted)
        candidates = sorted(areas.items(), key=lambda item: item[1], reverse=True)

        for i in range(min(k, len(candidates))):
            if candidates[i][1] > area_least:
                out_mask[labels_out == int(candidates[i][0])] = out_label

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        images = batch_data['image'].to(self.device)
        labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)

        # Post-processing for metric calculation
        # For Dice metric, we need class indices or one-hot.
        num_classes = 2
        # post_pred = mt.Compose([
        #     mt.AsDiscrete(threshold=0.5),
        #     mt.Lambda(lambda x: self._post_process(x))
        # ])
        post_pred = mt.AsDiscrete(threshold=0.5)

        with torch.amp.autocast(self.device.type):
            volume_logits = sliding_window_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self.model,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Use Gaussian weighting for smoother predictions
            )  # Shape: (B, N, H, W, D), where N = 32
            # The model outputs logits, apply sigmoid to get probabilities
            volume_probs = torch.sigmoid(volume_logits)

            # Extract the target class probability and the ground truth mask for it
            target_probs = volume_probs[:, self.target_class_index:self.target_class_index + 1]

            # For AUROC and ConfMat, we need the probabilities
            volume_probs_seg = torch.cat([1 - target_probs, target_probs], dim=1)  # Shape: (B, N, H, W, D), where N = 2
            # print("volume_probs_seg shape:", volume_probs_seg.shape)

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
    evaluator = SuPreMEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
