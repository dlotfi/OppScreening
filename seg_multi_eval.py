import torch
from monai.transforms import AsDiscrete
from monai.utils import Average

from engine import parse_args_and_launch
from seg_eval import SegEvaluator, seg_eval_additional_args
from utils import load_config, NameValuePair


class SegMultiLabelEvaluator(SegEvaluator):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.post_pred_transform = AsDiscrete(threshold=self.cfg.eval.threshold)
        self.target_class_index = self.cfg.dataset.roi_names.index(self.cfg.eval.target_class)

    def _get_main_metric_name_value(self, metrics_data) -> NameValuePair:
        main_metric = self.metrics[0]  # DiceScoreMetric
        return main_metric.get_name_value(
            metrics_data[main_metric.name], average = Average.NONE, category_index=self.target_class_index)

    def _logits_to_seg_probs(self, volume_logits):
        return torch.sigmoid(volume_logits)

    def _seg_probs_to_cls_probs(self, volume_probs_seg):
        # Aggregate only target ROI into binary classification distribution
        target_probs = volume_probs_seg[:, self.target_class_index:self.target_class_index + 1]
        volume_probs_seg = torch.cat([1 - target_probs, target_probs], dim=1)  # (B,2,H,W,D)
        return self.prob_aggregator.get_aggregated_probs(
            volume_probs_seg.permute(0, 2, 3, 4, 1)
        )


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SegMultiLabelEvaluator(
        cfg, debug=args.debug, output_results=True, ckpt_path=args.ckpt_path,
        only_predict=args.only_predict, no_progress=args.no_progress)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main, seg_eval_additional_args)  # pragma: no cover
