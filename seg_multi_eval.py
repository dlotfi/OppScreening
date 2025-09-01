import torch
from monai.transforms import AsDiscrete
from monai.utils import Average

from engine import parse_args_and_launch
from seg_eval import SegEvaluator
from utils import load_config, NameValuePair


class SegMultiLabelEvaluator(SegEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        assert cfg.eval.binary_category, \
            "binary_category must be True for SegMultiLabelEvaluator."
        self.post_pred_transform = AsDiscrete(threshold=self.cfg.eval.threshold)
        self.skip_saving_channels = []  # Save all channels

    def get_main_metric_name_value(self, metrics_data) -> NameValuePair:
        main_metric = self.metrics[0]  # DiceScoreMetric
        target_class_index = self.cfg.eval.target_class_index
        return main_metric.get_name_value(
            metrics_data[main_metric.name], average = Average.NONE, category_index=target_class_index)

    def _logits_to_seg_probs(self, volume_logits):
        return torch.sigmoid(volume_logits)

    def _seg_probs_to_cls_probs(self, volume_probs_seg):
        # Aggregate only target ROI into binary classification distribution
        target_class_index = self.cfg.eval.target_class_index
        target_probs = volume_probs_seg[:, target_class_index:target_class_index + 1]
        volume_probs_seg = torch.cat([1 - target_probs, target_probs], dim=1)  # (B,2,H,W,D)
        return self.prob_aggregator.get_aggregated_probs(
            volume_probs_seg.permute(0, 2, 3, 4, 1)
        )


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SegMultiLabelEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
