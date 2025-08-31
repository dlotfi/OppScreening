import cc3d
import fastremap
import numpy as np
import torch

from engine import parse_args_and_launch
from seg_multi_eval import SegMultiLabelEvaluator
from utils import load_config


class SuPreMEvaluator(SegMultiLabelEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        self.num_instances = cfg.eval.num_instances or 1
        self.instance_area_least = cfg.eval.instance_area_least or 100
        # self.post_pred_transform = mt.Compose([
        #     mt.AsDiscrete(threshold=self.cfg.eval.threshold),
        #     mt.Lambda(lambda x: self._post_process(x))
        # ])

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

def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = SuPreMEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
