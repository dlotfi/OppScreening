import os
import torch
from monai.transforms import SaveImaged
from monai.inferers import sliding_window_inference

from data import get_eval_loader
from engine import DefaultEvaluator, parse_args_and_launch
from metrics import ImageQualityMetric
from utils import name_with_key_formatter, load_config


class GANEvaluator(DefaultEvaluator):
    def __init__(self, cfg, debug: bool, output_results: bool, **kwargs):
        super().__init__(cfg, debug, output_results, **kwargs)
        assert cfg.task == "GAN", f"Task should be 'GAN', got '{cfg.task}'"

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            ImageQualityMetric(name="ImageQuality")
        ]

    def _save_batch_results(self, batch_data, generated_images,
                            save_extra_keys=('image', 'mask')):
        """Save generated images and compute metrics"""
        if not self.output_results:
            return

        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)

        save_extra_keys = [key for key in save_extra_keys or [] if key in batch_data]
        batch_size = len(batch_data['image'])

        # Prepare keys for saving
        saver_keys = ['generated_image'] + save_extra_keys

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

        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)
            # Convert to regular Tensors (no embedded meta)
            generated_image_i = torch.Tensor(generated_images[i])

            sample_dict = {
                'generated_image': generated_image_i,
                'generated_image_meta_dict': {**meta_dict_img, "key": "generated_image"}
            }

            # Add extra keys
            for key in save_extra_keys:
                sample_dict[key] = torch.Tensor(batch_data[key][i])
                sample_dict[f"{key}_meta_dict"] = {**meta_dict_img, "key": key}

            saver(sample_dict)

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluate a batch of data with GAN model using sliding-window inference.
        """
        masks = batch_data['mask'].to(self.device)          # Shape: (B, C, H, W, D)
        real_images = batch_data['image'].to(self.device)   # Reference real images

        self.model.eval()

        with torch.amp.autocast(self.device.type):
            # Sliding-window synthesis (patch-based generation with blending)
            generated_images = sliding_window_inference(
                inputs=masks,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self.model,
                overlap=self.cfg.eval.sw_overlap,
                mode='gaussian'  # Gaussian weighting for smooth stitching
            )

        # Metrics (image quality vs real images)
        for metric in self.metrics:
            metric.accumulate(generated_images, real_images)

        if self.output_results:
            self._save_batch_results(batch_data, generated_images)



def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = GANEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
