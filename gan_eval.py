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
        self.category_names = self.eval_loader.category_names
        self.num_classes = self.cfg.model.in_channels  # Number of input channels (e.g., segmentation masks)
        # Expand single-logit binary model to 2 classes internally
        if self.num_classes == 1:
            self.num_classes = 2
        assert self.num_classes == len(self.category_names["SEG"]), \
            f"Number of classes ({self.num_classes}) does not match number of segmentation category names ({len(self.category_names['SEG'])})"

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split, keep_meta=True)

    @classmethod
    def build_metrics(cls, cfg, category_names):
        return [
            ImageQualityMetric(name="ImageQuality")
        ]

    def _save_batch_results(self, batch_data, generated_images):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)
        batch_size = len(batch_data['image'])

        # Detect if mask is single-channel (multi-class) or multi-channel (multi-label)
        is_single_channel_mask = batch_data['mask'][0].shape[0] == 1

        # Prepare keys for saving
        saver_keys = ["image", 'generated_image']
        saver_keys.extend(
            ["mask"] if is_single_channel_mask else [f"mask_{c}" for c in range(self.num_classes)])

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
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            generated_image_i = torch.Tensor(generated_images[i])
            image_i = torch.Tensor(batch_data["image"][i])
            mask_i = torch.Tensor(batch_data['mask'][i])  # (C_or_1, ...)

            sample_dict = {
                'generated_image': generated_image_i,
                'generated_image_meta_dict': {**meta_dict_img, "key": "generated_image"},
                'image': image_i,
                'image_meta_dict': {**meta_dict_img, "key": "image"},
            }
            if is_single_channel_mask:
                sample_dict["mask"] = mask_i
                sample_dict["mask_meta_dict"] = {**meta_dict_img, "key": "mask"}
            else:
                for c in range(self.num_classes):
                    cat_name = self.category_names["SEG"][c]
                    mask_c = mask_i[c:c + 1].to(torch.uint8)
                    sample_dict[f"mask_{c}"] = mask_c
                    sample_dict[f"mask_{c}_meta_dict"] = {**meta_dict_img, "key": f"mask_{cat_name}"}

            saver(sample_dict)

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluate a batch of data with GAN model using sliding-window inference.
        """
        real_images = batch_data['image'].to(self.device)   # Reference real images
        masks = batch_data['mask'].to(self.device, dtype=real_images.dtype)          # Shape: (B, C, H, W, D)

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
