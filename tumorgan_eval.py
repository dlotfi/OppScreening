import _suppress_warnings
import os

import torch
from monai.transforms import SaveImaged

from engine import DefaultEvaluator, parse_args_and_launch
from metrics import CumulativeMetric
from models import build_model
from tumorgan import TGAN
from utils import name_with_key_formatter, load_config


class TumorGANEvaluator(DefaultEvaluator):
    def __init__(self, cfg, only_generate: bool = False, **kwargs):
        super().__init__(cfg, keys=["Gen", "Seg_Disc"], **kwargs)
        assert len(self.cfg.model.Gen.organs) == self.cfg.model.Gen.num_classes, \
            "The number of generator's output channels must match the number of target organs."
        self.only_generate = only_generate
        if only_generate:
            self.tgan = TGAN(
                cfg,
                netG=self.model["Gen"],
                netD=None,
                netSeg=None,
                logger=self.logger,
                mask_mapping=self.cfg.dataset.tgan_mapping,
                gen_organs=self.cfg.model.Gen.organs,
            )
        else:
            self.tgan = TGAN(
                cfg,
                netG=self.model["Gen"],
                netD=None,
                netSeg=self.model["Seg_Disc"],
                logger=self.logger,
                mask_mapping=self.cfg.dataset.tgan_mapping,
                seg_mapping=self.cfg.model.Seg_Disc.tgan_mapping,
                seg_multi_label=self.cfg.model.Seg_Disc.multi_label,
                gen_organs=self.cfg.model.Gen.organs,
            )
        self.category_names = self.eval_loader.category_names
        self.num_classes = len(self.category_names["SEG"])

    @classmethod
    def _build_model(cls, cfg):
        return {
            'Gen': build_model(cfg.model.Gen, cfg.deterministic_algorithms),
            'Seg_Disc': build_model(cfg.model.Seg_Disc, cfg.deterministic_algorithms) if cfg.model.Seg_Disc else None,
        }

    @classmethod
    def _build_metrics(cls, cfg, category_names):
        return [CumulativeMetric(name="Segmentation_Dice")]

    def _save_batch_results(self, batch_data, generated_images, generated_labels):
        output_dir = os.path.join(self.cfg.run_dir, "results")
        os.makedirs(output_dir, exist_ok=True)
        batch_size = len(batch_data['image'])

        # Detect if mask is single-channel (multi-class) or multi-channel (multi-label)
        is_single_channel_mask = batch_data['mask'][0].shape[0] == 1

        # Prepare keys for saving
        saver_keys = ["image", 'generated_image', 'generated_label']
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
            data_root_dir=self.cfg.dataset.data_dir,
            separate_folder=False,
            print_log=False
        )

        for i in range(batch_size):
            meta_dict_img = dict(batch_data['image'][i].meta)
            # Convert to regular Tensors (no embedded meta), otherwise saver will ignore provided metadata.
            generated_image_i = torch.Tensor(generated_images[i])
            generated_label_i = torch.Tensor(generated_labels[i])
            image_i = torch.Tensor(batch_data["image"][i])
            mask_i = torch.Tensor(batch_data['mask'][i])  # (C_or_1, ...)

            sample_dict = {
                'generated_image': generated_image_i,
                'generated_image_meta_dict': {**meta_dict_img, "key": "generated_image"},
                'generated_label': generated_label_i,
                'generated_label_meta_dict': {**meta_dict_img, "key": "generated_label"},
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
    def _evaluate_batch(self, batch_data):
        image = batch_data["image"].to(self.device)
        mask = batch_data["mask"].to(self.device)

        with torch.amp.autocast(self.device.type):
            b, _, x, y, z = image.size()

            fake_image, fake_label, _, _, dices_acc, proportions, _ = \
                self.tgan(image, mask, mode='generate')

            if self.output_results:
                self._save_batch_results(batch_data, fake_image, fake_label)

            if not self.only_generate:
                for metric in self.metrics:
                    if metric.name == "Segmentation_Dice":
                        metric.accumulate(dices_acc.unsqueeze(1))
                    elif metric.name == "QC_Proportion":
                        metric.accumulate(proportions.unsqueeze(1))
                    else:
                        raise NotImplementedError(f"The value of metric '{metric.name}' is not available.")


def main(args):
    cfg = load_config(args.config_file, args.opts)
    evaluator = TumorGANEvaluator(
        cfg, debug=args.debug, output_results=True, ckpt_path=args.ckpt_path,
        only_generate=args.only_generate, no_progress=args.no_progress)
    evaluator.logger.log_params(cfg, args)
    evaluator.evaluate()


def tumorgan_eval_additional_args(parser):
    parser.add_argument(
        "--only-generate",
        action="store_true",
        help="If set, only generate images and save results without computing metrics."
    )

if __name__ == "__main__":
    parse_args_and_launch(main, tumorgan_eval_additional_args)  # pragma: no cover
