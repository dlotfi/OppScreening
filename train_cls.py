import logging
import os
from functools import partial

import torch
import torch.nn.functional as F

from data import ShenzhenTrainDataLoader, ShenzhenEvalDataLoader
from engine import DefaultEvaluator, DefaultTrainer, default_argument_parser, launch, AUROCMetric, ConfMatMetric
from utils import load_config, sliding_patch_inference, setup_logger


class Evaluator(DefaultEvaluator):
    def __init__(self, cfg, debug, **kwargs):
        super().__init__(cfg, debug, **kwargs)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return ShenzhenEvalDataLoader(cfg, logger, debug, test_eval=True)

    @classmethod
    def build_metrics(cls, cfg):
        category_names = cfg.dataset.categories if not cfg.eval.binary_category else \
            ["Normal", "Abnormal"]
        return [
            AUROCMetric(name="AUROC", category_names=category_names),
            ConfMatMetric(name="ConfMat", category_names=category_names,
                          metric_name=["accuracy", "f1_score", "precision", "recall"]),
            AUROCMetric(name="Patch_AUROC", category_names=category_names),
            ConfMatMetric(name="Patch_ConfMat", category_names=category_names,
                          metric_name=["accuracy", "f1_score", "precision", "recall"]),
        ]

    def _get_patch_label(self, inputs, labels):
        # Assuming inputs are binary masks of shape: (B', 1, H', W', D')
        # where B' = sliding window batch size, and H', W', D' = patch dimensions
        input_volume = inputs[0].numel()
        all_except_batch = tuple(range(1, inputs.dim()))
        p_labels = torch.ge(
            torch.sum(inputs, dim=all_except_batch) / input_volume, self.cfg.eval.sw_patch_fg_threshold)
        p_labels = p_labels.to(self.device)
        return p_labels * labels  # Shape: (B')

    def _predict_patch(self, inputs):
        # Assuming inputs are volume patches of shape: (B', C, H', W', D')
        # where B' = sliding window batch size, C = number of input channels, and H', W', D' = patch dimensions
        logits = self.model(inputs)
        return logits  # Shape: (B', N)

    def _infer_volume_probs(self, patch_probs):
        # Assuming patch_probs are of shape: (B, P_b, N)
        # where B = batch size, P_b = P/B is the number of patches per sample, and N = number of classes
        # Infer volume predictions based on the average prediction probabilities of
        # all patches of each sample in the batch
        avg_probs = torch.mean(patch_probs, dim=1)  # Shape: (B, N)
        normalized = avg_probs / torch.sum(avg_probs, dim=1, keepdim=True)
        return normalized

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        """
        Evaluates a batch of 3D CT volumes.

        Args:
            batch_data (dict): Dictionary containing 'image' and 'label' keys.
        """
        images = batch_data['image'].to(self.device)  # Shape: (B, C, H, W, D)
        labels = batch_data['label'].to(self.device)  # Shape: (B)
        masks = batch_data['mask'].to(self.device)  # Shape: (B, 1, H, W, D)

        with torch.amp.autocast(self.device.type):
            # Perform sliding window inference to find the label of each patch
            patch_labels = sliding_patch_inference(
                inputs=masks,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=partial(self._get_patch_label, labels=labels),
                overlap=self.cfg.eval.sw_overlap
            ).squeeze(1)  # Shape: (P), where P = total number of patches
            # Perform sliding window inference to find model prediction for each patch
            patch_logits = sliding_patch_inference(
                inputs=images,
                roi_size=self.cfg.eval.sw_patch_size,
                sw_batch_size=self.cfg.eval.sw_batch_size,
                predictor=self._predict_patch,
                overlap=self.cfg.eval.sw_overlap
            ).squeeze(1)  # Shape: (P, N), where P = total number of patches and N = number of classes

            # Convert logits to probabilities using softmax
            patch_probs = F.softmax(patch_logits, dim=1)  # Shape: (P, N)
            if self.cfg.eval.binary_category and patch_probs.size(1) > 2:
                # Keep normal probability (index 0) and sum all abnormal probabilities (index 1+)
                abnormal_probs = torch.sum(patch_probs[:, 1:], dim=1, keepdim=True)  # Sum abnormal classes
                normal_probs = patch_probs[:, 0:1]  # Keep normal class probability
                # Combine into binary probabilities [normal, abnormal]
                patch_probs = torch.cat([normal_probs, abnormal_probs], dim=1)   # Shape: (P, 2)

            num_classes = patch_probs.size(1)
            batch_size = labels.size(0)

            # Get patch class predictions and patch_labels in one-hot format
            patch_preds = torch.argmax(patch_probs, dim=1)  # Shape: (P)
            patch_preds = F.one_hot(patch_preds, num_classes=num_classes)  # Shape: (P, N)
            patch_labels = F.one_hot(patch_labels, num_classes=num_classes)  # Shape: (P, N)

            volume_probs = self._infer_volume_probs(
                patch_probs.view(batch_size, -1, num_classes))  # Shape: (B, N)
            volume_preds = torch.argmax(volume_probs, dim=1)  # Shape: (B)
            volume_preds = F.one_hot(volume_preds, num_classes=num_classes)  # Shape: (B, N)
            labels = F.one_hot(labels, num_classes=num_classes)  # Shape: (B, N)

            for metric in self.metrics:
                if metric.name.startswith("Patch"):
                    # Compute patch-level metrics
                    if metric.require_binarized_pred:
                        metric.accumulate(patch_preds, patch_labels)
                    else:
                        metric.accumulate(patch_probs, patch_labels)
                else:
                    # Compute volume-level metrics
                    if metric.require_binarized_pred:
                        metric.accumulate(volume_preds, labels)
                    else:
                        metric.accumulate(volume_probs, labels)


class Trainer(DefaultTrainer):

    @classmethod
    def build_logger(cls, cfg):
        log_filter = logging.Filter()
        # Suppress MONAI warning:
        # Num foregrounds 0, Num backgrounds #, unable to generate class balanced samples, setting `pos_ratio` to 0.
        log_filter.filter = lambda rec: \
            (rec.levelname != "WARNING" or "Num foregrounds 0," not in rec.getMessage())
        return setup_logger(cfg.run_dir, log_filter=log_filter)

    @classmethod
    def build_train_loader(cls, cfg, logger, seed, debug):
        return ShenzhenTrainDataLoader(cfg, logger, seed, debug)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return ShenzhenEvalDataLoader(cfg, logger, debug)

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model, metrics):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return Evaluator(cfg, debug, logger=logger, seed=seed, device=device,
                         eval_loader=eval_loader, model=model, metrics=metrics)

    @classmethod
    def build_metrics(cls, cfg):
        category_names = cfg.dataset.categories if not cfg.eval.binary_category else \
            ["Normal", "Abnormal"]
        return [
            AUROCMetric(name="AUROC", category_names=category_names),
            ConfMatMetric(name="ConfMat", category_names=category_names,
                          metric_name=["accuracy", "f1_score"]),
            AUROCMetric(name="Patch_AUROC", category_names=category_names),
        ]


def main(args):
    cfg = load_config(args.config_file)
    if args.debug:
        os.environ["MONAI_DEBUG"] = "True"
    if cfg.deterministic_algorithms:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    if args.eval_only:
        evaluator = Evaluator(cfg, args.debug, ckpt_path=args.ckpt_path)
        evaluator.logger.log_params(cfg, args)
        evaluator.evaluate(log_results=True)
        return

    trainer = Trainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


def invoke_main() -> None:
    args = default_argument_parser().parse_args()
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    invoke_main()  # pragma: no cover
