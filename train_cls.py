import logging

import torch

from data import ShenzhenTrainDataLoader, ShenzhenEvalDataLoader, get_shenzhen_categories
from engine import DefaultTrainer, default_argument_parser, launch
from evaluator_cls import Evaluator
from utils import load_config, setup_logger, average_stats


class Trainer(DefaultTrainer):

    @classmethod
    def build_logger(cls, cfg):
        log_filter = logging.Filter()
        # Suppress MONAI warning:
        # Num foregrounds 0, Num backgrounds #, unable to generate class balanced samples, setting `pos_ratio` to 0.
        log_filter.filter = lambda rec: \
            (rec.levelname != "WARNING" or "Num foregrounds 0," not in rec.getMessage())
        return setup_logger(cfg.run_dir, name="Train", log_filter=log_filter)

    @classmethod
    def build_train_loader(cls, cfg, logger, seed, debug):
        return ShenzhenTrainDataLoader(cfg, logger, seed, debug)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return ShenzhenEvalDataLoader(cfg, logger, debug, split=cfg.eval.split)

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model, metrics):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return Evaluator(cfg, debug, output_results=False, logger=logger, seed=seed, device=device,
                         eval_loader=eval_loader, model=model, metrics=metrics)

    @classmethod
    def build_metrics(cls, cfg):
        return Evaluator.build_metrics(cfg)

    def get_train_batch_stats(self, batch_data):
        batch_stats = super().get_train_batch_stats(batch_data)
        labels = batch_data['label']
        label_counts = torch.bincount(labels, minlength=self.cfg.model.num_classes)
        category_names = get_shenzhen_categories(
            self.cfg.dataset.categories, self.cfg.train.binary_category)
        label_stats = {}
        for i, count in enumerate(label_counts):
            label_stats[category_names[i]] = count.item()
        batch_stats['label_stats'] = label_stats
        return batch_stats

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats_str = super().format_stats_for_log(stats_list)
        stats = average_stats(stats_list)
        label_stats = stats['label_stats']
        label_stats_str = ", ".join(f"{k}: {v:.1f}" for k, v in label_stats.items())
        stats_str += f" Label-Stats: ({label_stats_str})"
        return stats_str


def main(args):
    cfg = load_config(args.config_file, args.opts)

    if args.eval_only:
        evaluator = Evaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
        evaluator.logger.log_params(cfg, args)
        evaluator.evaluate()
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
