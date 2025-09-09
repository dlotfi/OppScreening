import _suppress_warnings
import torch

from data import get_eval_loader
from engine import DefaultTrainer, parse_args_and_launch
from cls_eval import ClsEvaluator
from utils import load_config, average_stats


class ClsTrainer(DefaultTrainer):
    def __init__(self, cfg, debug, label_key="label", **kwargs):
        super().__init__(cfg, debug, label_key=label_key, **kwargs)
        assert cfg.task == "Classification", f"Task should be 'Classification', got '{cfg.task}'"

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return get_eval_loader(cfg, logger, debug, split=cfg.eval.split)

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return ClsEvaluator(cfg, debug, output_results=False, logger=logger, seed=seed,
                            device=device, eval_loader=eval_loader, model=model)

    def get_train_batch_stats(self, batch_data):
        batch_stats = super().get_train_batch_stats(batch_data)
        labels = batch_data['label']
        label_counts = torch.bincount(labels, minlength=self.cfg.model.num_classes)
        label_stats = {}
        for i, count in enumerate(label_counts):
            label_stats[self.train_loader.category_names["CLS"][i]] = count.item()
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
    trainer = ClsTrainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
