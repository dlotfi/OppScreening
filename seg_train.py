import _suppress_warnings
from engine import DefaultTrainer, parse_args_and_launch
from seg_eval import SegEvaluator
from seg_multi_eval import SegMultiLabelEvaluator
from cls_train import ClsTrainer
from utils import load_config


class SegTrainer(ClsTrainer):
    def __init__(self, cfg, debug, **kwargs):
        super().__init__(cfg, debug, label_key="mask", **kwargs)
        assert cfg.task == "Segmentation", f"Task should be 'Segmentation', got '{cfg.task}'"

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        evaluator_class = SegMultiLabelEvaluator if cfg.eval.multi_label_segmentation else SegEvaluator
        return evaluator_class(cfg, debug, output_results=False, logger=logger, seed=seed,
                               device=device, eval_loader=eval_loader, model=model)

    def get_train_batch_stats(self, batch_data):
        return DefaultTrainer.get_train_batch_stats(self, batch_data)

    @classmethod
    def format_stats_for_log(cls, stats_list):
        return DefaultTrainer.format_stats_for_log(stats_list)


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = SegTrainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
