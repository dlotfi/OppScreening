import _suppress_warnings
from engine import DefaultTrainer, parse_args_and_launch
from seg_eval import SegEvaluator
from seg_multi_eval import SegMultiLabelEvaluator
from utils import load_config


class SegTrainer(DefaultTrainer):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, label_key='mask', **kwargs)

    @classmethod
    def _build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        eval_loader = cls._build_eval_loader(cfg, logger, device, debug)
        evaluator_class = SegMultiLabelEvaluator if cfg.eval.multi_label_segmentation else SegEvaluator
        return evaluator_class(
            cfg, logger=logger, debug=debug, seed=seed, device=device, model=model, no_progress=no_progress,
            output_results=False, eval_loader=eval_loader)

def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = SegTrainer(cfg, debug=args.debug, no_progress=args.no_progress)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
