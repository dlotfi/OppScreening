from engine import default_argument_parser, launch
from seg_evaluator import SegEvaluator
from cls_train import ClsTrainer
from utils import load_config


class SegTrainer(ClsTrainer):
    def __init__(self, cfg, debug, **kwargs):
        super().__init__(cfg, debug, label_key="mask", **kwargs)

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return SegEvaluator(cfg, debug, output_results=True, logger=logger, seed=seed,
                            device=device, eval_loader=eval_loader, model=model)


def main(args):
    cfg = load_config(args.config_file, args.opts)

    if args.eval_only:
        evaluator = SegEvaluator(cfg, args.debug, output_results=True, ckpt_path=args.ckpt_path)
        evaluator.logger.log_params(cfg, args)
        evaluator.evaluate()
        return

    trainer = SegTrainer(cfg, args.debug)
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
