# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.

"""
This file contains components with some default boilerplate logic user may need
in training / testing. They will not work for everyone, but many users may find them useful.

The behavior of functions/classes in this file is subject to change,
since they are meant to represent the "common default behavior" people need in their projects.
"""

import argparse
import os
import sys


def default_argument_parser(epilog=None):
    """
    Create a parser with common arguments.

    Args:
        epilog (str): epilog passed to ArgumentParser describing the usage.

    Returns:
        argparse.ArgumentParser:
    """
    parser = argparse.ArgumentParser(
        epilog=epilog
        or f"""
Examples:

Run on single machine:
    $ {sys.argv[0]} --num-gpus 8 --config-file config.json

Run on multiple machines:
    (machine0)$ {sys.argv[0]} --machine-rank 0 --num-machines 2 --dist-url <URL> [--other-flags]
    (machine1)$ {sys.argv[0]} --machine-rank 1 --num-machines 2 --dist-url <URL> [--other-flags]
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Whether to run the code for debugging.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Whether to attempt to resume from the checkpoint path (if provided). "
        "See documentation of `DefaultTrainer.resume_or_load()` for what it means.",
    )
    parser.add_argument(
        "--ckpt-path",
        nargs="+",
        default=None,
        action=ParseCkptAction,
        metavar="PATH|KEY=PATH",
        help="Single checkpoint path (PATH) or multiple named checkpoints (KEY=PATH ...)."
    )
    parser.add_argument("--num-gpus", type=int, default=1, help="number of gpus *per machine*")
    parser.add_argument("--num-machines", type=int, default=1, help="total number of machines")
    parser.add_argument(
        "--machine-rank", type=int, default=0, help="the rank of this machine (unique per machine)"
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars in train/evaluate loops."
    )

    # PyTorch still may leave orphan processes in multi-gpu training.
    # Therefore we use a deterministic way to obtain port,
    # so that users are aware of orphan processes by seeing the port occupied.
    port = 2**15 + 2**14 + hash(os.getuid() if sys.platform != "win32" else 1) % 2**14
    parser.add_argument(
        "--dist-url",
        default="tcp://127.0.0.1:{}".format(port),
        help="initialization URL for pytorch distributed backend. See "
        "https://pytorch.org/docs/stable/distributed.html for details.",
    )
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. Use "path.to.the.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


class ParseCkptAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # values is a list because we use nargs='+'
        if len(values) == 1 and '=' not in values[0]:
            # Single path
            setattr(namespace, self.dest, values[0])
            return

        # Multiple key=value pairs
        ckpts = {}
        for item in values:
            if '=' not in item:
                raise argparse.ArgumentTypeError(
                    f"Invalid '{item}' for {option_string}. Use a single path OR key=value pairs."
                )
            key, path = item.split('=', 1)
            ckpts[key] = path
        setattr(namespace, self.dest, ckpts)
