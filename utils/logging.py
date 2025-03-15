import atexit
import functools
import logging
import os
import sys
import warnings

from monai.config import print_debug_info

from .comm import get_rank

DEFAULT_LOG_BUFFER_SIZE: int = 1024 * 1024  # 1MB


@functools.lru_cache()  # so that calling setup_logger multiple times won't add many handlers
def setup_logger(
    output=None,
    *,
    name=None,
    enable_propagation: bool = False,
    configure_stdout: bool = True,
    capture_warnings: bool = True,
    log_filter: logging.Filter | None = None,
    debug=False,
):
    """
    Initialize the logger and set its verbosity level to "DEBUG".

    Args:
        output (str): a file name or a directory to save log. If None, will not save log file.
            If ends with ".txt" or ".log", assumed to be a file name.
            Otherwise, logs will be saved to `output/log.txt`.
        name (str): the root module name of this logger
        enable_propagation (bool): whether to propagate logs to the parent logger.
        configure_stdout (bool): whether to configure logging to stdout.
        capture_warnings (bool): whether to capture warnings to the logger.
        log_filter (logging.Filter): a filter to apply to the logger.
        debug (bool): whether to enable debug level logging.


    Returns:
        logging.Logger: a logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = enable_propagation
    distributed_rank = get_rank()

    plain_formatter = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s", datefmt="%m/%d %H:%M:%S"
    )
    # stdout logging: master only
    if configure_stdout and distributed_rank == 0:
        ch = logging.StreamHandler(stream=sys.stdout)
        formatter = plain_formatter
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    # file logging: all workers
    if output is not None:
        if output.endswith(".txt") or output.endswith(".log"):
            filename = output
        else:
            filename = os.path.join(output, "log.txt")
        if distributed_rank > 0:
            filename = filename + f".rank{distributed_rank}"
        log_dir = os.path.dirname(filename)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        fh = logging.StreamHandler(_cached_log_stream(filename))
        fh.setFormatter(plain_formatter)
        logger.addHandler(fh)

    logger.log_params = lambda *args, **kwargs: _log_params(logger, *args, **kwargs)

    # Add the log filter
    if log_filter is not None:
        logger.addFilter(log_filter)

    # Capture warnings
    if capture_warnings:
        # Initialize logging to capture all warnings
        logging.captureWarnings(True)
        # By default, captured warnings go to the "py.warnings" logger
        warning_logger = logging.getLogger("py.warnings")
        if log_filter is not None:
            warning_logger.addFilter(log_filter)
        for handler in logger.handlers:
            warning_logger.addHandler(handler)
        warning_logger.setLevel(logging.WARNING)

    return logger


# cache the opened file object, so that different calls to `setup_logger`
# with the same file name can safely write to the same file.
@functools.lru_cache(maxsize=None)
def _cached_log_stream(filename):
    io = open(filename, "a", buffering=DEFAULT_LOG_BUFFER_SIZE)
    atexit.register(io.close)
    return io


def _log_params(logger, cfg, args=None, log_monai_cfg=True):
    def _log_dict(d, indent=0):
        longest_key = max(len(k) for k, v in d.items() if not isinstance(v, dict))
        for key, value in d.items():
            if isinstance(value, dict):
                logger.info(f"{' ' * indent}{key}:")
                _log_dict(value, indent + 4)
            else:
                logger.info(f"{' ' * indent}{key.ljust(longest_key)} = {value}")
    logger.info("=" * 40)
    if args is not None:
        _log_dict(vars(args))
        logger.info("-" * 40)
    _log_dict(cfg.to_dict())
    if log_monai_cfg:
        for h in logger.handlers:
            if h.stream.name != "<stdout>":
                print_debug_info(h.stream)
    logger.info("=" * 40)
