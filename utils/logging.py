import atexit
import functools
import logging
import os
import sys
import warnings

from monai.config import print_config

from .comm import get_rank

DEFAULT_LOG_BUFFER_SIZE: int = 1024 * 1024  # 1MB


class DefaultLogFilter(logging.Filter):
    def filter(self, record):
        if record.levelno == logging.WARNING:
            # Suppress MONAI warning:
            # Num foregrounds 0, Num backgrounds #, unable to generate class balanced samples, setting `pos_ratio` to 0.
            if "Num foregrounds 0," in record.getMessage():
                return False
        return True


@functools.lru_cache()  # so that calling setup_logger multiple times won't add many handlers
def setup_logger(
    output=None,
    *,
    name=None,
    enable_propagation: bool = False,
    configure_stdout: bool = True,
    capture_warnings: bool = True,
    log_filter: logging.Filter | None = DefaultLogFilter(),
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
        log_filter (logging.Filter): a filter to apply to the logger.


    Returns:
        logging.Logger: a logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = enable_propagation
    distributed_rank = get_rank()

    # Capture warnings
    if capture_warnings:
        def custom_warning_handler(message, category, filename, lineno, file=None, line=None):
            log_message = f"{filename}:{lineno}: {category.__name__}: {message}"
            logger.warning(log_message)
        # Redirect warnings to the custom handler
        warnings.showwarning = custom_warning_handler

    # Add the log filter
    if log_filter is not None:
        logger.addFilter(log_filter)

    plain_formatter = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s", datefmt="%m/%d %H:%M:%S"
    )
    # stdout logging: master only
    if configure_stdout and distributed_rank == 0:
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.DEBUG)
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
            filename = filename + f".distributed_rank{distributed_rank}"
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        fh = logging.StreamHandler(_cached_log_stream(filename))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(plain_formatter)
        logger.addHandler(fh)

    return logger


# cache the opened file object, so that different calls to `setup_logger`
# with the same file name can safely write to the same file.
@functools.lru_cache(maxsize=None)
def _cached_log_stream(filename):
    io = open(filename, "a", buffering=DEFAULT_LOG_BUFFER_SIZE)
    atexit.register(io.close)
    return io


def log_config(cfg, log_monai_cfg: bool, logger):
    def _log_dict(d, indent=0):
        longest_key = max(len(k) for k, v in d.items() if not isinstance(v, dict))
        for key, value in d.items():
            if isinstance(value, dict):
                logger.info(f"{' ' * indent}{key}:")
                _log_dict(value, indent + 4)
            else:
                logger.info(f"{' ' * indent}{key.ljust(longest_key)} = {value}")
    logger.info("=" * 40)
    _log_dict(cfg.__dict__)
    if log_monai_cfg:
        # use only the logger handler of type StreamHandler which is related to a file
        file_streams = \
            [h.stream for h in logger.root.handlers
             if isinstance(h, logging.StreamHandler) and h.stream.name not in ('<stdout>', '<stderr>')]
        for stream in file_streams:
            print("-" * 40, file=stream, flush=True)
            print_config(stream)
    logger.info("=" * 40)
