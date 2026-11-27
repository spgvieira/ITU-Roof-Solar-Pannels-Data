import yaml
from types import SimpleNamespace
from itertools import product
import logging
from pathlib import Path
from time import gmtime, strftime
import shutil

RESULTS_DIR = Path("Results")
LOG_FMT = logging.Formatter(
        "%(asctime)s (%(levelname)s) %(message)s",
        datefmt="%H:%M:%S",
    )

logger = logging.getLogger(__name__)

def setup_experiment(path):
    """
    Set up logging
    Load config file
    Create results directory
    """
    root = setup_logging()
    cfg = load_config(path)
    setup_results(cfg, path)
    setup_config(cfg, root)

    return cfg


def setup_logging():
    """
    Setup printing logs in console
    """
    # Get Logger
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    logging.getLogger(__name__).setLevel(logging.DEBUG)
    
    # Print logs to console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(LOG_FMT)
    root.addHandler(console)

    return root


def load_config(path):
    """
    Reads config file
    Returns values in Namespace format
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    cfg = _to_namespace(raw)

    # validate(cfg)

    return cfg


def _to_namespace(obj):
    """
    Makes config values accessible in Namespace format
    Ex. cfg.lstm.train_set.start 
    """
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    return obj


def setup_config(cfg, root):
    """
    Adds extra configs variables 
    """
    # Print logs to file (if specified in config file)
    if cfg.logs == True:
        log_file = cfg.run_dir.joinpath("run_" + strftime("%Y-%m-%d-%H-%M", gmtime()) + ".log")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(LOG_FMT)
        root.addHandler(file_handler)
        logger.info("File logging enabled: %s", log_file)

    # Grid data
    if hasattr(cfg, "latitude_grid") and hasattr(cfg, "longitude_grid"):
        cfg.grid_data = True
        cfg.grid = list(product(cfg.latitude_grid, cfg.longitude_grid))
        logger.info("Grid Data")
    else:
        cfg.grid_data = False
        logger.info("Single Location")

    cfg.pad = -999.0


def setup_results(cfg, path):
    """
    Create results directory, if not specified in config file use time
    Copies used config file for experiment
    """
    if hasattr(cfg, "run_dir") :
        run_dir = RESULTS_DIR.joinpath(cfg.run_dir)
    else:
        run_dir = RESULTS_DIR.joinpath("run_" + strftime("%Y-%m-%d-%H-%M", gmtime()))
        cfg.run_dir = run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(path, run_dir / "config.yaml")


# def validate(cfg):
#     # SPLITS
#     for name in ("lstm.train_set", "lstm.val_set", "lstm.test_set"):
#         part = getattr(cfg, name)
#         assert part.start < part.end, f"{name}: start must be before end"
#     assert cfg.train_set.end < cfg.val_set.start < cfg.val_set.end < cfg.test_set.start, \
#         "splits must be chronological and non-overlapping"