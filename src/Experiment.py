"""Base class for all experiment types (serialize, train, inference, metrics, ...).

Owns the boilerplate that was previously duplicated in every script:
- config loading (handled upstream by ``src.utils.files.read_config``)
- output-directory creation and config snapshot
- logging setup
- random seeding

Subclasses override ``run()`` and, optionally, constructor-time resource
loading (``_load_dataset``, ``_load_engine``, ...).
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from dotmap import DotMap


def set_seed(seed: int) -> None:
    """Seed python + numpy + torch if available."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class Experiment:
    """Superclass of every task-specific experiment."""

    def __init__(
        self,
        config: DotMap,
        test_run: bool = False,
        lazy_load: bool = False,
    ):
        self.config = config
        self.test_run = test_run
        self.lazy_load = lazy_load

        self.name = config.get("name", "experiment")
        self.seed = config.get("seed", 42)
        self.save_dir = Path(config.get("save_dir", "outputs")) / self.name

        self._setup_directories()
        self._setup_logging()
        set_seed(self.seed)

        self.logger.info("Experiment '%s' initialised. save_dir=%s seed=%d test_run=%s",
                         self.name, self.save_dir, self.seed, self.test_run)

    # ── boilerplate ──────────────────────────────────────────────────────

    def _setup_directories(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        snapshot = self.save_dir / "config.json"
        with open(snapshot, "w") as f:
            json.dump(self.config.toDict(), f, indent=2, default=str)

    def _setup_logging(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            force=True,
        )
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── subclass hook ────────────────────────────────────────────────────

    def run(self) -> None:
        raise NotImplementedError
