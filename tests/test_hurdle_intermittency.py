from __future__ import annotations

"""Тесты intermittency-признаков и hurdle-фильтра."""

import copy
import unittest
from unittest.mock import patch

from ml.train import train_run
from storage import load_yaml_config


class HurdleIntermittencyTests(unittest.TestCase):
    """Проверяет признаки ритма заказов и hurdle-модель."""

    def test_train_rejects_unvalidated_hurdle(self) -> None:
        """Hurdle must not be presented as a validated train/serve path."""
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["hurdle"] = {"enabled": True, "tau": 0.35}
        config["features"]["intermittency"] = {"enabled": True, "windows": [7, 14], "alpha": 0.2}
        with patch("ml.train.load_yaml_config", return_value=config):
            with self.assertRaisesRegex(ValueError, "HOLD.*hurdle"):
                train_run("configs/model.yaml", seed=7)


if __name__ == "__main__":
    unittest.main()
