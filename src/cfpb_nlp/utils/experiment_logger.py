"""Experiment tracking and logging utilities for reproducibility.

Author: Farhad Hassani
"""


from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ExperimentLogger:
    """Lightweight experiment logger for tracking experiments and ensuring reproducibility.

    Saves experiment configuration, metrics, and metadata to timestamped folders
    under results/experiments/<experiment_name>/.
    """

    def __init__(
        self,
        experiment_name: str,
        base_results_dir: Path,
        create_timestamped_folder: bool = True,
    ):
        """Initialize experiment logger.

        Args:
            experiment_name: Name of the experiment (used in folder path).
            base_results_dir: Base results directory (typically RESULTS_DIR from config).
            create_timestamped_folder: If True, creates timestamped subfolder.
        """
        self.experiment_name = experiment_name
        self.base_results_dir = Path(base_results_dir)

        if create_timestamped_folder:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_dir = (
                self.base_results_dir / "experiments" / experiment_name / timestamp
            )
        else:
            self.experiment_dir = self.base_results_dir / "experiments" / experiment_name

        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Initialized experiment logger: %s", self.experiment_dir)

    def save_config(self, config_dict: Dict[str, Any], filename: str = "config.json") -> Path:
        """Save experiment configuration to JSON.

        Args:
            config_dict: Dictionary containing configuration parameters.
            filename: Name of the config file.

        Returns:
            Path to saved config file.
        """
        config_path = self.experiment_dir / filename

        config_serializable = self._make_json_serializable(config_dict)

        with config_path.open("w", encoding="utf-8") as f:
            json.dump(config_serializable, f, indent=2, sort_keys=True)

        logger.info("Saved experiment config to %s", config_path)
        return config_path

    def save_metrics(
        self,
        metrics: Dict[str, Any],
        model_name: str,
        filename: Optional[str] = None,
    ) -> Path:
        """Save model metrics to JSON.

        Args:
            metrics: Dictionary containing evaluation metrics.
            model_name: Name of the model (included in metadata).
            filename: Optional custom filename. If None, uses model_name_metrics.json.

        Returns:
            Path to saved metrics file.
        """
        if filename is None:
            filename = f"{model_name}_metrics.json"

        metrics_path = self.experiment_dir / filename

        metrics_with_meta = {
            "model_name": model_name,
            "experiment_name": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "metrics": self._make_json_serializable(metrics),
        }

        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics_with_meta, f, indent=2, sort_keys=True)

        logger.info("Saved metrics for %s to %s", model_name, metrics_path)
        return metrics_path

    def save_summary(
        self,
        summary: Dict[str, Any],
        filename: str = "experiment_summary.json",
    ) -> Path:
        """Save experiment summary (e.g., best model, overall results).

        Args:
            summary: Dictionary containing experiment summary.
            filename: Name of the summary file.

        Returns:
            Path to saved summary file.
        """
        summary_path = self.experiment_dir / filename

        summary_with_meta = {
            "experiment_name": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "summary": self._make_json_serializable(summary),
        }

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_with_meta, f, indent=2, sort_keys=True)

        logger.info("Saved experiment summary to %s", summary_path)
        return summary_path

    def get_experiment_dir(self) -> Path:
        """Get the experiment directory path.

        Returns:
            Path to experiment directory.
        """
        return self.experiment_dir

    def _make_json_serializable(self, obj: Any) -> Any:
        """Recursively convert objects to JSON-serializable types.

        Args:
            obj: Object to convert.

        Returns:
            JSON-serializable version of object.
        """
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, (datetime,)):
            return obj.isoformat()
        elif hasattr(obj, "__dict__"):
            return self._make_json_serializable(obj.__dict__)
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)


def log_experiment(
    experiment_name: str,
    config_dict: Dict[str, Any],
    metrics: Dict[str, Any],
    model_name: str,
    base_results_dir: Path,
    summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """Convenience function to log a complete experiment.

    Args:
        experiment_name: Name of the experiment.
        config_dict: Experiment configuration dictionary.
        metrics: Model evaluation metrics.
        model_name: Name of the model.
        base_results_dir: Base results directory.
        summary: Optional experiment summary.

    Returns:
        Path to experiment directory.
    """
    logger_instance = ExperimentLogger(experiment_name, base_results_dir)

    logger_instance.save_config(config_dict)
    logger_instance.save_metrics(metrics, model_name)

    if summary:
        logger_instance.save_summary(summary)

    return logger_instance.get_experiment_dir()

