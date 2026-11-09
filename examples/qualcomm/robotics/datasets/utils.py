from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CalibrationConfig:
    dataset_id: str
    global_task_ids: tuple[int, ...]
    max_episodes: int
    observation_interval: int
    seed: int


def load_calibration_config(
    path: str | Path,
) -> CalibrationConfig:
    """Load calibration configuration from YAML."""
    with open(path) as file:
        config = yaml.safe_load(file)

    global_task_ids = config["global_task_ids"]
    if (
        not isinstance(global_task_ids, list)
        or not global_task_ids
        or any(
            not isinstance(task_id, int) or isinstance(task_id, bool)
            for task_id in global_task_ids
        )
    ):
        raise ValueError("global_task_ids must be a nonempty list of integers")
    if len(set(global_task_ids)) != len(global_task_ids):
        raise ValueError("global_task_ids must not contain duplicates")

    return CalibrationConfig(
        dataset_id=config["dataset_id"],
        global_task_ids=tuple(global_task_ids),
        max_episodes=config["max_episodes"],
        observation_interval=config["observation_interval"],
        seed=config["seed"],
    )
