
TYPES = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "10": "libero_10",
    "90": "libero_90",
}
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
CAMERA_KW = {
    "camera_name": "agentview_image,robot0_eye_in_hand_image",
    "camera_name_mapping": {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    },
}

from collections import OrderedDict
from collections.abc import Mapping, Sequence

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import Dataset
from tqdm import tqdm


def select_obs_indices(
    dataset: LeRobotDataset,
    *,
    global_task_ids: Sequence[int],
    max_episodes: int,
    observation_interval: int,
) -> list[int]:
    """Select calibration observations for each requested global task ID."""
    if not global_task_ids:
        raise ValueError("global_task_ids must not be empty")
    if len(set(global_task_ids)) != len(global_task_ids):
        raise ValueError("global_task_ids must not contain duplicates")
    if max_episodes <= 0:
        raise ValueError("max_episodes must be positive")
    if observation_interval <= 0:
        raise ValueError("observation_interval must be positive")

    selected_task_ids = set(global_task_ids)
    selected_episodes = {task_id: OrderedDict() for task_id in global_task_ids}
    hf_dataset = dataset.hf_dataset
    task_indices = hf_dataset["task_index"]
    episode_indices = hf_dataset["episode_index"]
    for dataset_index, sample_task_id in tqdm(enumerate(task_indices)):
        task_id = int(sample_task_id)
        if task_id not in selected_task_ids:
            continue
        episodes = selected_episodes[task_id]
        episode_index = int(episode_indices[dataset_index])
        if episode_index not in episodes:
            if len(episodes) >= max_episodes:
                continue
            episodes[episode_index] = []
        episodes[episode_index].append(dataset_index)

    missing_task_ids = [
        task_id for task_id, episodes in selected_episodes.items() if not episodes
    ]
    if missing_task_ids:
        raise RuntimeError(
            f"No observations found for global_task_ids={missing_task_ids}"
        )

    selected_indices = []
    for task_id in global_task_ids:
        for episode_dataset_indices in selected_episodes[task_id].values():
            selected_indices.extend(episode_dataset_indices[::observation_interval])
    print(
        f"[calibration-worker] Selected calibration observations "
        f"global_task_ids={list(global_task_ids)} "
        f"episodes_per_task={max_episodes} "
        f"observation_interval={observation_interval} "
        f"selected={len(selected_indices)}",
        flush=True,
    )
    return selected_indices


class CalibrationDataset(Dataset):
    """Calibration observations selected from LeRobotDataset."""

    def __init__(
        self,
        dataset: LeRobotDataset,
        *,
        global_task_ids: Sequence[int],
        max_episodes: int,
        observation_interval: int,
    ) -> None:
        self.dataset = dataset
        self.indices = select_obs_indices(
            dataset,
            global_task_ids=global_task_ids,
            max_episodes=max_episodes,
            observation_interval=observation_interval,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(
        self,
        idx: int,
    ) -> Mapping[str, object]:
        sample = self.dataset[self.indices[idx]]

        if not isinstance(sample, Mapping):
            raise TypeError(
                "Dataset sample must be a mapping, " f"got {type(sample)!r}"
            )

        return sample
