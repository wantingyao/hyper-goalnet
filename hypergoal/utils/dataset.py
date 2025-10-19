import os
import torch
from pathlib import Path
from typing import List, Optional, Sequence, Union
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision import transforms
import random
from PIL import Image
import numpy as np
from collections import defaultdict
import pickle
import h5py
from hypergoal.utils.utils import normalize_data, unnormalize_data

normalize_threshold = 5e-2

def create_sample_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    pad_before: int = 0,
    pad_after: int = 0,
):
    indices = list()
    for i in range(len(episode_ends)):
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i - 1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        # range stops one idx before end
        for idx in range(min_start, max_start + 1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx + sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx + start_idx)
            end_offset = (idx + sequence_length + start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            indices.append(
                [buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx]
            )
    indices = np.array(indices)
    return indices

def sample_sequence(
    train_data,
    sequence_length,
    buffer_start_idx,
    buffer_end_idx,
    sample_start_idx,
    sample_end_idx,
):
    result = dict()
    for key, input_arr in train_data.items():
        sample = input_arr[buffer_start_idx:buffer_end_idx]
        data = sample
        if (sample_start_idx > 0) or (sample_end_idx < sequence_length):
            data = np.zeros(
                shape=(sequence_length,) + input_arr.shape[1:], dtype=input_arr.dtype
            )
            if sample_start_idx > 0:
                data[:sample_start_idx] = sample[0]
            if sample_end_idx < sequence_length:
                data[sample_end_idx:] = sample[-1]
            data[sample_start_idx:sample_end_idx] = sample
        result[key] = data
    return result

def get_data_stats(data):
    data = data.reshape(-1, data.shape[-1])
    stats = {"min": np.min(data, axis=0), "max": np.max(data, axis=0)}
    return stats

def check_dir_empty(path):
  """Return True if a directory is empty."""
  with os.scandir(path) as it:
    return not any(it)

def get_subdirs(
    d,
    nonempty = False,
    basename = False,
    sort_lexicographical = False,
    sort_numerical = False,
):
    """Return a list of subdirectories in a given directory.

    Args:
    d: The path to the directory.
    nonempty: Only return non-empty subdirs.
    basename: Only return the tail of the subdir paths.
    sort_lexicographical: Lexicographical sort.
    sort_numerical: Numerical sort.

    Returns:
    The list of subdirectories.
    """
    # Note: `iterdir()` does not yield special entries '.' and '..'.
    subdirs = [f for f in Path(d).iterdir() if f.is_dir()]
    if nonempty:
        subdirs = [f for f in subdirs if not check_dir_empty(f)]
    if sort_lexicographical:
        subdirs = sorted(subdirs, key=lambda x: x.stem)
    if sort_numerical:
        subdirs = sorted(subdirs, key=lambda x: int(x.stem))
    if basename:
        subdirs = [f.stem for f in subdirs]
    return [str(f) for f in subdirs]

class RobomimicBCDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_dirs,
        pred_horizon=4,
        obs_horizon=2,
        action_horizon=4,
        patch_size: Union[int, Sequence[int]] = (256, 256),
        mask=None,
        obs_image_based=True,
        unnormal_list=[],
        seed=0,
        use_alldemo = True,
        train_ratio=0.95,
        train=True,
        img_c=3,
        task_name = "debug",
    ):
        self.patch_size = patch_size
        self.train = train
        self.train_ratio = train_ratio

        self.image_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.patch_size),
            transforms.ToTensor(),
        ])

        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        
        if mask is not None and os.path.exists(mask) and not use_alldemo:
            self.mask = np.load(mask).tolist()
        else:
            self.mask = None

        self.use_alldemo = use_alldemo
        self.seed = seed
        self.set_seed(self.seed)
        self.obs_image_based = obs_image_based
        self.unnormal_list = unnormal_list
                
        self.data_dirs = data_dirs
        self._train_or_valid_mask()

        train_data = defaultdict(list)
        self.load_data(train_data)
        self.task_name = task_name

        episode_ends = []
        for eps_action_data in train_data["actions"]:
            episode_ends.append(len(eps_action_data))
            
        self.episode_length = episode_ends

        for k, v in train_data.items():
            train_data[k] = np.concatenate(v)

        print(f"training ({self.train}) data len {len(train_data['actions'])}")

        self.episode_ends = np.cumsum(episode_ends)

        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=self.episode_ends,
            sequence_length=pred_horizon,
            pad_before=obs_horizon - 1,
            pad_after=action_horizon - 1,
        )

        # compute statistics and normalized data to [-1,1]
        stats = dict()
        for key, data in train_data.items():
            if key == "images" or key in self.unnormal_list:
                pass
            else:
                stats[key] = get_data_stats(data)
                train_data[key] = normalize_data(data, stats[key])
                
        self.indices = indices
        self.stats = stats
        self.normalized_train_data = train_data
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon

    def set_seed(self, seed):
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)


    def _train_or_valid_mask(self):
        """Build a dict of indices for iterating over the dataset."""
        traj_nums = 1000
        sequences = list(range(traj_nums))
                
        num_train = int(traj_nums * self.train_ratio)
        if self.train:
            vids = sequences[:num_train]
        else:
            vids = sequences[num_train:]
        vids = sorted(vids)
        
        def read_hdf5_file(file_path):
            with h5py.File(file_path, 'r') as f:
                data = {}
                for i in vids:
                    demo_key = f'demo_{i}'
                    if demo_key not in data:
                        data[demo_key] = {'obs': {}, 'actions': {}}
                    data[demo_key]['obs']['robot0_eef_pos']=f[f'data/{demo_key}/obs/robot0_eef_pos'][:]
                    data[demo_key]['obs']['robot0_eef_quat']=f[f'data/{demo_key}/obs/robot0_eef_quat'][:]
                    data[demo_key]['obs']['robot0_gripper_qpos']=f[f'data/{demo_key}/obs/robot0_gripper_qpos'][:]
                    data[demo_key]['obs']['agentview_image']=f[f'data/{demo_key}/obs/agentview_image'][:]
                    data[demo_key]['actions']=f[f'data/{demo_key}/actions'][:]
            return data

        self.all_data = read_hdf5_file(self.data_dirs[0])
        self.demo_key_masks = vids

    def load_data(self, train_data):
        data = self.all_data
        for i in range(0, len(self.demo_key_masks)):
            data_obs = data[f"demo_{self.demo_key_masks[i]}"]["obs"]
            obs = np.concatenate((data_obs['robot0_eef_pos'], data_obs['robot0_eef_quat'], data_obs['robot0_gripper_qpos']), axis=1)[:]
            acs = data[f"demo_{self.demo_key_masks[i]}"]["actions"][:]
            train_data["obs"].append(np.array(obs, dtype=np.float32))
            train_data["actions"].append(np.array(acs, dtype=np.float32))
    
    def load_and_resize_image(self, img_path):
        image = Image.open(img_path).convert('RGB')
        if self.image_transform:
            image = self.image_transform(image)
        return image

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        (buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx,) = self.indices[idx]

        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx,
        )
        
        # IMPORTANT: By default the length of the action prediction will be greater than the length of the obs
        # discard unused observations
        nsample["obs"] = nsample["obs"][: self.obs_horizon, :]
        nsample["task_name"] = self.task_name
        
        if self.obs_image_based:
            for i, episode_end_idx in enumerate(self.episode_ends):
                if buffer_start_idx >= episode_end_idx:
                    continue

                imgs_dir = self.demo_key_masks[i]
                traj_idx = i
                
                start_idx = buffer_start_idx if i == 0 else buffer_start_idx - self.episode_ends[i-1]
                if self.obs_horizon <= buffer_end_idx - buffer_start_idx:
                    end_idx = start_idx + self.obs_horizon
                else:
                    end_idx = start_idx + (buffer_end_idx - buffer_start_idx)
                    
                if sample_start_idx==0 and sample_end_idx==self.pred_horizon:
                    start_idx = buffer_start_idx if i == 0 else buffer_start_idx - self.episode_ends[i-1]
                    end_idx = start_idx + self.obs_horizon
                elif sample_end_idx != self.pred_horizon:
                    start_idx = buffer_start_idx if i == 0 else buffer_start_idx - self.episode_ends[i-1]
                    end_idx = start_idx + min((buffer_end_idx - buffer_start_idx),self.obs_horizon)
                else:
                    start_idx = buffer_start_idx if i == 0 else buffer_start_idx - self.episode_ends[i-1]
                    end_idx = start_idx + (buffer_end_idx - buffer_start_idx)-(self.pred_horizon-self.obs_horizon)
                    
                images = []

                data = self.all_data
                for img_idx in range(start_idx, end_idx):
                    images.append(self.image_transform(data[f"demo_{imgs_dir}"]["obs"]['agentview_image'][img_idx]))

                if (end_idx-1)>(self.episode_length[i]-1):
                    x = 1

                if (start_idx + self.pred_horizon +1 >= self.episode_length[i]-1):
                    goal_idx = self.episode_length[i]-1
                else:
                    goal_idx = random.randint(start_idx + self.pred_horizon + 1, self.episode_length[i]-1)
                nsample["goal_image"] = self.image_transform(data[f"demo_{imgs_dir}"]["obs"]['agentview_image'][goal_idx])
                nsample["images"] = torch.stack(images)
                nsample["start_image"] = images[-1] # current image
                next_idx = min(end_idx, self.episode_length[i]-1)
                nsample["next_image"] = self.image_transform(data[f"demo_{imgs_dir}"]["obs"]['agentview_image'][next_idx])
                nsample["next_img_idx"] = end_idx/(self.episode_length[i]-1)
                nsample["curr_img_idx"] = (end_idx-1)/(self.episode_length[i]-1)
                
                if len(images) < self.obs_horizon:
                    if sample_start_idx > 0:
                        additional_slices = torch.repeat_interleave(nsample["images"][0:1], self.obs_horizon - len(images), axis=0)
                        nsample["images"] = torch.cat([additional_slices, nsample["images"]], axis=0)
                    if sample_end_idx < self.pred_horizon:
                        additional_slices = torch.repeat_interleave(nsample["images"][-1:], self.obs_horizon - len(images), axis=0)
                        nsample["images"] = torch.cat([nsample["images"], additional_slices], axis=0)
                break

        return nsample

class RobomimicBCDataset_Lightning(LightningDataModule):
    def __init__(
        self,
        data_path: str,
        train_batch_size: int = 8,
        val_batch_size: int = 8,
        patch_size: Union[int, Sequence[int]] = (256, 256),
        num_workers: int = 0,
        pin_memory: bool = True,
        **kwargs,
    ):
        super().__init__()
        print(data_path)
        self.data_dir = data_path
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.patch_size = patch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.kwargs = kwargs

    def setup(self, task_names: List[str], stats_dir: Optional[str] = None, stage: Optional[str] = None) -> None:
        train_dataset_list = []
        val_dataset_list = []
        stats_dict = {}
        for task_name in task_names:
            new_data_path = self.data_dir
            new_data_path = new_data_path if os.path.exists(new_data_path) else None
            
            train_dataset = RobomimicBCDataset(new_data_path, train=True, patch_size=self.patch_size, **self.kwargs)
            val_dataset = RobomimicBCDataset(new_data_path, train=False, patch_size=self.patch_size, **self.kwargs)
            train_dataset_list.append(train_dataset)
            val_dataset_list.append(val_dataset)
            stats_dict[task_name] = train_dataset.stats
            
        self.train_dataset = torch.utils.data.ConcatDataset(train_dataset_list)
        self.val_dataset = torch.utils.data.ConcatDataset(val_dataset_list)
        if not stats_dir is None:
            with open(os.path.join(stats_dir, "stats.pickle"), "wb") as f:
                pickle.dump(stats_dict, f)
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=self.pin_memory,
        )
    
    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=128,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=self.pin_memory,
        )

if __name__=="__main__":
    pass