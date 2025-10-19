import os, sys
from pathlib import Path
import numpy as np
import torch
from torch import optim, nn, Tensor
import pytorch_lightning as pl
from torch.nn import functional as F
from torchvision import transforms
from PIL import Image
from copy import deepcopy
import cv2
import imageio
import pickle
import random
import collections
import h5py
from hypergoal.utils.dataset import normalize_data, unnormalize_data
from hypergoal.utils.utils import unfreeze_model, freeze_model, generate_key_from_value_corrected, convert_images_to_tensors, process_images

if 'eval' in os.environ.get('SCRIPT_NAME', ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'robosuite'))
    import robosuite as suite
    from robosuite.controllers import load_controller_config
    from robosuite.utils.input_utils import *
    import mimicgen


class HYPEREXperiment(pl.LightningModule):
    def __init__(self,
                 pred_horizon: int,
                 action_dim: int,
                 hyper_model: nn.Module,
                 params: dict,
                 obs_encoder: nn.Module,
                 vision_encoder: nn.Module,
                 task_embedding_model: nn.Module,
                 predictive_model: nn.Module,) -> None:
        super(HYPEREXperiment, self).__init__()
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.params = params
        
        self.model = hyper_model
        self.obs_encoder = obs_encoder
        self.vision_encoder = vision_encoder
        self.task_embedding_model = task_embedding_model
        self.hypercon_model = vision_encoder

        self.predictive_model = predictive_model
        self.curr_device = None
        self.unfrozen = False

    def forward(self, batch) -> Tensor:
        obs = batch["obs"]
        imgs = batch["images"]
        task_name = batch["task_name"]
        goal_image = batch["goal_image"]
        start_image = batch["start_image"]
        next_image = batch["next_image"]
        actions = batch["actions"]
        loss_dict = {"loss_predictive": 0, "loss_dist": 0}

        batch_size, history, channels, height, width = imgs.shape

        task_feature = self.task_embedding_model(task_name)
        obs_feature = self.obs_encoder(obs)

        start_feat = self.hypercon_model(start_image)
        goal_feat = self.hypercon_model(goal_image)

        f_input = torch.cat([start_feat, goal_feat, task_feature], dim=-1)
        
        imgs = torch.cat([imgs, next_image.unsqueeze(1)], dim=1)
        imgs = imgs.view(-1, channels, height, width)
        all_img_feature = self.vision_encoder(imgs)
        all_img_feature = all_img_feature.view(batch_size, history+1, -1)

        img_feature = all_img_feature[:, :history, ...]
        predictive_img_feature = all_img_feature[:, -history:, ...]
        predictive_actions = actions[:, :history, ...]

        input_feature = torch.cat([img_feature, obs_feature], dim=-1)
        input_feature = input_feature.view(batch_size, -1)

        action_pred = self.model(f_input, input_feature).view(batch_size, self.pred_horizon, self.action_dim)

        # predictive loss
        loss_dict["loss_predictive"] = F.mse_loss(predictive_img_feature, self.predictive_model(torch.cat([img_feature, predictive_actions],dim=-1)))

        # distance loss
        diff = predictive_img_feature-goal_feat.unsqueeze(1)
        euclidean_distances = torch.norm(diff, p=2, dim=-1)
        distance_diffs = euclidean_distances[:, 1:] - euclidean_distances[:, :-1]
        loss_dict["loss_dist"] = F.relu(distance_diffs).mean()

        return action_pred, loss_dict

    def inference(self, obs: Tensor, imgs: Tensor, start_image: Tensor, goal_image: Tensor,task_name: str) -> Tensor:
        task_feature = self.task_embedding_model(task_name)
        obs_feature = self.obs_encoder(obs)

        start_feat = self.hypercon_model(start_image)
        goal_feat = self.hypercon_model(goal_image)

        f_input = torch.cat([start_feat, goal_feat, task_feature], dim=-1)

        batch_size, history, channels, height, width = imgs.shape
        imgs = imgs.view(-1, channels, height, width)
        img_feature = self.vision_encoder(imgs)
        img_feature = img_feature.view(batch_size, history, -1)
        
        input_feature = torch.cat([img_feature, obs_feature], dim=-1)
        input_feature = input_feature.view(batch_size, -1)
        
        action_pred = self.model(f_input, input_feature).view(batch_size, self.pred_horizon, self.action_dim)
        
        return action_pred

    def training_step(self, batch, batch_idx, optimizer_idx = 0):
        actions = batch["actions"]
        self.curr_device = batch["actions"].device
        results, train_loss = self.forward(batch=batch)
        train_loss["loss_action"] = F.mse_loss(results, actions)
        train_loss["loss"] = train_loss["loss_action"] + train_loss["loss_dist"] + train_loss["loss_predictive"]
        self.log_dict({key: val.item() for key, val in train_loss.items()}, sync_dist=True)

        return train_loss['loss']

    def validation_step(self, batch, batch_idx, optimizer_idx = 0):
        actions = batch["actions"]
        self.curr_device = batch["actions"].device
        results, val_loss = self.forward(batch=batch)

        val_loss["loss_action"] = F.mse_loss(results, actions)
        val_loss["loss"] = val_loss["loss_action"] + val_loss["loss_dist"] + val_loss["loss_predictive"]
        self.log_dict({f"val_{key}": val.item() for key, val in val_loss.items()}, sync_dist=True)

    def on_train_epoch_start(self):
        if self.current_epoch >= self.params["unfrozen_epoch"]:
            if(self.unfrozen is False):
                unfreeze_model(self.vision_encoder)
                print("Encoder parameters are unfrozen and will now be trained.")
                self.unfrozen = True
        
    def configure_optimizers(self):
        params = list(set(self.model.parameters()) | 
              set(self.hypercon_model.parameters()) | 
              set(self.obs_encoder.parameters()) | 
              set(self.vision_encoder.parameters()) | 
              set(self.task_embedding_model.parameters()))
                 
        optimizer = optim.Adam(params, lr=self.params['LR'], weight_decay=self.params['weight_decay'])
        scheduler = {
                'scheduler': optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.params['max_epochs'], eta_min=self.params['LR']*0.1),
            }


        return {'optimizer': optimizer, 'lr_scheduler': scheduler}


    def testing(self, cfg=None, device=torch.device("cuda")):
        self.curr_device = device
        obs_horizon = cfg['eval_cfg']['obs_horizon']
        max_steps = cfg['eval_cfg']['max_steps']
        
        pickle_path = os.path.join(cfg['model_path'], "stats.pickle")
        with open(pickle_path, "rb") as f:
            all_stats = pickle.load(f)
        tasks = [generate_key_from_value_corrected(value) for value in cfg['task_names']]
        task_stats = {cap: orig for cap, orig in zip(tasks, cfg['task_names'])}

        for task_name in tasks:
            suc = 0
            threshold_suc_cnt = 0
            env_suc_tasks_list = []
            threshold_suc_tasks_list = []
            
            seed = 77
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            for round in range(0, 50):
                threshold_done = False
                env_done = False

                imgs = []

                options = {}
                options["env_name"] = task_name
                robot_name = 'Panda'
                if cfg['task_name'] == 'nut_assembly_d0':
                    robot_name = 'Sawyer'
                options["robots"] = robot_name
                options["controller_configs"] = load_controller_config(default_controller="OSC_POSE")
                
                def configure_environment(cfg, options):
                    camera_names = ["agentview"]
                    env = suite.make(
                        **options,
                        has_renderer=True,
                        has_offscreen_renderer=True,
                        ignore_done=True,
                        use_camera_obs=True,
                        camera_heights=84,
                        camera_widths=84,
                        control_freq=20,
                        camera_names=camera_names,
                    )
                    return env

                env= configure_environment(cfg, options)

                with h5py.File(cfg['achievable_hdf5_path'], 'r') as hdf5_file:
                    group_obs = hdf5_file["data"][f"demo_{round}"]["obs"]
                    demo_length = group_obs['agentview_image'][:].shape[0]
                    initial_idx = 0
                    value = hdf5_file[f'data/demo_{round}/states'][initial_idx]
                    value[0] = 0
                    value[-cfg['state_no_use_dim']:] = 0

                obs = env.reset()
                env.set_specified_state(specified = True, value = value)
                obs = env.get_obs()
                env.viewer.set_camera(camera_id=0)

                img_obs_deque = process_images(obs, 'agentview_image', cfg['eval_cfg']['bc_resize'], obs_horizon)
                
                state_t = np.concatenate([obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos']])
                obs_deque = collections.deque([state_t] * obs_horizon, maxlen=obs_horizon)

                done = False
                step_idx = 0
                rewards  = list()

                with h5py.File(cfg['achievable_hdf5_path'], 'r') as hdf5_file:
                    group = hdf5_file["data"]
                    group_demo = group[f"demo_{round}"]
                    group_obs = group_demo["obs"]
                    achievable_goal_images = group_obs['agentview_image'][:]
                    demo_length = achievable_goal_images.shape[0]
                    goal_idx = demo_length-1
                    
                    goal_image = achievable_goal_images[goal_idx].squeeze().astype(np.uint8)
                    
                    goal_save = Image.fromarray(goal_image, mode='RGB')
                    goal_save_path = os.path.join(cfg['video_path'], f"{round}_goal.png")
                    goal_save.save(goal_save_path)
                    goal_image = Image.open(goal_save_path).convert('RGB')
                    goal_image = transforms.Compose([transforms.Resize(128), transforms.ToTensor(),])(goal_image).unsqueeze(0).to(device)

                while not done:
                    with torch.no_grad():
                        obs_seq = np.stack(obs_deque)
                        obs_seq = normalize_data(obs_seq, stats=all_stats[task_stats[task_name]]["obs"])
                        obs_seq = torch.from_numpy(obs_seq).to(device, dtype=torch.float32).unsqueeze(0)
                        visual_seq = np.stack(img_obs_deque)
                        visual_seq = convert_images_to_tensors(visual_seq, None).to(device).unsqueeze(0)
                        start_image = visual_seq.squeeze(0)[-1].unsqueeze(0)
                        task_txt = [task_stats[task_name]]

                        actions = self.inference(obs_seq, visual_seq, start_image, goal_image, task_txt)
                        action_pred = unnormalize_data(actions.detach().to("cpu").numpy()[0], stats=all_stats[task_stats[task_name]]["actions"])
                        start = obs_horizon - 1
                        end = start + cfg['action_horizon']
                        action = action_pred[start:end, :]
                        
                        for i in range(len(action)):
                            obs, reward, done, info = env.step(action[i])
                            state_t = np.concatenate([obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos']])
                            obs_deque.append(state_t)
                            
                            agentview_image = obs['agentview_image']
                            agentview_image = agentview_image[::-1, :, :]
                            raw_env_image = cv2.resize(agentview_image, cfg['eval_cfg']['bc_resize'])
                            
                            img_obs_deque.append(raw_env_image.copy())
                            imgs.append(raw_env_image)
                            
                            rewards.append(reward)

                            # update progress bar
                            step_idx += 1
                            if done:
                                reward = 1

                            # to calculate the the distance to the goal
                            cur_img = (torch.from_numpy(raw_env_image).float() / 255).permute(2, 0, 1).unsqueeze(0).to(device)

                            goal_feat = self.hypercon_model(goal_image)
                            cur_img_feat = self.hypercon_model(cur_img)

                            l2_dist = torch.norm(goal_feat - cur_img_feat, p=2, dim=-1)

                            if cfg['use_threshold']:
                                print("round", round, 'current_step', step_idx, "dist_to_goal", "{:.3f}".format(l2_dist[0].cpu()), 'reward', reward)
                                if reward == 1 and (not env_done):
                                    suc += 1
                                    env_suc_tasks_list.append(round)
                                    env_done = True
                                if l2_dist < cfg['threshold'] and (not threshold_done):
                                    threshold_suc_cnt += 1
                                    threshold_suc_tasks_list.append(round)
                                    threshold_done = True
                                if env_done and threshold_done:
                                    done = True
                                    break
                            else:
                                print("round", round, 'current_step', step_idx, 'reward', reward)
                                if reward >= 1:
                                    suc += 1
                                    env_suc_tasks_list.append(round)
                                    done = True
                                    break

                            if step_idx > max_steps:
                                done = True
                                break
                                
                video_save_path = os.path.join(cfg['video_path'], f"{round}_video_eval_{reward}.mp4")
                imageio.mimsave(video_save_path, imgs)
                print("*********save video***********")
                 
            suc_string = str(suc) 
            with open(os.path.join(cfg['eval_path'], f"one_task_result.txt"), 'w') as file:
                file.write(f"env success: {suc_string}\n")
                list_string = ', '.join(map(str, env_suc_tasks_list))
                file.write(list_string + '\n')
                if cfg['use_threshold']:
                    file.write(f"natural detect success: {threshold_suc_cnt}\n")
                    list_string = ', '.join(map(str, threshold_suc_tasks_list))
                    file.write(list_string + '\n')
            
