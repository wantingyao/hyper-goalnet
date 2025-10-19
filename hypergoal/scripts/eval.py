# Evaluation script for hypernetwork-based robot manipulation policy learning
import os, sys
from pathlib import Path
if __name__=="__main__":
    os.environ['SCRIPT_NAME'] = os.path.basename(__file__)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # os.environ['DISPLAY'] = 'localhost:10.0'

from omegaconf import OmegaConf
import argparse
from pytorch_lightning.utilities.seed import seed_everything
from hypergoal.models import TarNet, Hypernet
from hypergoal.models.networks import Mlp, ResnetConv, TaskEmbeddingModel
from hypergoal.algo.hyperpolicy import HYPEREXperiment

if __name__=="__main__":
    
    parser = argparse.ArgumentParser(description='Eval the hyper policy')
    parser.add_argument('--config',  '-c',
                    dest="filename",
                    metavar='FILE',
                    help =  'path to the eval config file',
                    default='./configs/eval_config.yaml')

    args = parser.parse_args()
    with open(args.filename, 'r') as file:
        try:
            eval_config = OmegaConf.load(file)
            OmegaConf.resolve(eval_config)
        except Exception as exc:
            print(f"Error loading YAML file: {exc}")

    device = eval_config['device']
    config_path = f"{os.path.dirname(os.path.dirname(eval_config['pretrained_path']))}/hparams.yaml"
    
    with open(config_path, 'r') as file:
        try:
            config = OmegaConf.load(file)
        except Exception as exc:
            print(f"Error loading YAML file: {exc}")

    seed_everything(config['exp_params']['manual_seed'], True)

    model = Hypernet(TarNet(in_dim=(config['vision_encoder']['embedding_size']+config['obs_encoder']['out_size'])*config['dataset_params']['obs_horizon'], 
                        out_dim=config['action_dim']*config['dataset_params']['pred_horizon'], **config['TargetNet']), 
                    ftask_dim=config['vision_encoder']['embedding_size']*2+config['task_embedding_model']["embedding_dim"], 
                    **config['Hypernet'])
    
    obs_encoder = Mlp(**config['obs_encoder'])
    vision_encoder = ResnetConv(**config['vision_encoder'])
    task_embedding_model = TaskEmbeddingModel(**config['task_embedding_model'])
    predictive_model = Mlp(config['vision_encoder']['embedding_size']+config['action_dim'],**config['predictive_model'])
    experiment = HYPEREXperiment.load_from_checkpoint(eval_config['pretrained_path'], pred_horizon=config['dataset_params']['pred_horizon'], 
                                                        action_dim=config['action_dim'], hyper_model=model, params=config['exp_params'], obs_encoder=obs_encoder,
                                                        vision_encoder=vision_encoder,task_embedding_model=task_embedding_model,predictive_model=predictive_model).to(device)

    eval_config['model_path'] = os.path.dirname(config_path)
    eval_config['action_horizon'] = config['dataset_params']["action_horizon"]
    eval_config['model_name'] = os.path.splitext(os.path.basename(eval_config['pretrained_path']))[0]
    eval_config['eval_path'] = os.path.join(eval_config['model_path'], "evals", f"{eval_config['task_name']}_{eval_config['model_name']}")
    eval_config['video_path'] = os.path.join(eval_config['eval_path'], f"videos")
    
    # coffee-22, threading-21, three_piece_assembly-27, nut-21, mug-16, kitchen-22, coffee_pre-29
    if "coffee_d" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 22
    elif "threading" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 21
    elif "three_piece_assembly" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 27
    elif "nut" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 21
    elif "mug" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 16
    elif "kitchen" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 22
    elif "coffee_pre" in eval_config['task_name']:
        eval_config['state_no_use_dim'] = 29

    cfg_file = os.path.join(eval_config['eval_path'], f"eval_config.yaml")
    
    os.makedirs(eval_config['eval_path'], exist_ok=True)
    os.makedirs(eval_config['video_path'], exist_ok=True)
    
    OmegaConf.save(eval_config, cfg_file)

    experiment.testing(eval_config, device=device)