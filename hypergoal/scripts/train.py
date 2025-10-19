# Training script for hypernetwork-based robot manipulation policy learning
import os
import sys
from omegaconf import OmegaConf
import argparse
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hypergoal.models import TarNet, Hypernet
from hypergoal.models.networks import Mlp, ResnetConv, TaskEmbeddingModel
from hypergoal.utils.dataset import RobomimicBCDataset_Lightning
from hypergoal.algo.hyperpolicy import HYPEREXperiment

if __name__=="__main__":
    os.environ['NCCL_P2P_DISABLE'] = '1'
    print("NCCL_P2P_DISABLE is set to:", os.getenv('NCCL_P2P_DISABLE'))
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  '-c',
                        dest="filename",
                        metavar='FILE',
                        help =  'path to the config file',
                        default='./configs/config.yaml')

    args = parser.parse_args()
    with open(args.filename, 'r') as file:
        try:
            config = OmegaConf.load(file)
            OmegaConf.resolve(config)
        except Exception as exc:
            print(f"Error loading YAML file: {exc}")

    tb_logger =  TensorBoardLogger(save_dir=config['logging_params']['save_dir'],
                                name=config['model_params']['name'],)
    
    Path(f"{tb_logger.log_dir}").mkdir(exist_ok=True, parents=True)
    print("*******************The saving dir: ",tb_logger.log_dir)
    with open(f'{tb_logger.log_dir}/hparams.yaml', 'w') as file:
        OmegaConf.save(config=config, f=file)

    seed_everything(config['exp_params']['manual_seed'], True)

    model = Hypernet(TarNet(in_dim=(config['vision_encoder']['embedding_size']+config['obs_encoder']['out_size'])*config['dataset_params']['obs_horizon'], 
                        out_dim=config['action_dim']*config['dataset_params']['pred_horizon'], **config['TargetNet']), 
                    ftask_dim=config['vision_encoder']['embedding_size']*2+config['task_embedding_model']["embedding_dim"], 
                    **config['Hypernet'])

    obs_encoder = Mlp(**config['obs_encoder'])
    vision_encoder = ResnetConv(**config['vision_encoder'])
    task_embedding_model = TaskEmbeddingModel(**config['task_embedding_model'])
    predictive_model = Mlp(config['vision_encoder']['embedding_size']+config['action_dim'],**config['predictive_model'])
    experiment = HYPEREXperiment(config['dataset_params']['pred_horizon'], config['action_dim'], model, config['exp_params'], obs_encoder,
                                 vision_encoder,task_embedding_model,predictive_model)

    data = RobomimicBCDataset_Lightning(**config["dataset_params"], pin_memory=len(config['trainer_params']['gpus']) != 0)
    data.setup(task_names=config['task_names'], stats_dir=tb_logger.log_dir)

    early_stopping = EarlyStopping(monitor='val_loss', patience=500, mode='min')
    checkpoint_every_n_epochs = ModelCheckpoint(
        dirpath=os.path.join(tb_logger.log_dir , "checkpoints"),
        filename="model-{epoch:02d}",
        save_top_k=-1,
        every_n_epochs=config['save_every_n_epochs']
    )
    
    def load_ckpt(ckpt = None):
        checkpoint = torch.load(ckpt, map_location="cpu")
        experiment.load_state_dict(ckpt)
        optimizer_config = experiment.configure_optimizers()
        optimizer = optimizer_config['optimizer']
        scheduler = optimizer_config['lr_scheduler']['scheduler']
        optimizer.load_state_dict(checkpoint['optimizer_states'][0])
        scheduler.load_state_dict(checkpoint['lr_schedulers'][0])
        epoch = checkpoint['epoch'] if 'epoch' in checkpoint else None
        global_step = checkpoint['global_step'] if 'global_step' in checkpoint else None
        return epoch, global_step

    if config["checkpoint_path"] != 'None':
        epoch, global_step = load_ckpt(config["checkpoint_path"])
        
    runner = Trainer(logger=tb_logger,
                    callbacks=[
                        LearningRateMonitor(),
                        ModelCheckpoint(save_top_k=5, 
                                        dirpath =os.path.join(tb_logger.log_dir , "checkpoints"), 
                                        monitor= "val_loss",
                                        save_last= True),
                        checkpoint_every_n_epochs,
                    ],
                    **config['trainer_params'])        
    
    if config["checkpoint_path"] != 'None':    
        runner.fit_loop.epoch_progress.current.completed = epoch
        runner.fit_loop.epoch_loop.batch_progress.total.completed = global_step 
      
    print(f"======= Training {config['model_params']['name']} =======")
    runner.fit(experiment, datamodule=data)