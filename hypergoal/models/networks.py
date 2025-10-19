from typing import List, Type, Callable
import numpy as np
from torch import nn
import torch
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from r3m import load_r3m

def replace_submodules(root_module: nn.Module, predicate: Callable[[nn.Module],
                                                                   bool],
                       func: Callable[[nn.Module], nn.Module]) -> nn.Module:
    """
    predicate: Return true if the module is to be replaced.
    func: Return new module to use.
    """
    if predicate(root_module):
        return func(root_module)
    bn_list = [
        k.split('.')
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    for *parent, k in bn_list:
        parent_module = root_module
        if len(parent) > 0:
            parent_module = root_module.get_submodule('.'.join(parent))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)

    bn_list = [
        k.split('.')
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    assert len(bn_list) == 0
    return root_module

class TaskEmbeddingModel(nn.Module):
    def __init__(self, task_names, embedding_dim):
        super(TaskEmbeddingModel, self).__init__()
        self.task_to_idx = {task_name: idx for idx, task_name in enumerate(task_names)}
        self.task_embeddings = nn.Embedding(num_embeddings=len(task_names), embedding_dim=embedding_dim)

    def forward(self, task_names):
        task_names = [list(self.task_to_idx)[0] if s.startswith('gen_demos') else s for s in task_names]
        
        task_indices = [self.task_to_idx[name] for name in task_names if name in self.task_to_idx]
        if len(task_indices) != len(task_names):
            raise ValueError("One or more task names not recognized.")
        device = next(self.parameters()).device
        task_indices_tensor = torch.tensor(task_indices, dtype=torch.long, device=device)
        return self.task_embeddings(task_indices_tensor)

class Mlp(nn.Module):
    def __init__(self, in_size, out_size, net_arch, use_batch_norm=False,use_group_norm=False,use_layer_norm=False,use_spectral_norm=False,sigmoid_output=False) -> None:
        super().__init__()
        self.net = nn.Sequential(*create_mlp(
            input_dim=in_size,
            output_dim=out_size,
            net_arch=net_arch,
            use_batch_norm=use_batch_norm,
            use_group_norm=use_group_norm,
            use_layer_norm=use_layer_norm,
            use_spectral_norm=use_spectral_norm,
            sigmoid_output=sigmoid_output,
        ))

    def forward(self, x):
        x = self.net(x)
        return x

def create_mlp(
    input_dim: int,
    output_dim: int,
    net_arch: List[int],
    activation_fn: Type[nn.Module] = nn.ReLU,
    use_batch_norm: bool = False,
    use_group_norm: bool = False,
    use_layer_norm: bool = False,
    use_spectral_norm: bool=False,
    squash_output: bool = False,
    sigmoid_output: bool =False,
    dropout_prob: float = 0,
) -> List[nn.Module]:
    """
    Create a multi layer perceptron (MLP), which is
    a collection of fully-connected layers each followed by an activation function.
    :param input_dim: Dimension of the input vector
    :param output_dim:
    :param net_arch: Architecture of the neural net
        It represents the number of units per layer.
        The length of this list is the number of layers.
    :param activation_fn: The activation function
        to use after each layer.
    :param squash_output: Whether to squash the output using a Tanh
        activation function
    :return:
    """

    if len(net_arch) > 0:
        if use_spectral_norm:
            modules = [spectral_norm(nn.Linear(input_dim, net_arch[0])), activation_fn()]
        else:
            modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        if use_spectral_norm:
            modules.append(spectral_norm(nn.Linear(net_arch[idx], net_arch[idx + 1])))
        else:
            modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))

        if use_batch_norm:
            modules.append(nn.BatchNorm1d(num_features=net_arch[idx]))
        if use_group_norm:
            modules.append(nn.GroupNorm(
                    num_groups=net_arch[idx]//16,
                    num_channels=net_arch[idx])
            )
        if use_layer_norm:
            modules.append(nn.LayerNorm(net_arch[idx+1]))
        modules.append(activation_fn())
        if dropout_prob > 0:
            modules.append(nn.Dropout(dropout_prob))

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    if sigmoid_output:
        modules.append(nn.Sigmoid())
    return modules

def replace_bn_with_gn(
    root_module: nn.Module, features_per_group: int = 16
) -> nn.Module:
    """
    Relace all BatchNorm layers with GroupNorm.
    """
    replace_submodules(
        root_module=root_module,
        predicate=lambda x: isinstance(x, nn.BatchNorm2d),
        func=lambda x: nn.GroupNorm(
            num_groups=x.num_features // features_per_group, num_channels=x.num_features
        ),
    )
    return root_module

class ResnetConv(torch.nn.Module):
    def __init__(
        self,
        embedding_size,
        pretrained=None,
        no_training=False,
        remove_layer_num=1,
        img_c=3,
        no_stride=False,
        use_group_norm=False,
        feature_per_group=16,
        pretrain_type = "r3m", # can be "r3m" or "imagenet"
    ):
        super().__init__()

        # load pretrained r3m
        rep = load_r3m("resnet18")
        layers = list(rep.module.convnet.children())[:-remove_layer_num]

        self.no_stride = no_stride
        if self.no_stride:
            layers[0].stride = (1, 1)
            layers[3].stride = 1
        self.resnet18_embeddings = torch.nn.Sequential(*layers)

        if use_group_norm:
            replace_submodules(
                root_module=self.resnet18_embeddings,
                predicate=lambda x: isinstance(
                    x, nn.BatchNorm1d) or isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features // feature_per_group, num_channels=x.num_features))

        if no_training:
            for param in self.resnet18_embeddings.parameters():
                param.requires_grad = False

        self.remove_layer_num = remove_layer_num
        if self.remove_layer_num == 1:
            self.encoder = nn.Linear(512, embedding_size)
        elif self.remove_layer_num == 2:
            # no pooling
            self.encoder = nn.Linear(8192, embedding_size)

    def forward(self, x):
        h = self.resnet18_embeddings(x)
        feats_flat = torch.flatten(h, 1)
        embs = self.encoder(feats_flat)
        return embs

if __name__ == "__main__":
    pass