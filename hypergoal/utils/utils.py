import torch
import numpy as np
import cv2
import collections

normalize_threshold = 5e-2

def normalize_data(data, stats):
    ndata = data.copy()
    for i in range(ndata.shape[1]):
        if stats["max"][i] - stats["min"][i] > normalize_threshold:
            ndata[:, i] = (data[:, i] - stats["min"][i]) / (
                stats["max"][i] - stats["min"][i]
            )
            ndata[:, i] = ndata[:, i] * 2 - 1
    return ndata

def unnormalize_data(ndata, stats):
    data = ndata.copy()
    for i in range(ndata.shape[1]):
        if stats["max"][i] - stats["min"][i] > normalize_threshold:
            ndata[:, i] = (ndata[:, i] + 1) / 2
            data[:, i] = (
                ndata[:, i] * (stats["max"][i] - stats["min"][i]) + stats["min"][i]
            )
    return data

def freeze_model(encoder):
    for param in encoder.parameters():
        param.requires_grad = False

def unfreeze_model(encoder):
    for param in encoder.parameters():
        param.requires_grad = True

def generate_key_from_value_corrected(value):
    words = value.split('_')
    suffix = words[-1]  
    transformed = ''.join(word.capitalize() for word in words[:-1])
    key_name = f"{transformed}_{suffix.capitalize()}"
    return key_name

def convert_images_to_tensors(images_arr, pipeline=None):
    images_tensor = np.transpose(images_arr, (0, 3, 1, 2))
    images_tensor = torch.tensor(images_tensor, dtype=torch.float32) / 255
    if pipeline is not None:
        images_tensor = pipeline(images_tensor)
    return images_tensor

def process_images(obs, camera_name, bc_resize, obs_horizon):
    image = obs[camera_name]
    image = image[::-1, :, :]
    resized_image = cv2.resize(image, bc_resize)
    return collections.deque([resized_image] * obs_horizon, maxlen=obs_horizon)

if __name__=="__main__":
    pass