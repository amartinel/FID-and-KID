import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import yaml
import torch
import torchvision.utils as vutils
from model import Generator
import matplotlib.pyplot as plt
import numpy as np
from pytorch_fid.inception import InceptionV3
from pytorch_fid.fid_score import compute_statistics_of_path, calculate_frechet_distance, calculate_activation_statistics_from_network


# Hyperparameters etc.
with open("params_fid.yaml") as stream_yaml:
    params = yaml.safe_load(stream_yaml)

BATCH_SIZE = int(params['gen']['BATCH_SIZE'])
IMAGE_SIZE = int(params['gen']['IMAGE_SIZE'])
CHANNELS_IMG = int(params['gen']['CHANNELS_IMG'])
NOISE_DIM = int(params['gen']['NOISE_DIM'])
FEATURES_DISC = int(params['gen']['FEATURES_DISC'])
FEATURES_GEN = int(params['gen']['FEATURES_GEN'])
PATH_GEN = str(params['gen']['PATH_GEN'])
NB_IMAGES = int(params['gen']['NB_IMAGES'])
INC_DIM = int(params['gen']['INC_DIM'])

# def generate_images_for_fid():
#     gen = Generator(NOISE_DIM, CHANNELS_IMG, FEATURES_GEN).to(device)
#     gen.load_state_dict(torch.load(PATH_GEN)['state_dict'])

#     images = []
#     for _i in range(NB_IMAGES // BATCH_SIZE):
#         noise = torch.randn(BATCH_SIZE, NOISE_DIM, 1, 1).to(device)
#         images.append(gen(noise))
#     images = torch.cat(images)
#     if images.shape[1] == 1:
#         images = images.repeat([1, 3, 1, 1])
#     return images

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[INC_DIM]
    inception_model = InceptionV3([block_idx]).to(device)

    gen = Generator(NOISE_DIM, CHANNELS_IMG, FEATURES_GEN).to(device)
    gen.load_state_dict(torch.load(PATH_GEN)['state_dict'])
    m2, s2 = compute_statistics_of_path(params['data']['root'], inception_model, BATCH_SIZE, INC_DIM, device, 1)
    print("files mean : " + str(m2) + " and cov : " + str(s2))
    m1, s1 = calculate_activation_statistics_from_network(gen, inception_model, NOISE_DIM, batch_size=BATCH_SIZE, dims=2048, nb_im=50000, cuda=torch.cuda.is_available())
    print("Network mean : " + str(m1) + " and cov : " + str(s1))
    fid_value = calculate_frechet_distance(m1, s1, m2, s2)
    print("FID : " + str(fid_value))