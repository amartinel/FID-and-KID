import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import yaml
import torch
import torchvision.utils as vutils
import torchvision.datasets as datasets
from model import Generator
import matplotlib.pyplot as plt
import numpy as np
from pytorch_fid.inception import InceptionV3
from pytorch_fid.fid_score import compute_statistics_of_path, calculate_frechet_distance, calculate_activation_statistics_from_network, compute_features_of_path, calculate_features_from_network
from feature_stats import FeatureStats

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

def compute_features_from_path(datapath, inception_model, BATCH_SIZE, INC_DIM, device, num_workers=1):
    inception_model.eval()
    transforms = transforms.Compose(
    [
        # transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
        transforms.ToTensor(),
        # transforms.Normalize(
        #     [0.5 for _ in range(CHANNELS_IMG)], [0.5 for _ in range(CHANNELS_IMG)]
        # ),
    ]
)

# # If you train on MNIST, remember to set channels_img to 1
# dataset = datasets.CIFAR10(root="dataset/", train=True, transform=transforms,
#                        download=True)

# comment mnist above and uncomment below if train on CelebA
    dataset = datasets.ImageFolder(datapath, transform=transforms)
    if data_loader_kwargs is None:
        data_loader_kwargs = dict(pin_memory=True, num_workers=3, prefetch_factor=2)

    # Initialize.
    num_items = len(dataset)
    # if max_items is not None:
    #     num_items = min(num_items, max_items)
    stats = FeatureStats(max_items=num_items)
    # progress = opts.progress.sub(tag='dataset features', num_items=num_items, rel_lo=rel_lo, rel_hi=rel_hi)
    # detector = get_feature_detector(url=detector_url, device=opts.device, num_gpus=opts.num_gpus, rank=opts.rank, verbose=progress.verbose)

    # Main loop.
    for images, _labels in torch.utils.data.DataLoader(dataset=dataset, batch_size=BATCH_SIZE):
        if images.shape[1] == 1:
            images = images.repeat([1, 3, 1, 1])
        # features = detector(images.to(opts.device), **detector_kwargs)
        with torch.no_grad():
            features = inception_model(images)[0]
            features = features.squeeze(3).squeeze(2)
        stats.append_torch(features, num_gpus=1, rank=0)
        # progress.update(stats.num_items)
    return stats
    

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[INC_DIM]
    inception_model = InceptionV3([block_idx]).to(device)
    num_subsets=100
    max_subset_size=1000

    gen = Generator(NOISE_DIM, CHANNELS_IMG, FEATURES_GEN).to(device)
    gen.load_state_dict(torch.load(PATH_GEN)['state_dict'])
    print('Computing real features')
    real_features = compute_features_of_path(params['data']['root'], inception_model, BATCH_SIZE, INC_DIM, device, 1)
    print('Computing real features')
    gen_features = calculate_features_from_network(gen, inception_model, NOISE_DIM, batch_size=BATCH_SIZE, dims=2048, nb_im=50000, cuda=torch.cuda.is_available())

    print('computing kid score')
    n = real_features.shape[1]
    m = min(min(real_features.shape[0], gen_features.shape[0]), max_subset_size)
    t = 0
    for _subset_idx in range(num_subsets):
        x = gen_features[np.random.choice(gen_features.shape[0], m, replace=False)]
        y = real_features[np.random.choice(real_features.shape[0], m, replace=False)]
        a = (x @ x.T / n + 1) ** 3 + (y @ y.T / n + 1) ** 3
        b = (x @ y.T / n + 1) ** 3
        t += (a.sum() - np.diag(a).sum()) / (m - 1) - b.sum() * 2 / m
    kid = t / num_subsets / m
    print("KID : " + str(float(kid)))