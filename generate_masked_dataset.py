import os
import torch
import numpy as np
from natsort import natsorted
from input_augmentor import InputAugmentor
from helper_scripts import *

#NOTE: specify variables here
dataset_name = "blocks"  # set name here
SemSAM_lvls = [1,2,3,4]  # [1,2,3,4] for drawers  and [1,2,3] for tabletop (blocks and pots)
area_threshold = 400  # 400 for drawers and 600 for tabletop (blocks and pots)
simplified_instruction = None  # write the simplfied instruction here if you are generating a relabeled dataset, otherwise write None


# Get the list of episode files
data_dir = f"data/{dataset_name}/" # Change this to the directory where the data is stored
episode_files = [f for f in os.listdir(data_dir)]
out_data_dir = f"data/{dataset_name}_masked/" #Change this to the directory where the output data (including masks) is stored

if not os.path.isdir(out_data_dir):
    os.mkdir(out_data_dir)


sam2_checkpoint = "segment-anything-2-real-time/checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
input_augmentor = InputAugmentor(model_cfg, sam2_checkpoint)

for i, episode_file in enumerate(natsorted(episode_files)):
    print(f"Episode {episode_file}")
    ep_path = os.path.join(out_data_dir, episode_file)
    if not (os.path.exists(ep_path)): #We can restart the data generation and it will only process episodes which do not yet exits in the output directory
        episode = np.load(os.path.join(data_dir, episode_file), allow_pickle=True)
        initialized = False
        for step in episode:
            frame = step['image']
            width, height = frame.shape[:2][::-1]
            if not initialized:
                instruction = step['language_instruction']
                labelled_img, reply, masks = input_augmentor.get_init_masks(instruction, frame, SemSAM_lvls, area_threshold)
                initialized = True
            else:
                masks = input_augmentor.propagate_masks(frame)
            step['masked_image'] = np.array(generate_image(Image.fromarray(step['image']), torch.from_numpy(masks), "mask_background", fontsize=16))
            if simplified_instruction:
                step['simplified_language_instruction'] = simplified_instruction

        #Save the augmented data
        np.save(ep_path, episode, allow_pickle=True)



