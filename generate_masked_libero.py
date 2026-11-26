# %%
import h5py
import os
from PIL import Image
import cv2
import re
import argparse

import os
import torch
import numpy as np
from natsort import natsorted
from input_augmentor import InputAugmentor
from helper_scripts import *
import run_SemSAM

parser = argparse.ArgumentParser()  
parser.add_argument("dataset_name", type=str)
dataset_name = parser.parse_args().dataset_name

# Get the list of episode files
data_dir = f"libero_data/{dataset_name}_no_noops/" 

tasks = [os.path.splitext(filename)[0] for filename in os.listdir(data_dir)]

sam2_checkpoint = "segment-anything-2-real-time/checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
input_augmentor = InputAugmentor(model_cfg, sam2_checkpoint)

for task in tasks:
    res = re.split(r'(?<=\d)\D', task, maxsplit=1) #for libero_10 remove e.g. "LIVING_ROOM_SCENE6" from the start
    #print(res)
    instruction = res[-1]

    full_data_path = f"{data_dir}/{task}.hdf5"
    instruction =  instruction.replace("demo","").replace("_", " ")
    print("Augmenting task: ", instruction)

    data_file = h5py.File(full_data_path, "r+")
    full_data = data_file["data"]

    for demo in natsorted(full_data.keys()):
        print("demo: ", demo)
        images = full_data[demo]['obs']['agentview_rgb']
        
        processed_imgs = []
        for img in images:
            rotated_img = cv2.rotate(img, cv2.ROTATE_180)
            scaled_img = cv2.resize(rotated_img, (480,480))
            processed_imgs.append(scaled_img)


        #NOTE: specify variables here
        SemSAM_lvls = [1,2,3]  # [1,2,3] for LIBERO
        area_threshold = 600  # 600 for LIBERO

        initialized = False
        masked_imgs = []
        for frame in processed_imgs:
            width, height = frame.shape[:2][::-1]
            if not initialized:
                labelled_img, reply, masks = input_augmentor.get_init_masks(instruction, frame, SemSAM_lvls, area_threshold)
                initialized = True
            else:
                masks = input_augmentor.propagate_masks(frame)
            masked_imgs.append(np.array(generate_image(Image.fromarray(frame), torch.from_numpy(masks), "mask_background", fontsize=16)))

        #restore image size and orientation
        restored_imgs = []
        for img in masked_imgs:
            re_rotated_img = cv2.rotate(img, cv2.ROTATE_180)
            re_scaled_img = cv2.resize(re_rotated_img, (256,256))
            restored_imgs.append(re_scaled_img)

        data_file["data"][demo]['obs']['agentview_rgb'][...] = restored_imgs

data_file.close()
