# %%
import numpy as np
import sys
import torch
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, 'Semantic-SAM/')
from semantic_sam import prepare_image, build_semantic_sam, SemanticSamAutomaticMaskGenerator

def call_semSAM(img, lvl):
    with torch.no_grad():
        input_image = torch.from_numpy(np.asarray(img.convert('RGB'))).permute(2, 0, 1).to('cuda:0') 

        #ORIGINAL: Using the harcoded config location
        #mask_generator = SemanticSamAutomaticMaskGenerator(build_semantic_sam(model_type='L', ckpt='checkpoints/swinl_only_sam_many2many.pth').to('cuda:0'), level = lvl)
        
        #NEW:
        #------------------------------------------------------------------------------------
        from utils.arguments import load_opt_from_config_file
        from semantic_sam.BaseModel import BaseModel
        from semantic_sam import build_model
        
        #ORIGINAL "main level folder" paths
        # ckpt='checkpoints/swinl_only_sam_many2many.pth'
        # cfgs={'T':"configs/semantic_sam_only_sa-1b_swinT.yaml",
        #     'L':"configs/semantic_sam_only_sa-1b_swinL.yaml"}
        # sam_cfg=cfgs['L']

        #NEW paths tested:
        ckpt='Semantic-SAM/checkpoints/swinl_only_sam_many2many.pth' #NOTE: I have created this folder inside SemSAM, it does not come by default!
        sam_cfg = 'Semantic-SAM/configs/semantic_sam_only_sa-1b_swinL.yaml'

        opt = load_opt_from_config_file(sam_cfg)
        model_semantic_sam = BaseModel(opt, build_model(opt)).from_pretrained(ckpt).eval().cuda()

        mask_generator = SemanticSamAutomaticMaskGenerator(model_semantic_sam, level=lvl)
        #------------------------------------------------------------------------------------

        masks = mask_generator.generate(input_image.to('cuda:0'))
        mask_list = []
        for mask in masks:
            mask_list.append(mask['segmentation'])
        mask_array = np.stack(mask_list)
        mask_tensor = torch.from_numpy(mask_array)
        return mask_tensor