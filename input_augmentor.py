import torch
import numpy as np
import run_SemSAM
from helper_scripts import *
from sam2.build_sam import build_sam2_camera_predictor

class InputAugmentor():
    #NOTE: See https://github.com/Gy920/segment-anything-2-real-time/blob/main/notebooks/video_predictor_example.ipynb for SAM2 usage
    def __init__(self, model_cfg, sam2_checkpoint):
        self.predictor = build_sam2_camera_predictor(model_cfg, sam2_checkpoint)
    def get_init_masks(self,instruction, frame, SemSAM_lvls, area_threshold):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.predictor.load_first_frame(frame)
        pil_frame = Image.fromarray(frame)
        mask_tensor = run_SemSAM.call_semSAM(pil_frame, SemSAM_lvls)
        mask_tensor = mask_patch_filter(mask_tensor)
        mask_tensor = mask_overlap_filter(mask_tensor)
        mask_tensor = mask_area_filter(mask_tensor,area_threshold)
        labelled_img, reply, mask_tensor = get_masks_GPT(instruction, pil_frame, mask_tensor, fontsize=16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            #add masks for propagation with SAM2
            for i, mask in enumerate(mask_tensor):
                _, out_obj_ids, out_mask_logits = self.predictor.add_new_mask(
                    frame_idx=0, obj_id=i, mask=mask
                )
        masks = mask_tensor.numpy()
        return labelled_img, reply, masks
    
    def propagate_masks(self, frame):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out_obj_ids, out_mask_logits = self.predictor.track(frame)
        masks = []
        for i in range(0, len(out_obj_ids)):
            masks.append(np.squeeze((out_mask_logits[i] > 0.0).permute(1, 2, 0).cpu().numpy().astype(np.uint8) * 255))
        masks = np.array(masks)
        return masks