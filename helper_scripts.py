
import numpy as np
import torch
import cv2
from PIL import Image, ImageDraw, ImageColor
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from torchvision.utils import draw_segmentation_masks
from openai import OpenAI, OpenAIError
import base64
from io import BytesIO
import json
from pydantic import BaseModel
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' #filter out tensorflow info messages
import tensorflow_datasets as tfds


def mask_area_filter(masks, min_area=600):
    areas = masks.sum(dim=(1,2))
    masks = masks[torch.argwhere(areas >= min_area)].squeeze()
    return masks

def mask_overlap_filter(masks, upper=0.80, lower=0.40): #Splits masks into non-overlapping parts, also checks how much of the processed mask is accounted for by other masks
    areas = masks.sum(dim=(1,2))
    sorted_indices = np.argsort(areas*-1).tolist() #negate values to sort in descending order i.e. starting with the largest areas
    keep_indices = []
    while sorted_indices:
        processed_index = sorted_indices.pop(0)
        coverage = torch.zeros_like(masks[processed_index], dtype=bool)
        for other_index in sorted_indices.copy():
            coverage = coverage | masks[other_index]
        total_intersection = coverage & masks[processed_index]
        total_overlap = total_intersection.sum() / masks[processed_index].sum()
        if total_overlap < upper: #NOTE: if most of the mask is already covered by other masks then it can be discarded
            #below we pairwise combine masks if the overlap is large, and finally subtract the intersection with any other masks which were not absorbed
            combined = torch.zeros_like(masks[processed_index], dtype=bool)
            #for other_index in sorted_indices:
            remaining_indexes = sorted_indices.copy()
            while remaining_indexes:
                other_index = remaining_indexes.pop(0)
                intersection = masks[processed_index] & masks[other_index]
                overlap = intersection.sum() / masks[processed_index].sum()
                if overlap > lower: #overlap between two masks, the currently processed one and one of the masks not processed yet
                    masks[processed_index] = masks[processed_index] | masks[other_index] #combine masks
                    sorted_indices.remove(other_index) #the mask with this index was combined with the currently proccessed mask
                else:
                    combined = combined | masks[other_index]
            #Remove the parts of the mask which is covered by other masks that did not get absorbed
            masks[processed_index] =  masks[processed_index] & (~combined)
            keep_indices.append(processed_index)
    masks = masks[keep_indices]
    return masks

def mask_patch_filter(masks):
    mask_list = []
    for i, mask in enumerate(masks):
        int_mask = np.squeeze(np.uint8(mask*255))
        contours, hierarchy = cv2.findContours(int_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        patches = []

        for j, contour in enumerate(contours):
            patch = np.zeros_like(int_mask)
            patch = np.ascontiguousarray(patch, dtype=np.uint8)
            cv2.drawContours(patch, [contour], -1, (255), thickness=cv2.FILLED)
            patches.append(patch.astype(bool))

        keep_indices = []
        for j, patch in enumerate(patches):
            parent_patch_id = hierarchy[0][j][3]
            if parent_patch_id == -1: #the patch is not a hole
                keep_indices.append(j)
            else: #the patch reperesents a hole in the parent patch
                patches[parent_patch_id] = patches[parent_patch_id] & ~patch #update the parent mask by subtracting the hole

        for keep_index in keep_indices:
            mask_list.append(torch.from_numpy(patches[keep_index]))
    masks = torch.stack(mask_list, dim=0)
    return masks



def generate_image(img, mask_tensor, mode, fontsize=16):
    #COLORS = ["burlywood", "coral", "orange", "cyan", "goldenrod", "dodgerblue", "fuchsia", "lightcoral", "white", "lightseagreen", "olivedrab", "red", "tomato", "cadetblue", "blueviolet", "darkgreen", "azure", "khaki", "hotpink", "turquoise", "maroon", "yellow", "lightgreen", "olive", 'mediumslateblue', "wheat", "slategrey"] #PIL named colors for contours and masks in the PIL
    COLORS = ["aqua", "aquamarine", "royalblue", "blueviolet", "brown", "burlywood", "cadetblue", "chartreuse", "chocolate", "coral", "cornflowerblue", "crimson", "darkkhaki", "darkorange", "deeppink", "forestgreen", "fuchsia", "gold", "goldenrod", "hotpink", "indianred", "lightcoral", "lightsalmon", "olive", "steelblue", "teal", "yellow", "yellowgreen", "grey", "white", "rosybrown", "sienna"] #PIL named colors for contours and masks in the PIL
    duplicatedCOLORS = ((mask_tensor.shape[0] + len(COLORS) - 1) // len(COLORS)) * COLORS #duplicate the list entries so that the list lenght is not shorter than the number of objects, as required by draw_segmentation_masks

    if mode == "mask_background":
        image_tensor = pil_to_tensor(img)
        #separate the masks from the background and highlight the masks by dimming the background
        combined_mask = torch.any(mask_tensor, dim=0)
        background = torch.logical_not(combined_mask)
        image_tensor = draw_segmentation_masks(image_tensor, background, 0.8, colors=["darkgrey"])
        img = to_pil_image(image_tensor)
    elif mode == "mask_objects":
        image_tensor = pil_to_tensor(img)
        image_tensor = draw_segmentation_masks(image_tensor, mask_tensor, 0.5, colors=duplicatedCOLORS)
        img = to_pil_image(image_tensor)
    elif mode == "contour":
        img = np.array(img)        
        for id, mask in enumerate(mask_tensor):
            #Set the color for the contour as an RGB ruple (cv2 uses BGR but we will convert the BGR cv2 image to PIL RBG at the end)
            #color = (255, 0, 0) #Fixed color for all outlines
            color = ImageColor.getrgb(duplicatedCOLORS[id])
            int_mask = np.squeeze(np.uint8(mask*255))
            contours, hierarchy = cv2.findContours(int_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                cv2.drawContours(img, [contour], -1, color, thickness=1)
        #convert back to PIL
        img = Image.fromarray(img) 

    #Otherwise just draw the numeric labels for use with GPT
    elif mode == "label":
        draw = ImageDraw.Draw(img)
        width, height = img.size
        label_mask = np.ones((height, width), np.uint8)

        for id, mask in reversed(list(enumerate(mask_tensor))): #Add IDs to the image starting from the smallest mask as there will be more room to adjust the ID placement for larger masks without overlapping with the previously placed ones.
            int_mask = np.squeeze(np.uint8(mask*255)) #convert from bool mask to int mask
            int_mask = int_mask*label_mask
            padded = np.pad(int_mask, 1, mode='constant', constant_values=(0)) #add zero padding outside to force labels away from edges
            distance_mask = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            #order is y first then x in np array vs image coordinates because the first dimension of a np array is numer of rows = height = y values
            y,x = np.unravel_index(np.argmax(distance_mask, axis=None), distance_mask.shape)

            #added offset to label for small masks to limit occlusion
            area = mask.sum() #use bool mask to calculate area
            if fontsize*fontsize > 0.1*area:
                if x < width/2:
                    x = int(x+0.3*fontsize)
                else:
                    x = int(x-0.3*fontsize)
                if y < height/2:
                    y = int(y+0.3*fontsize)
                else:
                    y = int(y-0.3*fontsize)

            draw.text((x, y), f"{id+10}", fill="white", anchor="mm", stroke_width=2, stroke_fill="black", font_size=fontsize)
            #draw.text((x, y), f"{id+10}", fill=duplicatedCOLORS[id], anchor="mm", stroke_width=2, stroke_fill="black", font_size=fontsize) #10 is added to each tag number to make them move visible in the image (otherwise tag 1 would be missed sometimes)
            d =  fontsize//2#mask a 2d*2d box around the (x,y) coordinate
            label_mask[max(y-d,0):min(y+d,height-1),max(x-d,0):min(x+d,width-1)] = 0
    else:
        raise ValueError(f'Invalid mode: {mode}.')
    return img


def encode_image(im):
    im_bytes = BytesIO()
    im.save(im_bytes, format="PNG")
    return base64.b64encode(im_bytes.getvalue()).decode('utf-8')

class ManipulationObject(BaseModel):
    object_name: str
    number_tag: int

class RelevantObjects(BaseModel):
    explanation: str
    relevant_objects: list[ManipulationObject]
    robot_number_tags: list[int]

system_instructions = """
        Assistant is a visual-language model trained to analyze images from robot manipulation settings and extract and extract the numeric labels for the objects relevant to the task. The object corresponding to a numeric tag will be the object that the tag overlaps with. Relevant objects are either objects the robot gripper directly interacts with, or objects which indicate important locations, e.g., where to pick an object from or where to place an object. Additionally, all numeric labels which clearly mark parts of the robot arm should be returned. The description of a relevant object should also include contextual information related to its position if this is given in the task. For example in the task "Pick up the rightmost cup and place it on the red plate." the relevant objects are "rightmost cup" and "red plate", and in the task "Pick the rightmost pot on the row furthest from the cabinet." the relevant objects are "rightmost pot on the row furthest from the cabinet". In tasks such as "Grasp the third red block from the left." or "Pick the second green plate from the right.", you should only consider the order of the items of specified type and color, and ignore the positions of all other objects when determining the tag of the target object instance. Provide an explanation of how the tags of the relevant objects were chosen. Use the provided Structured Output format."""

output_format = RelevantObjects

def get_masks_GPT(task, pil_image, mask_tensor, fontsize):
    client = OpenAI()
    
    question = f"""The robot manipulation task is "{task}" . Extract the relevant objects and identify the numeric tags corresponding to these objects from the provided image. Additionally, all numeric tags which clearly mark parts of the robot arm should be returned. Use the provided Structured Output format. """
    
    labelled_img = generate_image(pil_image.copy(), mask_tensor, "label", fontsize)

    user_content = [{"type": "input_text", "text": question}]
    encoded_string = encode_image(labelled_img)
    user_content.append({"type": "input_image", 
            "image_url":f"data:image/png;base64,{encoded_string}",
            "detail": "high"
            })

    MESSAGES = [
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": user_content}
    ]

    response = client.responses.parse(
        model= "gpt-4.1-2025-04-14",
        temperature=0,
        input=MESSAGES,
        text_format=output_format,
    )

    try:
        reply = response.output_text
    except OpenAIError as e:
        print(f"Error: {e}")

    answer_dict = json.loads(reply)

    object_ids = [object["number_tag"] for object in answer_dict["relevant_objects"]]

    if "robot_number_tags" in answer_dict:
        robot_ids = answer_dict["robot_number_tags"]
        mask_ids = list(set(object_ids + robot_ids)) #use set to remove duplicates if the model assigns the same id for multiple objects
    else:
        mask_ids = list(set(object_ids))

    mask_ids = [id-10 for id in mask_ids if id-10 < mask_tensor.size(dim=0)] #if IDs are hallucinated they could go out of bounds without filtering + offset by 10
    mask_tensor = mask_tensor[mask_ids] #extract the masks of the relevant objects
    return labelled_img, reply, mask_tensor