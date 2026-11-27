# HiTSeG: A Hierarchical framework for Training-free Semantic Grounding of complex instructions

**HiTSeG** is a Hierarchical Vision-Language-Action framework consisting of a training-free reasoning module containing a high-capacity vision-language model (VLM) and an action module containing a smaller action generator
network conditioned on language and vision. HiTSeG was developed for superior performance in semantically complex tasks, such as those involving duplicate objects, i.e., visually indistinguishable objects disambiguated only by spatial language. In this repository we instantiate HiTSeg with GPT-4.1 as the VLM, accessed via API, and OpenVLA (https://github.com/openvla/openvla) as the action generator. Semantic-SAM (https://github.com/UX-Decoder/Semantic-SAM) and a realtime fork of SAM2 (https://github.com/Gy920/segment-anything-2-real-time.git) are used for generating and tracking segmentation masks, which are used to highlight the relevant object instance among duplicates. Follow the installation instructions at the end of the page to install these modules.

A brief description of the code (third-party modules must additionally be installed as specified at the end of the page):  
**input_augmentor.py** - Generates masks using GPT-4.1, Semantic-SAM and mask filters. The code assumes you have set a valid OPENAI_API_KEY environment variable.  
**helper_scripts.py** - Defines the mask filters, how to apply the masking or numeric labels to images, how to query GPT for the relevant masks.  
**run_SemSAM.py** - Accesses SemanticSAM, after it has been installed according to the instructions below.  
**run_libero_eval.py** - Adapted from https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py with modifications so that our input augmetor applies masks to the inputs. This code performs Evaluation rollouts on OpenVLA models in the LIBERO benchmark.  
**generate_masked_dataset.py** - Generates a masked version of the raw libero datasets (.h5 files). 
**generate_masked_libero.py** - Uses our input augmentor to add masked images to a dataset, assuming that the dataset is a .npy file containing dictionaries where each time step corresponds to a dictionary, and each dictionary contains at least the keys "image" and "language_instruction". 

Both the raw LIBERO files (.h5) and our raw duplicate object dataset files (.npy) need to be converted to RLDS for training with OpenVLA, as specified on the OpenVLA site. The raw files for LIBERO are obtained as specified on the OpenVLA site, and our custom dataset designed for experimentation with duplicate objects can be found here: https://zenodo.org/records/24468079.

To run inference with a realworld robot, the key operations would look like this:

```
from transformers import AutoModelForVision2Seq, AutoProcessor
from input_augmentor import InputAugmentor
from helper_scripts import *

# Load Processor & VLA following the instructions of OpenVLA
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)

model_path = ... # Set path to OpenVLA finetuned duplicate object dataset augmented with masks

vla = AutoModelForVision2Seq.from_pretrained(
    model_path,
    attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16, 
    low_cpu_mem_usage=True, 
    trust_remote_code=True
).to("cuda:0")

# For a custom finetuned model, explicitly load the dataset statisics like shown here https://github.com/openvla/openvla/blob/main/experiments/robot/openvla_utils.py

dataset_statistics_path = os.path.join(model_path, "dataset_statistics.json")
if os.path.isfile(dataset_statistics_path):
    with open(dataset_statistics_path, "r") as f:
        norm_stats = json.load(f)
    vla.norm_stats = norm_stats
else:
    print(
        "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
        "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
        "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
    )


sam2_checkpoint = "segment-anything-2-real-time/checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
input_augmentor = InputAugmentor(model_cfg, sam2_checkpoint)


language_instruction = "lift the third blue block from the right" # Set the intended task here, even if the model was trained on simplified instrucitons only, as this instruction is used by GPT, and the simplifed instruction would be used only later
aug_init = False # Flag to check whether the input augmentor has been intiialized or not
simplify = False # Whether the VLA should use the original language instruction above or the simplified instruction below
simplified_instruction = "lift the highlighted block"

while True:
    #color_image = ... # Retrieve image as a numpy array from your camera

    if not aug_init:
        labelled_img, reply, step_masks = input_augmentor.get_init_masks(language_instruction, color_image, SemSAM_lvls=[1,2,3], area_threshold=600)
        print("Reply: ", reply)
        aug_init = True

    else:
        step_masks = input_augmentor.propagate_masks(color_image)

    step_masks = np.any(step_masks, axis=0) # Use a single mask for all relevant objects
    image = generate_image(Image.fromarray(color_image), torch.from_numpy(step_masks).unsqueeze(0), "mask_background")

    if simplify:
        prompt= f"In: What action should the robot take to {simplified_instruction}?\nOut:"
    else:
        prompt = f"In: What action should the robot take to {language_instruction}?\nOut:"

    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    action = vla.predict_action(**inputs, unnorm_key= ..., do_sample=False)  # Set unnorm_key to match the name of the duplicate dataset masked with HiTSeG that you finetuned OpenVLA on.

```



## Installation
The code requires ```python>=3.10``` as it uses SAM2. If a RealSense camera is used with the realsense2 module, then ```3.10<=python<=3.11``` is required for installation through pip to work. Set the appropriate cuda version in env.yml, then proceed with the following commands: 

```
conda create -n hitseg_env python=3.11
conda activate hitseg_env
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

```

You may need to change the cuda version for your pytorch to e.g. 
```
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```
depending on your system, see https://pytorch.org/get-started/previous-versions/ .


Now clone SAM2, specifically this fork allows realtime processing of video:

```
git clone https://github.com/Gy920/segment-anything-2-real-time.git

cd segment-anything-2-real-time

pip install --no-build-isolation -e .
```
Next, download the checkpoints:
```
cd checkpoints
./download_ckpts.sh
cd ..
```
 
Then return from the SAM2 to the higher-level directory and clone Semantic-SAM:
```
cd ..
git clone https://github.com/UX-Decoder/Semantic-SAM 
```
And download the model checkpoint in the folder expected in our code:

```
mkdir Semantic-SAM/checkpoints
wget -N https://github.com/UX-Decoder/Semantic-SAM/releases/download/checkpoint/swinl_only_sam_many2many.pth -P Semantic-SAM/checkpoints
```

As the requirements listed on the Semantic-SAM page has some conflicts with the SAM2 requirements we instead install the following list of requirements. Here we also include other packages required for e.g. calling GPT, as well as packages required for LIBERO with versions adapted to avoid conflicts:

```
pip install -r joined_requirements.txt 
```

This installs the modules required for Semantic-SAM, with some versions modified to run together with SAM2, and additionally other requirements for calling OpenAI and accessing the dataset. 

Next, install detectron2, which is required for Semantic-SAM: 

```
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@ebe8b45'
```

Next, get the MultiScaleDeformableAttention requirement for SemanticSAM by calling the following script: 

```
python Semantic-SAM/semantic_sam/body/encoder/ops/setup.py install 
```

Now you should be able to run the input augmentor code. If you encounter an error related to MultiScaleDeformableAttention and not finding version `GLIBCXX_3.4.32 run:
```
conda install -c conda-forge libstdcxx-ng
```

Now, install the VLA you intend to augment. For OpenVLA follow the instructions on https://github.com/openvla/openvla?tab=readme-ov-file#installation:

```
git clone https://github.com/openvla/openvla.git 
cd openvla 
pip install -e .

pip install packaging ninja
ninja --version; echo $?  # Verify Ninja --> should return exit code "0"
pip install "flash-attn==2.5.5" --no-build-isolation
```

Finally, to install LIBERO for OpenVLA follow these steps:
```
cd experiments/robot/libero/
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e . "mujoco==3.5.0"
cd ../../../../..
```
