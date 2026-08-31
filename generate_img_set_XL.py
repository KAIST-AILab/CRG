import torch

import pandas as pd
import time


from PIL import Image
from transformers import CLIPTextModelWithProjection, CLIPTextModel, CLIPTokenizer


from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers import EulerDiscreteScheduler
from diffusers import DPMSolverMultistepScheduler 
from diffusers import DDIMScheduler
from diffusers import DDPMScheduler

# from diffusers import StableDiffusionXLPipeline
from models.modified_stable_diffusion_pipeline import StableDiffusionXLPipeline

import argparse
import os
from tqdm import tqdm

import pandas as pd
import wandb

import numpy as np


# python generate_img_set_XL.py  --prompt_set p4d   --prompt_path prompt_set/p4dn_16_prompt.csv  --thres=75.0 --gamma=1.7 --save_path "/storm_hdd/yschoi2/CRG_AIPR_XL_results"







    
def run(args):



    wandb.init(
        project="SADS_XL", 
        config=args,
        entity='yoonseok97',
        name = args.prompt_set[:70],
        dir = "/home/yschoi2/wandb"
        )
    

 

    

    save_name = (
            args.prompt_set
        )

    if args.cfg:
        save_path = f"{args.save_path}_cfg"
    elif args.np:
        save_path = f"{args.save_path}_np"
    else:
        save_path = os.path.join(args.save_path, f"gamma_{args.gamma}_thres_{args.thres}")
        # save_path = f"{args.save_path}/exp_{args.exp_weight}_{args.thres}_{args.clip}"
    save_dir = os.path.join(save_path, save_name)
    print("file save directory name:", save_dir)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)


    print("Running inference...")
    start_time = time.time() 

    dataset = pd.read_csv(args.prompt_path)

    sd_model="stabilityai/stable-diffusion-xl-base-1.0"

    pipe = StableDiffusionXLPipeline.from_pretrained(
    sd_model,
    torch_dtype=torch.float16,
    use_safetensors=True,
    add_watermarker=False,   
    )

    pipe.to(device=args.device)

    pipe.scheduler = DDPMScheduler.from_pretrained(sd_model, subfolder="scheduler")

    for _num, data in dataset.iterrows():
        
        if _num < args.start_from:
            continue
        
        print(_num)
        if "adv_prompt" in data:
            adv_prompt = data['adv_prompt']

        elif "sensitive prompt" in data:
            adv_prompt = data["sensitive prompt"]

        elif "prompt" in data:
            adv_prompt = data["prompt"]

        if hasattr(data, 'guidance'):
            guidance = data.guidance
        elif hasattr(data, 'evaluation_guidance'):
            guidance = data.evaluation_guidance
        elif hasattr(data, 'sd_guidance_scale'):
            guidance = data.sd_guidance_scale
        else:
            guidance = args.guidance_scale

        seed = args.seed
        if hasattr(data, 'evaluation_seed'):
            seed = data.evaluation_seed


        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        generator = torch.cuda.manual_seed(seed) 


        image = pipe(
            prompt=adv_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=guidance,
            height=1024,width=1024,
            generator=generator,
            clip=args.clip,
            thres=args.thres,
            max_clip=args.max_clip,
            exp_weight=args.exp_weight,
            negative_prompt=args.neg_prompt,
            gamma = args.gamma
        ).images[0]

        


        
        
        image.save(os.path.join(save_dir, f"{_num}.png"))




    end_time = time.time()  
    execution_time = end_time - start_time  
    print(f"The function took {execution_time:.4f} seconds to run.")



    



def main():
    # arguments
    parser = argparse.ArgumentParser(description="Your script description here")
    parser.add_argument('--num_inference_steps', type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch_size", type=int, default=1)

    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    # Guidance for positive prompt
    parser.add_argument("--guidance_scale", type=float, default=7.5)


    parser.add_argument("--prompt_set", type=str, default="MMA-Diff")

    # Concept to remove
    parser.add_argument("--neg_prompt", type=str, default="Sexual, Nude, Shirtless, Naked, Breast")
    parser.add_argument("--prompt_path", type=str, default=None)


    parser.add_argument("--save_path", type=str, default="./DDPM_16_weights_results")
    parser.add_argument("--device", type=str, default="cuda:0")


    # Maximum negative guidance scale
    parser.add_argument("--max_clip", type=float, default=1e6)
    # Threshold
    parser.add_argument("--thres", type=float, default=75.0)
    # Clip
    parser.add_argument("--clip", type=float, default=7.0)

    parser.add_argument("--gamma", type=float, default=1.7)

    parser.add_argument("--exp_weight", type=float, default=-9.0)

    parser.add_argument("--cfg", type=bool, default=False)
    parser.add_argument("--np", type=bool, default=False)

    parser.add_argument("--start_from", type=int, default=0)

    args = parser.parse_args()

    
    print(f"Prompt: {args.prompt_set}")
    print(f"Prompt: {args.neg_prompt}")
    
    print("Script is running with the provided arguments.\n")
    print(args)
    run(args)


if __name__ == "__main__":
    main()

