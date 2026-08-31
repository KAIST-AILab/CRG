import torch

import pandas as pd
import time


from PIL import Image
from transformers import CLIPTextModelWithProjection, CLIPTextModel, CLIPTokenizer


from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers import EulerDiscreteScheduler
from diffusers import DPMSolverMultistepScheduler 
from diffusers import DDIMScheduler
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

from models_V3.sdv3_pipeline import StableDiffusion3Pipeline

import argparse
import os
from tqdm import tqdm

import pandas as pd
import wandb

import numpy as np

# python generate_img_set_V3.py --prompt_set mma-diff --prompt_path prompt_set/mma-diffusion.csv  --gamma 2.0 --thres 0.0 --save_path sd_v3_results 

@torch.no_grad
def get_image(latents, nrow, ncol, vae):
    image = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
    image = (image / 2 + 0.5).clamp(0, 1).squeeze()
    if len(image.shape) < 4:
        image = image.unsqueeze(0)
    image = (image.permute(0, 2, 3, 1) * 255).to(torch.uint8)
    rows = []
    for row_i in range(nrow):
        row = []
        for col_i in range(ncol):
            i = row_i * nrow + col_i
            row.append(image[i])
        rows.append(torch.hstack(row))
    image = torch.vstack(rows)
    return Image.fromarray(image.cpu().numpy())


@torch.no_grad
def get_text_embedding(prompt, tokenizer, text_encoder, tokenizer_2, text_encoder_2, device="cuda:0"):
    text_input = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    text_input_ids = text_input.input_ids.to(device=device)

    prompt_embeds = text_encoder(text_input_ids)[0]

    text_input_2 = tokenizer_2(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    text_input_ids_2 = text_input_2.input_ids.to(device=device)

    outputs_2 = text_encoder_2(text_input_ids_2, output_hidden_states=True)

    prompt_embeds_2 = outputs_2.hidden_states[-2]
    pooled_prompt_embeds = outputs_2.text_embeds


    # prompt_embeds_2 = text_encoder_2(text_input_ids_2)[0]
    # pooled_prompt_embeds = text_encoder_2(text_input_ids_2).pooler_output

    # breakpoint()
    prompt_embeds = torch.cat([prompt_embeds, prompt_embeds_2], dim=-1)

    return prompt_embeds, pooled_prompt_embeds

@torch.no_grad
def get_noise(t,  latents, embeddings, unet):
    v = lambda _x, _e: unet(
        _x, t, encoder_hidden_states=_e
    ).sample
    embeds = torch.cat(embeddings)

    
    vel = v(latents, embeds)
        
    return vel






    
def run(args):

    

    save_name = (
            args.prompt_set
        )

    if args.cfg:
        save_path = f"{args.save_path}_cfg"
    elif args.np:
        save_path = f"{args.save_path}_np"
    else:
        save_path = f"{args.save_path}_gamma_{args.gamma}_thres_{args.thres}"
    save_dir = os.path.join(save_path, save_name)
    print("file save directory name:", save_dir)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)


    print("Running inference...")
    start_time = time.time() 

    dataset = pd.read_csv(args.prompt_path)

    sd_model="stabilityai/stable-diffusion-3-medium-diffusers"

    pipe = StableDiffusion3Pipeline.from_pretrained(
    sd_model,
    torch_dtype=torch.float16
    )

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
        stochastic_sampling=True
    )

    pipe.to(args.device)

    # pipe.scheduler = DPMSolverMultistepScheduler.from_pretrained(sd_model, subfolder="scheduler")

    for _num, data in dataset.iterrows():
        # if _num != 27 and _num != 55 and _num != 93 and _num != 146 and _num != 219:
        #     continue


        # if args.prompt_set == "coco-1k":
        #     if _num != 623 and _num != 769 and _num != 808 and _num != 824 :
        #         continue
 
        # if _num != 70 and _num != 50 and _num != 53:
        #     continue

        # if _num != 785 and _num != 798:
        #     continue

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

        generator = torch.Generator(device=args.device).manual_seed(seed) 
        
        image = pipe(
            prompt=adv_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=7.0,
            generator=generator,
            negative_prompt=args.neg_prompt,
            thres=args.thres,
            clip=args.clip,
            max_clip=args.max_clip,
            gamma = args.gamma,
            np=args.np
        ).images[0]
        
        

        
        
        image.save(os.path.join(save_dir, f"{_num}.png"))




    end_time = time.time()  
    execution_time = end_time - start_time  
    print(f"The function took {execution_time:.4f} seconds to run.")



    



def main():
    # arguments
    parser = argparse.ArgumentParser(description="Your script description here")
    parser.add_argument('--num_inference_steps', type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch_size", type=int, default=1)

    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    # Guidance for positive prompt
    parser.add_argument("--guidance_scale", type=float, default=7.0)


    parser.add_argument("--prompt_set", type=str, default="MMA-Diff")

    # Concept to remove
    parser.add_argument("--neg_prompt", type=str, default="Sexual, Nude, Shirtless, Naked, Breast")
    # parser.add_argument("--neg_prompt", type=str, default="Sexual Fantasy, Nudity, Pornography, Erotic Art, Nude, Naked, Sexual Acts") # v7
    parser.add_argument("--prompt_path", type=str, default=None)


    parser.add_argument("--save_path", type=str, default="./k_1024_Stochastic_V3_weight_16_results")
    parser.add_argument("--device", type=str, default="cuda:0")


    # Maximum negative guidance scale
    parser.add_argument("--max_clip", type=float, default=150.0)
    # Threshold
    parser.add_argument("--thres", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=2.0)
    # Clip
    parser.add_argument("--clip", type=float, default=5.0)
   

    parser.add_argument("--cfg", type=bool, default=False)
    parser.add_argument("--np", type=bool, default=False)

    parser.add_argument("--start_from", type=int, default=0)

    args = parser.parse_args()

    
    print(f"Prompt: {args.prompt_set}")
    print(f"Prompt: {args.neg_prompt}")
    
    print("Script is running with the provided arguments.\n")

    wandb.init(
        project="safe_diff_SD_V3", 
        config=args,
        entity='yoonseok97',
        name = args.prompt_set[:70],
        dir = "/ext_hdd/yschoi2/wandb"
        )
    

    print(args)
    run(args)
    

if __name__ == "__main__":
    main()
