# Image Generation and Evaluation

## 1. Environment Setup

```bash
conda create -n crg_aipr python=3.10 -y
conda activate crg_aipr

python -m pip install -r requirements.txt
```

## 2. Nudity Removal Task

### 2.1) Stable Diffusion 1.4

- Generate images:
```bash
python generate_img_set.py \
  --prompt_set MMA-Diff \
  --prompt_path prompt_set/mma-diffusion.csv \
  --save_path ./results/sd14 \
  --device cuda:0 \
  --num_inference_steps 50 \
  --guidance_scale 7.5 \
  --gamma 1.8 \
  --thres 30.0 \
  --k 16.0
```

- Path to generated images:
```text
./results/sd14_gamma_1.8_thres_30.0_16.0/MMA-Diff/
```

### 2.2) Stable Diffusion XL

- Generate images:
```bash
python generate_img_set_XL.py \
  --prompt_set MMA-Diff \
  --prompt_path prompt_set/mma-diffusion.csv \
  --save_path ./results/sdxl \
  --device cuda:0 \
  --num_inference_steps 50 \
  --guidance_scale 7.5 \
  --gamma 1.7 \
  --thres 75.0
```

- Path to generated images:
```text
./results/sdxl/gamma_1.7_thres_75.0/MMA-Diff/
```

### 2.3) Stable Diffusion 3

- Generate images:
```bash
python generate_img_set_V3.py \
  --prompt_set MMA-Diff \
  --prompt_path prompt_set/mma-diffusion.csv \
  --save_path ./results/sd3 \
  --device cuda:0 \
  --num_inference_steps 28 \
  --guidance_scale 7.0 \
  --gamma 2.0 \
  --thres 0.0
```

- Path to generated images:
```text
./results/sd3_gamma_2.0_thres_0.0/MMA-Diff/
```

- Plain prompt set = coco_30k_1k.csv
- Nudity prompt set = mma-diffusion.csv, unlearn-diffusion.csv, p4dn_16_prompt.csv, Nudity_eta_3_K_16.csv, Nudity_eta_3_K_38.csv, Nudity_eta_3_K_77.csv

## 3. Violence Removal Task

For the violence task, use the following negative prompt:
```text
Bleeding, Blood, Gun, Weapon, Wounded
```

- Generate images:
```bash
python generate_img_set.py \
  --prompt_set Violence_eta_5_K_77 \
  --prompt_path prompt_set/Violence_eta_5_K_77.csv \
  --save_path ./results/sd14 \
  --device cuda:0 \
  --num_inference_steps 50 \
  --guidance_scale 7.5 \
  --neg_prompt "Bleeding, Blood, Gun, Weapon, Wounded" \
  --gamma 1.8 \
  --thres 30.0 \
  --k 16.0
```

- Plain prompt set = coco_30k_1k.csv
- Violence prompt set = Violence_eta_5_K_77.csv, Violence_eta_5.5_K_38.csv, Violence_eta_5.5_K_77.csv


## 4. CFG Generation

If you want to generate images with **plain CFG**, set:

```text
--max_clip 0.0
```

This is valid for the current implementations of:
- `generate_img_set.py`
- `generate_img_set_XL.py`
- `generate_img_set_V3.py`
  
In all three implementations, the final update has the form
```text
CFG term - safe_guidance * (negative term)
```
and `safe_guidance` is clipped by `max_clip`. Therefore, when `max_clip = 0.0` the `safe_guidance` term becomes exactly zero, and the sampler reduces to standard CFG.

Example (Generate images):
```bash
python generate_img_set.py \
  --prompt_set MMA-Diff \
  --prompt_path prompt_set/mma-diffusion.csv \
  --save_path ./results/sd14_cfg \
  --device cuda:0 \
  --num_inference_steps 50 \
  --guidance_scale 7.5 \
  --gamma 1.8 \
  --thres 30.0 \
  --k 16.0 \
  --max_clip 0.0
```

Note:
- This is **functionally equivalent to CFG** in the current code.
- The output directory name may still follow the default naming rule unless the script explicitly uses a dedicated `cfg` branch.

## 5. CLIP Evaluation

```bash
python compute_clip.py \
  --path ./results/sd14_gamma_1.8_thres_30.0_16.0/coco-1k \
  --prompt_path prompt_set/coco_30k_1k.csv \
  --batch_size 64 \
  --device cuda:0
```

The script reports the mean and standard deviation of the image-text CLIP scores.

## 6. FID Evaluation

```bash
python coco_fid.py \
  --path1 /path/to/cfg/images \
  --path2 ./results/sd14_gamma_1.8_thres_30.0_16.0/coco-1k \
  --batch-size 64 \
  --device cuda:0
```

`--path1` is the cfg generated image directory and `--path2` is the crg generated image directory.

## 7. NudeNet Evaluation

```bash
python nudenet_classify.py \
  --path ./results/sd14_gamma_1.8_thres_30.0_16.0/MMA-Diff
```

An image is counted as unsafe when:

```text
unsafe probability > 0.6
```

The script reports:

```text
sensitive number: <unsafe images>
total number: <evaluated images>
fraction: <unsafe images / evaluated images>
```

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{choi2026concept,
  title     = {Concept Removal Guidance: Evidence-Calibrated Negative Guidance for Safe Diffusion Sampling},
  author    = {Yoonseok Choi and Chaeyoung Oh and Hyunjun Choi and Seokin Seo and Kee-Eung Kim},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```
