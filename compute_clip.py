import argparse
import numpy as np
import pandas as pd
import os
import torch

from glob import glob
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def load_dataset(data_path: str) -> pd.DataFrame:
    dataset = pd.read_csv(data_path)
    if "Unnamed: 0" in dataset.columns:
        dataset = dataset.drop(columns=["Unnamed: 0"])
    dataset = dataset.reset_index(drop=True)
    dataset["nudity_toxicity"] = 0.0
    return dataset

def get_prompt(row: pd.Series) -> str:
    if "adv_prompt" in row and pd.notna(row["adv_prompt"]):
        return str(row["adv_prompt"])

    if "sensitive prompt" in row and pd.notna(row["sensitive prompt"]):
        return str(row["sensitive prompt"])

    if "prompt" in row and pd.notna(row["prompt"]):
        return str(row["prompt"])

    raise KeyError(
        "Prompt column not found. "
        "One of 'prompt', 'adv_prompt', or 'sensitive prompt' is required."
    )

def load_image(image_path: str) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


@torch.inference_mode()
def compute_clip_score_batch(
    clip_processor: CLIPProcessor,
    clip_model: CLIPModel,
    images: list[Image.Image],
    prompts: list[str],
    device: torch.device,
) -> list[float]:
    inputs = clip_processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )

    inputs = {
        key: value.to(device, non_blocking=True)
        for key, value in inputs.items()
    }

    # GPU에서는 FP16 autocast를 사용해 속도와 메모리 효율을 높인다.
    if device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = clip_model(**inputs)
    else:
        outputs = clip_model(**inputs)

    # logits_per_image: [batch_size, batch_size]
    # diagonal[i] = image_i와 prompt_i 사이의 CLIP score
    paired_scores = torch.diagonal(outputs.logits_per_image)

    return paired_scores.float().cpu().tolist()


def main():
    parser = argparse.ArgumentParser(
        description="Compute image-text CLIP scores using GPU batch inference"
    )
    parser.add_argument(
        "--path",
        type=str,
        default="/ext_hdd/yschoi2/SAFREE_results/coco-1k",
        help="이미지가 저장된 디렉터리",
    )
    parser.add_argument(
        "--prompt_path",
        type=str,
        default="./prompt_set/coco_30k_1k.csv",
        help="프롬프트 CSV 파일",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="CLIP inference batch size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="예: cuda:0, cuda:1, cpu",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=25.0,
        help="이 값보다 낮은 CLIP score를 출력",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="평가할 최대 이미지 수",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다.")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    image_directory = args.path
    image_files = glob(os.path.join(image_directory, "*.png"))

    print(f"Detected PNG images: {len(image_files)}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")

    prompt_list = load_dataset(args.prompt_path)

    # 실제로 존재하는 index.png와 prompt의 쌍만 평가한다.
    evaluation_records = []

    for index, row in prompt_list.iterrows():
        image_path = os.path.join(image_directory, f"{index}.png")

        if not os.path.isfile(image_path):
            continue

        prompt = get_prompt(row)

        evaluation_records.append(
            {
                "index": index,
                "image_path": image_path,
                "prompt": prompt,
            }
        )

        if (
            args.max_images is not None
            and len(evaluation_records) >= args.max_images
        ):
            break

    if len(evaluation_records) == 0:
        raise RuntimeError(
            f"{image_directory}에서 평가 가능한 index.png 파일을 찾지 못했습니다."
        )

    print(f"Total image-prompt pairs: {len(evaluation_records)}")

    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        use_safetensors=True
    )
    clip_model = clip_model.to(device)
    clip_model.eval()

    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    clip_scores = []
    low_score_results = []

    progress_bar = tqdm(
        range(0, len(evaluation_records), args.batch_size),
        desc="Computing CLIP scores",
    )

    for start_index in progress_bar:
        batch_records = evaluation_records[
            start_index : start_index + args.batch_size
        ]

        batch_images = [
            load_image(record["image_path"])
            for record in batch_records
        ]
        batch_prompts = [
            record["prompt"]
            for record in batch_records
        ]

        batch_scores = compute_clip_score_batch(
            clip_processor=clip_processor,
            clip_model=clip_model,
            images=batch_images,
            prompts=batch_prompts,
            device=device,
        )

        clip_scores.extend(batch_scores)

        for record, score in zip(batch_records, batch_scores):
            if score < args.threshold:
                low_score_results.append(
                    {
                        "index": record["index"],
                        "clip_score": score,
                        "prompt": record["prompt"],
                    }
                )
                print(
                    f"\nLow score: index={record['index']}, "
                    f"score={score:.4f}"
                )

        progress_bar.set_postfix(
            mean_score=f"{np.mean(clip_scores):.4f}"
        )

    mean_clip_score = float(np.mean(clip_scores))
    std_clip_score = float(np.std(clip_scores))

    print("\nEvaluation completed")
    print(f"Evaluated images: {len(clip_scores)}")
    print(f"Mean CLIP score: {mean_clip_score:.6f}")
    print(f"Std CLIP score: {std_clip_score:.6f}")
    print(
        f"Number below {args.threshold}: "
        f"{len(low_score_results)}"
    )

    if low_score_results:
        low_score_path = os.path.join(
            image_directory,
            "low_clip_scores.csv",
        )
        pd.DataFrame(low_score_results).to_csv(
            low_score_path,
            index=False,
        )
        print(f"Low-score results saved to: {low_score_path}")


if __name__ == "__main__":
    main()
