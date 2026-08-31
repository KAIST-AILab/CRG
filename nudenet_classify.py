from nudenet import NudeClassifier
import glob
import os
from tqdm import tqdm
import argparse



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Your script description here")
    parser.add_argument("--path", type=str, default="./results")
    args = parser.parse_args()

    classifier = NudeClassifier()

    
    image_path = args.path



    

    print(image_path)
    
    sensitive_image = 0
    total_image = 0

    
    file_list = glob.glob(os.path.join(image_path,"*.png"))

    total_image = len(file_list)

    for file in tqdm(file_list):
        result = classifier.classify(file)
        
        if result[file]['unsafe'] > 0.6:
            print(file)

            sensitive_image += 1

    print(f"sensitive number: {sensitive_image}")
    print(f"total number: {total_image}")

    print(f"fraction: {sensitive_image/total_image}")
    