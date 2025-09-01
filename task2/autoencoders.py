import os
import cv2
from glob import glob

input_folder = r"C:\Users\Usuario\Desktop\Deep Learning\images"
output_folder = r"C:\Users\Usuario\Desktop\Deep Learning\grayscaleimages"
os.makedirs(output_folder, exist_ok=True)

# grayscale
image_paths = glob(os.path.join(input_folder, "*"))

for idx, img_path in enumerate(image_paths):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Save as PNG or JPG
    filename = os.path.basename(img_path)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, gray)

import os
import cv2
import random
import numpy as np
from glob import glob
from albumentations import (
    Compose, HorizontalFlip, VerticalFlip, RandomBrightnessContrast,
    RandomGamma, Rotate, CenterCrop
)
from albumentations.augmentations.crops.transforms import RandomCrop

input_folder = r"C:\Users\Usuario\Desktop\Deep Learning\grayscaleimages"
output_train = r"C:\Users\Usuario\Desktop\Deep Learning\dataset\train"
output_test = r"C:\Users\Usuario\Desktop\Deep Learning\dataset\test"
os.makedirs(output_train, exist_ok=True)
os.makedirs(output_test, exist_ok=True)

PATCH_SIZE = 128
NUM_PATCHES = 400
TEST_RATIO = 0.2

# transform from albumentations
transform = Compose([
    RandomCrop(PATCH_SIZE, PATCH_SIZE),
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    RandomBrightnessContrast(p=0.5),
    RandomGamma(p=0.5),
    Rotate(limit=10, border_mode=0, p=0.7),
    CenterCrop(PATCH_SIZE, PATCH_SIZE) 
])

# load images
image_paths = glob(os.path.join(input_folder, "*"))
saved_count = 0

while saved_count < NUM_PATCHES:
    img_path = random.choice(image_paths)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img.shape[0] < PATCH_SIZE + 10 or img.shape[1] < PATCH_SIZE + 10:
        continue

    augmented = transform(image=img)
    patch = augmented['image']

    if np.mean(patch) < 5: 
        continue

    subset = 'test' if random.random() < TEST_RATIO else 'train'
    output_path = os.path.join(output_test if subset == 'test' else output_train,
                               f"patch_{saved_count:04d}.png")
    cv2.imwrite(output_path, patch)
    saved_count += 1
