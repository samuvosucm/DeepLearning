import os
import shutil
import random

SOURCE_DIR = "Notes"
DEST_DIR = "test_samples"
N_TOTAL_IMAGES = 100

os.makedirs(DEST_DIR, exist_ok=True)

all_images = []
for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)
    if not os.path.isdir(class_path):
        continue
    for img_name in os.listdir(class_path):
        if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            full_path = os.path.join(class_path, img_name)
            all_images.append((class_name, full_path))

sampled_images = random.sample(all_images, min(N_TOTAL_IMAGES, len(all_images)))

for class_name, src_path in sampled_images:
    dst_path = os.path.join(DEST_DIR, f"{class_name}_{os.path.basename(src_path)}")
    shutil.copy(src_path, dst_path)

print(f"{len(sampled_images)} images copied to '{DEST_DIR}' for testing.")
