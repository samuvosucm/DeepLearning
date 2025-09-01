import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import glob
import cv2

MODEL_PATH = "omr_cnn_model.h5"
TEST_DIR = "test_samples"
IMG_SIZE = (64, 64)

def distort_image(img_array):
    img = (img_array * 255).astype(np.uint8).squeeze()

    angle = np.random.uniform(-5, 5)
    center = (IMG_SIZE[0]//2, IMG_SIZE[1]//2)
    M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)

    tx = np.random.uniform(-2, 2)
    ty = np.random.uniform(-2, 2)
    M_trans = np.array([[1, 0, tx], [0, 1, ty]], dtype=np.float32)

    M = M_rot.copy()
    M[0, 2] += M_trans[0, 2]
    M[1, 2] += M_trans[1, 2]

    img = cv2.warpAffine(img, M, IMG_SIZE, borderMode=cv2.BORDER_REPLICATE)

    alpha = np.random.uniform(0.9, 1.1)
    beta = np.random.uniform(-10, 10)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    ksize = np.random.choice([1, 3])
    if ksize > 1:
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img.astype(np.float32) / 255.0

def main():
    model = load_model(MODEL_PATH)

    filepaths = glob.glob(os.path.join(TEST_DIR, "*.*"))
    true_labels = [os.path.basename(path).split("_")[0] for path in filepaths]

    label_encoder = LabelEncoder()
    label_encoder.fit(["Eight", "Half", "Quarter", "Sixteenth", "Whole"])
    true_encoded = label_encoder.transform(true_labels)

    X = []
    for path in filepaths:
        img = load_img(path, target_size=IMG_SIZE, color_mode="grayscale")
        img_array = img_to_array(img) / 255.0
        distorted_img = distort_image(img_array)
        distorted_img = np.expand_dims(distorted_img, axis=-1)
        X.append(distorted_img)

    X = np.array(X)

    pred_probs = model.predict(X)
    pred_classes = np.argmax(pred_probs, axis=1)
    pred_labels = label_encoder.inverse_transform(pred_classes)

    print("\nClassification Report:")
    print(classification_report(true_encoded, pred_classes, target_names=label_encoder.classes_))
    print("Accuracy:", accuracy_score(true_encoded, pred_classes))

    classes = label_encoder.classes_
    examples_per_class = 2
    selected_indices = []

    for cls_index in range(len(classes)):
        cls_indices = np.where(pred_classes == cls_index)[0]
        if len(cls_indices) >= examples_per_class:
            selected = cls_indices[:examples_per_class]
        else:
            selected = cls_indices 
        selected_indices.extend(selected)

    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(selected_indices):
        plt.subplot(len(classes), 2, i+1)
        plt.imshow(X[idx].squeeze(), cmap="gray")
        plt.title(f"True: {true_labels[idx]}\nPred: {pred_labels[idx]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
