from PIL import Image
import numpy as np
from glob import glob
from unet_model import unet_model
from utils import plot_imgs
from os.path import join, exists, basename
from os import makedirs
import matplotlib.pyplot as plt

path_to_images = r'C:\Users\Usuario\Desktop\Deep Learning\task3\augmented\test\images'
path_to_masks = r'C:\Users\Usuario\Desktop\Deep Learning\task3\augmented\test\masks'
path_to_results = 'Segmentations'

image_size = (96, 96)

def load_image(fn, img_size):
    im = Image.open(fn).convert("L")  # Convert to grayscale
    im_array = np.array(im.resize(img_size, Image.NEAREST))
    return im_array


def load_data(path_to_raw, path_to_labels, img_size):
    # Load images
    image_files = sorted(glob(path_to_raw + '/*.jpg'))
    images = np.stack([load_image(filename, img_size) for filename in image_files])

    # Load labels
    label_files = sorted(glob(path_to_labels + '/*.png'))
    labels = np.stack([load_image(filename, img_size) for filename in label_files])

    return images, labels, label_files


def test_model(display_plot=True, save_predictions=False):
    
    imgs_np, masks_np, label_files = load_data(path_to_images, path_to_masks, image_size)
    
    x = np.asarray(imgs_np, dtype=np.float32)/255
    y = np.asarray(masks_np, dtype=np.float32)/255
    
    y_val = y.reshape(y.shape[0], y.shape[1], y.shape[2], 1)
    x_val = x.reshape(x.shape[0], x.shape[1], x.shape[2], 1)
    
    
    input_shape = x_val[0].shape
    
    model = unet_model(
        input_shape,
        num_classes=1,
        filters=64,
        dropout=0.2,
        num_layers=4,
        output_activation='sigmoid'
    )
    
    
    model_filename = 'unet_model.h5'
    model.load_weights(model_filename)
    
    from time import time
    
    start = time()
    y_pred = model.predict(x_val)
    end = time()
    print(f'Prediction of {len(y_pred):d} images in {end - start:.2f}s')
    
    if display_plot:
        p = np.random.permutation(len(x_val))
        num_tests = 8
        fig, _ = plot_imgs(org_imgs=x_val[p], mask_imgs=y_val[p], pred_imgs=y_pred[p], nm_img_to_plot=num_tests)
        fig.set_size_inches(8, 10)

    if save_predictions:
        if not exists(path_to_results):
            makedirs(path_to_results)

        for i, segmentation in enumerate(y_pred):
            filename = basename(label_files[i])
            filename = filename.replace('roi', 'seg')
            im = Image.fromarray(np.squeeze(segmentation*255).astype('uint8'), 'L')
            im.save(join(path_to_results, filename))


if __name__ == '__main__':
    test_model(display_plot=True, save_predictions=False)
    