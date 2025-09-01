# Musical Notes Recognition  
*by Samuel Pérez Vos*  

## Introduction  
Optical Music Recognition (OMR) is the process of automatically reading and interpreting musical notation from printed or handwritten sheet music.  

Accurate recognition of music notes is a fundamental step in enabling OMR systems to digitize music scores, making them searchable, editable, and playable by computer applications.  

This project focuses on building a deep learning model to recognize individual music notes from images. Music note recognition is crucial for applications such as:  
- Music education  
- Digital archiving of musical works  
- Automatic transcription  
- Interactive music software  

By automating note recognition, OMR systems can reduce the manual effort required to transcribe music and open new possibilities for music analysis, retrieval, and synthesis.  

This project implements a **Convolutional Neural Network (CNN)** model that can classify different types of music notes from grayscale images, serving as a foundational component for advanced OMR pipelines.  

---

## Dataset Description (Training)  
For training, the [Music Notes Dataset](https://www.kaggle.com/datasets/kishanj/music-notes-datasets) from Kaggle was used.  

It contains five different types of musical note symbols:  
- Whole note  
- Half note  
- Quarter note  
- Eighth note  
- Sixteenth note  

Each class includes approximately 1,000 labeled grayscale images, for a total of around 5,000 samples.  

### Key features of the dataset  
- Balanced classes: Approximately equal number of images per class.  
- Standardized format: Grayscale images, uniform dimensions.  
- Labeled data: Supervised learning ready.  

This dataset is visually and structurally similar to MNIST, making it well-suited for CNN training.  

---

## Dataset Description (Testing)  
The test set comes from the same source but includes slight realistic distortions such as:  
- Small rotations  
- Translations  
- Brightness adjustments  
- Noise  

These distortions simulate imperfections found in scanned or handwritten music notes, allowing us to test the model’s robustness.  

---

## Model Architecture  
The CNN classifies 64×64 grayscale images into 5 categories.  

- Input: (64, 64, 1) grayscale images  
- Conv Layer 1: 32 filters, 3×3 kernel, ReLU  
- Max Pooling 1: 2×2  
- Conv Layer 2: 64 filters, 3×3 kernel, ReLU  
- Max Pooling 2: 2×2  
- Flatten → Dense layer  
- Dense Layer: 128 neurons, ReLU  
- Dropout: 50%  
- Output Layer: 5 neurons, softmax  

**Optimizer**: Adam  
**Loss**: Categorical Crossentropy  
**Metric**: Accuracy  

---

## Results  
The CNN achieved 94% accuracy on distorted handwritten test notes.  

<img width="768" height="336" alt="image" src="https://github.com/user-attachments/assets/2b32aaa1-9155-4695-8520-8eef9e19be76" />

### Class-wise Performance  
- Eighth: Precision = 0.79, Recall = 1.00, F1 = 0.88  
- Half: Precision = 1.00, Recall = 1.00, F1 = 1.00  
- Quarter: Precision = 0.96, Recall = 1.00, F1 = 0.98  
- Sixteenth: Precision = 1.00, Recall = 0.67, F1 = 0.80  
- Whole: Precision = 1.00, Recall = 1.00, F1 = 1.00  

**Macro Average**:  
- Precision = 0.95  
- Recall = 0.93  
- F1-score = 0.93  

---

## Conclusion and Retrospectives  
This project demonstrates a convolutional neural network’s ability to classify individual music note images with high accuracy, even when those images are subject to realistic distortions that mimic handwritten imperfections.  

The model performs well across most note classes, showing robustness to common image variations.  

While the current approach shows promising results for note-level classification, it is not sufficient for practical, end-to-end OMR applications. Real-world OMR involves much more than recognizing isolated notes; it requires handling entire scores, extracting staff lines, symbols, and musical context, and resolving spatial relationships between elements.  

Future work should extend this project by integrating detection and segmentation methods, building pipelines to process complete sheet music images, and evaluating performance on real scanned handwritten scores. Additionally, exploring data augmentation and more advanced architectures could further improve robustness and accuracy in more complex OMR tasks.  

---

## Dataset Link  
[Music Notes Dataset on Kaggle](https://www.kaggle.com/datasets/kishanj/music-notes-datasets)
