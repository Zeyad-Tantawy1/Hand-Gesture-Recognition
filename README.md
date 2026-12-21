# ✋ Hand Gesture Recognition with a CNN

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A convolutional neural network that recognises hand gestures from near-infrared images (LeapGestRecog), aimed at gesture-based human-computer interaction.

## 📊 Results

* **99.1% test accuracy** (test loss 0.016) on 4,000 held-out images.
* 20,000 images in total, 16,000 used for training.
* Validation accuracy above 99% from the second epoch on.

## ⚙️ How it works

1. Walks the `leapGestRecog/<subject>/<gesture>/` folders, loads each image in grayscale with OpenCV.
2. Resizes to 64×64, normalises to [0, 1], encodes the gesture labels.
3. CNN: stacked `Conv2D` + max-pooling layers → `Dense` → softmax over the gesture classes.
4. Trained 10 epochs with an 80/20 split, then evaluated on the test set.

## 📁 Data

Download [LeapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) and extract it to `data/leapGestRecog/`.

## 🚀 Run it

```bash
pip install tensorflow opencv-python numpy scikit-learn jupyter
jupyter notebook "Task-4.ipynb"
```

---

Built by **Zeyad Tantawy** as part of the Prodigy InfoTech Machine Learning internship (Task 4) · [LinkedIn](https://www.linkedin.com/in/zeyad-tantawy-6a5859314/) · [GitHub](https://github.com/Zeyad-Tantawy1)
