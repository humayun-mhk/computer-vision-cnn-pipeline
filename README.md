# Deep Learning Image Classification

A comprehensive deep learning project implementing Convolutional Neural Networks (CNNs) for image classification tasks using TensorFlow and Keras. This repository contains two complete implementations: CIFAR-10 classification and custom flower species recognition.

## 🎯 Project Overview

This project demonstrates practical applications of deep learning in computer vision through two distinct classification tasks:

1. **CIFAR-10 Classification**: Multi-class classification of 10 object categories from the CIFAR-10 dataset
2. **Flower Recognition**: Classification of 5 flower species (daisy, dandelion, rose, sunflower, tulip) using transfer learning techniques

## 📊 Datasets

### CIFAR-10 Dataset
- **Size**: 60,000 color images (32x32 pixels)
- **Classes**: 10 mutually exclusive categories
- **Split**: 50,000 training images, 10,000 testing images
- **Categories**: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

### Flowers Dataset
- **Source**: Kaggle Flowers Recognition Dataset
- **Classes**: 5 flower species (Daisy, Dandelion, Rose, Sunflower, Tulip)
- **Image Size**: Resized to 180x180 pixels
- **Split**: 80% training, 20% validation

## 🏗️ Model Architecture

### CIFAR-10 CNN Architecture
```
Layer (type)                Output Shape              Params
=================================================================
Conv2D                      (None, 30, 30, 32)        896
MaxPooling2D                (None, 15, 15, 32)        0
Conv2D                      (None, 13, 13, 64)        18,496
MaxPooling2D                (None, 6, 6, 64)          0
Conv2D                      (None, 4, 4, 64)          36,928
Flatten                     (None, 1024)              0
Dense                       (None, 64)                65,600
Dense                       (None, 10)                650
=================================================================
```

### Flower Classification CNN Architecture
```
Layer (type)                Output Shape              Params
=================================================================
Rescaling                   (None, 180, 180, 3)       0
Conv2D                      (None, 180, 180, 16)      448
MaxPooling2D                (None, 90, 90, 16)        0
Conv2D                      (None, 90, 90, 32)        4,640
MaxPooling2D                (None, 45, 45, 32)        0
Conv2D                      (None, 45, 45, 64)        18,496
MaxPooling2D                (None, 22, 22, 64)        0
Dropout (0.2)               (None, 22, 22, 64)        0
Flatten                     (None, 30976)             0
Dense                       (None, 128)               3,965,056
Dense                       (None, 5)                 645
=================================================================
```

## 🚀 Features

- **Data Preprocessing**: Automated data normalization and augmentation
- **Data Augmentation**: Random flips, rotations, and zoom for improved generalization
- **Regularization**: Dropout layers to prevent overfitting
- **Performance Visualization**: Training/validation accuracy and loss plots
- **Model Evaluation**: Confusion matrix and prediction visualization
- **Real-time Prediction**: Inference on new images with confidence scores

## 📋 Requirements

```txt
tensorflow>=2.10.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.0.0
Pillow>=9.0.0
kaggle>=1.5.12
```

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/deep-learning-image-classification.git
cd deep-learning-image-classification
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. For Flower Classification, set up Kaggle API:
```bash
# Place your kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## 💻 Usage

### CIFAR-10 Classification

```python
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

# Load and preprocess data
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_images, test_images = train_images / 255.0, test_images / 255.0

# Build model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10)
])

# Compile and train
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

history = model.fit(train_images, train_labels, epochs=10,
                    validation_data=(test_images, test_labels))
```

### Flower Classification

```python
import tensorflow as tf
from tensorflow.keras import layers
import pathlib

# Load dataset
data_dir = pathlib.Path("flowers")
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(180, 180),
    batch_size=32
)

# Build model with data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

model = tf.keras.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(5)
])

# Train model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

history = model.fit(train_ds, validation_data=val_ds, epochs=15)
```

### Making Predictions

```python
import numpy as np

# Load and preprocess image
img = tf.keras.utils.load_img('path/to/image.jpg', target_size=(180, 180))
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)

# Predict
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

print(f"Predicted class: {class_names[np.argmax(score)]}")
print(f"Confidence: {100 * np.max(score):.2f}%")
```

## 📈 Results

### CIFAR-10 Model Performance
- **Test Accuracy**: ~70-75% (baseline model)
- **Training Time**: ~10 epochs
- **Model Size**: ~122,000 parameters

### Flower Classification Performance
- **Validation Accuracy**: ~75-85% (with data augmentation)
- **Training Time**: ~15 epochs
- **Model Size**: ~4 million parameters

## 📊 Visualization

The project includes comprehensive visualization tools:

- **Sample Images**: Display of training data with labels
- **Training Progress**: Real-time accuracy and loss curves
- **Confusion Matrix**: Heatmap showing classification performance
- **Prediction Results**: Side-by-side comparison of predictions vs ground truth

## 🎓 Key Concepts Demonstrated

1. **Convolutional Neural Networks (CNNs)**
2. **Data Preprocessing and Normalization**
3. **Data Augmentation Techniques**
4. **Regularization (Dropout)**
5. **Transfer Learning Principles**
6. **Model Evaluation Metrics**
7. **Visualization of Results**

## 🔍 Model Evaluation

### Confusion Matrix Analysis
- Visualize class-wise prediction accuracy
- Identify commonly confused classes
- Evaluate model bias and errors

### Performance Metrics
- Training/Validation Accuracy
- Training/Validation Loss
- Per-class Precision and Recall

## 🛠️ Future Improvements

- [ ] Implement transfer learning with pre-trained models (VGG16, ResNet, EfficientNet)
- [ ] Add model checkpointing and early stopping
- [ ] Implement cross-validation for robust evaluation
- [ ] Deploy model as REST API using Flask/FastAPI
- [ ] Create web interface for real-time predictions
- [ ] Add support for more datasets and classes
- [ ] Implement ensemble methods for improved accuracy
- [ ] Optimize model for mobile deployment (TensorFlow Lite)



## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request



## 🙏 Acknowledgments

- TensorFlow and Keras teams for excellent documentation
- CIFAR-10 dataset creators (Alex Krizhevsky, Geoffrey Hinton)
- Kaggle community for the Flowers Recognition dataset
- Deep Learning community for continuous inspiration

## 📚 References

- [TensorFlow Image Classification Tutorial](https://www.tensorflow.org/tutorials/images/classification)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Convolutional Neural Networks for Visual Recognition (CS231n)](http://cs231n.stanford.edu/)

## 📧 Contact

For questions or feedback, please reach out:
- Email: humayunkhann47@gmail.com
- GitHub: [@yourusername](https://github.com/humayun-mhk)
- LinkedIn: [Your Name](https://www.linkedin.com/in/humayun-mhk-927407251/)

---

⭐ If you found this project helpful, please consider giving it a star!
