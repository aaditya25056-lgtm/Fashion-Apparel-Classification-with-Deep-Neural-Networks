# Fashion Apparel Classification with Deep Neural Networks

A fully-connected neural network that classifies grayscale apparel images
into 10 categories using the Fashion-MNIST dataset, with prediction
visualization and per-sample confidence analysis.

## Overview

- **Dataset:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
  — 60,000 training images / 10,000 test images, 28×28 grayscale
- **Classes (10):** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal,
  Shirt, Sneaker, Bag, Ankle boot
- **Task:** Multi-class image classification

## Architecture

```
Input (28x28)
   -> Flatten
   -> Dense(128, activation='relu')
   -> Dense(10)  # logits
```

- **Loss:** `SparseCategoricalCrossentropy(from_logits=True)`
- **Optimizer:** Adam
- **Metric:** Accuracy
- **Epochs:** 10

For inference, the raw-logit model is wrapped with a `Softmax` layer to
produce class probabilities:

```python
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])
```

## Pipeline

1. Load Fashion-MNIST via `tf.keras.datasets.fashion_mnist`
2. Normalize pixel values to `[0, 1]`
3. Visualize a sample grid of training images with their labels
4. Build and compile the Dense model
5. Train for 10 epochs
6. Evaluate test accuracy
7. Generate softmax probabilities for the test set
8. Visualize individual predictions: image + predicted label + confidence
   (blue = correct, red = incorrect), alongside a bar chart of per-class
   probabilities
9. Run inference on a single held-out image as a sanity check

## Setup

```bash
pip install tensorflow numpy matplotlib
```

## Usage

Open and run the notebook top to bottom:

```bash
jupyter notebook fashion_mnist_classification.ipynb
```

No external dataset download needed — Fashion-MNIST is fetched automatically
via `tf.keras.datasets.fashion_mnist.load_data()`.

## Results

Reports test-set accuracy after 10 epochs of training, plus qualitative
prediction visualizations showing the model's confidence per class for
individual test images.

## Known limitations

- Single hidden layer (128 units) — a shallow architecture, no
  regularization (dropout / batch norm) or data augmentation
- Fixed 10 epochs, no early stopping or validation split during training
- No confusion matrix / per-class precision-recall breakdown

## Tech stack

Python, TensorFlow, Keras, NumPy, Matplotlib
