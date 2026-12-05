# kan-conv — KAN image classification project

Build order (see KAN_Project_Plan.docx):
1. Setup + baseline  2. Iris repair  3. KANLinear (done)  4. MNIST pipeline
5. Reference CNN  6. Approach A (CNN + KAN)   (done)  7. KANConv2d  8. Approach B  9. Compare  10. Improve

## Run
    pip install -r requirements.txt
    pytest                                  # tests for KANLinear
    python experiments/iris_compare.py      # KAN vs MLP, 5 seeds

    python experiments/train_images.py --dataset mnist --models ref ref_bn a1 a2 --seeds 0 1 2 --epochs 10
    python experiments/summarize.py         # table from experiments/results.csv

## Model Architectures

The project implements four architectures to investigate the integration of Kolmogorov-Arnold Networks (KANs) into convolutional neural networks.

### Architecture Overview

| Model | Feature Extractor | Classifier | Description |
|---|---|---|---|
| `cnn` | Standard CNN | Linear | Baseline CNN |
| `cnn_kan` | Standard CNN | KAN | CNN with KAN classifier |
| `kanconv` | KAN Convolution | Linear | KAN-based convolutional feature extraction |
| `kanconv_kan` | KAN Convolution | KAN | Fully integrated KAN convolution and KAN classifier |

### 1. CNN + Linear (`cnn`)

- Two convolutional layers (1 → 8 → 16 channels).
- ReLU activation and MaxPooling.
- Flattened feature representation.
- Batch Normalization followed by a Linear classifier.

### 2. CNN + KAN (`cnn_kan`)

- Uses the standard CNN feature extractor.
- Extracts 400-dimensional features.
- Applies Batch Normalization.
- Uses a KAN layer as the classification head instead of a Linear layer.

### 3. KAN Convolution + Linear (`kanconv`)

- Uses two KAN convolutional layers (1 → 8 → 16 channels).
- Batch Normalization and MaxPooling.
- Extracts 400-dimensional features.
- Uses a Linear classification head.

### 4. KAN Convolution + KAN (`kanconv_kan`)

- Uses KAN convolutional layers for feature extraction.
- Applies Batch Normalization and MaxPooling.
- Passes the extracted features through a KAN classification head.
- Combines KAN-based spatial feature extraction and nonlinear classification.

### Model Configuration

The architectures support configurable KAN parameters:

| Parameter | Default | Description |
|---|---:|---|
| `grid_size` | 5 | Number of spline grid intervals |
| `spline_order` | 3 | B-spline polynomial order |
| `grid_range` | (-3.0, 3.0) | Spline grid range |
| `n_classes` | 10 | Number of output classes |


## Layout
    src/kan_layer.py            KANLinear + KAN
    src/image_data.py           MNIST / Fashion-MNIST loaders (fixed val split)
    src/models.py               reference CNN, Approach A, Approach B, size controls
    src/kan_conv.py             KANConv2d (+ slow naive reference for tests)
    tests/test_kan_layer.py     partition of unity, SciPy match, gradcheck, edge cases
    experiments/                runnable experiments
    notes/                      your notes (write the WHY here)
