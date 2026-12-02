# Deep Learning Projects

Five Jupyter notebooks that go from a single neuron up to object detection, using TensorFlow/Keras, NumPy, scikit-learn and Ultralytics YOLO.

| Notebook | Task | Approach | Result |
| --- | --- | --- | --- |
| `simple_linear_regression.ipynb` | Regression on synthetic data | scikit-learn closed-form fit vs. a one-neuron Keras network trained with RMSprop | Compares the learned slope, intercept and a prediction at x = 45 |
| `digit_mnist_image_classification.ipynb` | MNIST digit classification | Dense network (512 ReLU units, softmax output), 4-fold cross-validation, plus a zero vs. non-zero binary classifier | Learning curves used to diagnose overfitting |
| `fashion_mnist_image_classification_from-scratch.ipynb` | Fashion-MNIST classification | Two-layer network in NumPy only: forward pass, backpropagation and gradient descent by hand, then He initialization, a larger network and dropout | Dev accuracy 0.790 (baseline) to 0.845 (He init + 128 hidden units + dropout) |
| `imdb_sentiment_classification_tuning.ipynb` | IMDB review sentiment | Dense network tuned with a smaller network, L1, L2, elastic net, dropout and a learning-rate schedule, then 7 combined models | Best validation accuracy 0.8911 (dropout 0.5, learning rate 0.0005, 40 epochs) |
| `penguin_detection_yolo.ipynb` | Penguin species detection | Pretrained YOLO11n fine-tuned for 30 epochs on a 3-class penguin dataset with scale and rotation augmentation | Correct species in 29 of 30 separately collected test photos |

## Running the notebooks

Tested with Python 3.11, TensorFlow 2.21 and Ultralytics 8.4 on an NVIDIA RTX 3080.

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib
pip install ultralytics pyyaml pillow bing-image-downloader   # penguin notebook only
```

- Or open the folder in VS Code and use **Dev Containers: Reopen in Container**. `.devcontainer/` builds a GPU image with everything installed (needs Docker and an NVIDIA GPU).
- MNIST and IMDB download automatically through `keras.datasets`.
- The Fashion-MNIST notebook reads `fashion_data.csv` (2,000 images) from this folder.
- The penguin notebook needs the [KIT315 penguin dataset](https://universe.roboflow.com/utas/kit315-dequm/dataset/11) in YOLO format in `YOLOpenguins/`, plus test photos in `penguins/<species>/`. Set `work_dir` and the dataset `path` in the notebook to your local folders. Neither folder is in the repo.

## Background

These notebooks started as coursework for COMP 4531 Deep Learning at the University of Denver (Fall 2026). The function layout of the from-scratch Fashion-MNIST network and the IMDB baseline model and learning-rate schedule came from course templates.

## Data credits

- MNIST: Yann LeCun, Corinna Cortes and Christopher Burges
- Fashion-MNIST: Zalando Research (MIT License)
- IMDB reviews: Maas et al., *Learning Word Vectors for Sentiment Analysis* (ACL 2011)
- Penguin dataset: University of Tasmania KIT315 project on Roboflow Universe
