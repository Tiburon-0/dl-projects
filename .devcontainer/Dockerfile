# GPU environment for the notebooks in this repo: TensorFlow/Keras, PyTorch and Ultralytics YOLO.
# Tested on an RTX 3080 (sm_86) and an RTX 5090 (sm_120).

FROM tensorflow/tensorflow:latest-gpu-jupyter

# graphviz is needed by keras.utils.plot_model, along with pydot below
RUN apt-get update \
 && apt-get install -y --no-install-recommends graphviz \
 && rm -rf /var/lib/apt/lists/*

# PyTorch first, so ultralytics doesn't pull a default build from PyPI.
# cu128 includes kernels for RTX 50 series (sm_120) GPUs with backwards compatibility.
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch torchvision

# everything else in one command, so pip resolves all version constraints together
RUN pip install --no-cache-dir --upgrade \
      "tensorflow[and-cuda]" \
      "jax[cuda12]" \
      keras-hub \
      keras-tuner \
      kagglehub \
      tokenizers \
      sentencepiece \
      tensorboard \
      pandas \
      scikit-learn \
      matplotlib \
      seaborn \
      pydot \
      regex \
      pyyaml \
      pillow \
      ultralytics \
      transformers \
      sacrebleu \
      sacremoses

WORKDIR /tf/dl-projects

# OpenCV (pulled in by ultralytics) needs libGL and libglib even without a display
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# The base image's ptxas (CUDA 12.3) can't compile for sm_120, which breaks XLA training on RTX 50 series GPUs.
# Point XLA at the newer ptxas installed by tensorflow[and-cuda]. No effect on older GPUs.
ENV XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/lib/python3.11/dist-packages/nvidia/cuda_nvcc
