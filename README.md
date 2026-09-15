# DDPM implement for generating MNIST dataset
## Installation
To reproduce the experiment results, install conda environment on a Linux machine with Nvidia GPU. Ubuntu 24.04 with NVIDIA RTX 4500 Ada is been tested in this experiment. After installing conda, run:
```
conda env create -f environment.yml
```
And activate the environment by:
```
conda activate ddpm
```

## Training
All the parameter can be configed in config.yaml

in main folder DDPM, run
```
python train.py
```
data of MNIST will be automatically downloaded