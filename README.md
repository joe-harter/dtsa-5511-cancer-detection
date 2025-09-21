## Purpose

This repository contains all code and generated data for the week 3 project "CNN Cancer Detection Kaggle Mini-Project" in course DTSA-5511 at the University of Colorado - Boulder.

The goal was to explore different CNN architectures and apply that to the Kaggle challenge "Histopathologic Cancer Detection".

## Set Up

Create a virtual environment. I prefer [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html)

This project uses Python 3.10. Create an environment with

```bash
conda create -n nfl-analysis python=3.10
```

Activate the virtual environment with

```bash
conda activate nfl-analysis
```

Install all python dependencies

```
pip install -r requirements.txt
```

The python notebooks are already completed so they should be viewable, but if you want to re-run them you'll need some method of running a python notebook server. I used Visual Studio Code's Jupyter feature and select the right conda environment to run the page.

## Additional Steps

* Step 1 - Download all files from the [kaggle challenge](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data)
* Step 2 - Run preprocessing.py to generate a csv of all files in data directory and convert and prepare the TIF images.
* Step 3 - Run any models you'd like by executing the python file for them.
* Step 4 - Call the `test_model` function in common.py for the model you'd like to test. A submissions file will be generated in ./data/submissions