# scCT
Mapping Single-Cell Data to Human Reference Atlases to Identify Deviated Cell States


A novel reference-based single-cell Cell Type mapping method (scCT), built upon an encoder-generator framework with cyclic adversarial training. Through training process, a robust, integrated reference atlas is constructed. For new query data, scCT performs direct mapping via a single inference step without requiring fine-tuning. In the resulting latent space, disease data that lacks a corresponding match in normal data is well-represented as isolated clusters. By acting as a diagnostic "CT scan" at the cellular level, this approach ensures accurate cell-type annotation and highlights deviated cell states, revealing alterations in diseased cells. 



<img width="550" height="230" alt="屏幕截图 2026-12-10 202041" src="https://github.com/user-attachments/assets/8f6ad77b-c1c0-4f5e-a638-9cab38ed3d0f" />

## Features
- Reference-centered cell type mapping (encoder-decoder + cyclic adversarial training)
- One-step inference for new query data (no fine-tuning)
- Latent space separates deviated/disease cell states

## Model
<img width="550" height="300" alt="屏幕截图 2026-12-10 202104" src="https://github.com/user-attachments/assets/3233c1e3-9aa6-41be-899d-a8a89540ba21" />


## Environment

- Conda
  ```
  conda create -n scct python=3.10 -y
  conda activate scct
  pip install -r requirements.txt
  python -m pip install torch==1.11.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
  ```
For a CPU-only installation, use `torch==1.11.0+cpu` and the PyTorch CPU wheel index instead of the CUDA wheel above.

If you also want to compute the DAlogFC metric, first install the required environments and dependencies (R, compilation tools, and prerequisite packages):

```
conda install -y r-base=4.3.1
conda install -y compilers
conda install -y -c conda-forge xz zlib
conda install -y bioconda::bioconductor-edger=4.0.16
```

Then install the local package:

```
python -m pip install ./milopy
```

## Quick Start

A minimal, end-to-end runnable example from scratch to visualization.

1) Download example data  
You can download the prepared Breast dataset from the provided link.
```
https://cloud.tsinghua.edu.cn/f/64bef3a35b6e4da1996b/?dl=1
```
Unzip it and place the folder in the same directory as the code. Keep the original folder name as Breast2 after extraction.

2) Train and infer (build the reference atlas and map the query data to the reference)
```
python scCT.py example --dataset Breast
```

Expected output:  
After running, you should find a result folder under:
./scCT/Breast2/Breast2_delete_basal_cell/resultBreast/result

This folder contains UMAP visualization results.

<img width="800" height="375" alt="屏幕截图 2026-12-10 195310" src="https://github.com/user-attachments/assets/98b1efac-1589-45ee-9433-21fdcf31dbe7" />

  
3) If you also want to compute the DAlogFC metric, make sure you have installed package required.

```
python DAlogFC.py
```

Then you can see the DAlogFC AP and the score of UMAP plot.

<img width="200" height="200" alt="屏幕截图 2026-12-10 195255" src="https://github.com/user-attachments/assets/cacf83fa-5581-4565-a6b9-ac854e51409a" />

## Train and map your own data

Here we train on the Guilliams liver reference and map the Ramachandran 2019 query. Place the two prepared H5AD files and `train_features.csv` in the repository directory. You can download Ram2019 dataset from the provided link.
```
https://cloud.tsinghua.edu.cn/f/6e22c531b9c142f7b4b5/?dl=1
```
Unzip it and place the folder in the same directory as the code. Keep the original folder name as Ram2019 after extraction.

Train on the Guilliams reference:

```
python scCT.py train --ref Ram2019/guilliams_reference.h5ad --label-key cell_type --batch-key sample_ID --out result
```

And map the Ramachandran query:

```
python scCT.py map --run result --query Ram2019/ramachandran2019.h5ad --device cpu --out result/ramachandran2019_latent.h5ad
```

The mapped query H5AD contains the 50-dimensional embedding in `.X`, the predicted cell type in `.obs["scCT_pred_cell_type"]`, and its probability in `.obs["scCT_pred_probability"]`.
