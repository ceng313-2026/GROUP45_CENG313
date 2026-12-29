# GROUP45_CENG313 – Scientific Image Forgery Detection

CENG313 – Introduction to Data Science

## Group Information

| | |
|---|---|
| **Group ID** | 45 |
| **Member 1** | Mehmet Mete Köksal – 24118080026 – [@metekoksal](https://github.com/metekoksal) |
| **Member 2** | Abdullah Oğuzhan Turgut – 181180754 – [@apo1274](https://github.com/apo1274) |

## Competition

**[Recod.ai/LUC – Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection)**

The task is to detect and segment **copy-move forgeries** in biomedical research images. For each image the model must either predict *authentic* or output one binary mask per forged region (instance). The competition metric is **instance-level F1 (oF1)**, averaged over images. A false alarm on an authentic image or a missed forgery both score 0 for that image.

## Results

`Competition closed — evaluated on a held-out split.`

### Assignment 1 – Baseline Methods

| Method | Validation oF1 |
|---|---:|
| All-Authentic Baseline | 0.464 |
| SIFT + RANSAC | 0.542 |
| U-Net (ResNet34) | 0.528 |

### Assignment 2 – Final Model Comparison

| Method | Validation oF1 |
|---|---:|
| **SIFT + U-Net Ensemble** | **0.5633** |
| SIFT + RANSAC | 0.5424 |
| U-Net (ResNet34) | 0.5137 |
| All-Authentic Baseline | 0.4639 |
| Error Level Analysis (ELA) | 0.4639 |
| DCT Block Matching | 0.4376 |

All methods in the final comparison were evaluated on
the same held-out validation subset.

The selected ensemble achieved a relative improvement
of 21.42% over the all-authentic baseline and 3.85%
over SIFT + RANSAC.

The Assignment 1 and Assignment 2 U-Net scores differ
between evaluation runs. The final comparison uses
the scores measured during Assignment 2.

## Assignment 2 – Methods

### Error Level Analysis (ELA)

ELA was evaluated as a compression-based forgery
detection method. Despite parameter optimization,
it did not outperform the all-authentic baseline.

### DCT Block Matching

DCT-based block matching was evaluated for detecting
duplicated image regions. A total of 74 parameter
combinations were tested. The method failed to
outperform the baseline.

### SIFT + U-Net Ensemble

Three ensemble strategies were evaluated:

- **SIFT Priority:** Uses SIFT predictions when available
  and falls back to U-Net otherwise.
- **Union:** Combines regions detected by both methods.
- **Intersection:** Retains only overlapping regions.

SIFT Priority was selected based on the optimization
results and achieved 0.5633 oF1 on the held-out
validation subset.

This strategy was selected as the final prediction
method.


## Repository Structure

​```
GROUP45_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py       # Data loading and preprocessing
│   ├── models.py     # Detection models and ensemble
│   └── utils.py      # Metrics, visualization and submission
├── tests/
│   ├── test_metrics.py
│   └── test_postprocess.py
├── data/             # Not committed
└── submissions/
    └── submission.csv
​```

## How to Download the Data

The dataset is not stored in this repository due to Kaggle rules and file size.

1. Join the competition on Kaggle and **accept the competition rules** (required to download).
2. Create a Kaggle API token (Kaggle → Settings → API).
3. Download and unzip:

```bash
pip install -q --upgrade kaggle
export KAGGLE_API_TOKEN=<your_token>
kaggle competitions download -c recodai-luc-scientific-image-forgery-detection -p data
unzip -q data/*.zip -d data
```

* In Google Colab the notebook does this automatically, add your token as a Colab secret named `KAGGLE_API_TOKEN`.

## How to Run the Notebooks

### Google Colab

1. Open the desired notebook in Google Colab:
   - `assignment1_eda_baseline.ipynb`: EDA and baseline models.
   - `assignment2_solution.ipynb`: Additional experiments
     and the final ensemble model.
2. Add your Kaggle API token as a Colab secret named
   `KAGGLE_API_TOKEN` and enable notebook access.
3. Select a GPU runtime (Runtime → Change runtime type → GPU).
4. Run the setup, dependency installation and data
   download cells.
5. Run the desired experiment and evaluation cells.

### Pretrained Model Weights

The trained U-Net ResNet34 weights are available on the
repository's [Releases](https://github.com/ceng313-2026/GROUP45_CENG313/releases)
page.

Assignment 2 automatically downloads the required weights.
Retraining the U-Net model is not necessary.

### Reproducibility

Previously optimized parameters can be reused without
repeating computationally expensive optimization steps.
The original optimization results are preserved in the
notebook outputs.

GPU acceleration is recommended for U-Net inference.
SIFT, ELA and DCT-based methods run on the CPU.


## Submission

The final SIFT Priority ensemble was used to generate
predictions in the competition's required RLE format.

The generated submission file is available at:

[submissions/submission.csv](submissions/submission.csv)

The publicly available sample test set contains one image.
The submission file therefore contains one prediction.

No official Kaggle test score was obtained. The reported
final model performance of 0.5633 oF1 is based on the
held-out validation subset.
