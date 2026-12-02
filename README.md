# Milestone 4: Sentiment Analysis

This project compares two sentiment classifiers on a fixed test set: VADER and TF-IDF with Multinomial Naive Bayes. It also evaluates both models on a separate set of 30 hard cases.

## Results

| Model | Test accuracy | Test Macro-F1 | Hard-case accuracy | Seconds per 1,000 predictions | API cost per 1,000 |
|---|---:|---:|---:|---:|---:|
| VADER | 77.33% | 0.7652 | 56.67% | 0.0569 | $0.00 |
| TF-IDF + Multinomial Naive Bayes | 83.33% | 0.8332 | 63.33% | 0.2153 | $0.00 |
| Claude zero-shot | Not run | Not available | Not available | Not available | Not available |

The timing values are from one run on one computer and may differ on other systems. Claude zero-shot was not run because API credits were unavailable. The results above therefore compare VADER and TF-IDF + Naive Bayes only.

## Dataset

The main dataset is the UCI Sentiment Labelled Sentences dataset. It contains 3,000 English sentences from IMDb, Amazon, and Yelp, labeled positive or negative. The script prepares the CSV file from the source archive.

Dataset citation: Kotzias, D. (2015). *Sentiment Labelled Sentences*. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

The dataset is provided under the Creative Commons Attribution 4.0 International license. Please retain the citation when sharing or reusing it.

## Requirements

- Python 3.13
- Packages listed in `requirements.txt`
- Internet access for the first dataset download

## Run the project on Windows

Open this folder in VS Code. Open **Terminal → New Terminal**, then run:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 prepare_dataset.py
py -3.13 sentiment_analysis.py
```

If the `py` command is unavailable, use the Python interpreter selected in VS Code to run each file.

The first command installs the required packages. The second downloads and prepares `data/reviews.csv`. The third runs the evaluation and saves the outputs in `results/`.

## Hard-case evaluation

The 30 hard cases are stored in `data/hard_cases.csv`. The file uses `text` and `label` columns, with labels `positive` or `negative`. These examples are separate from the main evaluation set. Since the hard-case set is small, its accuracy is a focused check and should not be treated as a general estimate of model performance.

## Output files

The `results/` folder contains the metrics table, predictions, confusion matrices, and comparison charts. The fixed test split uses a random seed of 42 and contains 300 stratified examples.

## Disclaimer

This is an educational comparison, not a production sentiment system. The dataset has only positive and negative labels and does not represent every kind of review or real-world customer opinion. Results depend on the selected dataset, test split, and small hard-case set. They should not be generalized beyond this project.
