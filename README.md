# Milestone 4 Sentiment Analysis

This project compares VADER, TF-IDF with Multinomial Naive Bayes, and optional Claude zero-shot sentiment classification.

## Project files

- prepare_dataset.py downloads and prepares the sentiment dataset.
- sentiment_analysis.py evaluates the models.
- data/reviews.csv is created by prepare_dataset.py.
- data/hard_cases_template.csv is the template for 30 manually labeled hard cases.
- results contains metrics, predictions, and charts created by the analysis.

## Setup on Windows

Extract this ZIP into one new folder, for example:

C:\Users\cerik\OneDrive\Desktop\Milestone4_Sentiment_Project

Open that folder in VS Code. The files should be directly inside it. Do not open or run a second nested copy of the project folder.

In PowerShell, go to the extracted folder and install the packages:

py -3.13 -m pip install -r requirements.txt

If the py command is unavailable, use the Python interpreter path:

& 'C:\Users\cerik\AppData\Local\Programs\Python\Python313\python.exe' -m pip install -r requirements.txt

Download and prepare the dataset:

py -3.13 prepare_dataset.py

If the py command is unavailable:

& 'C:\Users\cerik\AppData\Local\Programs\Python\Python313\python.exe' prepare_dataset.py

Run the analysis:

py -3.13 sentiment_analysis.py

If the py command is unavailable:

& 'C:\Users\cerik\AppData\Local\Programs\Python\Python313\python.exe' sentiment_analysis.py

## Dataset

The preparation script downloads the UCI Sentiment Labelled Sentences dataset. It contains 3,000 positive and negative sentences from IMDb, Amazon, and Yelp. The script writes a combined CSV with text, label, and source columns.

The analysis uses a fixed random seed and a stratified 300-example evaluation set. The evaluation examples are held out from model training.

## Hard cases

Add 30 original, challenging examples to data/hard_cases_template.csv, with one example per row and a positive or negative label. Save the completed file as data/hard_cases.csv. The main analysis runs without it, but hard-case accuracy will be omitted.

Do not use examples from reviews.csv as hard cases.

## Optional Claude comparison

Install the additional package:

py -3.13 -m pip install -r requirements-llm.txt

Set ANTHROPIC_API_KEY in the environment, then run:

py -3.13 sentiment_analysis.py --run-llm

The Claude comparison calls the API and may incur usage charges. The key must not be saved in the project files.

## Dataset citation

Kotzias, D. (2015). Sentiment Labelled Sentences. UCI Machine Learning Repository. https://doi.org/10.24432/C57604
