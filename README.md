# Toxic Comment Classification: An Analysis

## Overview

This project evaluates multiple natural language processing (NLP) approaches for detecting toxic comments in online text. Three modeling paradigms are compared:

1. **Traditional ML**: TF-IDF + Naive Bayes
2. **Embedding-Based Neural Network**: Word2Vec + Feed Forward Neural Network (FFNN)
3. **Transformer-Based**: Fine-tuned BERT (and DistilBERT)

The goal is to assess and compare performance across these models using the Jigsaw Toxic Comment dataset.

---

## Dataset

The dataset used is the **Jigsaw Toxic Comment Classification Challenge** from Kaggle:

* **Size**: ~130 MB
* **Number of samples**: 159,571
* **Classes**: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

**Download link**: [Kaggle competition](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)

> Place the downloaded dataset inside the `data/` folder before running notebooks.

---

## Methodology

### 1. Traditional ML

* TF-IDF vectorization of text
* Multinomial Naive Bayes classifier
* Hyperparameters: `alpha` and `fit_prior` tuned

### 2. Embedding-Based Neural Network

* Word2Vec embeddings
* Feed Forward Neural Network (FFNN)
* Tuned embedding dimension, window size, and FFNN architecture

### 3. Transformer-Based

* Fine-tuning pre-trained BERT and DistilBERT models
* Hugging Face Transformers library
* Hyperparameters adjusted according to class requirements

---

## Evaluation Metrics

Evaluation is performed on the test set using **precision, recall, F1-score, and support**.

### Naive Bayes (TF-IDF)

| Class         | Precision | Recall | F1-score |
| ------------- | --------- | ------ | -------- |
| toxic         | 0.87      | 0.59   | 0.70     |
| severe_toxic  | 0.39      | 0.57   | 0.46     |
| obscene       | 0.82      | 0.66   | 0.73     |
| threat        | 0.30      | 0.21   | 0.25     |
| insult        | 0.75      | 0.59   | 0.66     |
| identity_hate | 0.31      | 0.35   | 0.33     |

### Word2Vec + FFNN (CBOW)

| Class         | Precision | Recall | F1-score |
| ------------- | --------- | ------ | -------- |
| toxic         | 0.77      | 0.74   | 0.75     |
| obscene       | 0.76      | 0.80   | 0.78     |
| insult        | 0.66      | 0.79   | 0.72     |
| severe_toxic  | 0.38      | 0.64   | 0.48     |
| identity_hate | 0.52      | 0.38   | 0.44     |
| threat        | 0.55      | 0.45   | 0.49     |

### BERT

| Class         | Precision | Recall | F1-score |
| ------------- | --------- | ------ | -------- |
| identity_hate | 0.55      | 0.54   | 0.54     |
| insult        | 0.74      | 0.77   | 0.76     |
| obscene       | 0.80      | 0.84   | 0.82     |
| severe_toxic  | 0.44      | 0.56   | 0.49     |
| threat        | 0.59      | 0.55   | 0.57     |
| toxic         | 0.78      | 0.84   | 0.81     |

> More detailed results can be found in `results/metrics/bert_evaluation_results.xlsx`.

---

## Results

Key figures and outputs are available in `results/figures`:

* `bert_multilabel_confusion_matrix.png`
* `label_distribution.png`
* `sample-inference.png` (example predictions)

---

## Folder Structure

```
assets/                  # Images used in README and inference
data/                    # Dataset description & sample data
docs/                    # Project proposal, analysis poster, preprocessing pipeline
notebooks/               # All notebook experiments
results/
    figures/             # Confusion matrices, plots
    metrics/             # Evaluation Excel & CSV files
```

---

## Installation

Create a Python environment (Python ≥ 3.8 recommended):

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch transformers tensorflow gensim tqdm codecarbon
```

> All dependencies can also be added to `requirements.txt` for convenience.

---

## Usage

1. Place the Kaggle dataset inside `data/`.
2. Open notebooks in order (`01_dataset_analysis.ipynb`, `02_naive_bayes_model.ipynb`, etc.)
3. Run the notebooks to reproduce analyses and see results.

> Note: Notebooks are self-contained; some results are precomputed for demonstration.

---

## Contributors

* **Dhruval Shah**: Project coordination, TF-IDF + Naive Bayes implementation, evaluation metrics, error analysis
* **Pranay Patel**: Word2Vec + FFNN implementation, BERT fine-tuning, results visualization
* **Both**: Dataset preparation, project demo, and presentations

---

## References

1. Devlin, Jacob, et al. *BERT: Pre-training of deep bidirectional transformers for language understanding.* NAACL 2019
2. Mikolov, Tomas, et al. *Efficient estimation of word representations in vector space.* arXiv 2013
3. McCallum, Andrew, Nigam, Kamal. *A comparison of event models for naive Bayes text classification.* AAAI-98
4. Pennington, Jeffrey, Socher, Richard, Manning, Christopher. *GloVe: Global vectors for word representation.* EMNLP 2014
5. Zhang, Ziqi, Robinson, David, Tepper, Jonathan. *Detecting hate speech on Twitter using convolution-GRU.* ESWC 2018
6. Warner, William, Hirschberg, Julia. *Detecting hate speech on the [WWW](http://WWW).* Second Workshop on Language in Social Media 2012
7. Fortuna, Paula, Nunes, Sergio. *A survey on automatic detection of hate speech in text.* ACM Computing Surveys 2018
8. Vaswani, Ashish, et al. *Attention is all you need.* NeurIPS 2017
9. Howard, Jeremy, Ruder, Sebastian. *Universal language model fine-tuning for text classification.* arXiv 2018
