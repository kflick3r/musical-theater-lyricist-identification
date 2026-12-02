# Identifying Musical Theater Lyricists Using NLP and Stylometry

An NLP research project investigating whether text classifiers can identify musical theater lyricists based on their song lyrics and generalize to songs from musicals not included in training.

This project combines my background in music with natural language processing to explore computational authorship attribution and the relationship between writing style, vocabulary, and contextual language representations.

## Project Presentation

[![Watch the Final Project Presentation](https://img.youtube.com/vi/UjBRC-NwSEM/maxresdefault.jpg)](https://youtu.be/UjBRC-NwSEM)

[Watch the Final Project Presentation on YouTube](https://youtu.be/UjBRC-NwSEM)

An approximately 12-minute presentation covering the research motivation, dataset construction, methodology, experimental results, limitations, and future research directions.

## Research Questions

1. Can NLP models accurately identify a lyricist using song lyrics alone?
2. How do TF-IDF and pretrained BERT embeddings compare?
3. Can these models generalize to previously unseen musicals?

## Dataset

A custom dataset of musical theater song lyrics was manually collected, cleaned, and organized by lyricist, musical, and song.

| Dataset Characteristic | Value |
|---|---:|
| Lyricists | 4 |
| Musicals | 16 |
| Songs | 315 |
| Total words | 84,010 |
| Average words per song | 266.7 |

### Lyricists

- Oscar Hammerstein II
- Stephen Sondheim
- Stephen Schwartz
- Jason Robert Brown

### Data Collection and Preprocessing

Lyrics were collected from multiple online sources and manually reviewed to ensure consistency.

Preprocessing included:

- Removing spoken dialogue, stage directions, and character labels.
- Removing unnecessary whitespace and formatting.
- Preserving repeated lyrics as potential stylistic features.
- Verifying lyricist attribution.
- Checking for missing, empty, and duplicate songs.

## Methodology

Two text representation approaches were compared using Logistic Regression as the classification algorithm.

### Model 1: TF-IDF + Logistic Regression

A traditional NLP approach using term frequency-inverse document frequency (TF-IDF) to represent songs through weighted lexical features.

### Model 2: Pretrained BERT Embeddings + Logistic Regression

A Transformer-based approach using `bert-base-uncased` to generate fixed, 768-dimensional contextual embeddings for each song.

Songs exceeding BERT's input length limit were divided into chunks. Chunk embeddings were combined using token-count-weighted averaging to produce a single representation for each song.

BERT was used as a pretrained feature extractor without fine-tuning.

## Experimental Design

Both models were evaluated using two different splitting strategies to investigate the impact of musical-specific vocabulary and themes on classification performance.

### Random Song-Level Split

Songs were randomly divided into training and testing sets. Songs from the same musical could appear in both partitions.

### Held-Out-Musical Split

One musical from each lyricist was excluded from training and reserved for testing.

The held-out musicals were:

- Oscar Hammerstein II — *South Pacific*
- Stephen Sondheim — *Follies*
- Stephen Schwartz — *The Queen of Versailles*
- Jason Robert Brown — *The Last Five Years*

Both evaluation strategies used 246 training songs and 69 testing songs. Identical partitions were used across feature representations within each splitting strategy to support a controlled comparison.

## Results

| Model | Evaluation Strategy | Accuracy | Macro F1 |
|---|---|---:|---:|
| TF-IDF + Logistic Regression | Random song-level | 69.57% | 0.7020 |
| BERT + Logistic Regression | Random song-level | **89.86%** | **0.9025** |
| TF-IDF + Logistic Regression | Held-out musical | 44.93% | 0.3768 |
| BERT + Logistic Regression | Held-out musical | **65.22%** | **0.6694** |

Models were evaluated using accuracy, precision, recall, F1-scores, and confusion matrices.

<p align="center">
  <img src="results/model_performance_comparison.png"
       alt="Model Accuracy Comparison"
       width="700">
</p>

### Key Findings

- Pretrained BERT embeddings outperformed TF-IDF under both evaluation strategies by approximately 20 percentage points.
- Both approaches experienced a 24.64-percentage-point decrease in accuracy when evaluated on unseen musicals.
- Random song-level evaluation may overestimate a model's ability to generalize across musicals.
- Contextual embeddings improved lyricist classification without requiring Transformer fine-tuning.
- Neither representation fully resolved the challenge of cross-musical generalization.

These findings suggest that musical-specific characteristics may contribute substantially to classification performance, highlighting the importance of evaluation strategies that account for relationships between documents.

### Qualitative Error Analysis

BERT incorrectly attributed 13 of the 23 songs from Stephen Schwartz's *The Queen of Versailles* to Jason Robert Brown. Drawing on my background in music, I identified similarities between several misclassified songs and Brown's work.

I used cosine similarity to compare my observations with the BERT embeddings. All three Brown songs I initially identified ranked within the top 30% of Brown's training songs for their respective comparisons.

Further comparisons revealed similarities to both lyricists, raising questions about whether the embeddings capture individual writing style or shared themes, emotions, and approaches to storytelling.

The full analysis is documented in the modeling notebook and final project report.

## Limitations and Future Work

Although the results demonstrate the potential of NLP for musical theater authorship attribution, several limitations remain:

- Relatively small dataset with only four lyricists.
- Limited number of independent musicals.
- Evaluation using a single combination of held-out musicals.
- Potential influence of musical-specific themes, characters, and vocabulary.
- Limited contextual relationships across BERT input chunks.

Future research could explore:

- Expanding the dataset to include additional musicals and lyricists.
- Group-based cross-validation across musicals.
- Explicit stylometric features, such as rhyme, syntax, and function word usage.
- Fine-tuning pretrained Transformer models.
- Alternative document embedding and chunk aggregation strategies.

## Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- NLTK
- scikit-learn
- PyTorch
- Hugging Face Transformers
- Matplotlib
- Seaborn

## Getting Started

### Installation

Clone or download this repository and navigate to the project directory.

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Project

**Note:** The original song lyrics are not included in this repository due to copyright considerations. Full execution of the notebooks requires reconstructing the dataset using the provided inventory CSVs and documented lyric sources. Saved BERT embeddings, notebook outputs,
and evaluation results are included for reference.

Open the notebooks using Jupyter Notebook or VS Code with the configured Python environment.

Run the notebooks in the following order:

1. `notebooks/data_collection_and_exploration.ipynb` — Dataset construction, preprocessing, validation, and exploratory data analysis.
2. `notebooks/modeling_and_evaluation.ipynb` — Feature extraction, model training, evaluation, and comparison of TF-IDF and pretrained BERT embeddings.

Pretrained BERT model weights are downloaded automatically from Hugging Face when first used. An internet connection is required for the initial download.

## Repository Layout

```text
musical-theater-lyricist-identification/
├── data/
│   ├── raw/
│   └── embeddings/
├── docs/
├── notebooks/
│   ├── data_collection_and_exploration.ipynb
│   └── modeling_and_evaluation.ipynb
├── results/
├── requirements.txt
├── README.md
└── .gitignore
```

- `data/raw/`: Song inventory CSVs containing metadata and lyric source information.
- `data/embeddings/`: Saved pretrained BERT embeddings used for classification.
- `docs/`: Project proposal, reports, and presentation materials.
- `notebooks/`: Dataset construction, preprocessing, exploratory data analysis, modeling, and evaluation.
- `results/`: Model evaluation results and visualizations.
- `requirements.txt`: Python dependencies required to run the project.

### Dataset Availability

Due to copyright considerations, the raw and processed song lyrics are not distributed with this repository.

The repository includes song inventory CSVs containing metadata and source information, along with the saved BERT embeddings used in the experiments.

Full reproduction of the experiments requires obtaining the original lyrics from the documented sources and organizing them within `data/raw/` by lyricist and musical, using the song IDs as filenames. Cleaned lyrics are stored locally in `data/processed/` using the same organizational structure.

The saved notebook outputs and evaluation results are provided for reference.

## Project Status

**Completed — Fall 2026**

Developed as a final research project for a Natural Language Processing course at the University of Colorado Boulder.