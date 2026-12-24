
# Aspect-Based Sentiment Analysis (ABSA)

## Project Overview

This project implements an Aspect-Based Sentiment Analysis
pipeline using traditional machine learning and deep learning.

Unlike standard sentiment analysis, which assigns a single
sentiment to an entire review, ABSA identifies individual
aspects and predicts the sentiment associated with each one.

### Example

Input:

"The food was delicious but the service was terrible."

Illustrative expected output:

| Aspect | Sentiment |
|--------|-----------|
| food | Positive |
| service | Negative |

## Objectives

- Explore and preprocess annotated review datasets.
- Implement a CRF baseline for aspect term extraction.
- Fine-tune BERT for aspect term extraction.
- Compare traditional and transformer-based approaches.
- Train a BERT model for aspect sentiment classification.
- Integrate both components into an end-to-end ABSA pipeline.
- Develop an interactive application for review analysis.

## Dataset

SemEval 2014 Task 4: Aspect Based Sentiment Analysis.

The project uses the restaurant and laptop review domains.

Dataset source:
https://alt.qcri.org/semeval2014/task4/

The original and processed datasets are not included
in this repository.

## Methodology

### Aspect Term Extraction (ATE)

Aspect extraction is formulated as a token classification
task using BIO labelling:

- B-ASP: Beginning of an aspect term
- I-ASP: Inside an aspect term
- O: Outside an aspect term

Two approaches are implemented:

1. Conditional Random Fields (CRF)
2. Fine-tuned BERT

### Aspect Sentiment Classification (ASC)

Sentiment classification takes a sentence and an aspect
term as input and predicts one of four sentiment classes:

- Positive
- Negative
- Neutral
- Conflict

## Results

### Aspect Term Extraction — Validation Set

| Model | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| CRF | 79.84% | 71.16% | 75.25% |
| BERT | 81.41% | 83.94% | 82.65% |

BERT improves the validation F1-score by 7.40 percentage
points compared with the CRF baseline.

These results were obtained using our internal validation
split, not the official SemEval test set.

![CRF vs BERT](reports/figures/crf_vs_bert_validation.png)

### Aspect Sentiment Classification — Internal Test Set

- Accuracy: 76.18%
- Test examples: 659
- Correct predictions: 502

These results evaluate sentiment classification using
gold-standard aspect terms, not automatically extracted
aspects.

### Performance by Domain

BERT outperforms the CRF baseline in both domains:

- Restaurants: 83.69% vs 75.43% F1-score.
- Laptops: 81.41% vs 69.28% F1-score.

The largest improvement is observed in the laptop domain,
with a gain of 12.13 percentage points.

![Domain Performance](reports/figures/domain_performance.png)

### Performance by Aspect Length

Both models perform better on single-word aspects than
on multi-word aspects.

However, BERT substantially improves multi-word aspect
extraction, increasing the F1-score from 61.89% to 75.20%.

This suggests that contextual representations help the
model identify more complex aspect terms.

![Aspect Length Performance](reports/figures/aspect_length_performance.png)

### End-to-End ABSA Evaluation

The complete pipeline was evaluated on the held-out internal
test set without providing manually annotated aspects.

| Task | Precision | Recall | F1-score |
|---|---|---|---|
| Aspect Extraction | 81.2% | 84.5% | 82.83% |
| End-to-End ABSA | 62.4% | 64.9% | 63.64% |

The sentiment classification accuracy on correctly extracted
aspects is 76.84%.

The difference between standalone aspect extraction and
end-to-end performance illustrates error propagation between
the two stages of the pipeline.

![End-to-End Evaluation](reports/figures/end_to_end_performance.png)

## Limitations

- Class imbalance, particularly for the conflict class.
- Limited training data.
- Potential sensitivity to unseen review domains.
- Error propagation between aspect extraction and
  sentiment classification in the combined pipeline.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Conditional Random Fields
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook

## Installation

Clone this repository and create a Python virtual
environment.

```bash
git clone https://github.com/tiphaaane/ABSA-project.git
cd ABSA-project
python -m venv .venv
```

On Windows, install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

The trained model weights are distributed separately.

Place the saved aspect extraction model in:

models/bert_aspect_extractor/

Then run:

```bash
python src/aspect_extraction.py
```
## Interactive Streamlit Application

The project includes an interactive application that allows
users to analyze customer reviews using the complete ABSA
pipeline.

### Features

- Automatic aspect term extraction
- Aspect-level sentiment classification
- Color-coded aspect highlighting
- Model confidence scores
- Sentiment distribution visualization
- CSV export of predictions
- Model performance dashboard

### Running the application

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The trained models and tokenizers must be available in:

- models/bert_aspect_extractor/
- models/bert_sentiment_classifier/

Launch the application:

```bash
python -m streamlit run app.py
```

The application runs locally in the user's browser.
## Interactive Application Demonstration

### Review Analysis

The application automatically extracts aspect terms,
classifies their sentiments and highlights them in the review.

![Review Analysis](reports/figures/app_demo.png)

### Aspect Extraction Performance

The dashboard displays a comparison between the CRF
baseline and the fine-tuned BERT model.

![Validation Performance](reports/figures/app_validation.png)

### End-to-End Performance

The application also presents the evaluation of the
complete ATE + ASC pipeline.

![End-to-End Performance](reports/figures/app_end_to_end.png)

## Reproducing the Experiments

The project was developed using Python 3.11.

Download the SemEval 2014 Task 4 training datasets
from the referenced dataset source.

Place the XML files in:

```text
data/raw/Laptop_Train_v2.xml
data/raw/Restaurants_Train_v2.xml
```

Run the six notebooks in notebooks_public/ sequentially,
using the notebook directory as the working directory.

The experiments use an internal 80/10/10
training, validation and test split, with random seed 42
and grouped splitting to reduce duplicate-sentence leakage.

The checkpoint recovery cell in notebook 05 is optional
and intended only for restoring a previously trained model.

The data, trained weights and checkpoints are excluded
from the repository and must be obtained or generated separately.

## Testing

The project includes five automated unit tests covering
input validation, aspect extraction and sentiment
classification integration.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

The tests use mocked model outputs to verify pipeline logic
without requiring trained model weights.