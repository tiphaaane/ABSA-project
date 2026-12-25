# Aspect-Based Sentiment Analysis (ABSA)

## Project Overview

This project implements an Aspect-Based Sentiment Analysis (ABSA) pipeline using traditional machine learning and deep learning.

Unlike standard sentiment analysis, which assigns a single sentiment to an entire review, ABSA identifies individual aspects and predicts the sentiment associated with each one.

### Example

**Input:**

"The food was delicious but the service was terrible."

**Expected output:**

| Aspect | Sentiment |
|---|---|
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

The project uses the **SemEval 2014 Task 4: Aspect-Based Sentiment Analysis** dataset.

Two domains are considered:
- Restaurant reviews.
- Laptop reviews.

Dataset source: https://alt.qcri.org/semeval2014/task4/

The original and processed datasets are not included in this repository.

## Methodology

### Aspect Term Extraction (ATE)

Aspect extraction is formulated as a token classification task using BIO labelling:

- B-ASP: Beginning of an aspect term.
- I-ASP: Inside an aspect term.
- O: Outside an aspect term.

Two approaches are implemented:

1. Conditional Random Fields (CRF).
2. Fine-tuned BERT.

### Aspect Sentiment Classification (ASC)

Sentiment classification takes a sentence and an aspect term as input and predicts one of four sentiment classes:

- Positive
- Negative
- Neutral
- Conflict

The project also includes a custom sentiment classification model based on BERT.

### End-to-End ABSA Pipeline

The complete pipeline combines:

1. Automatic aspect term extraction.
2. Aspect-level sentiment classification.
3. Integration of both predictions into a single output.

The pipeline does not require manually annotated aspects at inference time.

## Results

### Aspect Term Extraction — Validation Set

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| CRF | 79.84% | 71.16% | 75.25% |
| BERT | 81.41% | 83.94% | 82.65% |

BERT improves the validation F1-score by 7.40 percentage points compared with the CRF baseline.

These results were obtained using the internal validation split, not the official SemEval test set.

![CRF vs BERT](reports/figures/crf_vs_bert_validation.png)

### Aspect Sentiment Classification — Internal Test Set

The standalone sentiment classification model was evaluated using gold-standard aspect terms.

- Accuracy: 76.18%
- Test examples: 659
- Correct predictions: 502

These results evaluate sentiment classification independently from automatic aspect extraction.

### Performance by Domain

BERT outperforms the CRF baseline in both domains:

- Restaurants: 83.69% vs 75.43% F1-score.
- Laptops: 81.41% vs 69.28% F1-score.

The largest improvement is observed in the laptop domain, with a gain of 12.13 percentage points.

![Domain Performance](reports/figures/domain_performance.png)

### Performance by Aspect Length

Both models perform better on single-word aspects than on multi-word aspects.

However, BERT substantially improves multi-word aspect extraction, increasing the F1-score from 61.89% to 75.20%.

This suggests that contextual representations help the model identify more complex aspect terms.

![Aspect Length Performance](reports/figures/aspect_length_performance.png)

### End-to-End ABSA Evaluation

The complete pipeline was evaluated on the held-out internal test set without providing manually annotated aspects.

| Task | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Aspect Extraction | 81.20% | 84.52% | 82.83% |
| End-to-End ABSA | 62.39% | 64.95% | 63.64% |

Additional evaluation information:

- Test sentences: 609
- Gold aspects: 659
- Predicted aspects: 686
- Correctly extracted aspects: 557
- Correct aspect-sentiment pairs: 428
- Matched sentiment accuracy: 76.84%

The matched sentiment accuracy measures sentiment classification accuracy on correctly extracted aspects.

The difference between standalone aspect extraction and end-to-end performance illustrates error propagation between the two stages of the pipeline.

![End-to-End Evaluation](reports/figures/end_to_end_performance.png)

## Limitations

- Class imbalance, particularly for the conflict class.
- Limited training data.
- Potential sensitivity to unseen review domains.
- Error propagation between aspect extraction and sentiment classification in the combined pipeline.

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
- Streamlit
- Docker

## Repository Structure

```text
ABSA-project/
│
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-docker.txt
├── README.md
│
├── src/
│   ├── absa_pipeline.py
│   ├── absa_pipeline_custom.py
│   ├── aspect_extraction.py
│   ├── sentiment_classification.py
│   └── sentiment_classification_custom.py
│
├── tests/
│
├── notebooks_public/
│
└── reports/
    ├── end_to_end_metrics.json
    └── figures/
        ├── crf_vs_bert_validation.png
        ├── domain_performance.png
        ├── aspect_length_performance.png
        ├── end_to_end_performance.png
        ├── end_to_end_errors.png
        ├── bert_training_curves.png
        ├── app_demo.png
        ├── app_validation.png
        └── app_end_to_end.png
```

## Installation

Clone this repository:

```bash
git clone https://github.com/tiphaaane/ABSA-project.git
cd ABSA-project
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

On Windows:

```powershell
.venv\Scripts\activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Model Weights

The pretrained models are hosted on Hugging Face:

- ATE model: [CamMetz/absa-ate-bert](https://huggingface.co/CamMetz/absa-ate-bert)
- ASC model: [CamMetz/absa-asc-bert](https://huggingface.co/CamMetz/absa-asc-bert)

The application automatically downloads the required pretrained models when they are first loaded.

The models are publicly accessible and do not require a Hugging Face authentication token.

Model weights and checkpoints are not stored directly in this GitHub repository.

## Interactive Streamlit Application

The project includes an interactive application that allows users to analyze customer reviews using the complete ABSA pipeline.

### Features

- Automatic aspect term extraction.
- Aspect-level sentiment classification.
- Color-coded aspect highlighting.
- Model confidence scores.
- Sentiment distribution visualization.
- CSV export of predictions.
- Model performance dashboard.
- End-to-end evaluation metrics.

### Running the application locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch Streamlit:

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

### Interactive Application Demonstration

#### Review Analysis

The application automatically extracts aspect terms, classifies their sentiments and highlights them in the review.

![Review Analysis](reports/figures/app_demo.png)

#### Aspect Extraction Performance

The dashboard displays a comparison between the CRF baseline and the fine-tuned BERT model.

![Validation Performance](reports/figures/app_validation.png)

#### End-to-End Performance

The application also presents the evaluation of the complete ATE + ASC pipeline.

![End-to-End Performance](reports/figures/app_end_to_end.png)

## Docker Deployment

The application can also be launched using Docker, without manually installing Python or downloading the model weights.

### Requirements

- Docker Desktop (Windows, macOS or Linux).
- An internet connection for downloading the pretrained models.

### Build the Docker image

From the project root directory, run:

```bash
docker build -t nlp-project .
```

### Run the application

```bash
docker run -p 8501:8501 nlp-project
```

### Access the application

Open the following address in your browser:

http://localhost:8501

The Docker image includes the application source code, runtime dependencies, evaluation metrics and figures.

The pretrained models are automatically downloaded from Hugging Face when required.

No Hugging Face authentication token is required.

To stop the application, press `Ctrl + C` in the terminal.

## Reproducing the Experiments

The project was developed using Python 3.11.

Download the SemEval 2014 Task 4 training datasets from the referenced dataset source.

Place the XML files in:

```text
data/raw/Laptop_Train_v2.xml
data/raw/Restaurants_Train_v2.xml
```

Run the six notebooks in `notebooks_public/` sequentially, using the notebook directory as the working directory.

The experiments use an internal 80/10/10 training, validation and test split, with random seed 42 and grouped splitting to reduce duplicate-sentence leakage.

The checkpoint recovery cell in notebook 05 is optional and intended only for restoring a previously trained model.

The data, trained weights and checkpoints are excluded from the repository and must be obtained or generated separately.

## Testing

The project includes five automated unit tests covering input validation, aspect extraction and sentiment classification integration.

Run the tests from the project root directory:

```bash
python -m pytest tests/test_absa_pipeline.py -v
```

The tests use mocked model outputs to verify pipeline logic without requiring trained model weights.
