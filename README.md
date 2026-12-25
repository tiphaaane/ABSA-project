# Aspect-Based Sentiment Analysis (ABSA)

An English-language NLP project for extracting explicit aspect terms from product reviews, then predicting the sentiment associated with each aspect. The final interactive application combines two fine-tuned BERT models and supports **positive, negative and neutral** sentiment.

**Example:** "The food was delicious but the service was terrible."

| Aspect | Expected sentiment |
|---|---|
| food | Positive |
| service | Negative |

## Quick start (final application)

Use Python 3.11 and an internet connection for the first model download (approximately 876 MB of model files combined).

```bash
git clone https://github.com/tiphaaane/ABSA-project.git
cd ABSA-project
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the **same application dependencies used by Docker**, then launch Streamlit:

```bash
python -m pip install -r requirements-docker.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The models and tokenizers are downloaded automatically from the public Hugging Face repositories on first inference:

- [ATE — CamMetz/absa-ate-bert](https://huggingface.co/CamMetz/absa-ate-bert)
- [ASC — CamMetz/absa-asc-bert](https://huggingface.co/CamMetz/absa-asc-bert)

No Hugging Face token or local training dataset is needed to run the application. Model weights, checkpoints and local datasets are excluded from Git. The app displays highlighted aspect spans, predicted sentiment, confidence scores, sentiment distribution, CSV export and historical evaluation results.

## Dataset and methodology

The project uses the [SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/) restaurant and laptop training datasets. The original XML files and processed data are not redistributed here; obtain them from the dataset source under its access conditions.

### Aspect term extraction (ATE)

The extractor formulates aspect identification as token classification with BIO tags (`B-ASP`, `I-ASP`, `O`). A handcrafted-feature CRF is compared with fine-tuned BERT. The deployed BERT model converts predictions to character spans in the original review.

### Aspect sentiment classification (ASC)

Two related but distinct research tracks are included:

- **Four-class reference pipeline:** the original BERT classifier accepts sentence–aspect pairs and predicts positive, negative, neutral or conflict. This model was used for the original end-to-end evaluation.
- **Three-class laptop study:** TF-IDF with linear SVM is compared with BERT using aspect markers, weighted loss, aspect-prefixed input and separate aspect/sentence inputs. Conflict examples are excluded. The enhanced prefixed classifier is the basis of the final application.

The deployed pipeline in `src/absa_pipeline_custom.py` extracts aspects automatically, isolates relevant clauses when possible, marks each target, prefixes the aspect and classifies using the three-class BERT model and argmax. Neutral-threshold experiments below are exploratory and are **not** the deployed rule. No manually annotated aspect is required at inference time.

## Results

All results below come from internal splits of the SemEval-2014 training data, **not the official SemEval test benchmark**.

### Aspect extraction — internal validation

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| CRF | 79.84% | 71.16% | 75.25% |
| BERT | 81.41% | 83.94% | 82.65% |

BERT improves validation F1 by 7.40 percentage points.

![CRF vs BERT validation](reports/figures/crf_vs_bert_validation.png)

### Aspect extraction — internal test by domain and aspect length

| Domain | CRF F1 | BERT F1 |
|---|---:|---:|
| Restaurants | 75.43% | 83.69% |
| Laptops | 69.28% | 81.41% |

Multi-word aspect F1 increases from 61.89% to 75.20%.

![Domain Performance](reports/figures/domain_performance.png)
![Aspect Length Performance](reports/figures/aspect_length_performance.png)

### Three-class laptop sentiment experiments — gold aspects

The ASC study uses 2,313 positive, negative and neutral annotations after excluding 45 conflict annotations. There are 1,831 examples in the grouped training partition and 482 in the grouped test partition, with zero identical sentences shared across them. The 1,556/275 inner training/validation split is stratified at the aspect-example level; identical sentences may therefore occur in both inner subsets.

| Model / decision rule | Split | Accuracy | Macro F1 |
|---|---|---:|---:|
| TF-IDF + linear SVM | Internal test | 63.07% | 55.49% |
| Initial marker-based BERT | Internal test | 71.37% | 67.89% |
| Enhanced marker-based BERT, argmax | Internal test | 68.26% | 66.26% |
| Enhanced marker-based BERT, threshold 0.70 (exploratory) | Internal test | 72.20% | 68.62% |
| Enhanced marker-based BERT, argmax | Inner validation | — | 71.12% |
| Enhanced marker-based BERT, threshold 0.67 (validation-selected) | Inner validation | — | 74.21% |
| Aspect-prefixed BERT | Inner validation | 74.18% | 71.58% |
| Aspect/sentence-pair BERT | Inner validation | 70.18% | 67.60% |

These metrics were transcribed from the saved outputs of Camille's historical notebook into [reports/asc_experiment_metrics.json](reports/asc_experiment_metrics.json), including provenance and limitations. They are gold-aspect classification results, not full-pipeline scores. A dash means the metric was not recorded in that comparison.

The threshold of 0.70 explored on the test set differs from the validation-selected 0.67 threshold. Representations were compared under changing training configurations; the observed differences are not three independently controlled ablations. The context-isolation examples are qualitative diagnostics, not a held-out score.

### Historical four-class reference ASC — internal test

Accuracy with gold aspect terms: **76.18% (502/659)**. This refers to the earlier four-class classifier, not the three-class laptop study.

### Historical four-class reference end-to-end pipeline — internal test

| Task | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Aspect extraction | 81.20% | 84.52% | 82.83% |
| End-to-end ABSA (correct aspect span and sentiment) | 62.39% | 64.95% | 63.64% |

The evaluation uses 609 sentences, 659 gold aspects and 686 predicted aspects: 557 correct spans, of which 428 also have correct sentiment. Matched sentiment accuracy is **76.84% (428/557)**; it is conditional on successful extraction, not overall accuracy.

The 360 error events comprise 102 missed gold spans, 129 spurious predicted spans and 129 incorrect sentiments on matched spans. They are not 360 independent reviews or individually annotated linguistic errors.

![Historical end-to-end evaluation](reports/figures/end_to_end_performance.png)

**Important:** these metrics were measured before integration of the final three-class classifier. The full deployed custom pipeline has not yet been evaluated on an independent held-out test set; no final end-to-end score or statistical significance result is claimed.

## Application and deployment

The following screenshots were captured from the final containerized application on 25 December 2026.

**Live inference with the three-class classifier:**

![Final Docker application: four detected aspects and sentiment predictions](reports/figures/app_demo.png)

**Model performance tab:** the three-class laptop experiments classify gold aspects; the four-class end-to-end evaluation is a separate historical reference.

![Three-class sentiment classification experiments](reports/figures/app_asc_experiments.png)

![Historical four-class end-to-end evaluation with scope clarification](reports/figures/app_end_to_end.png)

![Model limitations](reports/figures/app_limitations.png)

### Docker

From the repository root, with Docker running:

```bash
docker build -t nlp-project .
docker run --rm -p 8501:8501 nlp-project
```

Then open [http://localhost:8501](http://localhost:8501). The image includes the application, source, figures and metrics. The public models are downloaded on demand. To persist the Hugging Face cache across container runs, optionally use a named volume:

```bash
docker run --rm -p 8501:8501 -v absa-hf-cache:/tmp/huggingface nlp-project
```

#### Verified Docker smoke test (25 December 2026)

A clean clone at commit [`c46dab2`](https://github.com/tiphaaane/ABSA-project/commit/c46dab2c43a97ef8fefc21114ac8f29a206b90d0) was built successfully in Docker Desktop on Windows (WSL). The following commands were used from that clone, mapping the container's port 8501 to local port 8502:

```bash
docker build -t absa-project:submission .
docker run --rm --name absa-submission-test -p 127.0.0.1:8502:8501 -v absa-submission-hf:/tmp/huggingface absa-project:submission
```

At [http://localhost:8502](http://localhost:8502), both public models loaded successfully. The restaurant example produced four explicit aspects: **food**, **prices** and **atmosphere** (positive), and **service** (negative). The app highlighted the terms and exported a [CSV of the actual predictions](reports/docker_smoke_test_predictions.csv); all four character offsets were checked against the example review:

> The food was delicious but the service was terrible. The prices were reasonable and the atmosphere was lovely.

The screenshot above shows this successful run. This is a real-model functional smoke test for reproducibility, not a held-out evaluation or a claim that every example is correct. The separate [GitHub Actions run](https://github.com/tiphaaane/ABSA-project/actions/runs/51773832133) verified dependency consistency and all 14 mocked unit tests.

The `requirements-docker.txt` file is the inference profile used both for the quick start and Docker. `requirements.txt` records the fuller historical notebook environment; it intentionally contains different versions of some packages. Keep inference and training in separate virtual environments rather than installing both lists over each other. Package compatibility on a fresh machine should be verified before running a full training session.

## Reproducing the experiments

Place the authorized training XML files at:

```text
data/raw/Laptop_Train_v2.xml
data/raw/Restaurants_Train_v2.xml
```

For experiments, install the fuller `requirements.txt` in a separate Python 3.11 virtual environment and select it as the Jupyter kernel. Run the notebooks from the `notebooks_public/` directory in the following order:

| Notebook | Purpose |
|---|---|
| [01](notebooks_public/01_aspect_extraction_exploration.ipynb) | Load and preprocess both domains; create the internal splits |
| [02](notebooks_public/02_baseline_aspect_extraction.ipynb) | Train the CRF baseline |
| [03](notebooks_public/03_bert_aspect_extraction.ipynb) | Fine-tune the BERT extractor |
| [04](notebooks_public/04_model_evaluation.ipynb) | Compare models and analyze extraction errors |
| [05](notebooks_public/05_aspect_sentiment_classification.ipynb) | Train and evaluate the earlier four-class ASC model |
| [06](notebooks_public/06_end_to_end_evaluation.ipynb) | Evaluate the historical reference pipeline |
| [ASC study](notebooks_public/ASC_Sentiment_Classification.ipynb) | Separate three-class laptop experiments and prototype integration |

Notebooks 01–06 use an internal approximately 80/10/10 train/validation/test protocol (seed 42 and grouped splitting to reduce sentence overlap). The optional checkpoint-recovery cell in notebook 05 is only needed to restore a previously trained model. The ASC study uses its own split described above and does not depend on running 01–06; the final integration examples in that notebook use the public models.

The historical ASC notebook's saved outputs have been cleared for privacy, and numerical results retained in the aggregate metrics file. Setup cells no longer need a private Drive path. Model training is stochastic; exact repeatability across different hardware, package versions and checkpoints is not guaranteed. This repository does not include raw review data, checkpoints or all individual predictions.

## Test the code

From the project root (with application dependencies installed):

```bash
python -m unittest discover -s tests -v
```

The 14 reference and custom pipeline unit tests cover empty/invalid input, no aspects, multiple predictions, offsets, sentiment labels and context isolation. They mock inference calls and do not download models. These tests check software logic, not trained-model accuracy. The [Pipeline checks workflow](.github/workflows/pipeline-checks.yml) installs the inference dependencies in a fresh Python 3.11 environment and runs the same tests on relevant pull requests.

If the full notebook environment is installed, an equivalent command is:

```bash
python -m pytest tests -v
```

For a real inference smoke test, open the app, analyze the restaurant and laptop examples, verify the highlighted offsets and export CSV. The model weights are required for that test.

## Repository layout

```text
ABSA-project/
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-docker.txt
├── notebooks_public/                # six reference notebooks + ASC study
├── src/
│   ├── aspect_extraction.py
│   ├── sentiment_classification.py  # four-class reference
│   ├── absa_pipeline.py            # historical reference integration
│   ├── sentiment_classification_custom.py
│   └── absa_pipeline_custom.py     # current application integration
├── tests/
│   ├── test_absa_pipeline.py
│   └── test_absa_pipeline_custom.py
└── reports/
    ├── end_to_end_metrics.json      # historical reference evaluation
    ├── asc_experiment_metrics.json  # historical three-class study
    ├── docker_smoke_test_predictions.csv # actual smoke-test example
    └── figures/
```

## Limitations and responsible use

- The application extracts explicit mentions, not reliable implicit aspects or aspect categories.
- Predictions are intended for short English restaurant and laptop reviews. Long inputs, repeated aspect occurrences, mixed sentiment and unseen domains can produce errors.
- The deployed classifier has three classes; conflict annotations were excluded. Neutral remains difficult and class distributions are imbalanced.
- Mistakes in span boundaries propagate to sentiment prediction. Model confidence is not calibrated certainty.
- Avoid entering personal or sensitive reviews. Predictions are illustrative research results, not reliable automated decisions or individual judgments.

## Contributors

- **Tiphaine:** data preparation, CRF and BERT aspect extraction, comparative evaluation, original four-class reference pipeline and Streamlit prototype.
- **Camille:** three-class laptop ASC baseline and BERT variants, sentiment error analysis, context isolation, final model integration and Docker deployment.
- **Both:** integration, documentation, testing and final presentation.
