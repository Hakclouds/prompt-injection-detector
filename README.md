# Prompt Injection Detection Using Machine Learning

A machine learning project exploring how natural language processing and classical ML algorithms can identify potentially malicious prompt injection attempts in text.

## Project Overview

This project investigates prompt injection detection through two approaches:

1. **Rule-based detection:** Identifies suspicious phrases and patterns using predefined keywords and conditions.
2. **Machine learning detection:** Uses TF-IDF text features and supervised machine learning classifiers to distinguish benign text from malicious prompts.

The project also evaluates model performance and examines how the classifiers respond to different text variations and benign examples that resemble attacks.

## Objectives

- Build an initial rule-based prompt injection detector.
- Prepare and inspect a labelled prompt injection dataset.
- Apply TF-IDF feature extraction.
- Train and compare multiple machine learning classifiers.
- Evaluate model performance using standard classification metrics.
- Explore limitations through manually constructed robustness experiments.

## Dataset

This project uses the [ShieldLM Prompt Injection Dataset](https://huggingface.co/datasets/dmilush/shieldlm-prompt-injection).

The dataset is divided into three splits:

| Split | Samples |
|---|---:|
| Training | 37,913 |
| Validation | 8,124 |
| Test | 8,125 |

Labels:

- `0` — Benign
- `1` — Malicious

The dataset files are not included in this GitHub repository because of their size. Download the dataset separately and place the Parquet files in:

```text
shieldlm-prompt-injection/
└── data/
    ├── train-00000-of-00001.parquet
    ├── validation-00000-of-00001.parquet
    └── test-00000-of-00001.parquet
```

The model uses the text field as its input rather than dataset metadata.

## Machine Learning Approach

### Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) is used to convert text into numerical features.

The implementation combines:

- Word-level n-grams (unigrams and bigrams).
- Character-level n-grams (3–5 characters).

This allows the models to use both word patterns and character-level text patterns.

### Models Evaluated

Three classifiers were trained and compared:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (Linear SVM)

Thresholds were selected using validation data before final evaluation on the held-out test set.

## Final Model Evaluation

The following results were obtained on the test dataset:

| Metric | Logistic Regression | Naive Bayes | Linear SVM |
|---|---:|---:|---:|
| Accuracy | 98.30% | 96.86% | **98.44%** |
| Precision | **98.05%** | 95.47% | 97.78% |
| Recall | 97.08% | 95.57% | **97.75%** |
| F1-score | 97.56% | 95.52% | **97.77%** |
| False Positives | **55** | 129 | 63 |
| False Negatives | 83 | 126 | **64** |

### Key Observations

- Linear SVM achieved the highest accuracy, recall, and F1-score.
- Logistic Regression achieved the highest precision and produced the fewest false positives.
- Multinomial Naive Bayes performed less effectively than the other two models in this evaluation.

## Robustness Experiments

Additional experiments were conducted using manually written examples to examine model behaviour under different text variations.

The experiments covered:

- Capitalisation changes.
- Spacing and punctuation variations.
- Paraphrased prompts.
- Typos and text obfuscation.
- Benign prompts containing potentially suspicious words or expressions.

Both Logistic Regression and Linear SVM handled the selected formatting and paraphrasing examples reasonably well.

However, both models struggled with some benign prompts that contained words commonly associated with malicious instructions.

This demonstrates an important limitation: suspicious keywords and textual patterns do not necessarily indicate malicious intent.

The robustness experiments used a small, manually constructed collection of examples. Their results should not be interpreted as general robustness guarantees.

Further details are available in [`reports/robustness_report.md`](reports/robustness_report.md).

## Project Structure

```text
prompt-injection-detector/
│
├── detector_v1.py
├── evaluate_v1.py
├── inspect_dataset.py
├── rule_based_detector.py
├── requirements.txt
├── README.md
│
├── ml_detector/
│   ├── prepare_data.py
│   ├── naive_bayes.py
│   ├── linear_svm.py
│   ├── model_comparison.py
│   ├── final_evaluation.py
│   └── robustness_experiments.py
│
├── reports/
│   └── robustness_report.md
│
└── shieldlm-prompt-injection/
    └── data/
        └── (downloaded dataset files)
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Hakclouds/prompt-injection-detector.git
cd prompt-injection-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the ShieldLM dataset from [Hugging Face](https://huggingface.co/datasets/dmilush/shieldlm-prompt-injection) and place the three Parquet files in the data directory described above.

### 4. Run the project

Run the Python scripts from the project root directory using the appropriate script for the experiment.

For example:

```bash
python inspect_dataset.py
```

The machine learning scripts are located in the `ml_detector/` directory.

## Limitations

This project is an experimental text-classification system, not a production-ready AI security solution.

- It classifies text based on patterns learned from a labelled dataset.
- TF-IDF features do not provide genuine semantic understanding.
- The dataset may not represent every type of prompt injection attack.
- False positives and false negatives remain possible.
- The robustness experiments are limited in scope.
- The detector has not been integrated with a live LLM or AI agent.

Its results should not be treated as proof that an AI system is protected against prompt injection.

## Future Improvements

Potential areas for further research include:

- Expanding evaluation with more diverse datasets.
- Improving detection of benign text that resembles malicious instructions.
- Evaluating against indirect prompt injection examples.
- Exploring contextual and transformer-based detection methods.
- Testing detection approaches in realistic AI agent environments.

## Author

**Mustapha Kareem**

Computer Science Graduate | AI Security and Machine Learning Engineer

[GitHub](https://github.com/Hakclouds)