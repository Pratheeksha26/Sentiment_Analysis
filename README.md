# Sentiment Analysis of Women’s Clothing Reviews
A machine-learning project that analyzes customer reviews from an e-commerce clothing dataset and predicts whether a review has a Good (positive) or Poor (negative) sentiment.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Objectives](#project-objectives)
- [Methodology](#methodology)
- [Models Used](#models-used)
- [Model Performance](#model-performance)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## Overview

Customer reviews contain valuable information about product quality, fit, style, and customer satisfaction. This project uses natural language processing and machine-learning techniques to classify clothing reviews.

The original five-point ratings are converted into a binary sentiment target:

- `0` — Poor review: ratings 1 or 2
- `1` — Good review: ratings 3, 4, or 5

The notebook compares several classification algorithms using review text and positive-feedback counts as input features.

## Dataset

The project uses **Womens Clothing E-Commerce Reviews.csv**, which contains 23,486 records.

### Dataset Columns

| Column | Description |
|---|---|
| Age | Age of the reviewer |
| Review Text | Customer-written review |
| Rating | Product rating from 1 to 5 |
| Positive Feedback Count | Number of users who found the review helpful |
| Division Name | Clothing division |
| Department Name | Clothing department |
| Class Name | Specific clothing category |

The following original columns are removed from the notebook:

- Title
- Unnamed: 0
- Clothing ID
- Recommended IND

## Project Objectives

The project aims to:

- Perform exploratory data analysis
- Handle missing and empty review values
- Convert numerical ratings into binary sentiment labels
- Transform review text into numerical features with TF-IDF
- Compare multiple supervised classification algorithms
- Evaluate models with classification metrics and confusion matrices
- Demonstrate sentiment prediction on a custom review

## Methodology

### 1. Data Import

The CSV dataset is loaded with Pandas:

```python
df = pd.read_csv("Womens Clothing E-Commerce Reviews.csv")
```

> Update the CSV path in the notebook if the file is not in the notebook’s current working directory.

### 2. Missing Value Handling

- Empty review strings are replaced with missing values.
- Missing review values are filled with `"No Review"`.
- Rows containing remaining missing values are removed.

```python
df["Review Text"].replace("", np.nan, inplace=True)
df["Review Text"].fillna("No Review", inplace=True)
df.dropna(axis=0, inplace=True)
```

### 3. Target Variable Creation

The original rating scale is converted into two categories:

```python
df.replace({"Rating": {1: 0, 2: 0, 3: 1, 4: 1, 5: 1}}, inplace=True)
```

### 4. Data Splitting

The dataset is divided into:

- 70% training data
- 30% testing data

The split is stratified to preserve the proportion of both sentiment classes.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    stratify=y,
    train_size=0.7,
    random_state=42529
)
```

### 5. Text Vectorization

The `Review Text` column is converted to TF-IDF vectors using scikit-learn:

```python
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train["Review Text"])
X_test_vec = vectorizer.transform(X_test["Review Text"])
```

TF-IDF features are combined with `Positive Feedback Count` before model training.

### 6. Model Training

The following classifiers are trained and evaluated:

- Multinomial Naive Bayes
- Random Forest
- Logistic Regression
- K-Nearest Neighbors

## Models Used

### Multinomial Naive Bayes

A probabilistic classifier that works particularly well with TF-IDF and word-frequency features.

### Random Forest

An ensemble of decision trees that captures complex patterns by combining multiple trees.

### Logistic Regression

A linear classifier that estimates the probability of a review belonging to each sentiment category.

### K-Nearest Neighbors

A distance-based classifier that assigns sentiment according to the classes of nearby training samples.

## Model Performance

The test set contains 7,042 reviews.

| Model | Accuracy |
|---|---:|
| Logistic Regression | 90.90% |
| Random Forest | 89.88% |
| Naive Bayes | 89.75% |
| K-Nearest Neighbors | 89.58% |

### Logistic Regression Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Poor / 0 | 0.67 | 0.22 | 0.33 | 722 |
| Good / 1 | 0.92 | 0.99 | 0.95 | 6320 |

Logistic Regression achieved the highest overall accuracy, but the dataset is strongly imbalanced: 6320 of the 7042 test samples belong to the good-review class.

Because of this imbalance:

- Accuracy may overstate real performance.
- The poor-review class has substantially lower recall.
- Precision, recall, F1-score, macro averages, and class-balanced sampling should be considered during further analysis.

## Results

The notebook includes:

- Department review-count visualizations
- Division review-count visualizations
- Dataset information and shape
- Missing-value summaries
- Rating distributions
- Accuracy scores
- Classification reports
- A confusion matrix
- Prediction for a custom review

Example custom prediction:

```python
new_review_text = "The dress is best"
new_review_feedback = 66

predicted_rating = model.predict(new_review_combined)
# Predicted Rating: 1
```

The result `1` represents a **good review**.

## Repository Structure

```text
Sentiment_Analysis/
├── README.md
├── Women_Clothing_Review.ipynb
└── Womens Clothing E-Commerce Reviews.csv
```

## Requirements

Install Python 3 and the following packages:

```text
pandas
numpy
nltk
scikit-learn
matplotlib
seaborn
jupyter
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Pratheeksha26/Sentiment_Analysis.git
cd Sentiment_Analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux or macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy nltk scikit-learn matplotlib seaborn jupyter
```

### 4. Download NLTK resources

The notebook imports NLTK, so download the required resources when executing relevant preprocessing:

```python
import nltk
nltk.download("stopwords")
nltk.download("punkt")
```

## Usage

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open `Women_Clothing_Review.ipynb` and run the cells sequentially.

Before running, change the dataset path if necessary:

```python
df = pd.read_csv("Womens Clothing E-Commerce Reviews.csv")
```

## Known Limitations

- The notebook uses only basic text preprocessing and TF-IDF.
- The binary labels combine neutral ratings (`3`) with positive ratings.
- The classes are highly imbalanced.
- A local Windows dataset path is hardcoded in the notebook.
- The final prediction uses the last model from the training loop.
- The notebook has not included text cleaning with regex or stop-word removal despite importing the required libraries.
- Numerical and TF-IDF features are combined with `numpy.hstack`, which creates a dense matrix and may consume considerable memory for a large dataset.

## Future Improvements

- Add regex-based text cleaning
- Remove stop words
- Apply stemming or lemmatization
- Use n-grams instead of individual words only
- Implement class weighting or oversampling
- Add cross-validation and hyperparameter tuning
- Include `SVC` and Gradient Boosting models already imported in the notebook
- Evaluate macro F1 and ROC-AUC
- Compare dense and sparse feature representations
- Create reusable preprocessing and prediction functions
- Build a command-line interface or web application
- Add unit tests and experiment tracking
- Save the vectorizer and trained model using `joblib`

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a pull request describing the update

## License

No license has been specified for this repository. Add a license file before permitting commercial or open-source reuse.
