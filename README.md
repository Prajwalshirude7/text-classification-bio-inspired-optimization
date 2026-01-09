# Text Classification using Bio-Inspired Optimization

##  Project Overview
This project implements a unified framework for **text classification**
using **bio-inspired optimization algorithms** to tune hyperparameters
of machine learning classifiers.

The system evaluates multiple optimizer–classifier combinations
to identify the best-performing model based on classification accuracy.

---

##  Bio-Inspired Optimization Algorithms Used
- Particle Swarm Optimization (PSO)
- Genetic Algorithm (GA)
- Grey Wolf Optimizer (GWO)
- Whale Optimization Algorithm (WOA)

---

##  Machine Learning Classifiers
- XGBoost
- Support Vector Machine (SVM)
- Multinomial Naive Bayes
- Random Forest
- Logistic Regression
- Decision Tree
- AdaBoost
- K-Nearest Neighbors (KNN)

---

##  Methodology
1. Load and preprocess text data
2. Convert text into numerical features using TF-IDF
3. Define hyperparameter search space
4. Optimize classifier parameters using bio-inspired algorithms
5. Evaluate performance using accuracy and classification report
6. Compare results across different optimizers

---

##  Dataset

The dataset used in this project is obtained from Kaggle:

Text Document Classification Dataset  
Author: Sunil Thite  
Link: https://www.kaggle.com/datasets/sunilthite/text-document-classification-dataset

The dataset contains labeled text documents belonging to multiple categories
and is used to evaluate the performance of bio-inspired optimization techniques
for text classification.


##  Project Structure
text-classification-bio-inspired-optimization/
│
├── data/
│ └── text_doc_classification.csv
│
├── src/
│ ├── data_loader/
│ ├── feature_extraction/
│ ├── bounds/
│ ├── classifiers/
│ ├── objective/
│ ├── optimizers/
│ ├── evaluation/
│ └── utils/
│
├── experiments/
│ └── run_experiment.py
│
├── results/
│ └── accuracy_results.csv
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
