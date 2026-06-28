# Email Spam Detection with Machine Learning — Data Science Track (Task 4)

## Objective
Build an NLP binary classifier that distinguishes spam messages from legitimate (ham) messages using text features.

## Dataset
**SMS Spam Collection Dataset** — download from Kaggle (search "SMS Spam Collection Dataset") or the UCI Machine Learning Repository (archive.ics.uci.edu/dataset/228/sms+spam+collection).

Place the file as `spam.csv` in this folder before running the notebook. Source encoding is typically `latin-1`; the notebook handles this and trims to the two relevant columns (label, message).

## Approach
1. Checked class distribution (spam vs ham) — dataset is naturally imbalanced (~13% spam).
2. Text preprocessing: lowercasing, punctuation/number removal, stopword removal (custom lightweight stopword list — no internet-dependent NLTK download required).
3. Feature extraction using TF-IDF Vectorizer (explained in-notebook).
4. 80/20 train/test split.
5. Trained 2 classifiers: Multinomial Naive Bayes (industry standard for text) and Logistic Regression.
6. Evaluated using accuracy, precision, recall, F1-score, and confusion matrix.
7. Discussed why recall matters more than precision for spam detection.
8. Bonus: top-word frequency visualization for spam vs ham messages.

## Tech Stack
Python, pandas, scikit-learn (TF-IDF, Naive Bayes, Logistic Regression), Jupyter Notebook

## How to Run
1. Download the dataset and save as `spam.csv` in this folder.
2. Open `email_spam_detection.ipynb` and run all cells top to bottom.

## Results
Both models typically achieve >95% accuracy. See the notebook for the full classification report and the recall-vs-precision discussion specific to spam filtering.
