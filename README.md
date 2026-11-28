# besiktas-sentiment-analysis

This university NLP course project will classify the sentiment of Turkish football comments about Beşiktaş matches. It will compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM using TF-IDF features. A Streamlit dashboard is planned for a later stage.

## Data

`data/raw_comments.csv` holds the original comments and match metadata. `data/labeled_comments.csv` uses the same columns and adds `sentiment`. Valid labels are `positive`, `negative`, and `neutral`.

## Local setup

With Python 3.11 installed, run these commands from the project directory on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
