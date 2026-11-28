# besiktas-sentiment-analysis

This university NLP course project will classify the sentiment of Turkish football comments about Beşiktaş matches. It will compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM using TF-IDF features. A Streamlit dashboard is planned for a later stage.

## Data

`data/raw_comments.csv` holds the original comments and match metadata. `data/labeled_comments.csv` uses the same columns and adds `sentiment`. Valid labels are `positive`, `negative`, and `neutral`.

`data/training_dataset.csv` is derived from [FSMTSAD](https://github.com/kevserbusrazumberoglu/FSMTSAD) by Zümberoğlu, Dik, Karadeniz, and Sahmoud (2025), [Applied Sciences 15(4), 2062](https://doi.org/10.3390/app15042062). The upstream dataset includes author-generated LLM samples and augmented text. The published CSV provides only sentences and labels, so `source` identifies the dataset as `FSMTSAD`.

From the project directory, download the upstream CSV and regenerate the training dataset.

```sh
curl -fL https://raw.githubusercontent.com/kevserbusrazumberoglu/FSMTSAD/1279faaf05fb288734f0f666bce42a48f92c2932/FSMTSA_Dataset/fsmtsa.csv -o /tmp/fsmtsa.csv
python src/prepare_dataset.py /tmp/fsmtsa.csv
```

The script converts the published CSV's `0/1/2` labels to the paper's `-1/0/1` scale and then to `negative/neutral/positive`. It keeps the first occurrence of each nonblank text, ignoring surrounding whitespace when checking for duplicates.

## Local setup

With Python 3.11 installed, run these commands from the project directory on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
