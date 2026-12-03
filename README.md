# besiktas-sentiment-analysis

This university NLP course project classifies the sentiment of Turkish football comments about Beşiktaş matches. It compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM using TF-IDF features and includes a Streamlit dashboard.

## Data

`data/raw_comments.csv` holds the original comments and match metadata. `data/labeled_comments.csv` uses the same columns and adds `sentiment`. Valid labels are `positive`, `negative`, and `neutral`. Both files and the football splits are local.

### Dataset sources and licenses

- FSMTSAD was published by Zümberoğlu, Dik, Karadeniz, and Sahmoud (2025) in *Applied Sciences*, 15(4), 2062. Its repository includes a CC0 1.0 license and asks users to cite the authors and obtain permission for commercial use. The upstream CSV includes LLM-generated and augmented texts. [Dataset and usage guidelines](https://github.com/kevserbusrazumberoglu/FSMTSAD) · [Paper](https://doi.org/10.3390/app15042062)
- The BilTweetNews TSV published by C. Toraman on Hugging Face is licensed under CC BY-NC-SA 4.0. Cite *Early Prediction of Public Reactions to News Events Using Microblogs* (FDIA, 2017) and *Event-related microblog retrieval in Turkish* (2021). Redistributed adaptations require attribution, a link to the license, a description of changes, and the same license for noncommercial use. The BilTweetNews, merged, and conflict CSVs are generated locally and excluded from Git. [Dataset card and citations](https://huggingface.co/datasets/ctoraman/BilTweetNews-sentiment-analysis) · [2021 paper](https://doi.org/10.3906/elk-2108-167) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

### Prepare the datasets

After local setup, run from the project directory. The download URLs pin the input revisions.

```sh
dataset_dir=$(mktemp -d) &&
curl -fL https://raw.githubusercontent.com/kevserbusrazumberoglu/FSMTSAD/1279faaf05fb288734f0f666bce42a48f92c2932/FSMTSA_Dataset/fsmtsa.csv -o "$dataset_dir/fsmtsa.csv" &&
curl -fL https://huggingface.co/datasets/ctoraman/BilTweetNews-sentiment-analysis/resolve/9eacadde65cda741db0f46cab82f6ef787620fa8/BilTweetNews_Sentiment.tsv -o "$dataset_dir/BilTweetNews_Sentiment.tsv" &&
python src/prepare_dataset.py "$dataset_dir/fsmtsa.csv" "$dataset_dir/BilTweetNews_Sentiment.tsv"
```

Each run overwrites the outputs in `data/` with the columns `text,sentiment,source`. FSMTSAD's published CSV uses `0/1/2` for the paper's `-1/0/1` classes. BilTweetNews provides labels in its `Majority` column.

- `fsmtsad.csv` and `biltweetnews.csv` contain the prepared three-class datasets. Surrounding whitespace is ignored when matching texts, and the first copy is kept within each source.
- `biltweetnews_sarcastic_multi.csv` holds the BilTweetNews `sarcastic` and `multi` samples for later analysis.
- `sentiment_conflicts.csv` records rows excluded from the prepared three-class datasets because the same text has multiple sentiment labels.
- `training_dataset.csv` merges the prepared datasets and includes football training records when local football splits exist. Same-label overlaps keep the football row first, then the FSMTSAD row.

### Prepare matches and import comments

Download the latest 2026/27 Süper Lig results and create `data/matches.csv` locally. The script lists the latest completed matches by result and prints IDs for importing comments. If you have a saved copy of the season CSV, use `python -m src.prepare_matches --input data/T1_2627.csv`. Scores and results use Beşiktaş's perspective. [Football-Data.co.uk](https://football-data.co.uk/turkeym.php)

```sh
python -m src.prepare_matches
python -m src.import_match_comments --match-id MATCH_ID --source local /path/to/comments.txt
```

Use a match ID from the generated CSV and save one comment per line in each UTF-8 text file. The importer fills in match metadata, skips repeated text for that match, and writes unlabeled rows to `data/raw_comments.csv`.

### Label and split football comments

```sh
python src/label_comments.py
python src/prepare_football_dataset.py
```

The labeler creates header-only CSVs on first run if needed. Add real comments to `data/raw_comments.csv` with a unique `comment_id` and a `match_id` for each comment, then rerun the labeler. Use `1` for positive, `2` for negative, `3` for neutral, `s` to skip until the next session, or `q` to quit. Each label is saved immediately.

Prepare the academic datasets first and label comments from at least two matches. The football script uses a fixed seed and holds out approximately one third of the matches in `football_test.csv`. Both football splits retain match metadata. Text matching ignores surrounding whitespace. The script drops conflicting texts, keeps test copies of any duplicate shared across splits, and excludes every test text from the merged training CSV.

### Train and evaluate

From the project root, with both prepared academic CSVs available, run:

```sh
python -m src.train
```

The two training configurations share a 70/15/15 academic split stratified by source and sentiment. Add `--include-football` to include prepared football training comments in both configurations. Texts from the independent football test set are excluded from the experiment after normalization. The model and reports are written to `models/` and `results/`.

Load the saved pipeline from the project root with `joblib.load("models/best_model.joblib")` and pass raw text strings to `.predict()`.

### Compare text features

```sh
python -m src.compare_features
```

The experiment compares five sparse feature sets and three classifiers on the shared academic validation split. The CSV reports overall scores, per-source macro F1, feature counts, training times, and convergence warnings. Each reported training time combines the feature fit shared by that configuration's classifiers and the individual classifier fit. The comparison files and `models/best_feature_model.joblib` are saved locally.

### Analyze prediction errors

```sh
python -m src.error_analysis
```

The command uses both saved pipelines on the shared academic validation split. It writes local reports to `results/error_analysis/` for the Error Analysis tab. The negation breakdown groups texts by a fixed list of Turkish tokens and supports manual inspection of the predictions.

To evaluate a manually labeled UTF-8 CSV, pass `--challenge /path/to/linguistic_challenge.csv`. Its columns are `text`, `sentiment` (`positive`, `negative`, or `neutral`), and `category`. Categories can include negation, sarcasm, football terminology, mixed sentiment, and spelling variations. Reports for this optional input go to `results/error_analysis/challenge/`.

### Explain linear model predictions

The Model Explainability tab shows fitted class weights and compares both saved pipelines on a comment. A local feature contributes its fitted TF-IDF value multiplied by the coefficient difference between the predicted and runner-up classes. The contributions and intercept difference reconstruct the difference between their raw decision scores. LinearSVC scores are uncalibrated, and its weights describe associations within the fitted model.

Verify the reconstruction from the project root:

```sh
python -m src.explainability "İyi değil, ama son gol güzeldi."
```

### Run the dashboard

From the project root, launch the app with the trained model and reports available locally.

```sh
streamlit run app.py
```

Batch uploads require a `text` column. Match uploads use the `data/raw_comments.csv` schema. Model Performance displays the academic evaluation.

## Local setup

With Python 3.11 installed, run these commands from the project directory on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
