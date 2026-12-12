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
- `training_dataset.csv` combines the academic corpus and eligible football development records. Use the frozen manifest for academic train, validation, and test membership.

### Prepare matches and import comments

Create `data/matches.csv` from the local verified match list when it is available. The list includes stadiums and source links. It covers Süper Lig and the UEFA Europa League league phase. Scores and results use Beşiktaş's perspective. The venue can be home, away, or neutral. To use only the Football-Data Süper Lig feed, run the script without a local verified list, or pass a downloaded CSV with `--input data/T1_2627.csv`. [Beşiktaş fixture](https://bjk.com.tr/tr/fikstur/4/1/704/668) · [UEFA results](https://www.uefa.com/uefaeuropaleague/clubs/50157/matches/)

```sh
python -m src.prepare_matches --verified data/match_sources_2627.csv --through 2026-12-10
python -m src.import_match_comments --match-id MATCH_ID --source local /path/to/comments.txt
```

Use a match ID from the generated CSV and save one comment per line in each UTF-8 text file. The importer fills in match metadata, skips repeated text for that match, and writes unlabeled rows to `data/raw_comments.csv`.

### Collect and screen YouTube comments locally

Keep the verified match-to-video map in `data/youtube_sources.csv`. Its columns are `match_id,video_id,video_url,title,channel,kind,verification_url,permission_reference`. Multiple videos can share a match. Enter a path relative to `data/` in `permission_reference` only after verifying YouTube's written authorization for automated access with this tool and the relevant permissions to reuse the comments. Sources with no local permission record are skipped. [YouTube Terms of Service](https://www.youtube.com/t/terms)

```sh
python -m pip install youtube-comment-downloader==0.1.84
python -m src.collect_youtube_comments collect --target 250
python -m src.collect_youtube_comments stage-local VIDEO_ID --downloader /path/to/downloader.jsonl --yt-dlp /path/to/yt-dlp.info.json
python -m src.collect_youtube_comments review
```

The downloader handles new collection. The optional `stage-local` command reads existing exports offline, checks the video ID and comment ID sets, and stages one copy per ID. The local SQLite store retains the original comment text and video and comment IDs. It discards author metadata and saves progress as comments arrive. Running collection again skips previously recorded IDs.

Open `data/youtube_collection/review.csv` in a text editor. Set `decision` to `kabul` for relevant Turkish comments, `hariç` with a reason for exclusions, or keep `bekliyor` to defer a decision. Screening removes known contact details, user handles and links from display text. Exclude entries containing other unneeded personal information. Empty texts and normalized duplicates are omitted from the review. Eligibility screening preserves slang, emojis and punctuation. Sentiment annotation happens separately.

```sh
python -m src.collect_youtube_comments import-eligible
python -m src.collect_youtube_comments report
```

Aim for 200–300 raw comments and 100 eligible comments per match. `collection_status.csv` records the outcome for each video and `match_counts.csv` reports comments by match. Only accepted rows are copied to `raw_comments.csv`, with the original video URL as provenance. Skipped, pending and imported records, including the local source files and review edits, remain under the ignored `data/` directory.

### Collect and annotate football comments

Use the eligible comments for manual sentiment annotation. The 50-comment coverage indicator in the annotation app is the original annotation planning benchmark. Plan three held-out matches covering one win, one draw, and one loss before using the data for model development.

- Collect manually from freely accessible sources with appropriate reuse permission, or accept voluntary fan submissions with consent for this project. Keep source files and a local record of the source URL or anonymous batch ID, collection date, method, and permission or consent basis under `data/`. The annotation tool stores the method and provenance in each row's `source` field.
- Collect genuine comments relevant to the selected match. Omit usernames, account links, and other unnecessary identifiers from the comment text, and keep the raw and labeled files local.
- Label the expressed sentiment toward Beşiktaş or its performance. **Positive** covers praise, approval, or satisfaction. **Negative** covers criticism, disapproval, or frustration. **Neutral** covers factual comments or balanced mixed sentiment with no dominant stance. Use the dominant sentiment for clearly mixed comments, and skip ambiguous wording or unclear sarcasm for later review. Base every label on the comment; match scores and outcomes are metadata.

```sh
streamlit run annotate.py
```

Select a match, enter the provenance, and paste one comment per line under **Import comments**. **Annotate** saves each label immediately, **Skip** postpones a comment for the current session, and **Review** lets you correct saved labels. The terminal labeler remains available with `python -m src.label_comments`.

### Split football comments by match

```sh
python -m src.prepare_football_dataset --test-matches sl-2627-away-konyaspor sl-2627-home-galatasaray sl-2627-away-trabzonspor
```

Choose and record exactly three test IDs from your collected matches, one win, one draw, and one loss. Keep those IDs fixed across evaluations. Without explicit IDs, the script searches for a valid split with seed 42. After deduplication there must be at least two development matches and all three sentiment labels in each partition. The script writes `football_train.csv` and `football_test.csv` and reports match and sentiment counts.

### Preserve the academic split

```sh
python -m src.train --verify-academic-split
```

This command saves and verifies the local `data/academic_split_manifest.csv` without training. Each row records a partition and a SHA-256 hash of the source, sentiment, and exact text retained after normalized deduplication. With the original prepared datasets, the manifest reproduces the ordered **11,491 train / 2,462 validation / 2,463 test** split. Its fingerprint is pinned in the code so academic changes that affect the split require restoring the verified snapshots.

Football imports follow the frozen academic partition. The football preparation script removes comments whose normalized text occurs anywhere in the academic corpus, including academic validation and test. It also removes football texts with conflicting labels and retains a test copy when identical normalized text crosses the football split. Future football-assisted training rejects a football test file that still overlaps the academic corpus and excludes overlapping development rows.

The frozen split removes exact normalized duplicates. FSMTSAD contains generated and augmented variants, and the prepared data lacks identifiers for groups of related variants. Similar comments may therefore appear in separate academic partitions and make scores optimistic. Interpret domain generalization using the held-out football matches once genuine data is available.

### Train and evaluate

From the project root, with both prepared academic CSVs available, run:

```sh
python -m src.train
```

The two training configurations share the frozen 70/15/15 academic split stratified by source and sentiment. Add `--include-football` to include eligible football development comments in both configurations. This command replaces the deployed model and its baseline reports. Use the domain adaptation command below to evaluate a separately saved candidate.

Load the saved pipeline from the project root with `joblib.load("models/best_model.joblib")` and pass raw text strings to `.predict()`.

### Compare text features

```sh
python -m src.compare_features
```

The experiment compares five sparse feature sets and three classifiers on the shared academic validation split. The CSV reports overall scores, per-source macro F1, feature counts, training times, and convergence warnings. Each reported training time combines the feature fit shared by that configuration's classifiers and the individual classifier fit. The comparison files and `models/best_feature_model.joblib` are saved locally.

### Evaluate football domain adaptation

After collecting and labeling genuine comments and running the football split command, run:

```sh
python -m src.domain_adaptation
```

Football development needs at least two matches, and both football partitions need all three sentiment classes. Leave-one-match-out validation ranks 11 configurations by pooled out-of-fold macro F1. Per-fold tables include class support, and macro metrics always use the three project labels.

The command refits the validation winner and evaluates it on the independent football and frozen academic tests. The football test also scores four fixed academic-only and football-adapted pairs with identical feature and classifier settings. Reports appear under `results/domain_adaptation/` and in **Model Performance**. The candidate is saved as `models/best_domain_model.joblib`. Deployment uses `models/best_model.joblib` and requires an explicit promotion decision.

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

Batch uploads require a `text` column. Match uploads use the `data/raw_comments.csv` schema. Keep each `results/*_integrity.json` file with its reports and model files from the same run. The dashboard checks fingerprints before displaying reports and recognizes the preserved baseline, feature, and validation-error snapshots.

## Local setup

With Python 3.11 installed, run these commands from the project directory on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The saved pipelines were verified with Python 3.13.2 and the scikit-learn version in `requirements.txt`. Use that Python version to reproduce the verified artifact environment.
