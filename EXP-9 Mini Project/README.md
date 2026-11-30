# EXP-9 Mini Project: Cyberbullying Detection in Hinglish Social Media Text

7-class text classification: abusive, age, gender, mockery, not_cyberbullying, offensive, religion.
**Content warning:** the dataset contains offensive and hateful language.

## 1. Dataset
[MC-Hinglish1.0](https://huggingface.co/datasets/sahinurlaskar/MC-Hinglish1.0) (CC BY-NC-SA 4.0). Romanised Hindi-English comments.
The CSVs are not included here. Download them and save as `data/train.csv` and `data/test.csv`.
Columns: `tweets` (text), `cyberbullying_type` (label). The training file has 7,400 rows and the test file 1,000.

## 2. Data cleaning and preprocessing
| Step | Training rows left |
|---|---|
| Remove missing/empty text | 7,399 |
| Remove texts with conflicting labels | 7,339 |
| Remove duplicates (after normalisation) | 7,122 |
| Remove texts that exactly match a test text | 7,083 |

The cleaned data is split 85/15 (stratified) into 6,020 training and 1,063 validation rows.

Text is lowercased; URLs, mentions, long numbers and punctuation (including emojis) are removed; stretched letters are shortened.
Stopwords and swear words are kept. No stemming is used because Hinglish has no standard spelling.

The test set is unchanged. 179 of its rows still closely resemble a training row
(character 3-5 gram TF-IDF cosine similarity >= 0.8), so results are also reported without them (**strict**, 821 rows).

## 3. Features and models
- TF-IDF word 1-2 grams + character 3-5 grams: Naive Bayes, Logistic Regression, Linear SVM, Random Forest
- Learned word embeddings: BiLSTM with early stopping on validation macro-F1
- Optional pretrained Transformers: MuRIL and XLM-R (`transformer.py`)

Vocabularies and TF-IDF are fitted on the training split only. Hyperparameters are fixed; no grid search was done.

## 4. How to run
```bash
pip install -r requirements.txt
python train.py                 # trains 5 models, writes results/
python predict.py "your comment"
```
Transformers (GPU recommended, downloads model weights):
```bash
python transformer.py --model google/muril-base-cased
python transformer.py --model xlm-roberta-base
```

## 5. Results (test set)
| Model | Val macro-F1 | Test accuracy | Test macro-F1 | Strict macro-F1 |
|---|---|---|---|---|
| Naive Bayes | 0.719 | 0.657 | 0.631 | 0.624 |
| Logistic Regression | 0.791 | 0.722 | 0.708 | 0.695 |
| **Linear SVM** | **0.800** | **0.733** | **0.718** | **0.706** |
| Random Forest | 0.770 | 0.667 | 0.655 | 0.620 |
| BiLSTM | 0.723 | 0.608 | 0.591 | 0.567 |

BiLSTM values are from the team's local run. Small differences are possible across library versions and hardware.
The Transformer models have no results here yet; add them after running.

![Model comparison](results/figures/e9_compare.png)

### Linear SVM per-class results
| Class | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| abusive | 0.724 | 0.601 | 0.657 | 148 |
| age | 0.850 | 0.922 | 0.885 | 129 |
| gender | 0.734 | 0.823 | 0.776 | 141 |
| mockery | 0.489 | 0.362 | 0.416 | 127 |
| not_cyberbullying | 0.737 | 0.870 | 0.798 | 200 |
| offensive | 0.667 | 0.629 | 0.647 | 124 |
| religion | 0.841 | 0.847 | 0.844 | 131 |

![Linear SVM confusion matrix](results/figures/e9_cmsvm.png)
![Other confusion matrices](results/figures/e9_cmothers.png)
![Per-class precision, recall and F1](results/figures/e9_prf.png)
![ROC and precision-recall curves](results/figures/e9_rocpr.png)
![Precision-recall by class](results/figures/e9_prclass.png)
![BiLSTM training curves](results/figures/e9_bilstm.png)

Classical-model reports are in `results/`. Running `train.py` regenerates the result files.

### Dataset charts
![Class distribution](results/figures/e9_classes.png)
![Comment length](results/figures/e9_lengths.png)
![Median length by class](results/figures/e9_lenclass.png)

## 6. Observations
- Linear SVM had the best validation score, so it is used for the demo. Logistic Regression was close.
- For Linear SVM, age (F1 0.88) and religion (0.84) were easiest; mockery (0.42) was hardest.
  Its most frequent errors were mockery predicted as not_cyberbullying or abusive, and abusive predicted as mockery.
- The BiLSTM scored lowest. A likely reason is that it learns embeddings from scratch on little data with varied spelling.

## 7. Limitations
- Many rows look like paraphrased, reordered or templated variants of each other. Similar rows can also be split
  between training and validation, which may make validation scores optimistic. Validation is higher than test for all models.
- Some labels appear inconsistent, especially between mockery and other classes.
- The similarity filter does not catch every paraphrase.
- Keywords may drive predictions (for example, "aunty" for age), so the model may mislabel harmless text.

## 8. Future work
Fine-tune MuRIL/XLM-R, group paraphrases before splitting, review labels, normalise Hinglish spelling and tune hyperparameters.
