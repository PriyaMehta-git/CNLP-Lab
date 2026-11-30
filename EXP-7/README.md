# Experiment 7: IMDB Sentiment Classification with Deep Learning

| Notebook | Models | Status |
|---|---|---|
| `7a_LogReg_LSTM_Transformer.ipynb` | Logistic Regression, LSTM, vanilla Transformer encoder | Run, outputs saved |
| `7b_BERT.ipynb` | Pretrained `bert-base-uncased`, plus the four-model comparison | Run on a Colab GPU, outputs saved |

## Dataset
IMDB 50K movie reviews (balanced positive/negative), from the [reference repository](https://github.com/Ankit152/IMDB-sentiment-analysis) in the experiment sheet. The notebooks download it automatically.

## Preprocessing
- Decode HTML characters, remove `<br />` tags and extra spaces
- Remove 422 duplicate reviews (49,578 remain)
- Stratified split: 39,662 train, 4,958 validation, 4,958 test (seed 42)
- Logistic Regression: TF-IDF word 1-2 grams, up to 100,000 features, fitted on training data only
- LSTM and Transformer: 20,000-word vocabulary from training data, 200 tokens (first 100 and last 100 of long reviews)

## Models
| Model | Details |
|---|---|
| Logistic Regression | C = 4, chosen on validation accuracy |
| LSTM | 128-d embeddings, 128 hidden units, one direction, mean pooling, dropout 0.4, learning rate 0.002 |
| Vanilla Transformer | Trained from scratch; 128-d, 2 encoder layers, 4 heads, feed-forward 256, mean pooling, learning rate 0.0005 |
| BERT | Fine-tuning, 256 tokens (first 128 and last 126), 2 epochs, learning rate 2e-5 |

Neural models keep the epoch with the best validation F1 (up to 8 epochs, patience 2 for the LSTM and Transformer).

## How to run
`pip install numpy pandas matplotlib scikit-learn torch transformers jupyter`
- 7a runs on CPU or GPU. Training the Transformer on CPU is slow.
- 7b: open in Colab, select a GPU runtime and run all cells.

## Results (test set, macro-averaged)
| Model | Accuracy | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|
| **BERT** | **0.9425** | **0.9425** | **0.9425** | **0.9425** | 143 | 142 |
| Logistic Regression | 0.9155 | 0.9159 | 0.9154 | 0.9155 | 247 | 172 |
| LSTM | 0.8919 | 0.8926 | 0.8920 | 0.8919 | 215 | 321 |
| Vanilla Transformer | 0.8657 | 0.8657 | 0.8656 | 0.8657 | 347 | 319 |

BERT validation F1: 0.9344 after epoch 1 and 0.9439 after epoch 2.

![Comparison](results/comparison_all.png)
![Training curves](results/training_curves.png)

The training curves cover the LSTM and the vanilla Transformer.

| Logistic Regression | LSTM | Vanilla Transformer | BERT |
|---|---|---|---|
| ![](results/cm_logistic_regression.png) | ![](results/cm_lstm.png) | ![](results/cm_vanilla_transformer.png) | ![](results/cm_bert.png) |

## Analysis
- BERT scored highest, 2.7 percentage points above Logistic Regression in F1. A likely reason is its pretrained language knowledge. It also reads up to 256 tokens and uses a different tokenizer than the other neural models, so this experiment does not separate these factors.
- Logistic Regression came second. A likely reason is that words and word pairs are strong sentiment clues, and it uses the full review, while the LSTM and vanilla Transformer see at most 200 tokens.
- The LSTM misses more positive reviews (321) than it wrongly marks as positive (215).
- The from-scratch Transformer scored lowest. It has no pretrained knowledge; limited data and settings are possible reasons. Both neural models overfit: training loss kept falling after validation F1 peaked.
- Hyperparameters were not searched extensively, and each model was run once.
