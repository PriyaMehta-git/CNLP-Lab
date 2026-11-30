# Experiment 8: Abstractive Summarization with mT5 and mBART

**Status: not run yet.** The notebook needs a Google Colab GPU, so there are no results to report.

## Dataset
[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum), **Hindi** (CC BY-NC-SA 4.0, non-commercial research use).
The full set has 70,778 train, 8,847 validation and 8,847 test articles. To fit Colab limits, the notebook uses random subsets of 4,000 / 300 / 500 (seed 42).

## Preprocessing
Drop empty rows, truncate articles to 512 tokens and summaries to 96 tokens, using each model's own tokenizer (mBART language code `hi_IN`).

## Models
| | mT5 | mBART |
|---|---|---|
| Checkpoint | `google/mt5-small` | `facebook/mbart-large-50` |
| Precision | float32 | mixed float16 |
| Batch x accumulation | 4 x 2 | 2 x 4 |
| Learning rate | 5e-4 | 3e-5 |

Both are fine-tuned for 3 epochs on the same data and decoded with beam size 4. The mBART model is larger, so this does not compare equal-sized models.

## Evaluation
ROUGE-1, ROUGE-2, ROUGE-L (F-measure, with a Hindi-safe tokenizer) and BERTScore using `bert-base-multilingual-cased` (mBERTScore). A Lead-1 baseline is included.

## How to run
Open `Experiment_8_mT5_vs_mBART.ipynb` in Colab, choose a T4 GPU runtime and run all cells. If GPU memory runs out, lower `MAX_SRC` for both models. The last cell downloads `exp8_results.zip`.

## Results
To be added after the run.
