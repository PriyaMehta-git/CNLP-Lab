# EXP-10 Mini Project: Low-Resource Neural Machine Translation (English to Assamese)

## Dataset
English-Assamese parallel files, labelled WMT23.
Note: the assignment sheet refers to the [WMT 2026 Indic MT task](https://www2.statmt.org/wmt26/indic-mt-task.html).
Data files are not included. Put these in `data/` (one sentence per line, line-aligned):
`en-as-{train,valid,test}-{en,as}.txt`

| Split | Pairs |
|---|---|
| Train | 50,000 |
| Validation | 2,000 |
| Test | 2,000 |

## Preprocessing
| Stage | Training pairs |
|---|---|
| Original | 50,000 |
| Remove empty pairs | 50,000 |
| Remove duplicate pairs | 49,008 |
| Remove sentences also in validation or test (either language) | 48,840 |
| Remove pairs over 80 words or with word-count ratio over 3 | 48,118 |

Text is NFC-normalised and extra spaces are removed. Case and punctuation are kept.
SentencePiece (unigram, vocabulary up to 8,000 per language) is trained on training text only.
Validation and test files are not filtered.

## Models (both trained from scratch)
1. **GRU + attention:** bidirectional GRU encoder, GRU decoder, 256-d embeddings, 384 hidden units
2. **Transformer:** 3 encoder and 3 decoder layers, 256-d, 4 heads, feed-forward 1024, tied target embeddings

Training: AdamW, label smoothing 0.1, gradient clipping, early stopping on validation chrF (patience 5, at most 30 epochs).
Decoding: greedy for validation, beam search (size 4) for test.

## How to run (GPU recommended)
```bash
pip install -r requirements.txt
python train.py --model gru
python train.py --model transformer
python compare.py
python translate.py "I am going home ."
```
The data separates punctuation with spaces, so type demo sentences the same way.
`python train.py --model gru --smoke` is a quick code check; its scores are meaningless.

Outputs in `results/<model>/`: `history.csv`, `test_metrics.json`, `test_translations.csv`.
`compare.py` writes `comparison.csv`, `comparison.png` and `training_curves.png`.
The metrics, training history and test translations from the reported run are in `results/`. Model weights are not included, so train before using `translate.py`. Running `train.py` overwrites the saved results.

## Evaluation
BLEU and chrF (higher is better) and TER (lower is better), computed with sacrebleu default settings.

## Results (test set, 2,000 pairs, beam search)
| Model | BLEU ↑ | chrF ↑ | TER ↓ | Parameters | Epochs | Training minutes |
|---|---|---|---|---|---|---|
| GRU + attention | 2.28 | 17.02 | 92.32 | 9,256,128 | 30 | 19.5 |
| **Transformer** | **3.68** | **25.69** | **87.27** | 9,626,624 | 30 | 28.6 |

- The Transformer is better on all three metrics, with a similar parameter count.
- By sentence-level chrF it is better on 1,628 test sentences; the GRU is better on 368; the rest tie.
- Absolute quality is low. Many translations are not usable.
- Both models reached the 30-epoch limit without early stopping. Best validation chrF (epoch 29): GRU 17.75, Transformer 24.92. More epochs might help (not tested).

![Test metrics](figures/comparison.png)
![Training curves](figures/training_curves.png)

### chrF by English sentence length
| Words | Sentences | GRU | Transformer |
|---|---|---|---|
| 1-10 | 435 | 13.94 | 23.02 |
| 11-20 | 1,013 | 16.32 | 25.78 |
| 21-30 | 481 | 18.12 | 26.31 |
| 31+ | 71 | 20.89 | 25.74 |

![chrF by length](figures/bylength.png)

### Training data sentence lengths
![Sentence lengths](figures/lengths.png)

### Example Transformer outputs (picked to show both success and failure)
| Input | Output | Comment |
|---|---|---|
| What is your name ? | আপোনাৰ নাম কি ? | Correct |
| The Prime Minister , Shri Narendra Modi , visited Varanasi today . | প্ৰধানমন্ত্ৰী শ্ৰী নৰেন্দ্ৰ মোদীয়ে আজি বাৰাণসী ভ্ৰমণ কৰে । | Close to the reference |
| Guwahati people will see history-making boxer Mary Kom in a new look . | গুৱাহাটীত অনুষ্ঠিত হ’ব নৰ্থইষ্ট য়ুনাইটেডৰ এক নতুন মেচ । | Wrong: invents a football match |

## Limitations
- Small training set and no pretrained models, so quality is expected to be modest.
- Sampled lines include religious, news-style and dictionary-style text; performance on other text may be weaker.
- Validation and test samples include dictionary-style definitions. Source mix was not measured.
- One run with fixed settings; no hyperparameter search.
- Observed errors include invented content, dropped names and repeated phrases (243 Transformer outputs and 293 GRU outputs repeat a three-word sequence).
- Outputs are shorter than references on average (word-length ratio: GRU 0.78, Transformer 0.83).
- No pretrained model such as IndicTrans2 was compared.
