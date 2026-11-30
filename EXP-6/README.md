# Experiment 6: GloVe Word Embeddings and N-gram Language Model

| File | What it does |
|---|---|
| `6.1a_GloVe_from_scratch.ipynb` | GloVe without any pretrained model (NumPy): co-occurrence matrix, weighted loss, AdaGrad |
| `6.1b_GloVe_pretrained_Gensim.ipynb` | Pretrained `glove-wiki-gigaword-100` loaded with Gensim |
| `6.2_Ngram_language_model.ipynb` | Unigram, bigram and trigram model with backoff, perplexity and text generation |
| `glove_corpus.txt`, `ngram_corpus.txt` | Corpora from the experiment sheet |

## Preprocessing
Text is lowercased and split into alphabetic words. Stop words are kept.

## How to run
`pip install numpy matplotlib gensim jupyter`, then run each notebook from this folder. On Colab, upload the `.txt` files first.

## Results: words most similar to "king"
| Method | Top 5 |
|---|---|
| From scratch (24-sentence corpus) | the, rules, queen, lives, laboratory |
| Pretrained (Gensim) | prince, queen, son, brother, monarch |

With the pretrained vectors, `king - man + woman` is closest to **queen** (0.770).
The from-scratch result reflects only the tiny corpus: "the" ranks first, "laboratory" appears, and the order changes with the random seed.

## N-gram examples
| Context | Most likely next word | Probability |
|---|---|---|
| natural language | processing | 1.000 |
| is a | branch | 0.667 |
| the next | word | 1.000 |

With add-one bigram smoothing, a correctly ordered sentence has lower perplexity (12.31) than the same words scrambled (38.85).

## Limitations
The corpora are very small. The N-gram model cannot score unknown words, and its next-word predictions use only the last two words at most.
