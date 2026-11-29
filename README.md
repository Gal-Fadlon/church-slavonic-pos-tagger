# Part-of-speech tagging for Old Church Slavonic

A word form can have different grammatical roles depending on the words before and after it. This word-level tagger uses both directions of a sentence to predict a Universal POS tag for each token in the PROIEL treebank.

![Validation comparison by epoch](assets/validation-comparison.svg)

## Model and evaluation

A 100-dimensional embedding feeds a two-layer bidirectional LSTM with 64 hidden units per direction. A linear head scores each token. The comparison inserts batch normalization between the recurrent outputs and the classifier. Training minimizes cross entropy. Padding is excluded from both the loss and the token-accuracy denominator.

| Configuration | Epoch 1 validation accuracy | Epoch 5 validation accuracy |
| --- | ---: | ---: |
| Bidirectional LSTM | 65.36% | 85.14% |
| With batch normalization | 72.17% | 86.99% |

The normalized run finished 1.85 percentage points ahead on validation tokens. These figures come from the original five-epoch experiments. The runner reads CoNLL-U directly and pads within each batch. It rebuilds the word vocabulary from the training split.

![Training and validation token accuracy over five epochs with normalization](assets/normalized-training.png)

## Getting started

Use Python 3.11. The commands pin the data revision and run the two configurations on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/UniversalDependencies/UD_Old_Church_Slavonic-PROIEL.git data
git -C data checkout 33c0e6d1baf6cf29beb8a38e8946ae3d6c08f86b
python src/train.py
python src/train.py --normalize
```

The treebank maintainers provide corpus provenance and licensing in the [UD Old Church Slavonic PROIEL repository](https://github.com/UniversalDependencies/UD_Old_Church_Slavonic-PROIEL).
