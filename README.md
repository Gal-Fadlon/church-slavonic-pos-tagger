# Contextual part-of-speech tagging for Old Church Slavonic

Given an annotated sentence with the labels removed, recover one Universal Part-of-Speech tag per word. This is a sequence-labeling problem. The preposition **НА** and the words around it must each receive their own grammatical category, so compressing the entire sentence into one prediction would discard the alignment the task requires.

The experiment trains on the Old Church Slavonic PROIEL treebank and asks whether normalizing recurrent features helps on held-out sentences. It uses whole-word forms, including their original spelling and case.

![Three adjacent treebank forms aligned with forward and backward recurrent states and their reference UPOS tags](assets/architecture.svg)

## From a CoNLL-U sentence to token scores

1. Read the word form and UPOS columns from integer-ID rows. Build the word vocabulary from training sentences. Reserve separate IDs for padding and for a word first seen at validation time.
2. Map each word to a 100-dimensional embedding. Two stacked bidirectional LSTM layers read the sentence in both directions. At each position, concatenate the two 64-dimensional states to obtain 128 contextual features.
3. Apply a shared linear classifier at **every** position. In the comparison model, batch normalization acts on the 128 feature channels just before that projection. The training target remains the reference tag of the word at the same position.
4. Pad sentences to the longest sequence in each batch. The loss ignores the padding target (−100), and validation accuracy divides correct word predictions by the number of real words. The recurrent layers still process padded positions, and batch normalization sees them in its training statistics.

## What changed over five epochs?

| Historical validation token accuracy | Epoch 1 | Epoch 5 |
| --- | ---: | ---: |
| Bidirectional LSTM | 65.36% | 85.14% |
| Same encoder with batch normalization | 72.17% | 86.99% |

Normalization led by **6.81 percentage points** after one epoch and **1.85 points** after five. Both configurations continued to learn. These are two recorded training trajectories, so the final difference describes those runs. It gives no estimate of seed-to-seed uncertainty.

![Per-epoch validation token accuracy for the baseline and normalized configurations](assets/validation-comparison.svg)

In a fresh CPU run on the pinned treebank revision, the packaged baseline reached **81.94%** and the normalized model reached **84.47%** at epoch five. This implementation builds its own word vocabulary and pads within each batch. Its measured margin was **2.53 points**.

The [training script](src/train.py) includes the CoNLL-U reader, batch collation, both taggers and the token-level evaluation loop. It prints one validation score after each epoch.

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
