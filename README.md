# Contextual part-of-speech tagging for Old Church Slavonic

## The problem

Given an annotated sentence with the labels removed, recover one Universal Part-of-Speech tag per word. This is a sequence-labeling problem. The preposition **НА** and the words around it must each receive their own grammatical category, so compressing the entire sentence into one prediction would discard the alignment the task requires.

The experiment trains on the Old Church Slavonic PROIEL treebank and asks whether normalizing recurrent features helps on held-out sentences. It uses whole-word forms, including their original spelling and case.

A dictionary is a sensible starting point for this problem. Many forms recur, and assigning each familiar form its most frequent training tag needs no recurrent network at all. Two situations make the task harder. A familiar spelling can have several grammatical uses, and a held-out word form may never have appeared during training. For a word-level model, the second situation is especially demanding because different unseen spellings all receive the same unknown-word ID.

The pinned training split contains **18,327 sentences, 159,710 word tokens, 38,547 distinct forms and 14 observed UPOS labels** after the reader's integer-ID filter. The development split contains **2,205 sentences and 18,984 tokens**. Of these, 3,413 are occurrences of forms absent from the training vocabulary. Token-weighted accuracy gives frequent forms more influence on the overall score, so it is useful to inspect familiar and unseen forms separately.

## Bidirectional tagger architecture

![Three adjacent treebank forms aligned with forward and backward recurrent states and their reference UPOS tags](assets/architecture.svg)

## From a CoNLL-U sentence to token scores

1. Read the word form and UPOS columns from integer-ID rows. Build the word vocabulary from training sentences. Reserve separate IDs for padding and for a word first seen at validation time.
2. Map each word to a 100-dimensional embedding. Two stacked bidirectional LSTM layers read the sentence in both directions. At each position, concatenate the two 64-dimensional states to obtain 128 contextual features.
3. Apply a shared linear classifier at **every** position. In the comparison model, batch normalization acts on the 128 feature channels just before that projection. The training target remains the reference tag of the word at the same position.
4. Pad sentences to the longest sequence in each batch. The loss ignores the padding target (−100), and validation accuracy divides correct word predictions by the number of real words. The recurrent layers still process padded positions, and batch normalization sees them in its training statistics.

### A batch viewed at three scales

At the input boundary, each row is a sentence and each column a position. The first three forms in the diagram come from one development sentence. Their tags stay aligned with those positions throughout processing. The embedding lookup turns the integer matrix into a batch × time × 100 tensor. A forward recurrent state carries information from the prefix, while a backward state carries information from the suffix. Their concatenation at a given word becomes that word's input to the classifier.

The optional normalization step requires a change of layout. The implementation transposes the recurrent tensor from batch × time × 128 to batch × 128 × time, applies one-dimensional batch normalization and transposes back. The linear layer then maps each 128-dimensional position to fourteen logits. The winning logit supplies a UPOS label independently at each position. Dependencies between words enter through the recurrent features. There is no separate search over complete tag sequences.

Training uses batches of 24 sentences and Adam. A short sentence can share a batch with a long sentence, so its trailing positions contain padding. Assigning those targets the ignore index removes their contribution to cross entropy. A second mask counts only real words when aggregating evaluation results. If accuracy were averaged over sentences instead, a three-word sentence and a thirty-word sentence would contribute equally and answer a different evaluation question.

## What changed over five epochs?

| Historical validation token accuracy | Epoch 1 | Epoch 5 |
| --- | ---: | ---: |
| Bidirectional LSTM | 65.36% | 85.14% |
| Same encoder with batch normalization | 72.17% | 86.99% |

Normalization led by **6.81 percentage points** after one epoch and **1.85 points** after five. Both configurations continued to learn. These are two recorded training trajectories, so the final difference describes those runs. It gives no estimate of seed-to-seed uncertainty.

![Per-epoch validation token accuracy for the baseline and normalized configurations](assets/validation-comparison.svg)

In a fresh CPU run on the pinned treebank revision, the packaged baseline reached **81.94%** and the normalized model reached **84.47%** at epoch five. This implementation builds its own word vocabulary and pads within each batch. Its measured margin was **2.53 points**.

The [training script](src/train.py) includes the CoNLL-U reader, batch collation, both taggers and the token-level evaluation loop. It prints one validation score after each epoch.

### Who benefited from normalization?

![Development accuracy for familiar and unseen forms after five epochs](assets/vocabulary-coverage.svg)

A fresh evaluation split the same development predictions according to whether each exact spelling occurred in training. The baseline got **14,426 of 15,571** familiar-form tokens right (92.65%) and **1,130 of 3,413** unseen-form tokens right (33.11%). With normalization the counts were **14,350** (92.16%) and **1,685** (49.37%). The net gain of 479 correct tokens consisted of 555 additional correct predictions on unseen forms and 76 fewer on familiar ones. That breakdown locates the observed overall improvement much more precisely than the final accuracy alone.

As a reference, a lookup table assigning each known form its most frequent training tag and falling back to the most frequent training tag, VERB, got **16,274 of 18,984** development tokens right (85.72%). It exceeds both packaged recurrent runs on the aggregate metric. Thus the measured benefit of normalization is relative to the same recurrent architecture. The lexical reference demonstrates how much can already be recovered from the repeated forms in this particular split. The parameters for all three comparisons were derived from the training data.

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
