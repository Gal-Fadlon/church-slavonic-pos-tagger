"""Train a word-level bidirectional part-of-speech tagger on PROIEL."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def sentences(path):
    result, words, tags = [], [], []
    for line in path.read_text().splitlines() + ['']:
        if not line.strip():
            if words:
                result.append((words, tags))
                words, tags = [], []
            continue
        fields = line.split('\t')
        if fields[0].isdigit():
            words.append(fields[1])
            tags.append(fields[3])
    return result


def batch(rows):
    words, tags = zip(*rows)
    return pad_sequence(words, batch_first=True), pad_sequence(tags, batch_first=True, padding_value=-100)


class Tagger(nn.Module):
    def __init__(self, num_words, num_tags, normalize):
        super().__init__()
        self.embedding = nn.Embedding(num_words, 100, padding_idx=0)
        self.encoder = nn.LSTM(100, 64, num_layers=2, batch_first=True, bidirectional=True)
        self.norm = nn.BatchNorm1d(128) if normalize else nn.Identity()
        self.classifier = nn.Linear(128, num_tags)

    def forward(self, words):
        states, _ = self.encoder(self.embedding(words))
        return self.classifier(self.norm(states.transpose(1, 2)).transpose(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    training = sentences(args.data / 'cu_proiel-ud-train.conllu')
    validation = sentences(args.data / 'cu_proiel-ud-dev.conllu')
    vocabulary = {w: i + 2 for i, w in enumerate(sorted({w for words, _ in training for w in words}))}
    labels = {t: i for i, t in enumerate(sorted({t for _, tags in training for t in tags}))}

    def loader(split):
        rows = [(torch.tensor([vocabulary.get(w, 1) for w in words]),
                 torch.tensor([labels[t] for t in tags])) for words, tags in split]
        return DataLoader(rows, batch_size=24, collate_fn=batch)

    train, dev = loader(training), loader(validation)
    model = Tagger(len(vocabulary) + 2, len(labels), args.normalize)
    optimizer = torch.optim.Adam(model.parameters())
    for epoch in range(args.epochs):
        model.train()
        for words, tags in train:
            optimizer.zero_grad()
            logits = model(words)
            nn.functional.cross_entropy(logits.transpose(1, 2), tags).backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for words, tags in dev:
                correct += (model(words).argmax(-1) == tags).sum().item()
                total += (tags != -100).sum().item()
        print(f'Epoch {epoch + 1}: validation token accuracy {correct / total:.2%}', flush=True)


if __name__ == '__main__':
    main()
