import torch
import torch.nn as nn
import torch.optim as optim
import nltk

from nltk.tokenize import word_tokenize
from collections import Counter
from torch.utils.data import Dataset, DataLoader

from model import LSTMModel

nltk.download("punkt")


DOCUMENT = open("data.txt", "r", encoding="utf-8").read()


class CustomDataset(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def text_to_indices(tokens, vocab):

    return [
        vocab.get(token, vocab["<unk>"])
        for token in tokens
    ]


tokens = word_tokenize(DOCUMENT.lower())

vocab = {
    "<pad>": 0,
    "<unk>": 1
}

for token in Counter(tokens).keys():
    if token not in vocab:
        vocab[token] = len(vocab)

sentences = DOCUMENT.split("\n")

numerical_sentences = []

for sentence in sentences:

    if sentence.strip() == "":
        continue

    tokenized = word_tokenize(sentence.lower())

    numerical_sentences.append(
        text_to_indices(tokenized, vocab)
    )

training_sequences = []

for sentence in numerical_sentences:

    for i in range(1, len(sentence)):

        training_sequences.append(
            sentence[: i + 1]
        )

max_len = max(
    len(seq)
    for seq in training_sequences
)

padded_sequences = []

for seq in training_sequences:

    padded = (
        [0] * (max_len - len(seq))
        + seq
    )

    padded_sequences.append(padded)

padded_sequences = torch.tensor(
    padded_sequences,
    dtype=torch.long
)

X = padded_sequences[:, :-1]
y = padded_sequences[:, -1]

dataset = CustomDataset(X, y)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = LSTMModel(
    vocab_size=len(vocab)
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 50

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for batch_x, batch_y in loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        outputs = model(batch_x)

        loss = criterion(
            outputs,
            batch_y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {total_loss:.4f}"
    )

torch.save(
    {
        "model_state_dict":
        model.state_dict(),

        "vocab":
        vocab,

        "max_len":
        max_len
    },
    "saved_model.pth"
)

print("Model Saved!")