import re
from collections import Counter

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset


PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def build_vocab(tokenized_train, min_freq=2, max_vocab=20000):
    cnt = Counter(w for s in tokenized_train for w in s)
    words = [w for w, c in cnt.most_common() if c >= min_freq][: max_vocab - 4]
    vocab = {PAD: 0, UNK: 1, BOS: 2, EOS: 3}
    vocab.update({w: i + 4 for i, w in enumerate(words)})
    return vocab


def encode(tokens, vocab):
    return [vocab[BOS]] + [vocab.get(w, vocab[UNK]) for w in tokens] + [vocab[EOS]]


def make_xy(encoded_sentences, seq_len=64):
    xs, ys = [], []
    for s in encoded_sentences:
        for i in range(0, len(s) - 1, seq_len):
            chunk = s[i : i + seq_len + 1]
            if len(chunk) < 2:
                continue
            x, y = chunk[:-1], chunk[1:]
            if len(x) < seq_len:
                pad = [0] * (seq_len - len(x))
                x, y = x + pad, y + pad
            xs.append(x)
            ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def prepare_part1_data(
    seed=42,
    max_train_samples=25000,
    val_ratio=0.1,
    min_freq=2,
    max_vocab=20000,
    seq_len=64,
    batch_size=64,
):
    ds = load_dataset("imdb")
    split = ds["train"].train_test_split(test_size=val_ratio, seed=seed)
    train_ds, val_ds, test_ds = split["train"], split["test"], ds["test"]

    train_tok = [tokenize(t) for t in train_ds["text"]]
    val_tok = [tokenize(t) for t in val_ds["text"]]
    test_tok = [tokenize(t) for t in test_ds["text"]]

    vocab = build_vocab(train_tok, min_freq=min_freq, max_vocab=max_vocab)
    train_ids = [encode(s, vocab) for s in train_tok]
    val_ids = [encode(s, vocab) for s in val_tok]
    test_ids = [encode(s, vocab) for s in test_tok]

    id2tok = {i: w for w, i in vocab.items()}
    ngram_data = {
        "train": [[id2tok[i] for i in s] for s in train_ids],
        "val": [[id2tok[i] for i in s] for s in val_ids],
        "test": [[id2tok[i] for i in s] for s in test_ids],
    }

    x_tr, y_tr = make_xy(train_ids, seq_len=seq_len)
    x_va, y_va = make_xy(val_ids, seq_len=seq_len)
    x_te, y_te = make_xy(test_ids, seq_len=seq_len)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size, shuffle=False)

    return {
        "train_text": train_ds,
        "val_text": val_ds,
        "test_text": test_ds,
        "vocab": vocab,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "ngram_data": ngram_data,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "consistency_info": {
            "seed": seed,
            "full_train_split_used": True,
            "val_ratio": val_ratio,
            "seq_len": seq_len,
            "same_source_for_all_models": True,
        },
    }


if __name__ == "__main__":
    data = prepare_part1_data()
    print(f"train/val/test text size: {len(data['train_text'])}/{len(data['val_text'])}/{len(data['test_text'])}")
    print(f"vocab size: {len(data['vocab'])}")
    x, y = next(iter(data["train_loader"]))
    print(f"train batch x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    print(data["consistency_info"])


# Processing Steps (for report)
# 1) Load IMDB, split the full official train set into train + validation, keep original test unchanged.
# 2) Tokenize all texts with one rule (lowercase + simple regex tokenizer).
# 3) Build one vocabulary from train tokens only; map OOV tokens to <unk>; add <bos>/<eos>.
# 4) Encode all splits with the same vocabulary; n-gram data is decoded from these encoded ids (same source).
# 5) Build neural LM next-token chunks (seq_len) from the same encoded ids and return DataLoaders.
