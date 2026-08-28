# ST5230 Text Analytics Coursework

This repository explores statistical and neural language modelling on the IMDb dataset. It compares an n-gram baseline with RNN, LSTM, and Transformer models, then studies fixed embeddings and transfers a frozen Transformer representation to sentiment classification.

## What is included

| File | Purpose |
| --- | --- |
| `part1_data_prep.py` | IMDb loading, tokenisation, vocabulary construction, and data loaders |
| `part1_model_train.ipynb` | N-gram, RNN, LSTM, and Transformer language-model comparison |
| `part2_fixed_embeddings.ipynb` | Models trained with frozen, self-trained Word2Vec embeddings |
| `part2_pretrained_embeddings.ipynb` | Models trained with frozen pretrained embeddings |
| `part3_downstream_task.ipynb` | Frozen Transformer features for IMDb sentiment classification |
| `generated_text_samples.txt` | Qualitative samples from the Part 1 language models |

## Results snapshot

- The Part 1 Transformer achieved the lowest test perplexity: **113.21**.
- With frozen self-trained embeddings, the LSTM achieved the lowest test perplexity: **122.93**.
- With frozen pretrained embeddings, the Transformer achieved the lowest test perplexity: **133.33**.
- The downstream frozen-Transformer classifier achieved **72.60%** test accuracy and macro F1.

These figures are the recorded outputs from the included notebooks and may vary with hardware, random seeds, and dependency versions.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the notebooks in numerical order. The pretrained-embedding notebook downloads external model weights, and the training notebooks run substantially faster with CUDA.

## Data and generated files

The code downloads IMDb through Hugging Face Datasets. Downloaded datasets, model checkpoints, and notebook checkpoints are excluded from version control. Do not commit course-provided data or generated model artifacts.

## Academic integrity

This repository documents completed coursework. If you are currently taking ST5230 or a related course, follow your institution's academic-integrity requirements and do not submit this work as your own.
