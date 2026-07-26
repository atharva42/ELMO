# Contextual Word Embeddings with ELMo

PyTorch implementation of an **ELMo-inspired contextual embedding pipeline**, developed as part of an **Natural Language Processing course during my M.Tech in Computer Science**. The project implements bidirectional language model pretraining and transfers the learned contextual embeddings to a downstream text classification task using trainable layer weighting.

---

## Overview

This project explores contextual word representations by implementing the key ideas behind **ELMo (Embeddings from Language Models)**.

Unlike static embedding techniques such as Word2Vec, contextual embeddings generate different vector representations for the same word depending on its surrounding context. The project consists of two stages:

* **Language Model Pretraining** using independent forward and backward LSTM language models.
* **Downstream Text Classification** using contextual embeddings generated from the pretrained models.

---

## Features

* Contextual word embeddings
* Bidirectional language modelling
* Forward and backward language models
* Custom vocabulary generation
* Custom PyTorch Dataset and DataLoader
* Two-layer LSTM encoder
* Transfer learning for downstream classification
* Trainable layer-weighting (λ₁, λ₂, λ₃)
* GPU training support
* Accuracy and Micro-F1 evaluation

---

## Tech Stack

| Category      | Technologies                  |
| ------------- | ----------------------------- |
| Language      | Python                        |
| Deep Learning | PyTorch                       |
| NLP           | ELMo-inspired Language Models |
| Optimizer     | Adam                          |
| Evaluation    | Accuracy, Micro-F1            |

---

## System Architecture

```text
                     Raw Text
                         │
              Text Preprocessing
                         │
          Vocabulary Construction
                         │
         ┌───────────────┴───────────────┐
         │                               │
         ▼                               ▼
 Forward Language Model          Backward Language Model
     (2-layer LSTM)                 (2-layer LSTM)
         │                               │
         └───────────────┬───────────────┘
                         ▼
        Contextual Representations
    (Embedding + LSTM Layer 1 + Layer 2)
                         │
             Trainable Layer Weights
                λ₁ · x₀ + λ₂ · x₁ + λ₃ · x₂
                         │
                 Downstream LSTM
                         │
                 Linear Classifier
                         │
                  Class Prediction
```

---

## Stage 1: Language Model Pretraining

The first stage trains two independent language models.

### Forward Language Model

Learns to predict the next word in a sequence.

### Backward Language Model

Learns to predict the previous word by processing sequences in reverse order.

Each model consists of:

* Trainable embedding layer (300 dimensions)
* Two stacked LSTM layers
* Vocabulary prediction layer
* Cross-Entropy language modelling objective

The pretrained models are saved and reused during downstream training.

---

## Text Processing Pipeline

The preprocessing pipeline performs:

* Lowercasing
* Removal of punctuation
* Removal of numeric tokens
* Whitespace normalization
* Vocabulary construction
* Random replacement of a token with `unk` for robustness during language model training

---

## Downstream Classification

The downstream model loads both pretrained language models and extracts contextual representations from:

* Embedding layer
* First LSTM layer
* Second LSTM layer

Forward and backward representations are concatenated to obtain bidirectional contextual embeddings.

Instead of selecting a fixed representation, the model learns three trainable scalar parameters:

```
Representation = λ₁x₀ + λ₂x₁ + λ₃x₂
```

where each λ is optimized during training to learn the most informative combination of embedding and hidden representations.

The resulting contextual representation is passed through:

* LSTM encoder
* Linear classification layer

---

## Training Configuration

### Language Model

| Parameter      | Value         |
| -------------- | ------------- |
| Embedding Size | 300           |
| LSTM Layers    | 2             |
| Optimizer      | Adam          |
| Learning Rate  | 0.001         |
| Batch Size     | 50            |
| Epochs         | 10            |
| Loss           | Cross Entropy |

### Downstream Classifier

| Parameter     | Value              |
| ------------- | ------------------ |
| Optimizer     | Adam               |
| Learning Rate | 0.0001             |
| Batch Size    | 50                 |
| Epochs        | 4                  |
| Loss          | Cross Entropy      |
| Metrics       | Accuracy, Micro-F1 |

---

## Repository Structure

```text
.
├── ELMO.py
├── classifier.py
├── forward_model.pt
├── backward_model.pt
├── word2idx.pt
├── idx2word.pt
└── README.md
```

---

## Key Engineering Highlights

* Built a complete bidirectional language modelling pipeline in PyTorch.
* Implemented custom preprocessing, vocabulary construction and dataset generation.
* Trained separate forward and backward language models for contextual embedding learning.
* Reused pretrained language models through transfer learning.
* Learned an optimal weighted combination of contextual representations using trainable scalar parameters.
* Evaluated the downstream classifier using Accuracy and Micro-F1.

---

## Contextual vs Static Embeddings

| Word2Vec                         | Contextual ELMo-style Embeddings              |
| -------------------------------- | --------------------------------------------- |
| Static representation            | Context-dependent representation              |
| Same vector for every occurrence | Representation varies with sentence context   |
| Lightweight                      | Richer semantic information                   |
| Limited contextual understanding | Better captures polysemy and sentence meaning |

---

## Future Improvements

* Replace LSTMs with Transformer encoders
* Compare against BERT and RoBERTa
* Hyperparameter optimisation
* Attention-based classifier
* Mixed precision training
* Larger corpus pretraining

---

## License

This repository is intended for educational and research purposes.
