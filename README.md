# Lab 5: Character-Level Text Generation with a Recurrent Neural Network

**Course:** PHYS 427 — Neural Network Methods for Signals in Engineering and Physical Sciences  
**Institution:** University of Washington

---

## Overview

This lab introduces recurrent neural networks (RNNs) through a character-level language model trained on Arthur Conan Doyle's Sherlock Holmes stories. The model learns the statistical patterns of English text at the character level — which characters tend to follow which — and generates new prose in the style of the training data.

The training corpus is a 10,000-character slice of `sherlock.txt`. Each unique character is mapped to an integer index, embedded into a dense vector representation, and processed by a multi-layer vanilla RNN. After training, the model samples character-by-character from its output distribution to generate novel sequences.

---

## What Was Built

**Character-level RNN** — `CharRNN(torch.nn.Module)` with:
- `nn.Embedding(vocab_size, 100)` — maps character indices to 100-dimensional dense vectors
- `nn.RNN(input_size=100, hidden_size=512, num_layers=4, nonlinearity='relu')` — 4-layer vanilla RNN with 512 hidden units per layer
- Linear output layer projecting hidden state back to `vocab_size` logits

**Character tokenization** — building `character_to_num` and `num_to_character` dictionaries from the unique characters in the corpus, enabling bidirectional mapping between text and integer sequences.

**Text generation** — after training, the model generates new text by sampling from the output probability distribution using `torch.distributions.Categorical`, autoregressively feeding each generated character back as the next input.

---

## Concepts

- Sequence modeling with RNNs: hidden state as compressed memory of past inputs
- Character-level tokenization vs. word-level
- Embedding layers: turning discrete tokens into continuous vector representations
- Autoregressive text generation and temperature sampling
- Vanishing gradient problem in vanilla RNNs (motivates GRUs/LSTMs in Lab 6)
- Adam optimizer and CrossEntropy loss for sequence classification

---

## Repository Structure

```
Lab 5/
└── src/
    ├── Lab_5_ShivamHingorani.ipynb     ← full lab implementation
    ├── lab5_exercise.png               ← exercise prompt image
    └── sherlock.txt                    ← Arthur Conan Doyle text corpus
```
