# MINI_LLM-
# MiniLLM: Decoder-Only Transformer From Scratch in PyTorch

An autoregressive GPT-style language model (`~30M` parameters) implemented from scratch in PyTorch without high-level transformer libraries. Designed to explore causal self-attention, residual transformer blocks, subword tokenization, and training/validation convergence dynamics.

## Model Architecture (`GPTConfig`)

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Vocabulary Size (`vocab_size`)** | `50,257` | GPT-2 BPE subword tokenizer vocabulary |
| **Context Window (`block_size`)** | `128` | Maximum sequence length in tokens |
| **Transformer Layers (`n_layer`)** | `6` | Stacked decoder blocks with pre-layer normalization |
| **Attention Heads (`n_head`)** | `6` | Multi-head causal self-attention (`64` dims per head) |
| **Embedding Dimension (`n_embd`)** | `384` | Token and learned positional embedding width |
| **Dropout (`dropout`)** | `0.1` | Regularization across attention and residual connections |
| **Parameter Count** | `~30M` | Total trainable parameters (with weight-tied output head) |

## Training & Convergence

The model was trained for `~3,800` optimization steps using cross-entropy loss. Both training and validation loss decreased smoothly from `~8.5` to `~2.08` (perplexity `~8.0`) with tight generalization alignment and minimal overfitting gap.

![Training and Validation Loss Curve](assets/loss_curve.png)

## Key Components Implemented

* **Multi-Head Causal Self-Attention:** Masked scaled dot-product attention enforcing autoregressive token causality.
* **Transformer Decoder Blocks:** Pre-LayerNorm architecture with residual connections and position-wise feed-forward networks (MLP).
* **Custom Batching & Optimization:** Context-window data loader, AdamW optimization, and periodic validation loss evaluation.
* **Autoregressive Text Generation:** Token-by-token sampling supporting temperature scaling and top-k decoding.

## Quickstart

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/atharva24darbhe-boop/MiniLLM-From-Scratch.git](https://github.com/atharva24darbhe-boop/MiniLLM-From-Scratch.git)
   cd MiniLLM-From-Scratch
   pip install -r requirements.txt
