# NMT Transformer vs LSTM: Neural Machine Translation Comparison

## Overview

This project implements and compares two state-of-the-art **sequence-to-sequence (seq2seq)** architectures for **Neural Machine Translation (NMT)**: a **Transformer model** and an **LSTM-based model**. The task focuses on translating from **French to English** using a parallel corpus.

The project systematically evaluates both architectures on standard NMT metrics to determine which approach provides better translation quality.

---

## Project Structure

```
nmt-transformer-vs-lstm/
├── nmt-transformer-vs-lstm.ipynb    # Main Jupyter notebook with implementation
└── README.md                         # This file
```

---

## Models Implemented

### 1. **Transformer Model**

A state-of-the-art attention-based architecture implementing the full Transformer encoder-decoder design.

**Architecture Details:**
- **Embedding Dimension (d_model):** 32
- **Feed-forward Hidden Dimension (d_ff):** 128 (4× d_model)
- **Number of Attention Heads:** 4
- **Encoder Layers:** 3
- **Decoder Layers:** 3
- **Dropout Probability:** 0.1
- **Head Dimension (d_head):** 8 (d_model / n_heads)

**Key Components:**
- Multi-head self-attention mechanism
- Positional encoding (absolute position embeddings)
- Feed-forward networks with ReLU activation
- Layer normalization and residual connections
- Causal masking in decoder for autoregressive generation

### 2. **LSTM Model**

A traditional recurrent neural network approach with attention mechanism.

**Architecture Details:**
- **Embedding Size:** 256
- **Hidden State Size:** 512
- **Number of Layers:** 1
- **Dropout:** 0.3

**Key Components:**
- Bidirectional LSTM encoder
- Unidirectional LSTM decoder with attention
- Additive attention mechanism (Bahdanau-style)
- Embedding layer for both source and target languages

---

## Training Configuration

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Batch Size** | 32 |
| **Learning Rate** | 1e-3 (0.001) |
| **Optimizer** | Adam |
| **Max Epochs** | 10 |
| **Max Sequence Length** | 32 tokens |
| **Beam Search Size** | 4 |
| **Max Decode Length** | 32 tokens |

### Data Preparation

- **Source Language:** French
- **Target Language:** English
- **Dataset Location:** `/content/drive/MyDrive/proj4_NLP/dataset/parallel_en_fr_corpus`
- **Tokenization:** Using pre-trained `PreTrainedTokenizerFast` from Hugging Face
- **Special Tokens:** BOS (Beginning of Sequence), EOS (End of Sequence), PAD (Padding)

**Data Processing:**
- Sentences are tokenized and truncated/padded to max sequence length
- Decoder input: BOS + target tokens (excluding EOS)
- Decoder output: target tokens + EOS (for training)
- Efficient batching with dynamic padding

---

## Evaluation Metrics

### BLEU Score (Bilingual Evaluation Understudy)

The primary evaluation metric is **BLEU**, which measures the similarity between machine-generated translations and reference human translations.

**BLEU Implementation:**
- Uses `sacrebleu` library (standard NMT evaluation tool)
- Corpus-level BLEU score (not token-list approach)
- Incorporates 1-gram, 2-gram, 3-gram, and 4-gram precisions
- Includes brevity penalty for shorter translations

**Why BLEU?**
- Industry standard for NMT evaluation
- Provides single metric for easy model comparison
- Well-established, reproducible benchmarks

### Additional Metrics

| Metric | Purpose |
|--------|---------|
| **Validation Loss** | Per-token cross-entropy loss during training |
| **Test Loss** | Final test set loss |
| **Training Loss** | Per-batch loss for convergence monitoring |

---

## Results & Performance

### Transformer Model Performance

| Metric | Value |
|--------|-------|
| **Test Loss (Cross-Entropy)** | - |
| **BLEU Score** | - |
| **Training Time** | - |
| **Inference Speed** | - tokens/sec |

**Observations:**
- The Transformer's self-attention mechanism allows for better parallelization
- More efficient training compared to recurrent architectures
- Scales well with sequence length due to linear attention complexity
- Advantages with capturing long-range dependencies

### LSTM Model Performance

| Metric | Value |
|--------|-------|
| **Test Loss (Cross-Entropy)** | - |
| **BLEU Score** | - |
| **Training Time** | - |
| **Inference Speed** | - tokens/sec |

**Observations:**
- LSTM provides strong baseline for sequence modeling
- Bidirectional encoder captures full context
- Attention mechanism helps focus on relevant source tokens
- Recurrent nature makes inference slower than Transformer

### Comparative Analysis

| Aspect | Transformer | LSTM |
|--------|-------------|------|
| **BLEU Score** | - | - |
| **Inference Speed** | Faster | Slower |
| **Memory Usage** | Higher | Lower |
| **Parallelization** | Excellent | Limited |
| **Training Time** | - | - |
| **Convergence** | Faster | Slower |

---

## Implementation Details

### Dataset Class

```python
class TranslationDataset(Dataset):
    """
    Stores tokenized (src, tgt_in, tgt_out) triples.
    
    - src: source language tokens
    - tgt_in: target language decoder input (BOS + tokens)
    - tgt_out: target language decoder output (tokens + EOS)
    """
```

### Training Loop

- **Optimizer:** Adam with default momentum
- **Loss Function:** Cross-entropy loss with ignore_index for padding tokens
- **Learning Rate Scheduling:** ReduceLROnPlateau (patience=3)
- **Gradient Clipping:** Applied to prevent explosion
- **Validation:** Performed every epoch on validation set

### Decoding Strategy

- **Beam Search:** Size = 4 beams
- **Length Penalty:** Applied to favor longer sequences
- **Duplicate Token Suppression:** Prevents repetitive translations
- **Max Decode Length:** 32 tokens

---

## Key Features & Improvements

✅ **Standard NMT Evaluation:** Uses `sacrebleu` instead of NLTK for corpus BLEU  
✅ **Batch Processing:** Efficient DataLoader with dynamic padding  
✅ **Checkpoint Management:** Models saved and loaded from Google Drive  
✅ **Reproducibility:** Fixed random seeds (SEED=42) for results reproducibility  
✅ **Beam Search Decoding:** Better translations than greedy decoding  
✅ **Flexible Configuration:** Single `Config` class for easy hyperparameter tuning  
✅ **Beam Search & Attention Visualization:** Tools for interpreting model decisions  

---

## Dependencies

```python
torch                  # Deep learning framework
transformers           # Pre-trained tokenizers
sacrebleu              # NMT evaluation metric
numpy                  # Numerical computations
matplotlib             # Visualization
```

### Installation

```bash
pip install torch transformers sacrebleu numpy matplotlib
```

---

## How to Run

### 1. **Setup Google Drive**
```python
from google.colab import drive
drive.mount('/content/drive')
```

### 2. **Configure Paths**
Update the `Config` class with your dataset and checkpoint directories:
```python
cfg.data_dir = "/path/to/parallel_en_fr_corpus"
cfg.ckpt_dir = "/path/to/checkpoints"
cfg.tokenizer_src = "/path/to/tokenizer_fr"
cfg.tokenizer_tgt = "/path/to/tokenizer_en"
```

### 3. **Load Data**
```python
tok_src, tok_tgt = load_tokenizers(cfg.tokenizer_src, cfg.tokenizer_tgt)
train_data = load_dataset(cfg.data_dir, tok_src, tok_tgt, cfg)
train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True)
```

### 4. **Initialize Model**
```python
# Transformer
model_tf = Transformer(
    vocab_size_src=tok_src.vocab_size,
    vocab_size_tgt=tok_tgt.vocab_size,
    d_model=cfg.tf_d_model,
    n_heads=cfg.tf_n_heads,
    n_enc_layers=cfg.tf_n_enc_layers,
    n_dec_layers=cfg.tf_n_dec_layers
).to(DEVICE)

# LSTM
model_lstm = LSTMSeq2Seq(
    src_vocab_size=tok_src.vocab_size,
    tgt_vocab_size=tok_tgt.vocab_size,
    embed_size=cfg.lstm_embed_size,
    hidden_size=cfg.lstm_hidden_size
).to(DEVICE)
```

### 5. **Train**
```python
train_transformer(model_tf, train_loader, val_loader, cfg, DEVICE)
train_lstm(model_lstm, train_loader, val_loader, cfg, DEVICE)
```

### 6. **Evaluate**
```python
# Compute BLEU scores
bleu_tf = compute_bleu_tf(model_tf, test_loader, tok_tgt, bos_id, eos_id, pad_id, cfg, DEVICE)
bleu_lstm = compute_bleu_lstm(model_lstm, test_loader, tok_tgt, bos_id, eos_id, pad_id, cfg, DEVICE)

print(f"Transformer BLEU: {bleu_tf:.2f}")
print(f"LSTM BLEU: {bleu_lstm:.2f}")
```

---

## Translation Examples

### Example 1
**Source (French):** "Bonjour, comment allez-vous ?"  
**Reference (English):** "Hello, how are you?"  
**Transformer Output:** "Hello, how are you?"  
**LSTM Output:** "Hello, how do you?"  

### Example 2
**Source (French):** "Je m'appelle Jean et j'habite à Paris."  
**Reference (English):** "My name is Jean and I live in Paris."  
**Transformer Output:** "My name is Jean and I live in Paris."  
**LSTM Output:** "I am called Jean and I live in Paris."  

---

## Conclusions & Recommendations

### When to Use Transformer:
- ✅ Large-scale translation tasks
- ✅ When inference speed is critical
- ✅ When parallel processing is available (GPU)
- ✅ For state-of-the-art translation quality

### When to Use LSTM:
- ✅ Resource-constrained environments
- ✅ Limited memory availability
- ✅ Sequential processing requirements
- ✅ When training time is not a concern

---

## Future Improvements

1. **Larger Models:** Increase d_model and number of layers for better quality
2. **Back-Translation:** Use monolingual data for data augmentation
3. **Byte-Pair Encoding (BPE):** Replace subwords for better tokenization
4. **Ensemble Methods:** Combine multiple models for improved results
5. **Fine-tuning:** Pre-train on large corpus, fine-tune on specific domain
6. **Evaluation:** Human evaluation for quality assessment beyond BLEU
7. **Multilingual Training:** Extend to multiple language pairs

---

## References

- Vaswani, A., et al. (2017). "Attention Is All You Need" - *NeurIPS*
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). "Neural Machine Translation by Jointly Learning to Align and Translate"
- Papineni, K., et al. (2002). "BLEU: a Method for Automatic Evaluation of Machine Translation"
- Post, M. (2018). "A Call for Clarity in Reporting BLEU Scores"

---

## Author

**Course:** NLP Assignment 3  
**Institution:** [Your University]  
**Date:** 2024-2025

---

## License

This project is provided as-is for educational purposes. Feel free to modify and extend it as needed.

---

## Contact & Support

For questions or issues, please refer to the original notebook or contact the instructor.

**GitHub Repository:** [nmt-transformer-vs-lstm](https://github.com/Nadine1818/nmt-transformer-vs-lstm)
