# NMT: Transformer vs. LSTM (French → English)

Two sequence-to-sequence translation models, written from scratch in PyTorch and compared on a French → English parallel corpus:

- a small **encoder–decoder Transformer** (multi-head attention implemented by hand), and
- a **Bi-LSTM encoder / LSTM decoder with Bahdanau (additive) attention** (hand-written LSTM cell, BiLSTM and embedding).

Everything lives in one notebook: [nmt-transformer-vs-lstm.ipynb](nmt-transformer-vs-lstm.ipynb). It was developed and run on Google Colab with data and checkpoints on Google Drive.

## Results

Test-set corpus BLEU (sacreBLEU, beam size 4) and per-token cross-entropy on the validation set, using the best-validation checkpoint of each model:

| | Transformer | LSTM |
|---|---|---|
| **Test BLEU** | 23.02 | **56.82** |
| Best val loss (per-token CE) | 2.292 (epoch 10) | **1.156** (epoch 4) |
| Val perplexity | 9.9 | **3.2** |
| Train loss at epoch 10 | 2.129 | 0.057 |
| Time per epoch | ~15 s | ~420 s |
| Epochs run | 10 | 10 (best checkpoint = epoch 4) |

![Loss and BLEU comparison](figures/comparison_loss_bleu.png)

![Training curves](figures/training_curves.png)

### What the numbers say

- **The LSTM wins by a wide margin (+33.8 BLEU)** in this setup. This is the opposite of what is usually reported for large-scale NMT, and it should not be read as "LSTMs beat Transformers". The two models are very different in size: the Transformer uses `d_model = 32` (3+3 layers, 4 heads), whereas the LSTM uses 256-d embeddings and a 512-d hidden state.
- **The Transformer is under-fitted, not over-fitted.** Train and validation loss are still falling together at epoch 10 (2.13 / 2.29). It is probably capacity- and schedule-limited (tiny model, 10 epochs, constant LR with no warmup).
- **The LSTM over-fits after epoch 4.** Validation loss bottoms out at 1.156 and then creeps up to 1.20 while train loss goes to 0.06. The reported LSTM numbers use the epoch-4 checkpoint.
- **Training time is not an architecture comparison.** The LSTM trained ~28× slower per epoch, but the notebook output shows `Device: cpu`, and the LSTM encoder is a Python loop over time steps and the decoder runs one step at a time. A GPU run and cuDNN LSTM layers would change this a lot. Inference speed was **not measured**.
- Single run, single seed (`SEED = 42`), no confidence intervals, and a test set of only 486 sentences. Differences of a few BLEU points should not be trusted; a 34-point gap is large enough to be a real effect of this configuration.

### BLEU caveat

BLEU is computed with `sacrebleu.corpus_bleu` on text decoded from the tokenizer (lowercase, punctuation tokens separated, apostrophes dropped, e.g. `i m not .`). It is internally consistent for comparing these two models, but it is **not comparable with published sacreBLEU scores** on detokenized text. The sentences are also short (max 32 tokens), which favours both models.

### Example translations

First 10 test sentences, beam search size 4. Note: in the saved notebook, the demo cell loaded a Transformer checkpoint from **epoch 1** (`val_loss = 3.5950`), not the final epoch-10 model (`val_loss = 2.2923`) that produced the 23.02 BLEU. The Transformer column below is therefore from a weaker checkpoint and should be regenerated after a fresh run; the LSTM column uses the epoch-4 best checkpoint.

| # | French | Reference | Transformer (epoch-1 ckpt) | LSTM |
|---|---|---|---|---|
| 1 | on peut me faire confiance . | i m trustworthy . | i m you . | we re being being paid . |
| 2 | je ne suis pas malheureux . | i m not miserable . | i m not . | i m not unhappy . |
| 3 | je vais prendre ma voiture . | i m going to take my car . | i m glad . | i m going to take my car . |
| 4 | il adore les chats . | he s a cat lover . | he s . . | he is fond of cats . |
| 5 | j en suis contente . | i m happy with that . | i m . . | i m happy with it . |
| 6 | ils sont en dessous . | they re downstairs . | they re all . | they re downstairs . |
| 7 | je ne suis pas ton ennemi . | i am not your enemy . | i m not . | i m not your enemy . |
| 8 | il n est pas idiot . | he is not stupid . | he s not . | he s not stupid . |
| 9 | elles ont la frousse . | they re jittery . | they re all . | they re jittery . |
| 10 | je ne suis pas celle que tu penses . | i m not who you think i am . | i m not you . | i m not who you think . |

The Transformer tends to produce short, generic outputs that start correctly and then stop. The LSTM gets most sentences right or close to right, with occasional hallucinations (#1).

### Attention visualisations

The notebook plots attention for `je ne suis pas fatigué .`:

- Transformer cross-attention, one figure per decoder layer with one panel per head: [layer 0](figures/attention_transformer_layer0.png), [layer 1](figures/attention_transformer_layer1.png), [layer 2](figures/attention_transformer_layer2.png)
- LSTM additive attention over all decoder steps: [figures/attention_lstm.png](figures/attention_lstm.png)

![LSTM attention](figures/attention_lstm.png)

## Models

### Transformer

Encoder–decoder, post-LayerNorm, written without `nn.MultiheadAttention` or `F.scaled_dot_product_attention`.

| Setting | Value |
|---|---|
| `d_model` | 32 |
| Heads / `d_head` | 4 / 8 |
| `d_ff` | 128 |
| Encoder / decoder layers | 3 / 3 |
| Dropout | 0.1, applied **only inside the feed-forward blocks** (none on embeddings or attention weights) |
| Positions | **learned** positional embeddings (`nn.Embedding`), max length 32 |
| Weight tying | decoder input embedding tied to the output projection |
| Masks | padding masks (source and target) + causal mask in decoder self-attention |

### LSTM

| Setting | Value |
|---|---|
| Embedding size | 256 (hand-written `ManualEmbedding`, PAD row zeroed) |
| Hidden size | 512 |
| Layers | 1 |
| Encoder | bidirectional LSTM built from `ManualLSTMCell` (explicit i/f/g/o gates) |
| Decoder | unidirectional `nn.LSTM`, input = previous-token embedding + attention context |
| Attention | additive (Bahdanau): `v·tanh(W·s + U·h)`, padded positions masked |
| Initial decoder state | `tanh(Linear([h_fwd ; h_bwd]))` of the encoder final states |
| Output layer | `Linear([decoder out ; context ; embedding]) → vocab` |
| Dropout | 0.3 on embeddings (no inter-layer dropout since there is one layer) |

## Training and decoding

| Parameter | Value |
|---|---|
| Batch size | 32 |
| Optimizer | Adam, lr 1e-3 |
| LR schedule | `ReduceLROnPlateau` (factor 0.5, patience 2) on val loss |
| Gradient clipping | max-norm 1.0 (both models) |
| Epochs | 10 |
| Max sequence length | 32 tokens (source and target, truncated) |
| Loss | cross-entropy, PAD ignored, averaged per token |
| Checkpointing | best validation loss |
| Decoding | beam search, beam 4, max 32 tokens, **length-normalised** scores (score / length) |
| Seed | 42 |

Decoder input is `BOS + target`, decoder output is `target + EOS` (teacher forcing).

## Data

- **Source:** a French–English parallel corpus (`parallel_en_fr_corpus`) distributed as part of the course resources for the assignment (Alexandria University, Faculty of Engineering, NLP, Spring 2026). It was provided, not collected or built for this project, and the assignment does not name the original corpus. Dataset and tokenizers download: [course resources folder (Google Drive)](https://drive.google.com/drive/folders/1F6JLDU6EBGWgxps4sP7b4JJIS6OosVTW?usp=sharing).
- **Format:** a Hugging Face dataset saved with `save_to_disk`, loaded with `datasets.load_from_disk`. It has `train`, `validation` and `test` splits and the columns `text_fr` and `text_en`.
- **Split sizes (sentence pairs):** train 8,701 · validation 485 · test 486 (printed by `build_dataloaders` when the data loads). This is a small corpus, which helps explain the Transformer's weak results and the LSTM's early over-fitting.
- **Tokenizers:** two pre-trained BPE tokenizers (French and English) provided with the assignment, loaded as `PreTrainedTokenizerFast` from the local folders `tokenizer_fr` and `tokenizer_en`. Vocabulary size is **3,200 each**. They were **not trained in this project**; the `transformers` package is used for tokenisation only.
- The sentences are short, lowercased and punctuation-spaced (see the examples above).
- **The dataset and tokenizers are not part of this repository** (they are course material). To reproduce the results, download `parallel_en_fr_corpus`, `tokenizer_fr` and `tokenizer_en` from the link above and point `Config` at them.

## How to run

The notebook sets a single `DATA_ROOT` folder in its first cell. All paths (`data_dir`, `ckpt_dir`, the two tokenizers and the demo checkpoints) are derived from it.

- **On Colab with Drive:** the first cell mounts Drive and uses `/content/drive/MyDrive/proj4_NLP/dataset`. Put `parallel_en_fr_corpus/`, `tokenizer_fr/` and `tokenizer_en/` there (checkpoints are written to `checkpoints/` in the same folder).
- **On Kaggle:** see the steps below. The notebook finds `parallel_en_fr_corpus/` under `/kaggle/input` automatically and writes checkpoints to `/kaggle/working/checkpoints`.
- **Locally / elsewhere:** `DATA_ROOT` falls back to the `NMT_DATA_ROOT` environment variable, or `./dataset`. Download the three folders from the link above into it; checkpoints go in `DATA_ROOT/checkpoints`.

### Running on Kaggle

1. Download the course folder from the link above and keep `parallel_en_fr_corpus/`, `tokenizer_fr/` and `tokenizer_en/` together in one folder.
2. On Kaggle: **Create → New Dataset**, upload that folder (Kaggle keeps the subfolders), and publish it as private.
3. **Create → New Notebook → File → Import Notebook**, and upload `nmt-transformer-vs-lstm.ipynb`.
4. In the notebook sidebar: **Add Input** and attach your dataset. In **Settings**, set **Accelerator** to a GPU (T4 / P100) and turn **Internet** on (needed for the `pip install` in the first cell).
5. **Run All**. The first cell prints `DATA_ROOT` (under `/kaggle/input/...`) and `CKPT_DIR` (`/kaggle/working/checkpoints`). Checkpoints and curve images appear in the notebook's **Output** tab, so they survive after the session ends if you save a version.

### Steps (any environment)

1. Install dependencies: `pip install -r requirements.txt` (the first cell also runs `pip install sacrebleu datasets`).
2. Make sure `DATA_ROOT` contains `parallel_en_fr_corpus/`, `tokenizer_fr/` and `tokenizer_en/`.
3. Run all cells. The main cell does:
   ```python
   tok_src, tok_tgt = load_tokenizers(cfg.tokenizer_src, cfg.tokenizer_tgt)
   train_loader, val_loader, test_loader = build_dataloaders(cfg, tok_src, tok_tgt)

   tf_model,   tf_bleu,   tf_history   = train_tf_pipeline(cfg, tok_src, tok_tgt, train_loader, val_loader, test_loader)
   lstm_model, lstm_bleu, lstm_history = train_lstm_pipeline(cfg, tok_src, tok_tgt, train_loader, val_loader, test_loader)
   ```
   Each pipeline trains, saves the best checkpoint to `ckpt_dir`, reloads it and reports test BLEU.
4. The remaining cells run a translation demo, attention plots and the comparison plots. They load the checkpoints from `cfg.ckpt_dir` and the dataset from `cfg.data_dir`.

## Repository contents

```
.
├── nmt-transformer-vs-lstm.ipynb   # all code, outputs included
├── README.md
├── requirements.txt
├── .gitignore
└── figures/                        # plots exported from the notebook outputs
    ├── comparison_loss_bleu.png
    ├── training_curves.png
    ├── attention_transformer_layer{0,1,2}.png
    └── attention_lstm.png
```

## Limitations and ideas

- **Unequal model sizes.** To compare architectures fairly, match parameter counts (or sweep size for both).
- **Transformer training recipe.** Add LR warmup + decay, more epochs and a larger `d_model`; this would very likely close much of the gap.
- **LSTM early stopping.** Overfits after epoch 4; add early stopping or stronger regularisation.
- **Missing measurements.** Test loss, inference speed (tokens/s), parameter counts and peak memory are not reported. The Transformer has no KV cache, so its beam search recomputes the full prefix at every step.
- **Evaluation.** Single seed, no error analysis, no human evaluation; BLEU is on tokenised lowercase text (see caveat above). Consider adding chrF/COMET.
- **Demo checkpoint mismatch.** Re-run the demo cell after training so it loads the final Transformer checkpoint.

## References

- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS.
- Bahdanau, Cho & Bengio (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR.
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*. Neural Computation.
- Papineni et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL.
- Post (2018). *A Call for Clarity in Reporting BLEU Scores*. WMT.

## Author

NLP Assignment 3 (Alexandria University, Faculty of Engineering) — [Nadine1818](https://github.com/Nadine1818/nmt-transformer-vs-lstm)
