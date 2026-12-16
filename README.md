# Paraphrase detection with LoRA

Can a small language model learn to tell when two sentences mean the same thing, even if they share almost every word? This project will test whether low-rank adaptation (LoRA) on English examples improves paraphrase detection in English and transfers to Russian.

## Progress

The first step was to explore the English configuration of [PAWS-X](https://huggingface.co/datasets/google-research-datasets/paws-x). Model training and evaluation are still ahead.

### Label distribution

| Split | Pairs | Different meaning (0) | Same meaning (1) |
| --- | ---: | ---: | ---: |
| Training | 49,401 | 27,572 (55.81%) | 21,829 (44.19%) |
| Validation | 2,000 | 1,137 (56.85%) | 863 (43.15%) |
| Test | 2,000 | 1,093 (54.65%) | 907 (45.35%) |

The most common training label is 0. Always predicting that label would give 56.85% accuracy on validation pairs. This gives us a simple reference for future models.

### Training sentence lengths

| Column | Minimum | Maximum | Mean | Median |
| --- | ---: | ---: | ---: | ---: |
| sentence1 | 5 | 37 | 21.34 | 21 |
| sentence2 | 2 | 36 | 21.34 | 21 |

Lengths count items separated by whitespace using Python’s `str.split()`. Punctuation surrounded by spaces counts as a separate item. A model tokenizer may split the same text differently.

## Run the analysis

From the repository root with a virtual environment active, run these commands. The first run downloads the English data from Hugging Face. Tested with Python 3.12.10 and datasets 5.2.0.

```bash
python -m pip install datasets==5.2.0
python src/explore_data.py
```

## Next steps

1. Build a TF-IDF and logistic regression baseline on English pairs.
2. Compare a small instruction model before and after LoRA training using PyTorch, Transformers and PEFT. Use validation data for decisions and reserve the test split for final scoring.
3. Evaluate both model versions on a separate Russian dataset. Compare changes within each language and examine errors.

## References

- Zhang et al. (2019). [PAWS: Paraphrase Adversaries from Word Scrambling](https://aclanthology.org/N19-1131/).
- Yang et al. (2019). [PAWS-X: A Cross-lingual Adversarial Dataset for Paraphrase Identification](https://aclanthology.org/D19-1382/).
