# Detect paraphrase sentences 
## Training a small model to detect paraphrased sentences

The dataset that is used  
'google-research-datasets/paws-x'  
In this dataset we have  
|dataset|0|1|
|---|---|--|
|training|27572|21829|
|validation|1137|863|
|test|1093|907|

the 0 and the 1 means:
|label|value|
|---|---|
|0|means that this is not paraphrace|
|1|mean that this is paraphrace

---
## TF-IDF + logistic regression
```
src/baseline.py
```

The TF-IDF was used to turn the text into numbers then the logistic regression for the prediction.
The resulsts are saved in the media/baseline_confusion.png


![TF-IDF confusion matrix](media/baseline_confusion.png)

The evaluation:
- accuracy: 0.5645
- F1:  0.08412197686645637
- Recall: 0.046349942062572425
- Precision: 0.45454545454545453

## Model: Qwen2.5-0.5B-Instruct 
This project uses Qwen2.5-0.5B-Instruct, a small language model (SLM)
developed by Alibaba Cloud. 
Before task-specific fine-tuning, the model is evaluated on 2,000
English sentence pairs from the PAWS-X validation dataset to establish
a baseline. 
Each  prompt is the same for each pair:
```
 Do these two sentences have the same meaning? Answer only Yes or No.

 Sentence 1: {sentence1}
 Sentence 2: {sentence2}
```
The classification decision is based on the difference between the
next-token logits for "Yes" and "No".  
score = logit(Yes) - logit(No)

![Qwen_before_confusion](media/qwen_before_confusion.png)

Validation scores:
- accuracy: 0.665
- F1: 0.648
- recall: 0.716
- precision: 0.592