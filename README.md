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

