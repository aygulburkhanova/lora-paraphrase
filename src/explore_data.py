from collections import Counter
from statistics import mean, median
from datasets import load_dataset

# Load the English data
dataset = load_dataset("google-research-datasets/paws-x", "en")


train_data = dataset["train"]
test_data = dataset["test"]
validation_data = dataset["validation"]

  
labels_train = train_data["label"]
labels_test = test_data["label"]
labels_val = validation_data["label"]

# 0 differnt 1 is same meaning
print(Counter(labels_train))
print(Counter(labels_test))
print(Counter(labels_val))

# Check sentence lengths in the training data
train_data = dataset["train"]

for column in ["sentence1", "sentence2"]:
    lengths = [len(sentence.split()) for sentence in train_data[column]]

    print(column)
    print("Minimum:", min(lengths))
    print("Maximum:", max(lengths))
    print("Mean:", round(mean(lengths), 2))
    print("Median:", median(lengths))
    print()
