from datasets import load_dataset
from collections import Counter
ds = load_dataset('google-research-datasets/paws-x', 'en')

print(ds)
pair = ds['train'][0]
print(pair['sentence1'])
print(pair['sentence2'])
print('Label:', pair['label'])

for name in ds:
    labels = ds[name]['label']
    print(name, Counter(labels))


