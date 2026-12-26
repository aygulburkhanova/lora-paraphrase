from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from plots import save_confusion_plot

ds = load_dataset('google-research-datasets/paws-x', 'en')

# all the training sentences in one list
sentences = list(ds['train']['sentence1']) + list(ds['train']['sentence2'])

# learn the words
vectorizer = TfidfVectorizer()
vectorizer.fit(sentences)

print(len(vectorizer.vocabulary_))

def make_features(part):
    u = vectorizer.transform(part['sentence1'])
    v = vectorizer.transform(part['sentence2'])
    return abs(u - v)

X_train = make_features(ds['train'])
X_val = make_features(ds['validation'])

print(X_train.shape)
print(X_val.shape)

y_train = ds['train']['label']
y_val = ds['validation']['label']

model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_val)

print(predictions[:10])
print(list(y_val[:10]))


# evaluation of our prediction
def evaluate(y_true, y_pred):
    print('accuracy:', accuracy_score(y_true, y_pred))
    print('F1: ', f1_score(y_true, y_pred))
    print('Recall:', recall_score(y_true, y_pred))
    print('Precision:', precision_score(y_true, y_pred))


evaluate(y_val, predictions)

save_confusion_plot(y_val, predictions, 'TF-IDF baseline: 2,000 validation pairs', 'baseline_confusion.png')
