"""Qwen before training: Yes or No for every validation pair."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics import evaluate
from plots import save_confusion_plot

ds = load_dataset('google-research-datasets/paws-x', 'en')

# load Qwen and put it on the GPU
NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to('cuda')
model.eval()

yes_id = tokenizer.encode('Yes')[0]
no_id = tokenizer.encode('No')[0]


def make_prompt(sentence1, sentence2):
    question = 'Do these two sentences have the same meaning? Answer only Yes or No.'
    return f'{question}\n\nSentence 1: {sentence1}\nSentence 2: {sentence2}'


def get_score(sentence1, sentence2):
    messages = [{'role': 'user', 'content': make_prompt(sentence1, sentence2)}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt').to('cuda')
    with torch.no_grad():
        next_scores = model(**inputs).logits[0, -1]
    yes_score = next_scores[yes_id].item()
    no_score = next_scores[no_id].item()
    score = yes_score - no_score
    return score


predictions = []

# go through all the validation pairs
for pair in ds["validation"]:
    # get the score of this pair
    score = get_score(pair['sentence1'], pair['sentence2'])
    prediction = 1 if score > 0 else 0
    # add the prediction to the list
    predictions.append(prediction)

    # show the progress
    if len(predictions) % 200 == 0:
        print(len(predictions), 'pairs done')

y_val = ds['validation']['label']

# compare the right answers with the predictions
evaluate(y_val, predictions)

save_confusion_plot(y_val, predictions, 'Qwen before training: 2,000 validation pairs', 'qwen_before_confusion.png')
