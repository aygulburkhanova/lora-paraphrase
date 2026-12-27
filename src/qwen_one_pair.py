import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics import evaluate

# load Qwen and put it on the GPU
NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to('cuda')
model.eval()


def make_prompt(sentence1, sentence2):
    # writing the question for Qwen. It must answer only Yes or No
    question = 'Do these two sentences have the same meaning? Answer only Yes or No.'
    return f'{question}\n\nSentence 1: {sentence1}\nSentence 2: {sentence2}'


# the token numbers of "Yes" and "No"
yes_id = tokenizer.encode('Yes')[0]
no_id = tokenizer.encode('No')[0]

prompt = make_prompt('The cat chased the dog.', 'The dog chased the cat.')

# put the prompt in the chat format and turn it into numbers
messages = [{'role': 'user', 'content': prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors='pt').to('cuda')

# run the model once, without training
with torch.no_grad():
    logits = model(**inputs).logits

# the scores of all possible next tokens, after the last token of the prompt
next_scores = logits[0, -1]

yes_score = next_scores[yes_id].item()

no_score = next_scores[no_id].item()

# one number that is positive when Yes wins, and negative when No wins
score = yes_score - no_score

# the answer is 1 when Yes has the higher score
prediction = 1 if score > 0 else 0

print('Yes:', yes_score)
print('No:', no_score)
print('score:', score)
print('prediction:', prediction)

