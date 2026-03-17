import json

with open('data/train_10h.json') as f:
    data = json.load(f)

chars = set()
for utt in data.values():
    for char in utt['word']:
        chars.add(char)

chars.discard(' ')

vocab = ['<blank>', '<space>', '<unk>'] + sorted(chars)

with open('data/vocab.txt', 'w') as f:
    for v in vocab:
        f.write(v + '\n')

print(vocab)