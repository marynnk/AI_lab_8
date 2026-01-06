import requests
from bs4 import BeautifulSoup
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import nltk
import pandas as pd
import pymorphy3
import numpy as np

from LanguageModel import LanguageModel
from LanguageModelDataset import LanguageModelDataset

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Used compute device: {device}")

url = 'https://www.ukrlib.com.ua/books/getfile.php?tid=1052&type=6'
response = requests.get(url)

soup = BeautifulSoup(response.content, 'html.parser')
poem_text = soup.body.get_text()

poem_text = re.sub(r'<.*?>', '', poem_text)

poem_text = poem_text.split('КОМЕНТАР ДО', 1)[0]

poem_text = re.sub(r"""[0-9]""", r" ", poem_text)
poem_text = re.sub(r"""[^А-ЩЬЮЯҐЄІЇа-щьюяґєії'\n]""", ' ', poem_text)
rows = poem_text.lower().split("\n")
rows = [row for row in rows if row]
rows_words = [[word for word in row.split(" ") if word] for row in rows]
words = [word for words in rows_words for word in words if word]

stop_words = "з, у, як, що, тут, щоб, так, то, по, та, а, або, аби, аж, але, аналогічно, б, багато, без, більш, більше, бо, буває, було, бути, в, вам, вас, весь, вже, від, він, вона, вони, все, всі, всіх, вся, втім, г, геть, говорив, говорить, д, да, давно, далеко, дарма, де, де-не-де, дехто, дещо, дійсно, для, до, довго, доводиться, досить, доцільно, дуже, е, є, ж, життя, за, звідки, звідси, звісно, здається, зі, знову, зовсім, і, із, іноді, ї, її, їм, їх, їхній, їхня, їхнє, й, к, каже, кілька, коли, колись, кому, конкретно, краще, крім, куди, ледве, ледь, лише, м, має, майже, мало, мене, мені, менш, ми, мимоволі, минулого, минулому, міг, між,мій, мільйонів, мною, могти, моє, мої, може, можливо, море, моя, на, навіть, навіщо, навіщось, над, найбільш, нам, нами, нарешті, нас, наш, наша, наше, наші, не, нею, ні, ніби, ніж, ніякий, нічого, ну, об, обоє, от, отже,оце, оцей, оцю, особливо, особливості, особливою, ось, перед, перш, під, підсумовуючи, після, поки, пора, порівняно, поряд, порядку, початку, по-друге, по-перше, правда, право, прекрасно, при, причому, про, просто, проте, після,ради, раніше, раз, разом, років, року, році, розмірковує, рік, с, сам, сама, саме, самим, самими, самі, самого, самому, себе, собі"
stop_words = set(stop_words.split(", "))
morph = pymorphy3.MorphAnalyzer(lang="uk")

series = pd.Series(words)
series = [s for s in series if s not in stop_words]
series = [morph.parse(s)[0].normal_form for s in series]
print ('Symbol quantity: ', len(series))
series=nltk.ngrams(series,1)
series=nltk.FreqDist(series)
print('Tokens quantity: ', series.N())
print('Uniq tokens: ', series.B())
print('Most used tokens: ', series.most_common(20))
series.plot(20, cumulative = True)

sequence_length = 20
learning_rate = 0.1
batch_size = 32
n_epochs = 10
words = words[:5000]

dataset = LanguageModelDataset(words, sequence_length)
data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
model = LanguageModel(len(dataset.uniq_words)).to(device)

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

model.train()

for epoch in range(n_epochs):
    state_h, state_c = model.init_state(sequence_length)
    state_h, state_c = state_h.to(device), state_c.to(device)
    loss = None
    epoch_loss = 0
    for batch, (x, y) in enumerate(data_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        y_pred, (state_h, state_c) = model(x, (state_h, state_c))
        loss = criterion(y_pred.transpose(1, 2), y)
        state_h = state_h.detach()
        state_c = state_c.detach()
        loss.backward()
        optimizer.step()
        epoch_loss = loss.item()
    print({ 'epoch': epoch, 'loss': epoch_loss })

def predict(dataset, model, text, next_words=10):
    model.eval()
    words_list = text.split(' ')
    state_h, state_c = model.init_state(len(words_list))
    state_h, state_c = state_h.to(device), state_c.to(device)
    for i in range(0, next_words):
        x = torch.tensor([[dataset.word_to_index.get(w, 0) for w in words_list[i:]]]).to(device)
        y_pred, (state_h, state_c) = model(x, (state_h, state_c))
        last_word_logits = y_pred[0][-1]
        p = torch.nn.functional.softmax(last_word_logits, dim=0).detach().cpu().numpy()
        word_index = np.random.choice(len(last_word_logits), p=p)
        words_list.append(dataset.index_to_word[word_index])
    return words
print(" ".join(predict(dataset, model, text='ти знаєш він який суціга')))