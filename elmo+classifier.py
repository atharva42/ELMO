# Generated from: elmo+classifier.ipynb
# Converted at: 2026-07-26T10:56:08.480Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import torch
import csv
import regex as re
from torch import nn, optim
import numpy as np

# Function to preprocess text
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'[0-9]+', '', text)
    text = text.strip()
    text = re.sub('\s+', ' ', text)
    text = text.split()
    rand_idx = np.random.randint(0, len(text))
    text[rand_idx] = "unk"
    text = " ".join(text)
    return text


file1 = open("/kaggle/input/elmodataset/train.csv", "r")
data = csv.reader(file1)

corpus_list = []
corpus_string = "<S>"
next(data)
for row in data:
    string = preprocess(row[1])
    corpus_list.append(string)
    corpus_string += string + " <S> <E>"

final_list = []
corp_words = corpus_string.split()
for i in range(0, len(corp_words), 32):
    final_list.append(corp_words[i:i+32])

# Create word dictionaries
word2idx = {}
idx2word = {}
word_set = set()
for i, word in enumerate(corp_words):
    word_set.add(word)

i = 0
for word in word_set:
    if word not in word2idx.keys():
        word2idx[word] = i
        idx2word[i] = word
        i+=1

class Dataset(torch.utils.data.Dataset):
    def __init__(self, sent_list, word2idx, idx2word):
        self.sent_list = sent_list
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.forward_labels, self.forward_targets = self.forward()
        self.backward_labels, self.backward_targets = self.backward()

    def forward(self):
        labels = []
        targets = []
        for sent in self.sent_list:
            loc_labels = []
            loc_targets = []
            for i in range(1, len(sent)-1):
                loc_labels.append(self.word2idx[sent[i]])
                loc_targets.append(self.word2idx[sent[i+1]])
            labels.append(loc_labels)
            targets.append(loc_targets)
        return labels, targets

    def backward(self):
        labels = []
        targets = []
        for_labels = self.forward_labels
        for_targets = self.forward_targets
        for label in for_labels:
            rev_label = label[::-1]
            labels.append(rev_label)
        for target in for_targets:
            rev_target = target[::-1]
            targets.append(rev_target)
        return labels, targets

    def __len__(self):
        return len(self.sent_list)

    def __getitem__(self, idx):
        if len(self.forward_labels[idx]) != len(self.forward_labels[0]):
            idx = idx -1
        return self.forward_labels[idx], self.backward_labels[idx], self.forward_targets[idx], self.backward_targets[idx]

# Initialize dataset
dataset = Dataset(final_list, word2idx, idx2word)

# Define LSTM model class
class LSTM(nn.Module):
    def __init__(self, vocab_size):
        super(LSTM, self).__init__()
        self.vocab_size = vocab_size
        num_stacks = 2
        self.embeddings = nn.Embedding(vocab_size, 300)
        self.lstm = nn.LSTM(300, 300, 1, batch_first=True)
        self.lstm1 = nn.LSTM(300, 300, 1, batch_first=True)
        self.linear = nn.Linear(300, vocab_size)

    def forward(self, x):
        embed = self.embeddings(x)
        x1, _ = self.lstm(embed)
        x2, _ = self.lstm1(x1)
        x = self.linear(x2)
        return x, (embed, x1, x2)

# Initialize forward and backward models

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


forward_model = LSTM(len(word2idx)).to(device)
backward_model = LSTM(len(word2idx)).to(device)
forward_model = forward_model.to(device)
backward_model = backward_model.to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer1 = optim.Adam(forward_model.parameters(), lr=0.001)
optimizer2 = optim.Adam(backward_model.parameters(), lr=0.001)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=50, shuffle=True)
n_epochs = 10
torch.save(word2idx, "word2idx.pt")
torch.save(idx2word, "idx2word.pt")

for epoch in range(n_epochs):
    forward_model.train()
    backward_model.train()
    batch = 0
    for batch, (forward_labels, backward_labels, forward_targets, backward_targets) in enumerate(dataloader):
        forward_targets = torch.stack(forward_targets).to(device)
        backward_targets = torch.stack(backward_targets).to(device)
        forward_labels = torch.stack(forward_labels).to(device)
        backward_labels = torch.stack(backward_labels).to(device)
        # change the shape of forward_vcts and backward_vcts to batch-size, seq_len, embedding_dim
        forward_targets = forward_targets.view(forward_targets.shape[1], forward_targets.shape[0])
        backward_targets = backward_targets.view(backward_targets.shape[1], backward_targets.shape[0])
        forward_labels = forward_labels.view(forward_labels.shape[1], forward_labels.shape[0])
        backward_labels = backward_labels.view(backward_labels.shape[1], backward_labels.shape[0])
        
        optimizer1.zero_grad()
        forward_out,_  = forward_model(forward_labels)
        forward_out = forward_out.view(forward_out.shape[0]*forward_out.shape[1], forward_out.shape[2])
        forward_targets = forward_targets.view(forward_targets.shape[0]*forward_targets.shape[1])
        forward_loss = loss_fn(forward_out, forward_targets)
        forward_loss.backward()
        optimizer1.step()
        
        optimizer2.zero_grad()
        backward_out,_ = backward_model(backward_labels)
        backward_out = backward_out.view(backward_out.shape[0]*backward_out.shape[1], backward_out.shape[2])
        backward_targets = backward_targets.view(backward_targets.shape[0]*backward_targets.shape[1])
        backward_loss = loss_fn(backward_out, backward_targets)
        backward_loss.backward()
        optimizer2.step()
        print("Epoch: {}, Batch: {}, Forward Loss: {}, Backward Loss: {}".format(epoch, batch, forward_loss, backward_loss))
        
        
torch.save(forward_model, "forward_model.pt")
torch.save(backward_model, "backward_model.pt")


# Downstream tasks


import torch
import json
import csv
from tqdm import tqdm
from pprint import pprint
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score
import gensim
import os
import regex as re
from torch import nn, optim

from torch.nn.utils.rnn import pad_sequence



def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'[0-9]+', '', text)
    text = text.strip()
    text = re.sub('\s+', ' ', text)
    return text


def Dataset(filename, word2idx, idx2word):
    filename = filename
    file1 = open(filename, "r")
    data = csv.reader(file1)
    next(data)
    seq_list = []
    label_list = []
    length_list = []
    for item in data:
        idx_seq = []
        seq = preprocess(item[1])
        label = item[0] 
        seq = seq.split()
        for word in seq:
            if word in word2idx.keys():
                idx_seq.append(word2idx[word])
            else:
                idx_seq.append(word2idx["unk"])
        length = len(idx_seq)
        length_list.append(length)
        seq_list.append(idx_seq)
        label_list.append(label)
    return seq_list, label_list, length_list

word2idx = torch.load("/kaggle/input/dependency/word2idx.pt")
idx2word = torch.load("/kaggle/input/dependency/idx2word.pt")
train_seqs, train_labels, train_lengths = Dataset("/kaggle/input/elmodataset/train.csv", word2idx, idx2word)
test_seqs, test_labels, test_lengths = Dataset("/kaggle/input/dependency/test.csv", word2idx, idx2word)



train_seqs = pad_sequence([torch.LongTensor(i) for i in train_seqs], batch_first=True)
test_seqs = pad_sequence([torch.LongTensor(i) for i in test_seqs], batch_first=True)


train_labels = torch.LongTensor([int(i) for i in train_labels])
test_labels = torch.LongTensor([int(i) for i in test_labels])
train_lengths = torch.LongTensor(train_lengths)
test_lengths = torch.LongTensor(test_lengths)

import torch.nn.functional as F

class classifier(nn.Module):
    def __init__(self, num_classes, in_dim):
        super(classifier, self).__init__()
        self.lstm = nn.LSTM(in_dim, 300, 1, batch_first=True)
        self.linear_layer = nn.Linear(300, num_classes)

    def forward(self, x, length):
        # Run through LSTM layer
        x, _ = self.lstm(x)
        # Get the last hidden state
        x = x[:, -1, :]
        # Pass through linear layer
        final_preds = self.linear_layer(x)
        return final_preds

# Define LSTM model class
class LSTM(nn.Module):
    def __init__(self, vocab_size):
        super(LSTM, self).__init__()
        self.vocab_size = vocab_size
        num_stacks = 2
        self.embeddings = nn.Embedding(vocab_size, 300)
        self.lstm = nn.LSTM(300, 300, 1, batch_first=True)
        self.lstm1 = nn.LSTM(300, 300, 1, batch_first=True)
        self.linear = nn.Linear(300, vocab_size)

    def forward(self, x):
        embed = self.embeddings(x)
        x1, _ = self.lstm(embed)
        x2, _ = self.lstm1(x1)
        x = self.linear(x2)
        return x, (embed, x1, x2)
forward_model=torch.load("/kaggle/input/dependency/forward_model.pt")
backward_model=torch.load("/kaggle/input/dependency/backward_model.pt")
input_size = len(word2idx)  # Size of vocabulary
hidden_size = 300  # Size of word embeddings
num_classes = 5  # Number of output classes
totalthree=600
train_dataset = torch.utils.data.TensorDataset(train_seqs, train_labels, train_lengths)
test_dataset = torch.utils.data.TensorDataset(test_seqs, test_labels, test_lengths)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=50, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=50, shuffle=True)
downstream_model = classifier(num_classes, totalthree).to(device)
loss_func = nn.CrossEntropyLoss()
n_epochs = 4

pred_list = []
truth_list = []

optimizer = optim.Adam(downstream_model.parameters(), lr=0.0001)
train_accurs = []
train_f1s = []

# Define the scalars l1, l2, l3 as trainable parameters and move them to the same device as the model
l1 = torch.nn.Parameter(torch.rand(1)).to(device)
l2 = torch.nn.Parameter(torch.rand(1)).to(device)
l3 = torch.nn.Parameter(torch.rand(1)).to(device)

# Inside the training loop
from tqdm import tqdm

# Inside your training loop
for epoch in range(n_epochs):
    pred_list = []
    truth_list = []
    train_accurs = []
    train_f1s = []
    downstream_model.train()
    pbar_train = tqdm(train_loader)  # Wrap train_loader with tqdm
    for b1, (data, label, length) in enumerate(pbar_train):
        data = data.to(device)
        data_reverse = data.flip(1)
        _, (xf0, xf1, xf2) = forward_model(data)
        _, (xb0, xb1, xb2) = backward_model(data_reverse)
        
        x0 = torch.cat((xf0, xb0), dim=2)
        x1 = torch.cat((xf1, xb1), dim=2)
        x2 = torch.cat((xf2, xb2), dim=2)
        
        # Apply scalars l1, l2, l3
        input_features = l1 * x0 + l2 * x1 + l3 * x2
        output = downstream_model(input_features, length)
        output = output.to("cpu")
        label = label.to("cpu")
        loss = loss_func(output, label)
        correct_pred_class = torch.argmax(output, dim=1)
        pred_list.append(correct_pred_class)
        truth_list.append(label)
        # calculate accuracy, micro-f1 based on pred_list and truth_list
        accruacy = accuracy_score(label, correct_pred_class)
        micro_f1 = f1_score(label, correct_pred_class, average="micro")
        train_accurs.append(accruacy)
        train_f1s.append(micro_f1)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        accuracy = sum(train_accurs) / len(train_accurs)
        micro_f1 = sum(train_f1s) / len(train_f1s)
        pbar_train.set_description(f'Epoch {epoch}: Train Accuracy: {accuracy:.4f}, Train Micro-F1: {micro_f1:.4f}')


    test_pred_list = []
    test_truth_list = []
    downstream_model.eval()
    test_accs = []
    test_f1s = []
    pbar_test = tqdm(test_loader)  # Wrap test_loader with tqdm
    for b2, (data, label, length) in enumerate(pbar_test):
        data = data.to(device)
        data_reverse = data.flip(1)
        _, (xf0, xf1, xf2) = forward_model(data)
        _, (xb0, xb1, xb2) = backward_model(data_reverse)
        # concat xf0 and xb0
        x0 = torch.cat((xf0, xb0), dim=2)
        x1 = torch.cat((xf1, xb1), dim=2)
        x2 = torch.cat((xf2, xb2), dim=2)
        # input features is concat of x0, x1, x2
        input_features = l1 * x0 + l2 * x1 + l3 * x2
        output = downstream_model(input_features, length)
        output = output.to("cpu")
        label = label.to("cpu")
        loss = loss_func(output, label)
        correct_pred_class = torch.argmax(output, dim=1)
        test_pred_list.append(correct_pred_class)
        test_truth_list.append(label)
        # calculate accuracy, micro-f1 based on pred_list and truth_list
        accuracy = accuracy_score(label, correct_pred_class)
        micro_f1 = f1_score(label, correct_pred_class, average="micro")
        test_accs.append(accuracy)
        test_f1s.append(micro_f1)
        pbar_test.set_description(f'Epoch {epoch}: Test Accuracy: {accuracy:.4f}, Test Micro-F1: {micro_f1:.4f}')

torch.save(downstream_model, "classifier.pt")
print("Train accuracy: ", sum(train_accurs)/len(train_accurs))
print("Train micro-f1: ", sum(train_f1s)/len(train_f1s))
print("Test accuracy: ", sum(test_accs)/len(test_accs))
print("Test micro-f1: ", sum(test_f1s)/len(test_f1s))
torch.save(pred_list, "pred_list.pt")
torch.save(truth_list, "truth_list.pt")
torch.save(test_pred_list, "test_pred_list.pt")
torch.save(test_truth_list, "test_truth_list.pt")