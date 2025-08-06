
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as f 
import requests
import random

d_model = 128
num_heads = 4
num_layers = 2
max_seq_len = 50


    
url = "https://raw.githubusercontent.com/datasets/covid-19/main/data/countries-aggregated.csv"
text = requests.get(url).text
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)

def encode(text):
    return [stoi[c] for c in text]

def decode(indices):
    return ''.join([itos[i] for i in indices])  

data = torch.tensor(encode(text), dtype=torch.long)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)

    def forward(self, x):
        # Ensure encoding is on the same device and shape matches x
        encoding = self.encoding[:, :x.size(1), :].to(x.device)
        return x + encoding
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x_t = x.transpose(0, 1)  # (seq_len, batch, d_model)
        attn_output, _ = self.attention(x_t, x_t, x_t)
        attn_output = attn_output.transpose(0, 1)  # (batch, seq_len, d_model)
        x = self.norm1(x + attn_output)
        ff_output = self.ff(x)
        return self.norm2(x + ff_output)
    
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_seq_len):
        super(MiniGPT, self).__init__()
        self.memory = []
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads) for _ in range(num_layers)]
        )
        self.fc_out = nn.Linear(d_model, vocab_size)


    def add_to_memory(self, prompt, output, reward):
        self.memory.append({
            'prompt': prompt,
            'output': output,
            'reward': reward
        })
        if len(self.memory) > 100:
            self.memory.pop(0)

    def train_from_memory(self, optimizer, loss_fn):
        if not self.memory:
            return
        
        prompt, output, reward = random.choice(self.memory).values()
        tokens = torch.tensor(output).unsqueeze(0)  # Add batch dimension
        targets = tokens.clone()
        logits = self(tokens)
        loss = loss_fn(logits.view(-1, vocab_size), targets.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Training from memory, Loss: {loss.item():.4f}, Reward: {reward:.4f}")



    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embedding(x) * (d_model ** 0.5)  # (batch, seq_len, d_model)
        x = self.positional_encoding(x)
        for block in self.transformer_blocks:
            x = block(x)
        return self.fc_out(x)
    
def reward_fn(generated):
    unique_ratio = len(set(generated)) / len(generated)
    return unique_ratio  # Reward based on uniqueness of generated sequence

def generate_from_token(model, start_token, max_len=50):
    tokens = [start_token]  # Start with a single token
    for _ in range(max_len):
        input_tokens = tokens[-max_seq_len:]  # Only use last max_seq_len tokens
        inp = torch.tensor(input_tokens).unsqueeze(0)  # (1, seq_len)
        logits = model(inp)
        next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
        tokens.append(next_token)
    return tokens

def generate(model, prompt_tokens, max_len=50):
    tokens = prompt_tokens[:]  # Start with a list of token indices
    for _ in range(max_len):
        input_tokens = tokens[-max_seq_len:]  # Only use last max_seq_len tokens
        inp = torch.tensor(input_tokens).unsqueeze(0)  # (1, seq_len)
        logits = model(inp)
        next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
        tokens.append(next_token)
    return tokens
    
model = MiniGPT(vocab_size, d_model, num_heads, num_layers, max_seq_len)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()


# Use real data for training
seq_len = max_seq_len
batch_size = 4
num_batches = len(data) // (batch_size * seq_len)
trimmed_len = num_batches * batch_size * seq_len
data_trimmed = data[:trimmed_len]
data_batches = data_trimmed.view(batch_size, -1)  # (batch_size, total_seq_len_per_batch)
'''
for epoch in range(10):
    total_loss = 0
    steps = 0
    for i in range(0, data_batches.size(1) - seq_len, seq_len):
        inputs = data_batches[:, i:i+seq_len]
        targets = data_batches[:, i+1:i+seq_len+1]
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_fn(logits.view(-1, vocab_size), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1
    print(f'Epoch {epoch}, Loss: {total_loss/steps:.4f}')
    model.add_to_memory(inputs.tolist(), targets.tolist(), reward_fn(targets.tolist()))
    torch.save(model.state_dict(), 'minigpt.pth')

# --- Training loop with random numbers (for testing) ---
# Uncomment this block to train on random data instead of real data
'''



for step in range(50):
    inputs = torch.randint(0, vocab_size, (1, max_seq_len))  # Random input
    targets = torch.randint(0, vocab_size, (1, max_seq_len))  # Random target
  # Generate a sequence of random length

    reward = reward_fn(inputs)
     # Use inputs for reward calculation

    if reward > 0.5:
        tokens = torch.tensor(inputs).unsqueeze(0)  # Add batch dimension
        targets = tokens.clone()
        logits = model(inputs)
        loss = loss_fn(logits.view(-1, vocab_size), targets.view(-1))
        optimizer.zero_grad()
        loss.backward() 
        optimizer.step()
        print(f"Step {step}, Loss: {loss.item():.4f}, Reward: {reward:.4f}")
        model.add_to_memory(inputs.tolist(), targets.tolist(), reward)  
        torch.save(model.state_dict(), f'minigpt_epoch{step}.pth')

'''
for step in range(50):
    inputs = torch.randint(0, vocab_size, (1, max_seq_len))  # Random input
    prompt_tokens = inputs.squeeze(0).tolist()
    generated = generate(model, prompt_tokens, max_len=random.randint(10, 20))  # Generate a sequence of random length
    
    reward = reward_fn(generated)

    model.add_to_memory(inputs.tolist(), generated[:max_seq_len], reward)

    if reward > 0.5:
        model.train_from_memory(optimizer, loss_fn)
        print(f"Step {step}, Generated: {generated}, Reward: {reward:.4f}")
'''



#model.train_from_memory(optimizer, loss_fn)


userinput = input("Enter a start token: ")
print("Generated sequence:", generate_from_token(model, int(userinput), max_len=50))
  # Example with a