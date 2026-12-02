import json
import os

import gradio as gr
import torch
import torch.nn as nn
from torch.nn import functional as F

# the model classes are copied from the notebook, the saved weights only fit this exact structure
dropout = 0.1


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        weights = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        v = self.value(x)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.attention = MultiHeadAttention(n_embd, n_head, block_size)
        self.feed_forward = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.output_layer = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tokens = self.token_embedding(idx)
        positions = self.position_embedding(torch.arange(T, device=idx.device))
        x = tokens + positions
        x = self.blocks(x)
        x = self.ln_final(x)
        return self.output_layer(x)


# load the model saved in step 11 of the notebook
results_folder = os.path.join(os.path.dirname(__file__), "results")

with open(os.path.join(results_folder, "tiny_transformer_config.json")) as file:
    config = json.load(file)

characters = config["characters"]
block_size = config["block_size"]
char_to_int = {ch: i for i, ch in enumerate(characters)}
int_to_char = {i: ch for i, ch in enumerate(characters)}

model = TinyTransformer(config["vocab_size"], config["n_embd"], config["n_head"], config["n_layer"], block_size)
model.load_state_dict(torch.load(os.path.join(results_folder, "tiny_transformer.pth"), map_location="cpu"))
model.eval()


def encode(s):
    # the model only knows the 72 characters it was trained on, so anything else is skipped
    return [char_to_int[ch] for ch in s if ch in char_to_int]


def decode(ids):
    return "".join(int_to_char[i] for i in ids)


@torch.no_grad()
def generate(prompt, max_new_chars, temperature):
    idx = torch.tensor([encode(prompt)], dtype=torch.long)
    for _ in range(max_new_chars):
        logits = model(idx[:, -block_size:])
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    return decode(idx[0].tolist())


def reply(message, history, max_new_chars, temperature):
    if not encode(message):
        return "Type the start of a story in English, for example: Once upon a time"
    return generate(message, int(max_new_chars), temperature)


demo = gr.ChatInterface(
    reply,
    title="Tiny Transformer story writer",
    description="Lab 03 character-level model (113,096 parameters). Type the start of a story and it carries on writing.",
    examples=[["Once upon a time", 300, 0.8], ["One day, Lily went to the park", 300, 0.8], ["Tom had a big red ball", 300, 0.5]],
    additional_inputs=[
        gr.Slider(50, 500, value=300, step=50, label="Characters to add"),
        gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperature"),
    ],
)

demo.launch()
