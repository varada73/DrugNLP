# app.py
import os
import json
import numpy as np
import torch
import torch.nn as nn
from transformers import BertTokenizerFast, BertModel
from nltk.tokenize import WordPunctTokenizer
import nltk
from scipy.special import softmax
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from typing import Dict
import re

# -------- CONFIG --------
MODEL_BIN = "./BEST_model/ratio2_max5/pytorch_model.bin"
REDDIT_BERT_DIR = "./data/BERT_pretrained_reddit"
TARGET_KEYWORDS_PATH = "./data/target_keywords.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128
MASK_TOKEN = "[MASK]"

# -------- sanity checks --------
if not os.path.isfile(MODEL_BIN):
    raise FileNotFoundError(f"Classifier weights not found at {MODEL_BIN}")
if not os.path.isdir(REDDIT_BERT_DIR):
    raise FileNotFoundError(f"Reddit BERT dir not found at {REDDIT_BERT_DIR}")
if not os.path.isfile(TARGET_KEYWORDS_PATH):
    raise FileNotFoundError(f"Target keyword file not found at {TARGET_KEYWORDS_PATH}")

# -------- load keywords --------
with open(TARGET_KEYWORDS_PATH, "r") as f:
    target_keywords = set([w.lower() for w in json.load(f)])
print(f"[INFO] loaded {len(target_keywords)} target keywords")

# -------- ensure NLTK data --------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("taggers/averaged_perceptron_tagger")
except LookupError:
    try:
        nltk.download("averaged_perceptron_tagger_eng")
    except:
        nltk.download("averaged_perceptron_tagger")

wp = WordPunctTokenizer()

# -------- Model class --------
class Model(nn.Module):
    def __init__(self, hidden_dim=768, dropout=0.2, alpha_range=(0.9, 0.99)):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased", return_dict=False)
        self.hidden_dim = hidden_dim
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout)
        self.unconstrained_alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha_range = alpha_range

        self.ffn_word_embedding = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            self.activation,
            self.dropout,
        )
        self.fc_part1 = nn.Linear(hidden_dim, 2, bias=False)
        self.fc_part2 = nn.Linear(hidden_dim, 2, bias=False)

    def forward(self, input_ids, attention_mask, emb):
        low, high = self.alpha_range
        alpha = low + (high - low) * (torch.tanh(self.unconstrained_alpha) + 1) / 2
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out[1]
        part2_out = self.ffn_word_embedding(emb)
        logits1 = self.fc_part1(pooled)
        logits2 = self.fc_part2(part2_out)
        return logits1, logits2, alpha

# -------- load models --------
print("[INFO] loading models...")
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
emb_model = BertModel.from_pretrained(REDDIT_BERT_DIR)
emb_model.eval().to(DEVICE)

model = Model()
state = torch.load(MODEL_BIN, map_location="cpu")
model.load_state_dict(state, strict=False)
model.to(DEVICE)
model.eval()
print("[INFO] models loaded to", DEVICE)

# -------- helpers --------
def exact_keyword_masking(sentences):
    masked_sentences, masked_words = [], []
    for s in sentences:
        toks = wp.tokenize(s)
        found = False
        for i, t in enumerate(toks):
            if t.isalnum() and t.lower() in target_keywords:
                orig = toks[i]
                toks[i] = MASK_TOKEN
                masked_sentences.append(" ".join(toks))
                masked_words.append(orig)
                found = True
                break
        if not found:
            masked_sentences.append(None)
            masked_words.append(None)
    return masked_sentences, masked_words

def get_mask_embeddings(masked_sentences, masked_words, batch_size=64):
    n = len(masked_sentences)
    H = model.hidden_dim
    out_embs = np.zeros((n, H), dtype=np.float32)

    valid_idx = [i for i, m in enumerate(masked_sentences) if m is not None]
    if len(valid_idx) == 0:
        return out_embs

    batch_masks = [masked_sentences[i] for i in valid_idx]
    batch_words = [masked_words[i] for i in valid_idx]

    for i in range(0, len(batch_masks), batch_size):
        sub_masks = batch_masks[i:i+batch_size]
        sub_words = batch_words[i:i+batch_size]
        inputs_with_mask = tokenizer(sub_masks, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(DEVICE)
        mask_positions = []
        for ids in inputs_with_mask["input_ids"]:
            pos = (ids == tokenizer.mask_token_id).nonzero(as_tuple=False)
            if pos.numel() == 0:
                mask_positions.append(0)
            else:
                mask_positions.append(int(pos[0].item()))
        replaced = [m.replace(MASK_TOKEN, w) for m, w in zip(sub_masks, sub_words)]
        tokenized = tokenizer(replaced, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(DEVICE)
        with torch.no_grad():
            outputs = emb_model(**tokenized)
            last_hidden = outputs.last_hidden_state
        idx_t = torch.arange(last_hidden.size(0), device=DEVICE)
        pos_t = torch.tensor(mask_positions, device=DEVICE, dtype=torch.long)
        target_embs = last_hidden[idx_t, pos_t].cpu().numpy()
        for j, emb_vec in enumerate(target_embs):
            out_embs[valid_idx[i+j]] = emb_vec
    return out_embs

def score_sentences(sentences):
    masked_sentences, masked_words = exact_keyword_masking(sentences)
    emb_array = get_mask_embeddings(masked_sentences, masked_words, batch_size=128)
    emb_tensor = torch.tensor(emb_array, dtype=torch.float32).to(DEVICE)

    toks = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(DEVICE)
    with torch.no_grad():
        logits1, logits2, alpha = model(toks["input_ids"], toks["attention_mask"], emb_tensor)
    logits1 = logits1.cpu().numpy()
    logits2 = logits2.cpu().numpy()
    probs1 = softmax(logits1, axis=1)
    probs2 = softmax(logits2, axis=1)
    alpha_val = float(alpha.item())

    results = []
    for i, s in enumerate(sentences):
        if masked_sentences[i] is None:
            combined = probs1[i]
            used_part2 = False
        else:
            combined = alpha_val * probs1[i] + (1 - alpha_val) * probs2[i]
            used_part2 = True

        results.append({
            "sentence": s,
            "masked_word": masked_words[i],
            "combined_probs": combined.tolist(),
            "used_part2": used_part2
        })
    return results

def score_user(chat_history, agg="hybrid"):
    res = score_sentences(chat_history)
    probs = np.array([r["combined_probs"][1] for r in res])
    if agg == "mean":
        score = float(probs.mean()) if len(probs)>0 else 0.0
    elif agg == "max":
        score = float(probs.max()) if len(probs)>0 else 0.0
    elif agg == "hybrid":
        score = 0.7* (probs.mean() if len(probs)>0 else 0.0) + 0.3* (float((probs>0.5).sum())/len(probs) if len(probs)>0 else 0.0)
    else:
        score = float(probs.mean()) if len(probs)>0 else 0.0
    return score, res

def classify_user(score, threshold=0.005):
    if score < threshold:
        perc = (score / threshold) * 50
        label = "✅ Benign"
    else:
        perc = 50 + ((score - threshold) / (1 - threshold)) * 50
        label = "🚨 Suspicious"
    return perc, label

# -------- FastAPI --------
app = FastAPI()

def parse_whatsapp_text(file_content: str):
    """
    Parses WhatsApp exported text (new format with phone numbers)
    Example line:
    02/08/24, 10:27 am - +91 99054 36927: message text
    """
    user_msgs = {}
    pattern = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}(?:\s?[ap]m)? - (.*?): (.*)$")
    for line in file_content.splitlines():
        match = pattern.match(line)
        if match:
            user, msg = match.groups()
            user_msgs.setdefault(user.strip(), []).append(msg.strip())
    return user_msgs

def parse_telegram_json(file_content: str):
    try:
        data = json.loads(file_content)
        user_msgs = {}
        for m in data.get("messages", []):
            user = m.get("from") or m.get("sender_name")
            text = m.get("text")
            if isinstance(text, list):
                text = "".join([t.get("text", "") if isinstance(t, dict) else str(t) for t in text])
            if user and text:
                user_msgs.setdefault(user.strip(), []).append(text.strip())
        return user_msgs
    except json.JSONDecodeError:
        return {}

@app.post("/score_chat_file")
async def score_chat_file(file: UploadFile = File(...)):
    content = await file.read()
    content_str = content.decode("utf-8", errors="ignore")

    if file.filename.endswith(".txt"):
        grouped_msgs = parse_whatsapp_text(content_str)
    elif file.filename.endswith(".json"):
        grouped_msgs = parse_telegram_json(content_str)
    else:
        return {"error": "Unsupported file type."}

    results = {}
    for user, messages in grouped_msgs.items():
        score, details = score_user(messages, agg="hybrid")
        perc, label = classify_user(score, threshold=0.005)
        results[user] = {
            "score": score,
            "percentage": perc,
            "label": label,
            "details": details
        }

    return results
