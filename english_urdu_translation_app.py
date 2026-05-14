import math
import os
import re
import unicodedata
from pathlib import Path
from typing import List, Optional

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template_string, request
from torch.nn.modules.normalization import LayerNorm


BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "umc005-corpus"
TRANSFORMER_CHECKPOINT = BASE_DIR / "english_urdu_transformer_best.pt"
LSTM_CHECKPOINT = BASE_DIR / "english_urdu_lstm_best.pt"
SRC_SPM_PREFIX = str(BASE_DIR / "english_bpe_tokenizer")
TGT_SPM_PREFIX = str(BASE_DIR / "urdu_bpe_tokenizer")

SRC_VOCAB_SIZE = 4000
TGT_VOCAB_SIZE = 4000
SRC_MAX_LEN = 110
TGT_MAX_LEN = 110

TRANSFORMER_D_MODEL = 384
TRANSFORMER_NUM_LAYERS = 4
TRANSFORMER_NUM_HEADS = 8
TRANSFORMER_D_FF = 1536
TRANSFORMER_DROPOUT = 0.2

LSTM_EMBED_DIM = 256
LSTM_HIDDEN_DIM = 512
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3

BEAM_SIZE = 4
LENGTH_PENALTY = 0.7

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_text(text: str, lowercase: bool = False) -> str:
    text = text.replace("\ufeff", "").strip()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower() if lowercase else text


def load_parallel_split(corpus_path: Path, split_name: str):
    en_path = corpus_path / f"{split_name}.en"
    ur_path = corpus_path / f"{split_name}.ur"

    with en_path.open("r", encoding="utf-8") as f:
        en_lines = f.readlines()
    with ur_path.open("r", encoding="utf-8") as f:
        ur_lines = f.readlines()

    cleaned_pairs = []
    for en_line, ur_line in zip(en_lines, ur_lines):
        en_text = normalize_text(en_line, lowercase=True)
        ur_text = normalize_text(ur_line, lowercase=False)
        if en_text and ur_text:
            cleaned_pairs.append((en_text, ur_text))

    src_texts = [pair[0] for pair in cleaned_pairs]
    tgt_texts = [pair[1] for pair in cleaned_pairs]
    return src_texts, tgt_texts


class SentencePieceVocabulary:
    def __init__(self, model_prefix: str):
        self.model_prefix = model_prefix
        self.model_file = f"{model_prefix}.model"
        self.processor = spm.SentencePieceProcessor()

    def load(self):
        self.processor.load(self.model_file)
        return self

    @property
    def pad_idx(self):
        return self.processor.pad_id()

    @property
    def unk_idx(self):
        return self.processor.unk_id()

    @property
    def bos_idx(self):
        return self.processor.bos_id()

    @property
    def eos_idx(self):
        return self.processor.eos_id()

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        token_ids = self.processor.encode(text, out_type=int)
        if max_len is not None:
            token_ids = token_ids[: max(0, max_len - 2)]
        return [self.bos_idx] + token_ids + [self.eos_idx]

    def decode(self, indices: List[int]) -> str:
        filtered = [
            int(idx)
            for idx in indices
            if int(idx) not in {self.pad_idx, self.bos_idx, self.eos_idx}
        ]
        if not filtered:
            return ""
        return self.processor.decode(filtered).strip()

    def __len__(self):
        return self.processor.get_piece_size()


def ensure_tokenizers():
    src_model = Path(f"{SRC_SPM_PREFIX}.model")
    tgt_model = Path(f"{TGT_SPM_PREFIX}.model")
    if src_model.exists() and tgt_model.exists():
        return

    train_en = []
    train_ur = []
    for corpus_name in ["bible", "quran"]:
        corpus_path = CORPUS_DIR / corpus_name
        split_train_en, split_train_ur = load_parallel_split(corpus_path, "train")
        train_en.extend(split_train_en)
        train_ur.extend(split_train_ur)

    src_corpus_path = BASE_DIR / "english_bpe_training_corpus.txt"
    tgt_corpus_path = BASE_DIR / "urdu_bpe_training_corpus.txt"

    if not src_model.exists():
        with src_corpus_path.open("w", encoding="utf-8") as f:
            for line in train_en:
                f.write(line + "\n")
        spm.SentencePieceTrainer.train(
            input=str(src_corpus_path),
            model_prefix=SRC_SPM_PREFIX,
            vocab_size=SRC_VOCAB_SIZE,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<PAD>",
            unk_piece="<UNK>",
            bos_piece="<SOS>",
            eos_piece="<EOS>",
            hard_vocab_limit=False,
            shuffle_input_sentence=True,
            input_sentence_size=min(len(train_en), 200000),
        )

    if not tgt_model.exists():
        with tgt_corpus_path.open("w", encoding="utf-8") as f:
            for line in train_ur:
                f.write(line + "\n")
        spm.SentencePieceTrainer.train(
            input=str(tgt_corpus_path),
            model_prefix=TGT_SPM_PREFIX,
            vocab_size=TGT_VOCAB_SIZE,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<PAD>",
            unk_piece="<UNK>",
            bos_piece="<SOS>",
            eos_piece="<EOS>",
            hard_vocab_limit=False,
            shuffle_input_sentence=True,
            input_sentence_size=min(len(train_ur), 200000),
        )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_length: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output, attention_weights

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.shape[0]
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(output)
        return output, attention_weights


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
                 d_ff: int = 2048, max_seq_length: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, self_attention_mask=None, cross_attention_mask=None):
        self_attn_output, _ = self.self_attention(x, x, x, self_attention_mask)
        x = self.norm1(x + self.dropout(self_attn_output))
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, cross_attention_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
                 d_ff: int = 2048, max_seq_length: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = LayerNorm(d_model)

    def forward(self, x, encoder_output, self_attention_mask=None, cross_attention_mask=None):
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x, encoder_output, self_attention_mask, cross_attention_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 512,
                 num_layers: int = 6, num_heads: int = 8, d_ff: int = 2048,
                 max_seq_length: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.encoder = Encoder(src_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_length, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_length, dropout)
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

    def generate_padding_mask(self, seq: torch.Tensor, pad_idx: int = 0):
        return (seq != pad_idx).unsqueeze(1).unsqueeze(2)

    def generate_causal_mask(self, seq_length: int):
        return torch.tril(torch.ones(seq_length, seq_length, device=device))

    def forward(self, src, tgt, src_pad_idx=0, tgt_pad_idx=0):
        src_mask = self.generate_padding_mask(src, src_pad_idx).to(src.device)
        tgt_mask = self.generate_padding_mask(tgt, tgt_pad_idx).to(tgt.device)
        causal_mask = self.generate_causal_mask(tgt.size(1)).unsqueeze(0).unsqueeze(0).to(tgt.device)
        tgt_self_mask = causal_mask * tgt_mask
        encoder_output = self.encoder(src, src_mask)
        decoder_output = self.decoder(tgt, encoder_output, tgt_self_mask, src_mask)
        return self.output_projection(decoder_output)


class LSTMEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(self, src, src_lens):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, cell) = self.lstm(packed)
        return hidden, cell


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_tokens, hidden, cell):
        embedded = self.dropout(self.embedding(input_tokens)).unsqueeze(1)
        decoder_output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.output_projection(decoder_output.squeeze(1))
        return logits, hidden, cell


class LSTMSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512,
                 num_layers: int = 2, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.tgt_vocab_size = tgt_vocab_size
        self.encoder = LSTMEncoder(src_vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_idx)
        self.decoder = LSTMDecoder(tgt_vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_idx)


def beam_search_decode(model, src, src_vocab, tgt_vocab, max_len=100, beam_size=4, length_penalty=0.7):
    model.eval()
    src = src.unsqueeze(0).to(device)
    src_mask = model.generate_padding_mask(src, src_vocab.pad_idx).to(device)

    with torch.no_grad():
        encoder_output = model.encoder(src, src_mask)

    beams = [([tgt_vocab.bos_idx], 0.0)]
    completed = []

    for _ in range(max_len):
        candidates = []
        for tokens, score in beams:
            if tokens[-1] == tgt_vocab.eos_idx:
                completed.append((tokens, score))
                candidates.append((tokens, score))
                continue

            tgt = torch.tensor([tokens], dtype=torch.long, device=device)
            tgt_mask = model.generate_padding_mask(tgt, tgt_vocab.pad_idx).to(device)
            causal_mask = model.generate_causal_mask(tgt.size(1)).unsqueeze(0).unsqueeze(0).to(device)
            tgt_self_mask = causal_mask * tgt_mask

            with torch.no_grad():
                decoder_output = model.decoder(tgt, encoder_output, tgt_self_mask, src_mask)
                logits = model.output_projection(decoder_output)[:, -1, :]
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)
            for log_prob, next_idx in zip(topk_log_probs.tolist(), topk_indices.tolist()):
                candidates.append((tokens + [next_idx], score + log_prob))

        beams = sorted(
            candidates,
            key=lambda item: item[1] / (len(item[0]) ** length_penalty),
            reverse=True,
        )[:beam_size]

        if all(tokens[-1] == tgt_vocab.eos_idx for tokens, _ in beams):
            break

    final_candidates = completed if completed else beams
    best_tokens, _ = max(
        final_candidates,
        key=lambda item: item[1] / (len(item[0]) ** length_penalty),
    )
    return best_tokens


def lstm_beam_search_decode(model, src, src_len, tgt_vocab, max_len=100, beam_size=4, length_penalty=0.7):
    model.eval()
    src = src.unsqueeze(0).to(device)
    src_len = torch.tensor([src_len], dtype=torch.long, device=device)

    with torch.no_grad():
        initial_hidden, initial_cell = model.encoder(src, src_len)

    beams = [([tgt_vocab.bos_idx], 0.0, initial_hidden, initial_cell)]
    completed = []

    for _ in range(max_len - 1):
        candidates = []
        for tokens, score, hidden, cell in beams:
            if tokens[-1] == tgt_vocab.eos_idx:
                completed.append((tokens, score))
                candidates.append((tokens, score, hidden, cell))
                continue

            input_tokens = torch.tensor([tokens[-1]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, next_hidden, next_cell = model.decoder(input_tokens, hidden, cell)
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)
            for log_prob, next_idx in zip(topk_log_probs.tolist(), topk_indices.tolist()):
                candidates.append((tokens + [next_idx], score + log_prob, next_hidden, next_cell))

        beams = sorted(
            candidates,
            key=lambda item: item[1] / (len(item[0]) ** length_penalty),
            reverse=True,
        )[:beam_size]

        if all(tokens[-1] == tgt_vocab.eos_idx for tokens, _, _, _ in beams):
            break

    final_candidates = completed if completed else [(tokens, score) for tokens, score, _, _ in beams]
    best_tokens, _ = max(
        final_candidates,
        key=lambda item: item[1] / (len(item[0]) ** length_penalty),
    )
    return best_tokens


class TranslationService:
    def __init__(self):
        ensure_tokenizers()
        self.src_vocab = SentencePieceVocabulary(SRC_SPM_PREFIX).load()
        self.tgt_vocab = SentencePieceVocabulary(TGT_SPM_PREFIX).load()
        self.transformer_max_len = min(SRC_MAX_LEN, TGT_MAX_LEN)
        self.transformer = self._load_transformer()
        self.lstm = self._load_lstm()

    def _score_transformer_head_count(self, state_dict, num_heads):
        d_model = state_dict["encoder.embedding.weight"].shape[1]
        d_ff = state_dict["encoder.layers.0.ffn.linear1.weight"].shape[0]
        num_layers = max(int(k.split(".")[2]) for k in state_dict if k.startswith("encoder.layers.")) + 1
        max_seq_length = state_dict["encoder.positional_encoding.pe"].shape[1]

        model = Transformer(
            src_vocab_size=len(self.src_vocab),
            tgt_vocab_size=len(self.tgt_vocab),
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_length=max_seq_length,
            dropout=0.0,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        eval_pairs = []
        for corpus_name in ["bible", "quran"]:
            corpus_path = CORPUS_DIR / corpus_name
            try:
                src_texts, tgt_texts = load_parallel_split(corpus_path, "dev")
                eval_pairs.extend(list(zip(src_texts[:2], tgt_texts[:2])))
            except FileNotFoundError:
                continue

        criterion = nn.CrossEntropyLoss(ignore_index=self.tgt_vocab.pad_idx)
        total_loss = 0.0
        total_count = 0

        with torch.no_grad():
            for src_text, tgt_text in eval_pairs:
                src_ids = self.src_vocab.encode(src_text, max_len=max_seq_length)
                tgt_ids = self.tgt_vocab.encode(tgt_text, max_len=max_seq_length)
                if len(tgt_ids) < 2:
                    continue

                src = torch.tensor([src_ids], dtype=torch.long, device=device)
                tgt = torch.tensor([tgt_ids], dtype=torch.long, device=device)
                output = model(
                    src,
                    tgt[:, :-1],
                    src_pad_idx=self.src_vocab.pad_idx,
                    tgt_pad_idx=self.tgt_vocab.pad_idx,
                )
                loss = criterion(output.reshape(-1, len(self.tgt_vocab)), tgt[:, 1:].reshape(-1))
                total_loss += float(loss.item())
                total_count += 1

        return total_loss / total_count if total_count > 0 else float("inf")

    def _load_transformer(self):
        state_dict = torch.load(TRANSFORMER_CHECKPOINT, map_location=device)
        d_model = state_dict["encoder.embedding.weight"].shape[1]
        d_ff = state_dict["encoder.layers.0.ffn.linear1.weight"].shape[0]
        num_layers = max(int(k.split(".")[2]) for k in state_dict if k.startswith("encoder.layers.")) + 1
        checkpoint_max_seq_length = state_dict["encoder.positional_encoding.pe"].shape[1]

        candidate_heads = [head for head in (2, 4, 8, 16) if d_model % head == 0]
        best_num_heads = candidate_heads[0]
        best_score = None
        for candidate in candidate_heads:
            try:
                score = self._score_transformer_head_count(state_dict, candidate)
                if best_score is None or score < best_score:
                    best_score = score
                    best_num_heads = candidate
            except Exception:
                continue

        self.transformer_max_len = checkpoint_max_seq_length
        model = Transformer(
            src_vocab_size=len(self.src_vocab),
            tgt_vocab_size=len(self.tgt_vocab),
            d_model=d_model,
            num_layers=num_layers,
            num_heads=best_num_heads,
            d_ff=d_ff,
            max_seq_length=checkpoint_max_seq_length,
            dropout=0.0,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def _load_lstm(self):
        state_dict = torch.load(LSTM_CHECKPOINT, map_location=device)
        embed_dim = state_dict["encoder.embedding.weight"].shape[1]
        hidden_dim = state_dict["encoder.lstm.weight_hh_l0"].shape[1]
        num_layers = max(int(k.rsplit("l", 1)[1]) for k in state_dict if k.startswith("encoder.lstm.weight_ih_l")) + 1
        model = LSTMSeq2Seq(
            src_vocab_size=len(self.src_vocab),
            tgt_vocab_size=len(self.tgt_vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=0.0,
            pad_idx=self.tgt_vocab.pad_idx,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def translate_transformer(self, text: str) -> str:
        normalized = normalize_text(text, lowercase=True)
        encoded = self.src_vocab.encode(normalized, max_len=self.transformer_max_len)
        src_tensor = torch.tensor(encoded, dtype=torch.long)
        pred_tokens = beam_search_decode(
            self.transformer,
            src_tensor,
            self.src_vocab,
            self.tgt_vocab,
            max_len=self.transformer_max_len,
            beam_size=BEAM_SIZE,
            length_penalty=LENGTH_PENALTY,
        )
        return self.tgt_vocab.decode(pred_tokens)

    def translate_lstm(self, text: str) -> str:
        normalized = normalize_text(text, lowercase=True)
        encoded = self.src_vocab.encode(normalized, max_len=SRC_MAX_LEN)
        src_tensor = torch.tensor(encoded, dtype=torch.long)
        pred_tokens = lstm_beam_search_decode(
            self.lstm,
            src_tensor,
            src_len=len(encoded),
            tgt_vocab=self.tgt_vocab,
            max_len=TGT_MAX_LEN,
            beam_size=BEAM_SIZE,
            length_penalty=LENGTH_PENALTY,
        )
        return self.tgt_vocab.decode(pred_tokens)

    def translate(self, text: str, model_name: str) -> str:
        if model_name == "lstm":
            return self.translate_lstm(text)
        return self.translate_transformer(text)


service = TranslationService()
app = Flask(__name__)


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>English to Urdu Translator</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --panel: #ffffff;
      --line: #dbe3f0;
      --text: #142033;
      --muted: #627188;
      --accent: #1f6feb;
      --user: #ffffff;
      --bot: #eef8ef;
      --bot-line: #bedfbe;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at top left, #dce9ff 0, transparent 28%),
        radial-gradient(circle at top right, #e6f7e8 0, transparent 24%),
        var(--bg);
      color: var(--text);
      font-family: "Segoe UI", Tahoma, sans-serif;
    }
    .shell {
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 24px;
    }
    .app {
      width: min(980px, 100%);
      background: rgba(255,255,255,0.72);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(219,227,240,0.9);
      border-radius: 28px;
      box-shadow: 0 18px 50px rgba(20,32,51,0.08);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .header {
      padding: 22px 24px 14px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.85);
    }
    .title {
      margin: 0;
      font-size: 26px;
      font-weight: 700;
    }
    .subtitle {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 14px;
    }
    .toolbar {
      display: flex;
      gap: 12px;
      align-items: center;
      margin-top: 16px;
      flex-wrap: wrap;
    }
    select, button, textarea {
      font: inherit;
    }
    select {
      padding: 10px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--text);
    }
    .clear-btn {
      padding: 10px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--text);
      cursor: pointer;
    }
    .history {
      padding: 22px;
      flex: 1;
      overflow-y: auto;
      min-height: 58vh;
    }
    .empty {
      max-width: 720px;
      margin: 40px auto;
      text-align: center;
      color: var(--muted);
      line-height: 1.6;
      padding: 28px;
      border: 1px dashed var(--line);
      border-radius: 20px;
      background: rgba(255,255,255,0.6);
    }
    .turn {
      margin-bottom: 24px;
    }
    .bubble {
      max-width: 84%;
      padding: 16px 18px;
      border-radius: 20px;
      border: 1px solid var(--line);
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .user {
      margin-right: auto;
      background: var(--user);
      text-align: left;
      border-top-left-radius: 8px;
    }
    .bot {
      margin-left: auto;
      margin-top: 10px;
      background: var(--bot);
      border-color: var(--bot-line);
      text-align: right;
      direction: rtl;
      font-size: 18px;
      border-top-right-radius: 8px;
    }
    .label {
      display: block;
      margin-bottom: 6px;
      font-size: 12px;
      color: var(--muted);
      direction: ltr;
      text-align: left;
    }
    .bot .label {
      color: #3d6a42;
      text-align: right;
      direction: rtl;
    }
    .composer {
      padding: 18px 22px 22px;
      border-top: 1px solid var(--line);
      background: rgba(255,255,255,0.9);
    }
    .composer-box {
      display: flex;
      gap: 14px;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      resize: none;
      min-height: 64px;
      max-height: 180px;
      padding: 16px 18px;
      border-radius: 20px;
      border: 1px solid var(--line);
      outline: none;
      background: #fff;
      color: var(--text);
    }
    textarea:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(31,111,235,0.14);
    }
    .send-btn {
      min-width: 118px;
      height: 58px;
      border: none;
      border-radius: 18px;
      background: linear-gradient(135deg, #1f6feb, #0f9d58);
      color: #fff;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 10px 24px rgba(31,111,235,0.22);
    }
    .status {
      margin-top: 10px;
      min-height: 20px;
      font-size: 13px;
      color: var(--muted);
    }
    @media (max-width: 720px) {
      .shell { padding: 10px; }
      .app { border-radius: 20px; }
      .bubble { max-width: 100%; }
      .composer-box { flex-direction: column; }
      .send-btn { width: 100%; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="app">
      <div class="header">
        <h1 class="title">English to Urdu Translator</h1>
        <p class="subtitle">Type English on the left, get Urdu below on the right, and keep the conversation history visible.</p>
        <div class="toolbar">
          <select id="model">
            <option value="transformer">Transformer</option>
            <option value="lstm">LSTM</option>
          </select>
          <button class="clear-btn" id="clearBtn" type="button">Clear History</button>
        </div>
      </div>

      <div class="history" id="history">
        <div class="empty" id="emptyState">
          Enter an English sentence below and press Enter or click Translate.
        </div>
      </div>

      <div class="composer">
        <div class="composer-box">
          <textarea id="message" placeholder="Enter English text and press Enter..."></textarea>
          <button class="send-btn" id="sendBtn" type="button">Translate</button>
        </div>
        <div class="status" id="status"></div>
      </div>
    </div>
  </div>

  <script>
    const historyEl = document.getElementById('history');
    const emptyStateEl = document.getElementById('emptyState');
    const messageEl = document.getElementById('message');
    const modelEl = document.getElementById('model');
    const sendBtnEl = document.getElementById('sendBtn');
    const clearBtnEl = document.getElementById('clearBtn');
    const statusEl = document.getElementById('status');

    const turns = [];

    function renderHistory() {
      historyEl.innerHTML = '';
      if (!turns.length) {
        historyEl.appendChild(emptyStateEl);
        return;
      }

      turns.forEach(turn => {
        const wrap = document.createElement('div');
        wrap.className = 'turn';

        const user = document.createElement('div');
        user.className = 'bubble user';
        user.innerHTML = `<span class="label">English</span>${escapeHtml(turn.source)}`;

        const bot = document.createElement('div');
        bot.className = 'bubble bot';
        bot.innerHTML = `<span class="label">Urdu (${escapeHtml(turn.modelLabel)})</span>${escapeHtml(turn.translation)}`;

        wrap.appendChild(user);
        wrap.appendChild(bot);
        historyEl.appendChild(wrap);
      });

      historyEl.scrollTop = historyEl.scrollHeight;
    }

    function escapeHtml(text) {
      const div = document.createElement('div');
      div.textContent = text;
      return div.innerHTML;
    }

    async function sendMessage() {
      const text = messageEl.value.trim();
      const model = modelEl.value;
      const modelLabel = modelEl.options[modelEl.selectedIndex].text;

      if (!text) return;

      sendBtnEl.disabled = true;
      statusEl.textContent = 'Translating...';

      try {
        const response = await fetch('/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, model })
        });

        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Translation failed');
        }

        turns.push({
          source: text,
          translation: data.translation,
          modelLabel
        });
        messageEl.value = '';
        renderHistory();
        statusEl.textContent = '';
      } catch (error) {
        statusEl.textContent = error.message;
      } finally {
        sendBtnEl.disabled = false;
        messageEl.focus();
      }
    }

    sendBtnEl.addEventListener('click', sendMessage);
    clearBtnEl.addEventListener('click', () => {
      turns.length = 0;
      renderHistory();
      statusEl.textContent = '';
      messageEl.focus();
    });
    messageEl.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
      }
    });
    renderHistory();
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/translate", methods=["POST"])
def translate():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    model_name = (payload.get("model") or "transformer").strip().lower()

    if not text:
        return jsonify({"error": "Please enter English text."}), 400

    try:
        translation = service.translate(text, model_name)
        return jsonify({"translation": translation})
    except Exception as exc:
        return jsonify({"error": f"Translation error: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
