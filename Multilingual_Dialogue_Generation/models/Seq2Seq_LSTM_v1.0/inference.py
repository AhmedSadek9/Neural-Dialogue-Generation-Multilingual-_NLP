"""Frozen Anees v1.0 Seq2Seq inference. Original definitions from notebook cells 14, 15 and 28."""
import os
import json
import math
import hashlib
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device(os.environ.get("SEQ2SEQ_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
final_config = json.loads((BASE_DIR / "final_selection.json").read_text(encoding="utf-8"))
config = final_config["architecture_config"]

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

assert sha256_file(BASE_DIR / "model_weights.pt") == "e7c6c433fe0142f47475807510192f7100ede65dd357290a8b5b36d3e98ec3d7"
assert sha256_file(BASE_DIR / "tokenizer.json") == config["tokenizer_sha256"]
tokenizer = Tokenizer.from_file(str(BASE_DIR / "tokenizer.json"))
VOCAB_SIZE = tokenizer.get_vocab_size()
PAD_ID, UNK_ID, BOS_ID, EOS_ID, AR_ID, EN_ID, SEP_ID = [tokenizer.token_to_id(t) for t in ("<pad>", "<unk>", "<bos>", "<eos>", "<ar>", "<en>", "<sep>")]
assert (PAD_ID, UNK_ID, BOS_ID, EOS_ID, AR_ID, EN_ID, SEP_ID) == tuple(range(7))
EMBED_DIM = config["embedding_dim"]
ENC_HIDDEN = config["encoder_hidden"]
DEC_HIDDEN = config["decoder_hidden"]
ATTN_DIM = config["attention_dim"]
DROPOUT = config["dropout"]
MAX_SRC_LEN = config["max_source_length"]
MAX_TGT_LEN = config["max_target_length"]
assert (VOCAB_SIZE, EMBED_DIM, ENC_HIDDEN, DEC_HIDDEN, ATTN_DIM, DROPOUT, MAX_SRC_LEN, MAX_TGT_LEN) == (8000, 128, 128, 256, 128, 0.2, 96, 48)
def truncate_ids(ids, limit, keep_end=False):

    if len(ids) <= limit:
        return ids

    ids = ids[-limit:] if keep_end else ids[:limit]

    # Avoid cutting a UTF-8 character in the middle
    while ids:

        decoded = tokenizer.decode(ids)

        if keep_end and decoded.startswith("\ufffd"):
            ids = ids[1:]

        elif not keep_end and decoded.endswith("\ufffd"):
            ids = ids[:-1]

        else:
            break

    return ids

def encode_source(context, message, language):

    lang_id = AR_ID if language == "ar" else EN_ID

    turns = context[-2:] + [message]

    ids = []

    for i, turn in enumerate(turns):

        if i > 0:
            ids.append(SEP_ID)

        ids.extend(tokenizer.encode(turn).ids)

    ids = truncate_ids(
        ids,
        MAX_SRC_LEN - 2,
        keep_end=True
    )

    return [lang_id] + ids + [EOS_ID]

class Seq2SeqAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM,
            padding_idx=PAD_ID
        )

        self.encoder = nn.LSTM(
            EMBED_DIM,
            ENC_HIDDEN,
            batch_first=True,
            bidirectional=True
        )

        self.decoder = nn.LSTM(
            EMBED_DIM,
            DEC_HIDDEN,
            batch_first=True
        )

        self.hidden_bridge = nn.Linear(
            ENC_HIDDEN * 2,
            DEC_HIDDEN
        )

        self.cell_bridge = nn.Linear(
            ENC_HIDDEN * 2,
            DEC_HIDDEN
        )

        self.enc_attention = nn.Linear(
            ENC_HIDDEN * 2,
            ATTN_DIM
        )

        self.dec_attention = nn.Linear(
            DEC_HIDDEN,
            ATTN_DIM
        )

        self.attention_score = nn.Linear(
            ATTN_DIM,
            1,
            bias=False
        )

        self.output = nn.Linear(
            DEC_HIDDEN + ENC_HIDDEN * 2,
            VOCAB_SIZE
        )

        self.dropout = nn.Dropout(DROPOUT)

    def encode(self, src, lengths):

        embedded = self.dropout(
            self.embedding(src)
        )

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, (hidden, cell) = self.encoder(
            packed
        )

        enc_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1)
        )

        hidden = torch.cat(
            [hidden[-2], hidden[-1]],
            dim=-1
        )

        cell = torch.cat(
            [cell[-2], cell[-1]],
            dim=-1
        )

        hidden = torch.tanh(
            self.hidden_bridge(hidden)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.cell_bridge(cell)
        ).unsqueeze(0)

        return enc_outputs, (hidden, cell)

    def attend(self, enc_outputs, dec_outputs, mask):

        enc = self.enc_attention(
            enc_outputs
        ).unsqueeze(1)

        dec = self.dec_attention(
            dec_outputs
        ).unsqueeze(2)

        scores = self.attention_score(
            torch.tanh(enc + dec)
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~mask.unsqueeze(1),
            float("-inf")
        )

        weights = torch.softmax(
            scores,
            dim=-1
        )

        context = torch.bmm(
            weights,
            enc_outputs
        )

        return context, weights

    def forward(self, src, lengths, tgt_input):

        enc_outputs, state = self.encode(
            src, lengths
        )

        dec_embedded = self.dropout(
            self.embedding(tgt_input)
        )

        dec_outputs, _ = self.decoder(
            dec_embedded,
            state
        )

        mask = src.ne(PAD_ID)

        context, weights = self.attend(
            enc_outputs,
            dec_outputs,
            mask
        )

        combined = torch.cat(
            [dec_outputs, context],
            dim=-1
        )

        logits = self.output(
            self.dropout(combined)
        )

        return logits

def get_banned_tokens(tokens, ngram_size=3):

    if ngram_size <= 0:
        return set()

    if len(tokens) < ngram_size - 1:
        return set()

    prefix = tuple(tokens[-(ngram_size - 1):])

    banned = set()

    for i in range(len(tokens) - ngram_size + 1):

        ngram = tuple(tokens[i:i + ngram_size])

        if ngram[:-1] == prefix:
            banned.add(ngram[-1])

    return banned

def beam_score(tokens, score, alpha):

    length = max(1, len(tokens) - 1)

    penalty = ((5 + length) / 6) ** alpha

    return score / penalty

@torch.inference_mode()
def decode_response(
    message,
    language,
    context=None,
    beam_width=1,
    no_repeat_ngram=0,
    alpha=0.0
):

    assert language in ["en", "ar"]

    context = context or []

    ids = encode_source(
        context, message, language
    )

    src = torch.tensor(
        [ids],
        dtype=torch.long,
        device=DEVICE
    )

    lengths = torch.tensor([len(ids)])

    enc_outputs, initial_state = model.encode(
        src, lengths
    )

    mask = src.ne(PAD_ID)

    blocked_ids = [
        PAD_ID, UNK_ID, BOS_ID,
        AR_ID, EN_ID, SEP_ID
    ]

    beams = [
        ([BOS_ID], 0.0, initial_state, False)
    ]

    for _ in range(MAX_TGT_LEN - 1):

        candidates = []

        for tokens, score, state, finished in beams:

            if finished:

                candidates.append(
                    (tokens, score, state, True)
                )

                continue

            current = torch.tensor(
                [[tokens[-1]]],
                device=DEVICE
            )

            embedded = model.embedding(current)

            dec_outputs, new_state = model.decoder(
                embedded, state
            )

            attended, _ = model.attend(
                enc_outputs,
                dec_outputs,
                mask
            )

            logits = model.output(
                torch.cat(
                    [dec_outputs, attended],
                    dim=-1
                )
            )[0, 0]

            log_probs = torch.log_softmax(
                logits, dim=-1
            )

            log_probs[blocked_ids] = float("-inf")

            banned = get_banned_tokens(
                tokens[1:],
                no_repeat_ngram
            )

            banned.discard(EOS_ID)

            if banned:
                log_probs[list(banned)] = float("-inf")

            values, indices = torch.topk(
                log_probs,
                beam_width
            )

            for value, index in zip(
                values.tolist(),
                indices.tolist()
            ):

                if not math.isfinite(value):
                    continue

                candidates.append((
                    tokens + [index],
                    score + value,
                    new_state,
                    index == EOS_ID
                ))

        if not candidates:
            break

        candidates.sort(
            key=lambda item: beam_score(
                item[0], item[1], alpha
            ),
            reverse=True
        )

        beams = candidates[:beam_width]

        if all(beam[3] for beam in beams):
            break

    best = max(
        beams,
        key=lambda item: beam_score(
            item[0], item[1], alpha
        )
    )

    generated_ids = [
        token for token in best[0][1:]
        if token != EOS_ID
    ]

    return {
        "response": tokenizer.decode(generated_ids),
        "token_count": len(generated_ids),
        "ended_with_eos": best[3]
    }
model = Seq2SeqAttention().to(DEVICE)
model.load_state_dict(torch.load(BASE_DIR / "model_weights.pt", map_location=DEVICE, weights_only=True), strict=True)
model.eval()
assert sum(p.numel() for p in model.parameters()) == final_config["parameter_count"] == 5984960
assert final_config["decoding_settings"] == {"beam_width": 4, "no_repeat_ngram": 3, "alpha": 0.6}

def generate(message, language, context=None):
    """Generate a response with the frozen configuration; context is chronological."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    if language not in ("ar", "en"):
        raise ValueError("language must be ar or en")
    if context is None:
        context = []
    if not isinstance(context, list) or not all(isinstance(t, str) for t in context):
        raise TypeError("context must be a list of strings")
    return decode_response(message, language, context[-2:], **final_config["decoding_settings"])
