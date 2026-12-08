"""Export frozen Seq2Seq inference assets and verify against recorded test predictions. No training."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version

INFERENCE_SOURCE = '"""Frozen Anees v1.0 Seq2Seq inference. Original definitions from notebook cells 14, 15 and 28."""\nimport os\nimport json\nimport math\nimport hashlib\nfrom pathlib import Path\nimport torch\nimport torch.nn as nn\nfrom torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence\nfrom tokenizers import Tokenizer\n\nBASE_DIR = Path(__file__).resolve().parent\nDEVICE = torch.device(os.environ.get("SEQ2SEQ_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))\nfinal_config = json.loads((BASE_DIR / "final_selection.json").read_text(encoding="utf-8"))\nconfig = final_config["architecture_config"]\n\ndef sha256_file(path):\n    h = hashlib.sha256()\n    with path.open("rb") as f:\n        for block in iter(lambda: f.read(1024 * 1024), b""):\n            h.update(block)\n    return h.hexdigest()\n\nassert sha256_file(BASE_DIR / "model_weights.pt") == "e7c6c433fe0142f47475807510192f7100ede65dd357290a8b5b36d3e98ec3d7"\nassert sha256_file(BASE_DIR / "tokenizer.json") == config["tokenizer_sha256"]\ntokenizer = Tokenizer.from_file(str(BASE_DIR / "tokenizer.json"))\nVOCAB_SIZE = tokenizer.get_vocab_size()\nPAD_ID, UNK_ID, BOS_ID, EOS_ID, AR_ID, EN_ID, SEP_ID = [tokenizer.token_to_id(t) for t in ("<pad>", "<unk>", "<bos>", "<eos>", "<ar>", "<en>", "<sep>")]\nassert (PAD_ID, UNK_ID, BOS_ID, EOS_ID, AR_ID, EN_ID, SEP_ID) == tuple(range(7))\nEMBED_DIM = config["embedding_dim"]\nENC_HIDDEN = config["encoder_hidden"]\nDEC_HIDDEN = config["decoder_hidden"]\nATTN_DIM = config["attention_dim"]\nDROPOUT = config["dropout"]\nMAX_SRC_LEN = config["max_source_length"]\nMAX_TGT_LEN = config["max_target_length"]\nassert (VOCAB_SIZE, EMBED_DIM, ENC_HIDDEN, DEC_HIDDEN, ATTN_DIM, DROPOUT, MAX_SRC_LEN, MAX_TGT_LEN) == (8000, 128, 128, 256, 128, 0.2, 96, 48)\ndef truncate_ids(ids, limit, keep_end=False):\n\n    if len(ids) <= limit:\n        return ids\n\n    ids = ids[-limit:] if keep_end else ids[:limit]\n\n    # Avoid cutting a UTF-8 character in the middle\n    while ids:\n\n        decoded = tokenizer.decode(ids)\n\n        if keep_end and decoded.startswith("\\ufffd"):\n            ids = ids[1:]\n\n        elif not keep_end and decoded.endswith("\\ufffd"):\n            ids = ids[:-1]\n\n        else:\n            break\n\n    return ids\n\ndef encode_source(context, message, language):\n\n    lang_id = AR_ID if language == "ar" else EN_ID\n\n    turns = context[-2:] + [message]\n\n    ids = []\n\n    for i, turn in enumerate(turns):\n\n        if i > 0:\n            ids.append(SEP_ID)\n\n        ids.extend(tokenizer.encode(turn).ids)\n\n    ids = truncate_ids(\n        ids,\n        MAX_SRC_LEN - 2,\n        keep_end=True\n    )\n\n    return [lang_id] + ids + [EOS_ID]\n\nclass Seq2SeqAttention(nn.Module):\n\n    def __init__(self):\n\n        super().__init__()\n\n        self.embedding = nn.Embedding(\n            VOCAB_SIZE,\n            EMBED_DIM,\n            padding_idx=PAD_ID\n        )\n\n        self.encoder = nn.LSTM(\n            EMBED_DIM,\n            ENC_HIDDEN,\n            batch_first=True,\n            bidirectional=True\n        )\n\n        self.decoder = nn.LSTM(\n            EMBED_DIM,\n            DEC_HIDDEN,\n            batch_first=True\n        )\n\n        self.hidden_bridge = nn.Linear(\n            ENC_HIDDEN * 2,\n            DEC_HIDDEN\n        )\n\n        self.cell_bridge = nn.Linear(\n            ENC_HIDDEN * 2,\n            DEC_HIDDEN\n        )\n\n        self.enc_attention = nn.Linear(\n            ENC_HIDDEN * 2,\n            ATTN_DIM\n        )\n\n        self.dec_attention = nn.Linear(\n            DEC_HIDDEN,\n            ATTN_DIM\n        )\n\n        self.attention_score = nn.Linear(\n            ATTN_DIM,\n            1,\n            bias=False\n        )\n\n        self.output = nn.Linear(\n            DEC_HIDDEN + ENC_HIDDEN * 2,\n            VOCAB_SIZE\n        )\n\n        self.dropout = nn.Dropout(DROPOUT)\n\n    def encode(self, src, lengths):\n\n        embedded = self.dropout(\n            self.embedding(src)\n        )\n\n        packed = pack_padded_sequence(\n            embedded,\n            lengths.cpu(),\n            batch_first=True,\n            enforce_sorted=False\n        )\n\n        packed_outputs, (hidden, cell) = self.encoder(\n            packed\n        )\n\n        enc_outputs, _ = pad_packed_sequence(\n            packed_outputs,\n            batch_first=True,\n            total_length=src.size(1)\n        )\n\n        hidden = torch.cat(\n            [hidden[-2], hidden[-1]],\n            dim=-1\n        )\n\n        cell = torch.cat(\n            [cell[-2], cell[-1]],\n            dim=-1\n        )\n\n        hidden = torch.tanh(\n            self.hidden_bridge(hidden)\n        ).unsqueeze(0)\n\n        cell = torch.tanh(\n            self.cell_bridge(cell)\n        ).unsqueeze(0)\n\n        return enc_outputs, (hidden, cell)\n\n    def attend(self, enc_outputs, dec_outputs, mask):\n\n        enc = self.enc_attention(\n            enc_outputs\n        ).unsqueeze(1)\n\n        dec = self.dec_attention(\n            dec_outputs\n        ).unsqueeze(2)\n\n        scores = self.attention_score(\n            torch.tanh(enc + dec)\n        ).squeeze(-1)\n\n        scores = scores.masked_fill(\n            ~mask.unsqueeze(1),\n            float("-inf")\n        )\n\n        weights = torch.softmax(\n            scores,\n            dim=-1\n        )\n\n        context = torch.bmm(\n            weights,\n            enc_outputs\n        )\n\n        return context, weights\n\n    def forward(self, src, lengths, tgt_input):\n\n        enc_outputs, state = self.encode(\n            src, lengths\n        )\n\n        dec_embedded = self.dropout(\n            self.embedding(tgt_input)\n        )\n\n        dec_outputs, _ = self.decoder(\n            dec_embedded,\n            state\n        )\n\n        mask = src.ne(PAD_ID)\n\n        context, weights = self.attend(\n            enc_outputs,\n            dec_outputs,\n            mask\n        )\n\n        combined = torch.cat(\n            [dec_outputs, context],\n            dim=-1\n        )\n\n        logits = self.output(\n            self.dropout(combined)\n        )\n\n        return logits\n\ndef get_banned_tokens(tokens, ngram_size=3):\n\n    if ngram_size <= 0:\n        return set()\n\n    if len(tokens) < ngram_size - 1:\n        return set()\n\n    prefix = tuple(tokens[-(ngram_size - 1):])\n\n    banned = set()\n\n    for i in range(len(tokens) - ngram_size + 1):\n\n        ngram = tuple(tokens[i:i + ngram_size])\n\n        if ngram[:-1] == prefix:\n            banned.add(ngram[-1])\n\n    return banned\n\ndef beam_score(tokens, score, alpha):\n\n    length = max(1, len(tokens) - 1)\n\n    penalty = ((5 + length) / 6) ** alpha\n\n    return score / penalty\n\n@torch.inference_mode()\ndef decode_response(\n    message,\n    language,\n    context=None,\n    beam_width=1,\n    no_repeat_ngram=0,\n    alpha=0.0\n):\n\n    assert language in ["en", "ar"]\n\n    context = context or []\n\n    ids = encode_source(\n        context, message, language\n    )\n\n    src = torch.tensor(\n        [ids],\n        dtype=torch.long,\n        device=DEVICE\n    )\n\n    lengths = torch.tensor([len(ids)])\n\n    enc_outputs, initial_state = model.encode(\n        src, lengths\n    )\n\n    mask = src.ne(PAD_ID)\n\n    blocked_ids = [\n        PAD_ID, UNK_ID, BOS_ID,\n        AR_ID, EN_ID, SEP_ID\n    ]\n\n    beams = [\n        ([BOS_ID], 0.0, initial_state, False)\n    ]\n\n    for _ in range(MAX_TGT_LEN - 1):\n\n        candidates = []\n\n        for tokens, score, state, finished in beams:\n\n            if finished:\n\n                candidates.append(\n                    (tokens, score, state, True)\n                )\n\n                continue\n\n            current = torch.tensor(\n                [[tokens[-1]]],\n                device=DEVICE\n            )\n\n            embedded = model.embedding(current)\n\n            dec_outputs, new_state = model.decoder(\n                embedded, state\n            )\n\n            attended, _ = model.attend(\n                enc_outputs,\n                dec_outputs,\n                mask\n            )\n\n            logits = model.output(\n                torch.cat(\n                    [dec_outputs, attended],\n                    dim=-1\n                )\n            )[0, 0]\n\n            log_probs = torch.log_softmax(\n                logits, dim=-1\n            )\n\n            log_probs[blocked_ids] = float("-inf")\n\n            banned = get_banned_tokens(\n                tokens[1:],\n                no_repeat_ngram\n            )\n\n            banned.discard(EOS_ID)\n\n            if banned:\n                log_probs[list(banned)] = float("-inf")\n\n            values, indices = torch.topk(\n                log_probs,\n                beam_width\n            )\n\n            for value, index in zip(\n                values.tolist(),\n                indices.tolist()\n            ):\n\n                if not math.isfinite(value):\n                    continue\n\n                candidates.append((\n                    tokens + [index],\n                    score + value,\n                    new_state,\n                    index == EOS_ID\n                ))\n\n        if not candidates:\n            break\n\n        candidates.sort(\n            key=lambda item: beam_score(\n                item[0], item[1], alpha\n            ),\n            reverse=True\n        )\n\n        beams = candidates[:beam_width]\n\n        if all(beam[3] for beam in beams):\n            break\n\n    best = max(\n        beams,\n        key=lambda item: beam_score(\n            item[0], item[1], alpha\n        )\n    )\n\n    generated_ids = [\n        token for token in best[0][1:]\n        if token != EOS_ID\n    ]\n\n    return {\n        "response": tokenizer.decode(generated_ids),\n        "token_count": len(generated_ids),\n        "ended_with_eos": best[3]\n    }\nmodel = Seq2SeqAttention().to(DEVICE)\nmodel.load_state_dict(torch.load(BASE_DIR / "model_weights.pt", map_location=DEVICE, weights_only=True), strict=True)\nmodel.eval()\nassert sum(p.numel() for p in model.parameters()) == final_config["parameter_count"] == 5984960\nassert final_config["decoding_settings"] == {"beam_width": 4, "no_repeat_ngram": 3, "alpha": 0.6}\n\ndef generate(message, language, context=None):\n    """Generate a response with the frozen configuration; context is chronological."""\n    if not isinstance(message, str) or not message.strip():\n        raise ValueError("message must be a non-empty string")\n    if language not in ("ar", "en"):\n        raise ValueError("language must be ar or en")\n    if context is None:\n        context = []\n    if not isinstance(context, list) or not all(isinstance(t, str) for t in context):\n        raise TypeError("context must be a list of strings")\n    return decode_response(message, language, context[-2:], **final_config["decoding_settings"])\n'

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-model-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    final = args.final_model_dir.resolve()
    exp = final.parent
    weights = final / "model_weights.pt"
    selection = final / "final_selection.json"
    tokenizer_path = exp / "pilot_v1" / "tokenizer.json"
    benchmark_path = exp.parent / "shared_test_evaluation" / "test_generation_benchmark.jsonl"
    predictions_path = final / "test_evaluation" / "test_generated_responses.csv"
    config = json.loads(selection.read_text(encoding="utf-8"))
    assert config["selected_model"] == "tuned_lr_0.0003"
    assert config["selected_before_test_evaluation"] is True
    assert config["decoding_settings"] == {"beam_width": 4, "no_repeat_ngram": 3, "alpha": 0.6}
    assert sha256_file(weights) == "e7c6c433fe0142f47475807510192f7100ede65dd357290a8b5b36d3e98ec3d7"
    assert sha256_file(tokenizer_path) == config["architecture_config"]["tokenizer_sha256"]
    assert sha256_file(benchmark_path) == "7b9caed82de0982372a9163c9e7c79c7105af220cfab8e7f3e9f8f562fa2317e"
    print("Frozen weights, tokenizer and benchmark hashes: PASS", flush=True)
    print("Tokenizers version:", version("tokenizers"), flush=True)
    # Select fixed saved records for regression testing only; do not tune on these.
    with benchmark_path.open(encoding="utf-8") as f:
        benchmark = {r["sample_id"]: r for r in map(json.loads, f)}
    with predictions_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(benchmark) == 1000
    assert len({r["sample_id"] for r in rows}) == 1000
    assert {r["sample_id"] for r in rows} == set(benchmark)
    cases = []
    for lang in ("ar", "en"):
        subset = sorted((r for r in rows if r["language"] == lang), key=lambda r: r["sample_id"])
        assert len(subset) == 500
        for r in subset[:6]:
            b = benchmark[r["sample_id"]]
            assert b["language"] == lang and b["input"] == r["input"]
            assert r["model"] == config["selected_model"] and r["strategy"] == config["selected_decoding_strategy"]
            eos = r["ended_with_eos"].strip().lower()
            assert eos in ("true", "false", "1", "0")
            cases.append({"sample_id": r["sample_id"], "message": b["input"], "language": lang, "context": b["context"], "expected": {"response": r["prediction"], "token_count": int(r["generated_tokens"]), "ended_with_eos": eos in ("true", "1")}})
    export_dir = final / "standalone"
    export_dir.mkdir(exist_ok=True)
    compile(INFERENCE_SOURCE, "inference.py", "exec")
    # Verify in a local staging directory before publishing assets to Drive.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for src, name in [(weights, "model_weights.pt"), (selection, "final_selection.json"), (tokenizer_path, "tokenizer.json")]:
            shutil.copy2(src, stage / name)
            assert sha256_file(src) == sha256_file(stage / name)
        (stage / "inference.py").write_text(INFERENCE_SOURCE, encoding="utf-8")
        child = """import json, sys
from inference import generate
cases = json.load(sys.stdin)
print(json.dumps([generate(c['message'], c['language'], c['context']) for c in cases], ensure_ascii=True))
"""
        inputs = [{k: c[k] for k in ("message", "language", "context")} for c in cases]
        env = os.environ.copy()
        env["SEQ2SEQ_DEVICE"] = args.device
        proc = subprocess.run([sys.executable, "-c", child], input=json.dumps(inputs, ensure_ascii=True), cwd=stage, env=env, capture_output=True, encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(proc.stderr or proc.stdout)
        outputs = json.loads(proc.stdout)
        assert len(outputs) == len(cases)
        checks = []
        for c, actual in zip(cases, outputs):
            checks.append({"sample_id": c["sample_id"], "language": c["language"], "expected_response": c["expected"]["response"], "actual_response": actual["response"], "response_match": actual["response"] == c["expected"]["response"], "token_count_match": actual["token_count"] == c["expected"]["token_count"], "eos_match": actual["ended_with_eos"] == c["expected"]["ended_with_eos"], "exact_match": actual == c["expected"]})
        # Evidence stays outside the distributable standalone directory (held-out text).
        evidence = final / "export_verification"
        evidence.mkdir(exist_ok=True)
        with (evidence / "saved_prediction_parity.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(checks[0]))
            writer.writeheader(); writer.writerows(checks)
        matched = sum(c["exact_match"] for c in checks)
        print(f"Saved prediction parity: {matched}/{len(checks)}", flush=True)
        if matched != len(checks):
            raise RuntimeError("Parity mismatch. See export_verification/saved_prediction_parity.csv. No new standalone files published; do not tune on test cases.")
        (stage / "requirements.txt").write_text(f"torch=={version('torch').split('+')[0]}\ntokenizers=={version('tokenizers')}\n", encoding="utf-8")
        manifest = {"model_version": config["model_version"], "selected_model": config["selected_model"], "decoding_settings": config["decoding_settings"], "parameter_count": config["parameter_count"], "verification_device": args.device, "parity_cases": len(cases), "parity_matches": matched, "files": {p.name: {"sha256": sha256_file(p), "size_bytes": p.stat().st_size} for p in sorted(stage.iterdir()) if p.is_file()}}
        (stage / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for p in stage.iterdir():
            if not p.is_file():
                continue
            target = export_dir / p.name
            temporary = export_dir / (p.name + ".tmp")
            shutil.copy2(p, temporary)
            assert sha256_file(p) == sha256_file(temporary)
            os.replace(temporary, target)
            assert sha256_file(p) == sha256_file(target)
        print("Independent inference process: PASS")
        print("Export directory:", export_dir)
        print("Parity evidence:", evidence / "saved_prediction_parity.csv")
        print("Standalone export and parity: PASS")

if __name__ == "__main__":
    main()
