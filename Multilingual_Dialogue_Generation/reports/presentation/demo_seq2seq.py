"""Read-only live demonstration of Hana's frozen Seq2Seq adapter.
Run from the project root: python -B reports/presentation/demo_seq2seq.py
No training, export, dataset reads, or model writes are performed here.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

CASES = [
    ("English", "What do you usually do on weekends?", "en", []),
    ("Arabic", "ماذا تحب أن تفعل في عطلة نهاية الأسبوع؟", "ar", []),
    ("English with context", "What book would you recommend?", "en", ["I enjoy reading books.", "I especially like science fiction."]),
    ("Arabic with context", "ما نوع الكتب الذي تنصحني بقراءته؟", "ar", ["أنا أحب القراءة.", "أحب كتب الخيال العلمي."]),
]


def load_adapter(root):
    path = root / "models" / "Seq2Seq_LSTM_v1.0" / "adapter.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing adapter: {path}. Extract the complete model folder first.")
    os.environ["SEQ2SEQ_DEVICE"] = "cpu"
    spec = importlib.util.spec_from_file_location("hana_live_demo_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_response


def show(generate_response, title, message, language, context):
    print(f"\n--- {title} ({language}) ---")
    print("Context:", json.dumps(context, ensure_ascii=False))
    print("Input:", message)
    result = generate_response(message, language, context=context)
    required = {"response", "model_name", "generation_time_seconds", "token_count", "ended_with_eos"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise RuntimeError("Unexpected adapter response contract")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--interactive", action="store_true", help="After fixed examples, accept new inputs.")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    print("Loading frozen Seq2Seq on CPU...", flush=True)
    generate_response = load_adapter(args.root.resolve())
    print("Adapter loaded; generating actual outputs (not saved responses).")
    for case in CASES:
        show(generate_response, *case)
    print("\nFour calls completed. This is a demonstration, not a quality benchmark.")
    if args.interactive:
        while True:
            language = input("\nLanguage (en/ar, or q to quit): ").strip().lower()
            if language == "q":
                break
            if language not in ("ar", "en"):
                print("Choose en or ar.")
                continue
            message = input("Message: ").strip()
            if not message:
                print("Message cannot be empty.")
                continue
            history = []
            for i in range(2):
                turn = input(f"Prior turn {i + 1} (oldest first, Enter to finish): ").strip()
                if not turn:
                    break
                history.append(turn)
            show(generate_response, "Interactive", message, language, history)


if __name__ == "__main__":
    main()
