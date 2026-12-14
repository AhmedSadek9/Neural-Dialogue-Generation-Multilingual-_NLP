
import csv
import json
import random
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ARABIC_RESULTS = Path(
    "evaluation/mbart50_arabic/arabic_test_results.jsonl"
)

ENGLISH_RESULTS = Path(
    "evaluation/mbart50_english/english_test_results.jsonl"
)

OUTPUT_DIR = Path("evaluation/human_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "human_evaluation_100_samples.csv"

SAMPLES_PER_LANGUAGE = 50
RANDOM_SEED = 42


# ============================================================
# LOAD RESULTS
# ============================================================

def load_results(file_path, language):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Results file not found: {file_path}"
        )

    results = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)

            results.append({
                "language": language,
                "conversation_id": item.get("conversation_id", ""),
                "context": item.get("context", ""),
                "reference": item.get("reference", ""),
                "generated": item.get("generated", "")
            })

    return results


# ============================================================
# SAMPLE DATA
# ============================================================

def select_samples(results, language):

    if len(results) < SAMPLES_PER_LANGUAGE:
        raise ValueError(
            f"{language}: only {len(results)} results found."
        )

    random.seed(RANDOM_SEED)

    selected = random.sample(
        results,
        SAMPLES_PER_LANGUAGE
    )

    return selected


# ============================================================
# CREATE EVALUATION SHEET
# ============================================================

def create_evaluation_sheet():

    print("=" * 60)
    print("CREATING HUMAN EVALUATION SHEET")
    print("=" * 60)

    print("\nLoading Arabic results...")

    arabic_results = load_results(
        ARABIC_RESULTS,
        "Arabic"
    )

    print(f"Arabic samples available: {len(arabic_results)}")

    print("\nLoading English results...")

    english_results = load_results(
        ENGLISH_RESULTS,
        "English"
    )

    print(f"English samples available: {len(english_results)}")

    print("\nSelecting 50 samples from each language...")

    arabic_selected = select_samples(
        arabic_results,
        "Arabic"
    )

    english_selected = select_samples(
        english_results,
        "English"
    )

    all_samples = arabic_selected + english_selected

    # Shuffle rows to reduce ordering bias
    random.seed(RANDOM_SEED)
    random.shuffle(all_samples)

    # Evaluation columns
    fieldnames = [
        "Sample_ID",
        "Language",
        "Conversation_ID",
        "Context",
        "Reference_Response",
        "Generated_Response",
        "Relevance_1_to_5",
        "Coherence_1_to_5",
        "Language_Quality_1_to_5",
        "Conversational_Quality_1_to_5",
        "Comments"
    ]

    print("\nSaving CSV file...")

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for index, sample in enumerate(all_samples, start=1):

            writer.writerow({
                "Sample_ID": index,
                "Language": sample["language"],
                "Conversation_ID": sample["conversation_id"],
                "Context": sample["context"],
                "Reference_Response": sample["reference"],
                "Generated_Response": sample["generated"],
                "Relevance_1_to_5": "",
                "Coherence_1_to_5": "",
                "Language_Quality_1_to_5": "",
                "Conversational_Quality_1_to_5": "",
                "Comments": ""
            })

    print("\n" + "=" * 60)
    print("HUMAN EVALUATION SHEET CREATED")
    print("=" * 60)

    print(f"Arabic samples: {len(arabic_selected)}")
    print(f"English samples: {len(english_selected)}")
    print(f"Total samples: {len(all_samples)}")

    print(f"\nOutput file:\n{OUTPUT_FILE}")

    print("\nEvaluation criteria:")
    print("1. Relevance")
    print("2. Coherence")
    print("3. Language Quality")
    print("4. Conversational Quality")

    print("\nRating scale: 1 (Very Poor) to 5 (Excellent)")


if __name__ == "__main__":
    create_evaluation_sheet()
