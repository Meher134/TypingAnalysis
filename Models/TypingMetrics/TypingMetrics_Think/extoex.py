import os
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "app", "uploads")
OUTPUT_FILE = os.path.join(BASE_DIR, "app", "typing_dataset.xlsx")

def extract_features(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    print(f"Processing: {os.path.basename(filepath)}")
    print("Top-level keys:", list(data.keys()))

    # Support both "analysis_report" and "report"
    report = data.get("analysis_report")
    if not report:
        report = data.get("report")
        if report:
            print("Warning: Using 'report' instead of 'analysis_report'")

    if not report:
        raise ValueError("Missing both 'analysis_report' and 'report' keys")

    typing = report.get("typing_metrics", {})
    grammar = report.get("grammar_report", {})
    stylometry = report.get("stylometry_report", {})
    bursts = typing.get("typing_bursts", {})

    similarities = stylometry.get("semantic_similarities", [])
    if similarities:
        avg_similarity = sum(similarities) / len(similarities)
        std_similarity = (sum((x - avg_similarity) ** 2 for x in similarities) / len(similarities)) ** 0.5
    else:
        avg_similarity, std_similarity = None, None

    return {
        "total_words": typing.get("total_words"),
        "total_time_seconds": typing.get("total_time_seconds"),
        "avg_typing_time_per_word": typing.get("avg_typing_time_per_word"),
        "std_typing_time_per_word": typing.get("std_typing_time_per_word"),
        "avg_pause_before_word": typing.get("avg_pause_before_word"),
        "std_pause_before_word": typing.get("std_pause_before_word"),
        "total_backspaces": typing.get("total_backspaces"),
        "avg_backspaces_per_word": typing.get("avg_backspaces_per_word"),
        "typing_speed_wpm": typing.get("typing_speed_wpm"),
        "long_thinking_pauses": typing.get("long_thinking_pauses"),
        "total_bursts": bursts.get("total_bursts"),
        "avg_words_per_burst": bursts.get("avg_words_per_burst"),
        "longest_burst_length": bursts.get("longest_burst_length"),
        "grammar_issues": grammar.get("total_issues"),
        "total_sentences": stylometry.get("total_sentences"),
        "avg_sentence_length": stylometry.get("avg_sentence_length"),
        "avg_word_length": stylometry.get("avg_word_length"),
        "punctuation_count": stylometry.get("punctuation_count"),
        "lexical_diversity": stylometry.get("lexical_diversity"),
        "drift_score": stylometry.get("drift_score"),
        "avg_semantic_similarity": avg_similarity,
        "std_semantic_similarity": std_similarity,
        "interpretation": stylometry.get("interpretation"),
        "label": "thoughtful"
    }

def create_excel_dataset():
    records = []
    total_files = 0
    processed_files = 0

    print(f"\nScanning folder: {UPLOAD_DIR}\n")

    for fname in os.listdir(UPLOAD_DIR):
        if fname.endswith(".json"):
            total_files += 1
            try:
                filepath = os.path.join(UPLOAD_DIR, fname)
                features = extract_features(filepath)
                records.append(features)
                processed_files += 1
            except Exception as e:
                print(f"Error processing {fname}:\n{e}\n")

    print(f"\nSummary: Processed {processed_files} / {total_files} JSON files.\n")

    if records:
        df = pd.DataFrame(records)
        df.to_excel(OUTPUT_FILE, index=False)
        print(f"Dataset saved to: {OUTPUT_FILE}")
    else:
        print("sNo valid records found. Excel file was not created.")

if __name__ == "__main__":
    create_excel_dataset()
