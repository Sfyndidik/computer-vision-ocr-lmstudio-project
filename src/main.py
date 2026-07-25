import csv
import os
from pathlib import Path

from dotenv import load_dotenv

from dataset_utils import get_test_pairs
from cer_metric import cer
from lmstudio_client import LMStudioOCR

def main():
    load_dotenv()

    base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    model = os.getenv("LMSTUDIO_MODEL", "").strip()
    dataset_dir = Path(os.getenv("DATASET_DIR", "dataset"))
    limit = int(os.getenv("LIMIT", "100"))
    timeout = int(os.getenv("REQUEST_TIMEOUT", "120"))

    if not model or model == "YOUR_LOADED_VLM_MODEL_NAME":
        raise SystemExit(
            "ERROR: LMSTUDIO_MODEL belum dikonfigurasi. "
            "Isi nama model VLM yang sedang di-load di LM Studio pada file .env."
        )

    pairs = get_test_pairs(dataset_dir)

    if not pairs:
        raise SystemExit(
            "ERROR: Tidak ditemukan gambar test. "
            "Periksa dataset/images/test."
        )

    if limit > 0:
        pairs = pairs[:limit]

    print("=" * 60)
    print("COMPUTER VISION OCR EVALUATION")
    print("=" * 60)
    print(f"Dataset : {dataset_dir}")
    print(f"Images  : {len(pairs)}")
    print(f"Model   : {model}")
    print()

    ocr = LMStudioOCR(base_url, model, timeout)

    results = []
    total_cer = 0.0
    exact_matches = 0

    for index, (image_path, ground_truth) in enumerate(pairs, start=1):
        print(f"[{index}/{len(pairs)}] Processing {image_path.name}")
        print(f"Ground Truth : {ground_truth}")

        try:
            prediction = ocr.predict(image_path)
            score = cer(ground_truth, prediction)
        except Exception as exc:
            print(f"ERROR: {exc}")
            prediction = ""
            score = 1.0 if ground_truth else 0.0

        if prediction == ground_truth:
            exact_matches += 1

        total_cer += score

        print(f"Prediction   : {prediction}")
        print(f"CER          : {score:.4f}")
        print("-" * 60)

        results.append({
            "image": image_path.name,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "CER_score": round(score, 6),
        })

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    output_file = results_dir / "results.csv"

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "ground_truth", "prediction", "CER_score"],
        )
        writer.writeheader()
        writer.writerows(results)

    average_cer = total_cer / len(results)

    print()
    print("=" * 60)
    print("OCR EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Total Images : {len(results)}")
    print(f"Average CER  : {average_cer:.4f}")
    print(f"Exact Match  : {exact_matches}/{len(results)}")
    print(f"Accuracy     : {exact_matches / len(results) * 100:.2f}%")
    print(f"CSV Output   : {output_file}")
    print("=" * 60)

if __name__ == "__main__":
    main()
