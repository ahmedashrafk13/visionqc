"""Fill the README results section from results/<category>/metrics.json.

Usage:
    python -m src.report
"""
import json

from .config import PROJECT_ROOT, RESULTS_DIR

BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"


def build_table() -> str:
    rows = ["| Category | Model | ROC-AUC | F1 | Recall | Precision | ms/img |",
            "|---|---|---|---|---|---|---|"]
    found = False
    for metrics_file in sorted(RESULTS_DIR.glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        found = True
        for key, label in [("supervised", "🎓 Supervised (ResNet-18)"),
                           ("autoencoder", "🕵️ Autoencoder (good-only)")]:
            s = m[key]
            rows.append(
                f"| {m['category']} | {label} | **{s['roc_auc']:.3f}** | "
                f"{s['f1']:.3f} | {s['recall']:.3f} | {s['precision']:.3f} | "
                f"{s['ms_per_image']:.1f} |")
    if not found:
        return "Run the pipeline to generate results."
    return "\n".join(rows)


def main() -> None:
    readme = PROJECT_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        # README is hand-curated; just print the table for manual updates
        print(build_table())
        return
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + BEGIN + "\n" + build_table() + "\n" + END + tail,
                      encoding="utf-8")
    print("README results section updated.")


if __name__ == "__main__":
    main()
