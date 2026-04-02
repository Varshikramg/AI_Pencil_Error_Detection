import argparse
from pathlib import Path

import cv2

from sketch_core import compare_sketches, load_image, load_similarity_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a sketch image to a reference image.")
    parser.add_argument("--reference", required=True, help="Path to the correct reference sketch.")
    parser.add_argument("--image", required=True, help="Path to the sketch to evaluate.")
    parser.add_argument(
        "--model",
        default="",
        help="Optional trained Siamese model path for a structure similarity score.",
    )
    parser.add_argument(
        "--output",
        default="comparison_output.png",
        help="Where to save the red-highlighted overlay image.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference = load_image(Path(args.reference))
    sketch = load_image(Path(args.image))
    similarity_model = load_similarity_model(Path(args.model)) if args.model else None

    result = compare_sketches(reference, sketch, similarity_model=similarity_model)
    cv2.imwrite(args.output, result.overlay)

    print(f"Issues found: {len(result.issues)}")
    print(f"Error area: {result.error_percent:.2f}%")
    print(f"Structure score: {result.structure_score:.3f}")
    print(f"Overlay saved to: {Path(args.output).resolve()}")
    for issue in result.issues:
        print(f"- {issue['label']} @ {issue['box']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
