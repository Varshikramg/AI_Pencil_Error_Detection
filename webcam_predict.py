import argparse
from pathlib import Path

import cv2

from sketch_core import compare_sketches, load_image, load_similarity_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a live pencil sketch against a reference image."
    )
    parser.add_argument("--reference", required=True, help="Path to the correct reference sketch.")
    parser.add_argument(
        "--model",
        default="",
        help="Optional trained Siamese model path for an additional structure score.",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference = load_image(Path(args.reference))
    similarity_model = load_similarity_model(Path(args.model)) if args.model else None

    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        print(f"Could not open camera index {args.camera_index}")
        return 1

    print("Camera started. Press 'c' to compare, 'q' to quit.")
    try:
        overlay = None
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Failed to read camera frame.")
                break

            display = frame.copy()
            if overlay is not None:
                overlay = cv2.resize(overlay, (display.shape[1], display.shape[0]))
                display = cv2.addWeighted(display, 0.5, overlay, 0.5, 0)

            cv2.putText(
                display,
                "Press c to check sketch | q to quit",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Pencil Sketch Error Detector", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                result = compare_sketches(reference, frame, similarity_model=similarity_model)
                overlay = result.overlay
                print(
                    f"Issues: {len(result.issues)} | "
                    f"Error area: {result.error_percent:.2f}% | "
                    f"Structure score: {result.structure_score:.3f}"
                )
                for issue in result.issues:
                    print(f"- {issue['label']} @ {issue['box']}")
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
