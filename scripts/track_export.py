import argparse
from pathlib import Path
import time
import cv2
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', required=True, help='Sequence name')
    parser.add_argument('--tracker', default='bytetrack.yaml', help='Tracker config YAML')
    parser.add_argument('--out', default='outputs/tracks/baseline', help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    args = parser.parse_args()

    img1_dir = Path(f'data/sportsmot/dataset/train_extracted/train/{args.seq}/img1')
    if not img1_dir.exists():
        # Fallback search if path differs slightly
        candidates = list(Path('data/sportsmot').rglob(args.seq))
        for c in candidates:
            if (c / 'img1').exists():
                img1_dir = c / 'img1'
                break

    image_paths = sorted(list(img1_dir.glob('*.jpg')) + list(img1_dir.glob('*.png')))
    if not image_paths:
        print(f"Error: No images found in {img1_dir}")
        return

    model_path = Path('models/yolov8n.pt')
    if not model_path.exists():
        model_path = 'yolov8n.pt'
    model = YOLO(str(model_path))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.seq}.txt"

    unique_ids = set()
    frames_processed = 0
    start_time = time.time()

    lines = []
    for frame_idx, img_path in enumerate(image_paths, start=1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        frames_processed += 1

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            imgsz=640,
            conf=args.conf,
            device="cpu",
            tracker=args.tracker,
            verbose=False
        )[0]

        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy().astype(int)
            confidences = results.boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(boxes, track_ids, confidences):
                unique_ids.add(track_id)
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                lines.append(f"{frame_idx},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")

    with open(out_file, 'w', encoding='utf-8') as f:
        f.writelines(lines)

    elapsed = time.time() - start_time
    ms_per_frame = (elapsed * 1000.0) / max(frames_processed, 1)

    print(f"Sequence: {args.seq}")
    print(f"Number of frames: {frames_processed}")
    print(f"Number of unique IDs: {len(unique_ids)}")
    print(f"Total ms/frame: {ms_per_frame:.2f} ms")
    print(f"Saved tracks to {out_file}")

if __name__ == '__main__':
    main()
