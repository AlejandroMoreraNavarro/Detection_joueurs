"""Pipeline de suivi de bout en bout : Inférence/Export BoT-SORT -> Post-traitement -> Rendu vidéo H.264.

Usage :
  python scripts/run_pipeline.py --seq v_iIxMOsCGH58_c013 --tracker botsort.yaml
"""
import argparse
from collections import defaultdict
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

import sys
sys.path.append(str(Path(__file__).parent))
from postprocess_tracks import parse_mot_file, merge_tracklets
from render_tracks import find_img_dir, load_tracks, H264Writer, draw_panel


def main():
    parser = argparse.ArgumentParser(description="End-to-end tracking pipeline")
    parser.add_argument("--seq", required=True, help="Sequence name")
    parser.add_argument("--tracker", default="botsort.yaml", help="Tracker config YAML")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--max-gap", type=int, default=45, help="Max frame gap for tracklet merging")
    parser.add_argument("--max-dist", type=float, default=120.0, help="Max spatial distance (pixels)")
    args = parser.parse_args()

    print(f"=== Étape 1/3 : Export des pistes ({args.tracker}) pour {args.seq} ===")
    img1_dir = find_img_dir(args.seq)
    image_paths = sorted(list(img1_dir.glob("*.jpg")) + list(img1_dir.glob("*.png")))
    if not image_paths:
        print(f"Erreur : Aucune image trouvée dans {img1_dir}")
        return

    model_path = Path("models/yolov8n.pt")
    if not model_path.exists():
        model_path = "yolov8n.pt"
    model = YOLO(str(model_path))

    raw_dir = Path("outputs/tracks/pipeline_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / f"{args.seq}.txt"

    unique_ids_raw = set()
    lines = []
    start_time = time.time()

    for frame_idx, img_path in enumerate(image_paths, start=1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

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
                unique_ids_raw.add(track_id)
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                lines.append(f"{frame_idx},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")

    raw_file.write_text("".join(lines), encoding="utf-8")
    print(f"-> Pistes brutes écrites : {raw_file} ({len(unique_ids_raw)} IDs uniques)")

    print(f"=== Étape 2/3 : Post-traitement (fusion de tracklets) ===")
    post_dir = Path("outputs/tracks/pipeline_post")
    post_dir.mkdir(parents=True, exist_ok=True)
    post_file = post_dir / f"{args.seq}.txt"

    tracklets = parse_mot_file(raw_file)
    n_before = len(tracklets)
    merged = merge_tracklets(tracklets, max_gap=args.max_gap, max_dist=args.max_dist)
    n_after = len(merged)

    sorted_merged = sorted(merged.values(), key=lambda t: t["start_frame"])
    out_lines = []
    for new_id, info in enumerate(sorted_merged, start=1):
        for frame, box, rest in info["dets"]:
            x, y, w, h = box
            rest_str = ",".join(rest)
            out_lines.append(f"{frame},{new_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{rest_str}\n")

    out_lines.sort(key=lambda l: (int(l.split(",")[0]), int(l.split(",")[1])))
    post_file.write_text("".join(out_lines), encoding="utf-8")
    print(f"-> Pistes post-traitées : {post_file} (IDs : {n_before} -> {n_after})")

    print(f"=== Étape 3/3 : Rendu vidéo H.264 annoté ===")
    vid_dir = Path("outputs/videos")
    vid_dir.mkdir(parents=True, exist_ok=True)
    out_video = vid_dir / f"{args.seq}_pipeline.mp4"

    tracks = load_tracks(post_file)
    sample_img = cv2.imread(str(image_paths[0]))
    h, w = sample_img.shape[:2]

    writer = H264Writer(out_video, fps=25.0, size=(w, h))
    history = defaultdict(list)
    seen = set()

    for frame_idx, img_path in enumerate(image_paths, start=1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        dets = [(tid, x, y, width, height) for tid, x, y, width, height in tracks.get(frame_idx, [])]
        annotated = draw_panel(frame, dets, history, seen, f"Pipeline {args.seq}", trail=30)
        writer.write(annotated)

    writer.close()
    elapsed = time.time() - start_time
    print(f"-> Vidéo générée avec succès : {out_video}")
    print(f"Temps total pipeline : {elapsed:.1f}s ({elapsed / len(image_paths) * 1000:.1f} ms/frame)")


if __name__ == "__main__":
    main()
