"""Post-traite les pistes MOT pour fusionner les tracklets non chevauchants.

Usage :
  python scripts/postprocess_tracks.py --in-dir outputs/tracks/botsort --out-dir outputs/tracks/botsort_post --max-gap 45 --max-dist 120
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np


def center(box):
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def parse_mot_file(path: Path):
    tracklets = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        frame = int(parts[0])
        tid = int(parts[1])
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        rest = parts[6:]
        if tid not in tracklets:
            tracklets[tid] = []
        tracklets[tid].append((frame, (x, y, w, h), rest))
    return tracklets


def merge_tracklets(tracklets, max_gap=45, max_dist=120.0):
    active = {}
    for tid, dets in tracklets.items():
        dets = sorted(dets, key=lambda x: x[0])
        active[tid] = {
            "id": tid,
            "dets": dets,
            "start_frame": dets[0][0],
            "end_frame": dets[-1][0],
            "start_box": dets[0][1],
            "end_box": dets[-1][1],
        }

    changed = True
    while changed:
        changed = False
        tids = list(active.keys())
        predecessors = []
        successors = []

        for tid in tids:
            if tid not in active:
                continue
            predecessors.append(tid)
            successors.append(tid)

        if not predecessors or not successors:
            break

        cost_matrix = []
        for p_id in predecessors:
            row = []
            p_end_f = active[p_id]["end_frame"]
            p_end_b = active[p_id]["end_box"]
            p_cx, p_cy = center(p_end_b)

            for s_id in successors:
                dist = float("inf")
                if p_id != s_id:
                    s_start_f = active[s_id]["start_frame"]
                    s_start_b = active[s_id]["start_box"]
                    s_cx, s_cy = center(s_start_b)
                    gap = s_start_f - p_end_f
                    if 0 < gap <= max_gap:
                        d = ((p_cx - s_cx) ** 2 + (p_cy - s_cy) ** 2) ** 0.5
                        if d <= max_dist:
                            dist = d
                row.append(dist)
            cost_matrix.append(row)

        cost_arr = np.array(cost_matrix)
        matched_preds = set()
        matched_succs = set()
        pairs = []

        flat_costs = []
        for r, p_id in enumerate(predecessors):
            for c, s_id in enumerate(successors):
                d = cost_arr[r, c]
                if d != float("inf"):
                    flat_costs.append((d, p_id, s_id))
        flat_costs.sort(key=lambda x: x[0])

        for d, p_id, s_id in flat_costs:
            if p_id not in matched_preds and s_id not in matched_succs and p_id != s_id:
                pairs.append((p_id, s_id))
                matched_preds.add(p_id)
                matched_succs.add(s_id)

        if pairs:
            merged_this_round = set()
            for p_id, s_id in pairs:
                if p_id in active and s_id in active and s_id not in merged_this_round and p_id not in merged_this_round:
                    active[p_id]["dets"].extend(active[s_id]["dets"])
                    active[p_id]["dets"] = sorted(active[p_id]["dets"], key=lambda x: x[0])
                    active[p_id]["end_frame"] = active[s_id]["end_frame"]
                    active[p_id]["end_box"] = active[s_id]["end_box"]
                    del active[s_id]
                    merged_this_round.add(s_id)
                    changed = True

    return active


def main():
    parser = argparse.ArgumentParser(description="Post-process MOT tracks by merging tracklets.")
    parser.add_argument("--in-dir", default="outputs/tracks/botsort", help="Input tracks directory")
    parser.add_argument("--out-dir", default="outputs/tracks/botsort_post", help="Output tracks directory")
    parser.add_argument("--max-gap", type=int, default=45, help="Max frame gap between tracklets")
    parser.add_argument("--max-dist", type=float, default=120.0, help="Max spatial distance (pixels)")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_dir.exists():
        print(f"Error: Input directory {in_dir} does not exist.")
        return

    print(f"{'Séquence':<25}{'IDs avant':>12}{'IDs après':>12}")
    for mot_file in sorted(in_dir.glob("*.txt")):
        tracklets = parse_mot_file(mot_file)
        n_before = len(tracklets)

        merged = merge_tracklets(tracklets, max_gap=args.max_gap, max_dist=args.max_dist)
        n_after = len(merged)

        # Re-index merged tracklets cleanly from 1 to N (sorted by start_frame)
        sorted_merged = sorted(merged.values(), key=lambda t: t["start_frame"])

        out_lines = []
        for new_id, info in enumerate(sorted_merged, start=1):
            for frame, box, rest in info["dets"]:
                x, y, w, h = box
                rest_str = ",".join(rest)
                out_lines.append(f"{frame},{new_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{rest_str}\n")

        def sort_key(line):
            parts = line.split(",")
            return (int(parts[0]), int(parts[1]))

        out_lines.sort(key=sort_key)

        out_file = out_dir / mot_file.name
        out_file.write_text("".join(out_lines), encoding="utf-8")

        print(f"{mot_file.stem:<25}{n_before:12d}{n_after:12d}")


if __name__ == "__main__":
    main()
