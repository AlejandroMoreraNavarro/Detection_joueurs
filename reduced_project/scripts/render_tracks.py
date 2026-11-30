"""Génère une vidéo annotée (boîtes, ID, traînées) à partir de pistes au format MOT.

Ne relance pas le détecteur : lit seulement les images de la séquence et les fichiers de pistes.
À lancer avec le .venv principal (OpenCV).

Exemples :
  python scripts/render_tracks.py --seq v_gQNyhv8y0QY_c013 --tracks-dir outputs/tracks/botsort
  python scripts/render_tracks.py --seq v_gQNyhv8y0QY_c013 --tracks-dir outputs/tracks/baseline outputs/tracks/botsort
(avec 2 dossiers : comparaison côte à côte)
"""
import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMG_ROOT = Path("data/sportsmot/dataset/train_extracted/train")


def find_img_dir(seq: str) -> Path:
    d = IMG_ROOT / seq / "img1"
    if d.exists():
        return d
    found = list(Path("data/sportsmot").rglob(f"{seq}/img1"))
    if not found:
        raise FileNotFoundError(f"Dossier img1 introuvable pour {seq}")
    return found[0]


def load_tracks(path: Path) -> dict:
    """frame -> liste de (id, x, y, w, h). Format MOT : frame,id,x,y,w,h,..."""
    tracks = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            p = line.split(",")
            tracks[int(p[0])].append((int(p[1]), *map(float, p[2:6])))
    return tracks


def color(track_id: int) -> tuple:
    rng = np.random.default_rng(track_id)  # couleur stable pour un même ID
    return tuple(int(c) for c in rng.integers(60, 255, 3))


class H264Writer:
    """Écrit une vidéo H.264 (étiquette avc1). FFmpeg d'abord, encodeur OpenCV avc1 en repli.

    Ne produit jamais de mp4v : si aucun encodeur H.264 n'est disponible, le script s'arrête.
    """

    def __init__(self, path: Path, fps: float, size: tuple, ffmpeg_path: str | None = None):
        w, h = size
        self.size = (w - w % 2, h - h % 2)  # yuv420p exige des dimensions paires
        exe = ffmpeg_path or shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                exe = None
        self.proc = None
        self.cv = None
        if exe:
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{self.size[0]}x{self.size[1]}", "-r", str(fps), "-i", "-", "-an",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-tag:v", "avc1",
                   "-movflags", "+faststart", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, self.size)
            if not vw.isOpened():
                sys.exit("Aucun encodeur H.264 (avc1) disponible : ajoute FFmpeg au PATH "
                         "ou passe --ffmpeg <chemin\\ffmpeg.exe>. Pas de repli en mp4v.")
            self.cv = vw

    def write(self, frame) -> None:
        frame = np.ascontiguousarray(frame[: self.size[1], : self.size[0]])
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                sys.exit("FFmpeg a échoué pendant l'encodage.")
        else:
            self.cv.release()


def draw_panel(img, dets, history, seen, label, trail):
    out = img.copy()
    for tid, x, y, w, h in dets:
        c = color(tid)
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        cv2.putText(out, str(tid), (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
        history[tid].append(((x1 + x2) // 2, y2))
        history[tid] = history[tid][-trail:]
        pts = history[tid]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(out, a, b, c, 1, cv2.LINE_AA)
        seen.add(tid)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    hud = f"{label} | IDs actifs : {len(dets)} | IDs crees depuis le debut : {len(seen)}"
    cv2.putText(out, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tracks-dir", nargs="+", required=True)
    ap.add_argument("--start", type=int, default=1, help="première frame (numérotée depuis 1)")
    ap.add_argument("--max-frames", type=int, default=375, help="375 = 15 s à 25 fps")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--trail", type=int, default=30, help="longueur des traînées (frames)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ffmpeg", default=None, help="chemin de ffmpeg.exe si absent du PATH")
    args = ap.parse_args()

    img_dir = find_img_dir(args.seq)
    dirs = [Path(d) for d in args.tracks_dir]
    all_tracks = [load_tracks(d / f"{args.seq}.txt") for d in dirs]
    labels = [d.name for d in dirs]
    histories = [defaultdict(list) for _ in dirs]
    seens = [set() for _ in dirs]

    out_path = Path(args.out or f"outputs/videos/{args.seq}_{'_vs_'.join(labels)}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    last = args.start + args.max_frames
    for f in range(args.start, last):
        img = cv2.imread(str(img_dir / f"{f:06d}.jpg"))
        if img is None:
            break
        panels = [draw_panel(img, t.get(f, []), h, s, lab, args.trail)
                  for t, h, s, lab in zip(all_tracks, histories, seens, labels)]
        if len(panels) > 1:  # côte à côte, réduit pour garder une largeur raisonnable
            panels = [cv2.resize(p, (960, int(p.shape[0] * 960 / p.shape[1]))) for p in panels]
        frame = np.hstack(panels)
        if writer is None:
            h, w = frame.shape[:2]
            writer = H264Writer(out_path, args.fps, (w, h), args.ffmpeg)
        writer.write(frame)
    if writer is None:
        raise SystemExit("Aucune image lue : vérifie --seq et --start.")
    writer.close()
    print(f"Vidéo écrite : {out_path}")
    for lab, s in zip(labels, seens):
        print(f"{lab} : {len(s)} IDs créés sur {args.max_frames} frames")


if __name__ == "__main__":
    main()