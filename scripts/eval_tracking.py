"""Évalue des pistes MOT avec TrackEval. À lancer avec .venv-eval.

Usage : python scripts/eval_tracking.py --tracks-dir outputs/tracks/baseline
Affiche un tableau compact : HOTA, DetA, AssA, IDF1 (en %), IDSW, IDs créés, GT_IDs.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import trackeval

DEFAULT_SEQS = ["v_gQNyhv8y0QY_c013", "v_iIxMOsCGH58_c013"]
GT_ROOT = Path("data/sportsmot/dataset/train_extracted/train")
TRACKER_NAME = "tracker"  # nom interne, sans importance


def find_gt(seq: str) -> Path:
    path = GT_ROOT / seq / "gt" / "gt.txt"
    if path.exists():
        return path
    found = list(Path("data/sportsmot").rglob(f"{seq}/gt/gt.txt"))
    if not found:
        raise FileNotFoundError(f"gt.txt introuvable pour {seq}")
    return found[0]


def prepare_tree(tmp: Path, tracks_dir: Path, seqs: list[str]) -> Path:
    """Crée l'arborescence attendue par TrackEval (copies, ne modifie jamais les originaux)."""
    if tmp.exists():
        shutil.rmtree(tmp)
    gt_root = tmp / "gt"
    trk_root = tmp / "trackers" / TRACKER_NAME
    trk_root.mkdir(parents=True)
    for seq in seqs:
        src_gt = find_gt(seq)
        seq_dir = gt_root / seq
        (seq_dir / "gt").mkdir(parents=True)
        shutil.copy(src_gt, seq_dir / "gt" / "gt.txt")
        n_frames = max(int(line.split(",")[0]) for line in src_gt.read_text().splitlines() if line.strip())
        (seq_dir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimgDir=img1\nframeRate=25\n"
            f"seqLength={n_frames}\nimWidth=1280\nimHeight=720\nimExt=.jpg\n"
        )
        src_trk = tracks_dir / f"{seq}.txt"
        if not src_trk.exists():
            raise FileNotFoundError(f"Pistes introuvables : {src_trk}")
        shutil.copy(src_trk, trk_root / f"{seq}.txt")
    seqmap = tmp / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    return seqmap


def pick(res: dict, metric: str, key: str, mean: bool = False):
    """Lit res[metric][key] ; en cas d'échec, affiche les clés disponibles."""
    try:
        val = res[metric][key]
    except KeyError:
        print(f"[!] clé introuvable : {metric}/{key}. Clés de {metric} : {list(res.get(metric, {}))}")
        return float("nan")
    return float(np.mean(val)) if mean else float(val)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks-dir", default="outputs/tracks/baseline")
    parser.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    args = parser.parse_args()

    tmp = Path("outputs/eval_tmp")
    seqmap = prepare_tree(tmp, Path(args.tracks_dir), args.seqs)

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
                       OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False)

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        GT_FOLDER=str(tmp / "gt"),
        TRACKERS_FOLDER=str(tmp / "trackers"),
        OUTPUT_FOLDER=str(tmp / "output"),
        SEQMAP_FILE=str(seqmap),
        SEQ_TO_EVAL=args.seqs,
        TRACKERS_TO_EVAL=[TRACKER_NAME],
        SKIP_SPLIT_FOL=True,
        TRACKER_SUB_FOLDER="",
        OUTPUT_SUB_FOLDER="",
        PRINT_CONFIG=False,
    )

    # Count est ajouté automatiquement par TrackEval : ne pas le mettre dans la liste.
    quiet = {"PRINT_CONFIG": False}
    metrics = [trackeval.metrics.HOTA(quiet), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)]
    evaluator = trackeval.Evaluator(eval_config)
    out, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(dataset_config)], metrics)

    per_seq = out["MotChallenge2DBox"][TRACKER_NAME]
    rows = [(s, per_seq[s]["pedestrian"]) for s in args.seqs] + [("COMBINED", per_seq["COMBINED_SEQ"]["pedestrian"])]

    print(f"{'Séquence':<22}{'HOTA':>7}{'DetA':>7}{'AssA':>7}{'IDF1':>7}{'IDSW':>7}{'IDs':>6}{'GT_IDs':>7}")
    for name, r in rows:
        print(f"{name:<22}"
              f"{100 * pick(r, 'HOTA', 'HOTA', True):7.1f}"
              f"{100 * pick(r, 'HOTA', 'DetA', True):7.1f}"
              f"{100 * pick(r, 'HOTA', 'AssA', True):7.1f}"
              f"{100 * pick(r, 'Identity', 'IDF1'):7.1f}"
              f"{pick(r, 'CLEAR', 'IDSW'):7.0f}"
              f"{pick(r, 'Count', 'IDs'):6.0f}"
              f"{pick(r, 'Count', 'GT_IDs'):7.0f}")


if __name__ == "__main__":
    main()