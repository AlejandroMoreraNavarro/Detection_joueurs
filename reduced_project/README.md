# Détection et Suivi de Joueurs (Football / Rugby)

## 1. Objectif et contexte
Ce projet vise la **détection** (classe unique `person/player`) et le **suivi anonyme** (IDs persistants sans reconnaissance d'identité) de joueurs sur plans larges.
- **Cible :** Inférence locale sur CPU (Intel Core i7-1165G7, Windows/PowerShell).
- **Modèle :** YOLOv8n (`imgsz=640`).
- **Philosophie :** Simplicité et évaluation rigoureuse sur la vérité terrain (IDF1, HOTA, ID switches) via le dataset SportsMOT.

## 2. Architecture à deux environnements
Pour garantir une évaluation légère et éviter les conflits de dépendances :
- **`.venv` (Inférence & Rendu) :** `torch` CPU, `ultralytics`, `OpenCV`, `imageio-ffmpeg`. Utilisé pour l'export des pistes MOT (`scripts/track_export.py`) et le rendu vidéo (`scripts/render_tracks.py`). 
  - *Note :* FFmpeg n'étant pas dans le PATH, `imageio-ffmpeg` est utilisé pour l'encodage H.264.
- **`.venv-eval` (Évaluation) :** `TrackEval 1.3.0` (sans `ultralytics`). Dédié au calcul des métriques (`scripts/eval_tracking.py`) à partir des fichiers `.txt` et de la vérité terrain `gt/gt.txt` (15 séquences football de SportsMOT).

## 3. Statistiques de suivi (Benchmarks)
Mesures sur deux séquences représentatives (875 + 451 frames, 42 joueurs annotés au total) :

| Tracker | HOTA | DetA | AssA | IDF1 | IDSW | IDs créés | Vitesse (ms/f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ByteTrack** (défaut/conf 0.1) | 44.5 | 59.2 | 33.8 | 50.1 | 299 | 299 | ~54 - 123 |
| **ByteTrack** (buffer 90) | 44.4 | 59.1 | 33.6 | 50.4 | 337 | 284 | ~54 - 123 |
| **BoT-SORT** (sans Re-ID) | **53.1** | **65.2** | **43.5** | **57.4** | **196** | **231** | ~71 - 74 |

*Observation visuelle (v_iIxMOsCGH58_c013) :* ByteTrack crée 148 IDs contre 118 pour BoT-SORT (plus stable).

## 4. Prochaines pistes
- Définir des seuils cibles d'IDF1/HOTA.
- Évaluer le besoin d'un post-traitement hors ligne, d'un fine-tuning ou d'un tracker appris.

---

## Installation et Utilisation

### Setup
```powershell
# Environnement principal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# Environnement d'évaluation
python -m venv .venv-eval
.\.venv-eval\Scripts\Activate.ps1
python -m pip install numpy pandas scipy
# Suivre la procédure d'installation de TrackEval 1.3.0
```

### Exécution
```powershell
$env:PYTHONPATH="src"
# Export des pistes
python scripts/track_export.py --seq v_gQNyhv8y0QY_c013 --tracker botsort.yaml
# Pipeline de bout en bout (Export BoT-SORT -> Post-traitement -> Rendu vidéo)
python scripts/run_pipeline.py --seq v_iIxMOsCGH58_c013 --tracker botsort.yaml
# Évaluation (nécessite .venv-eval)
python scripts/eval_tracking.py
```
