# Détection et Suivi de Joueurs (Football / Rugby)

## Pipeline de Suivi End-to-End
1. **Export BoT-SORT (`scripts/run_pipeline.py`) :** YOLOv8n (`imgsz=640`, classe `person`) + BoT-SORT (`configs/botsort.yaml`, sans Re-ID) par frame.
2. **Post-traitement (`scripts/postprocess_tracks.py`) :** Fusion des tracklets non chevauchants par écart temporel max (45 frames) et distance spatiale max (120 px), puis réindexation propre de 1 à N.
3. **Rendu vidéo H.264 (`scripts/render_tracks.py`) :** Génération vidéo via `imageio-ffmpeg` avec boîtes, IDs et traînées.

## Performances et Statistiques
- **Vitesse :** ~72.2 ms/frame (~13.8 FPS) pour la détection + suivi, ~95.8 ms/frame avec le rendu vidéo.
- **Métriques (2 séquences SportsMOT, 42 GT IDs) :**
  - Baseline ByteTrack : HOTA 44.5, IDF1 50.1, IDSW 299
  - BoT-SORT : HOTA 53.1, IDF1 57.4, IDSW 196
  - BoT-SORT + Post-traitement : HOTA 56.4, DetA 65.1, AssA 49.1, IDF1 65.6, IDSW 145, IDs 118

## Commande de Lancement Unique
```powershell
python scripts/run_pipeline.py --seq v_iIxMOsCGH58_c013 --tracker botsort.yaml
```
