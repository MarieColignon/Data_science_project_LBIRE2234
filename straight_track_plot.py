# -*- coding: utf-8 -*-
"""
MODULE D'EXPORTATION : TRACÉ PNG RECTILIGNE (output/trace_rectiligne.png)
La voie est dessinée comme une ligne droite : une case par image, colorée selon le statut
(intrusion, alerte, dégagé), avec PK, instant et distance.
Appelé par main.py pour les modes 2D et 3D.
"""

import os
import cv2
import numpy as np


def exporter_png_rectiligne(resultat, dossier_sortie="output", nom_fichier="trace_rectiligne.png"):
    os.makedirs(dossier_sortie, exist_ok=True)
    frames_data = resultat["frames"]
    chemin_sortie = os.path.join(dossier_sortie, nom_fichier)
    nb_frames = len(frames_data)

    px_par_sec = 26
    largeur_px = 960
    img = np.full((nb_frames * px_par_sec + 100, largeur_px, 3), 20, dtype=np.uint8)

    cx = 240
    larg_box = 44

    for i, f in enumerate(frames_data):
        y_top = 50 + i * px_par_sec
        y_bot = y_top + px_par_sec
        y_mid = (y_top + y_bot) // 2

        total_mobiles = f["nb_personnes"] + f["nb_voitures"]
        if total_mobiles > 0:
            rayon = int(larg_box / 2 + total_mobiles * 10)
            cv2.ellipse(img, (cx, y_mid), (rayon, px_par_sec // 2 + 4), 0, 0, 360, (230, 160, 20), -1)

        if f["pct_vegetation"] > 0:
            h_bar = int(px_par_sec * (min(100.0, f["pct_vegetation"]) / 100.0))
            cv2.rectangle(img, (cx - larg_box // 2 - 8, y_bot - h_bar), (cx - larg_box // 2 - 3, y_bot), (34, 197, 94), -1)

        if f["collision"]:
            col = (45, 45, 230)
        elif "Warning" in f["zone_alerte"]:
            col = (0, 165, 255)
        elif "Vigilance" in f["zone_alerte"]:
            col = (0, 220, 255)
        else:
            col = (210, 150, 40)

        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), col, -1)
        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), (255, 255, 255), 1)

        if i % 5 == 0 or f["collision"] or f["zone_alerte"] != "Dégagé":
            cv2.line(img, (cx + larg_box // 2 + 8, y_mid), (cx + larg_box // 2 + 25, y_mid), (150, 150, 150), 1)

            if f["collision"]:
                txt = f"{f['pk']} ({f['sec']}s) - DANGER: {f['collision_type']} ({f['intrusion_pct']}%)"
                col_t = (80, 80, 255)
            elif f["zone_alerte"] != "Dégagé":
                txt = f"{f['pk']} ({f['sec']}s) - {f['zone_alerte']}"
                col_t = (0, 195, 255)
            else:
                txt = f"{f['pk']} ({f['sec']}s - {f['dist_m']}m)"
                col_t = (200, 200, 200)

            cv2.putText(img, txt, (cx + larg_box // 2 + 32, y_mid + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_t, 1, cv2.LINE_AA)

    nb_u = len(resultat["intrusions_uniques"])
    cv2.putText(img, f"TRACE RECTILIGNE 3 GABARITS - {nb_u} INTRUSION(S) DANGER", (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    cv2.imwrite(chemin_sortie, img)
    print(f"[SUCCES] PNG généré : {chemin_sortie}")


