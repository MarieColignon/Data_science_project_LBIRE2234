import glob
import os
from PIL import Image
from depth_estimator import DepthEstimator

# 1. Initialisation du modèle Depth Anything V2
depth_est = DepthEstimator()

# 2. Dossiers d'entrée et de sortie
dossier_images = "dataset/images"
dossier_sortie = "output/cartes_profondeur"
os.makedirs(dossier_sortie, exist_ok=True)

# 3. Traitement de toutes les images
images = sorted(glob.glob(os.path.join(dossier_images, "*.jpg")))
print(f"{len(images)} images trouvées. Calcul des cartes de profondeur...")

for img_path in images:
    nom = os.path.splitext(os.path.basename(img_path))[0]
    pil_img = Image.open(img_path).convert("RGB")
    w, h = pil_img.size

    # Calcul de la carte (matrice float32) et sauvegarde en PNG colorisé
    disp_map = depth_est.predict(pil_img, out_width=w, out_height=h)
    depth_est.save_depth_visual(disp_map, os.path.join(dossier_sortie, f"depth_{nom}.png"))

print(f"Terminé ! Cartes enregistrées dans : {dossier_sortie}")