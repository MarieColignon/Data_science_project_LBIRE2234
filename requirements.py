"""
Installe les paquets de la pipeline qui manquent dans l'environnement Python courant.
Lancement : python requirements.py (alternative à pip install -r requirements.txt).
"""

# Installer les librairies
import importlib.util
import subprocess
import sys

# (nom pip, nom d'import)
packages = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("opencv-python", "cv2"),
    ("pillow", "PIL"),
    ("plotly", "plotly"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),                      # YOLO26, YOLOE
    ("git+https://github.com/ultralytics/CLIP.git", "clip"),  # requis par YOLOE ; nécessite git
    ("transformers", "transformers"),                    # SegFormer-B5, Depth Anything V2
    ("segmentation-models-pytorch", "segmentation_models_pytorch"),  # DeepLabV3+
    ("geopandas", "geopandas"),
    ("shapely", "shapely"),
    ("pyshp", "shapefile"),
    ("requests", "requests"),                            # API Overpass (OSM)
    ("flask", "flask"),                                  # Interface web
]

for pip_name, import_name in packages:
    if importlib.util.find_spec(import_name) is None:
        print(f"Installation de {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
    else:
        print(f"{pip_name} déjà installé")
