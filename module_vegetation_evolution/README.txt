Evolution de la vegetation

Module independant de la pipeline : il detecte la vegetation qui a pousse le long de la voie entre deux passages du train au meme endroit (par exemple printemps et ete), et dit si elle entre dans le gabarit. La pipeline (main.py, app.py) ne l'appelle pas : l'utilisateur le lance lui-meme s'il en a besoin.

Fichiers
Evolution vegetation.ipynb : le notebook complet, a ouvrir dans Google Colab.
evolution_vegetation.py : le meme code en script Python (meme resultat que le notebook).

Modele a telecharger (non versionne)
evolution_vegetation_unet.pt : le modele d'evolution entraine
Il est joint a la release v1.0 du depot :
https://github.com/MarieColignon/Data_science_project_LBIRE2234/releases/download/v1.0/evolution_vegetation_unet.pt
Le placer dans le dossier models/ a la racine du projet, avec les autres poids.

Utilisation
Ouvrir le notebook dans Colab avec un GPU et lancer toutes les cellules. Colab demande deux fichiers : le modele d'evolution et best.pt, le modele des rails du groupe (dans ce depot : runs/semantic/train/weights/best.pt). Les modeles de vegetation et de profondeur sont publics et se telechargent tout seuls. Par defaut le notebook teste sur les images Nordland (NRK, Norvege, printemps et ete, Hugging Face Somayeh-h/Nordland, licence CC BY-NC-SA 4.0). On peut aussi donner deux dossiers d'images ou deux videos, les options sont dans la partie 4. Le reentrainement du modele est optionnel (ENTRAINER = True dans la partie 2).

Methode
Le U-Net compare les deux images et colorie ce qui a change. On garde seulement la vegetation nouvelle ou devenue plus verte, reperee avec le code de segmentation (SegFormer-B5 ADE20K). Une alerte doit durer au moins 3 images de suite. Le gabarit est calcule avec le code (gabarit_bis), avec le profil final de la pipeline (3,3 m de large, 4,3 m de haut). La profondeur (Depth Anything V2, mise en metres avec les rails) sert a enlever du gabarit les arbres qui sont en realite loin derriere la voie. Niveaux, avec les zones de risque de la pipeline : rouge dans le gabarit, orange a moins de 1 m (Warning zone), jaune a moins de 2,5 m (Vigilance zone), vert plus loin.
On peut revenir aux versions precedentes avec FILTRE_VEGETATION = 'couleur' et UTILISER_PROFONDEUR = False.
Le code de segmentation et de gabarit est recopie dans le script (versions d'origine : dossiers segformer et gabarit de la branche ancien_main).

Resultats sur Nordland (300 images), avec le gabarit final
273 images analysees (27 trop sombres), 99 alertes : 16 rouge, 8 orange, 5 jaune, 70 vert. Distances mesurees entre 9 et 30 m devant le train.
Ancien gabarit (3 m x 3,2 m, orange a 1 m) : 99 alertes, 12 rouge, 8 orange, 79 vert.
Version avec le filtre couleur seul, sans profondeur : 77 alertes.
La video de resultat passe 2 images par seconde (le trajet Nordland a environ 1 image par seconde, donc la video va 2 fois plus vite que le train).

Lien avec la pipeline
Ce module se lance a part. Il reprend seulement le profil du gabarit de la pipeline (3,3 m x 4,3 m) et ses deux zones de risque (Warning +1 m, Vigilance +2,5 m). L'ecartement des rails y est fixe a 1,435 m.
