# Segmentation de tumeurs cérébrales et prédiction de la survie (BraTS 2019)

Projet du module **Computer Vision**, École Nationale d'Ingénieurs de Tunis (ENIT), classe 3ATEL1.DSIC.
Encadrante : Mme Linda MARRAKCHI. Réalisé par Belsem JEMAI et Yosser JABLOUN.

À partir d'IRM cérébrales multimodales, le projet segmente automatiquement les tumeurs avec un **U-Net 2D**, puis prédit la **survie** des patients à partir de paramètres de forme, d'intensité et de texture calculés dans la tumeur.

```
IRM (FLAIR, T1, T1ce, T2) → U-Net 2D → masque tumoral → paramètres (forme, intensité, GLCM) + âge → classe de survie
```

## Résultats clés

| Tâche | Résultat |
|---|---|
| Segmentation, U-Net pré-entraîné ResNet34 (validation, 67 sujets) | Dice WT 0,907 · TC 0,855 · ET 0,808 · **moyenne 0,857** |
| Segmentation, U-Net from scratch (validation, 67 sujets) | Dice WT 0,905 · TC 0,851 · ET 0,810 · **moyenne 0,855** |
| Évaluation 3D par patient (30 patients), tumeurs de haut grade | TC environ 0,86 · ET environ 0,79 |
| Évaluation 3D par patient (30 patients), tumeurs de bas grade | TC environ 0,57 · ET environ 0,5 |
| Survie, classification 3 classes, masques experts (5×5 plis) | 0,512 ± 0,077 |
| Survie, classification 3 classes, masques prédits (5×5 plis) | 0,469 (scratch) · 0,468 (pré-entraîné) |
| Baselines (5×5 plis) | majorité 0,386 · âge seul 0,473 |
| Survie, régression Lasso, masques prédits pré-entraîné | MAE 235 j · R² 0,175 · Spearman 0,429 |

**Lecture honnête** : la segmentation est de bonne qualité (les tumeurs de bas grade restent plus difficiles). En revanche, la survie à partir de la tumeur seule reste un problème difficile : avec 210 patients, les masques prédits ne dépassent pas nettement la baseline « âge seul ».

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda_brats2019.ipynb
│   ├── 02a_segmentation_unet_local_cpu.ipynb
│   ├── 02b_segmentation_unet_kaggle_gpu.ipynb
│   ├── 03a_survie_regression_masques_experts.ipynb
│   ├── 03b_survie_classification_masques_experts.ipynb
│   └── 03c_survie_masques_predits_unet.ipynb
├── docs/
│   ├── rapport_projet_brats2019.md
│   ├── compte_rendu_1_exploration.pdf
│   └── compte_rendu_3_survie.pdf
└── figures/            (captures utilisées dans la présentation)
```

## Les notebooks

| Notebook | Contenu | Environnement |
|---|---|---|
| `01_eda_brats2019` | Exploration de la base : format NIfTI, étiquettes, volumes par grade, atlas de fréquence, déséquilibre de classes, données de survie | Local ou Kaggle |
| `02a_segmentation_unet_local_cpu` | Entraînement **léger** (10 sujets, 128×128, 4 époques) : U-Net from scratch contre U-Net pré-entraîné ResNet18. Valide la chaîne complète | Local, CPU |
| `02b_segmentation_unet_kaggle_gpu` | Entraînement **complet** (335 sujets, 160×160) : U-Net from scratch (20 époques) et U-Net ResNet34 pré-entraîné (12 époques), avec checkpoints, reprise automatique et évaluation 3D | Kaggle, 2 × T4 |
| `03a_survie_regression_masques_experts` | Approche initiale : régression de la survie (Ridge, Random Forest) avec paramètres de forme, d'intensité et GLCM | Local ou Kaggle |
| `03b_survie_classification_masques_experts` | Approche améliorée : classification en 3 classes, type de résection, texture multi-coupes, sélection Lasso, baselines | Local ou Kaggle |
| `03c_survie_masques_predits_unet` | Survie avec les masques **prédits** par le U-Net (scratch et pré-entraîné), validation croisée 5×5 et analyse de la fuite de données | Kaggle, GPU |

### Ordre d'exécution
1. `01` (exploration, indépendant).
2. `02a` pour tester la chaîne, puis `02b` pour l'entraînement complet. `02b` produit `unet_scratch_best.pt`, `unet_pretrained_best.pt`, `config_et_split.json` et `evaluation_volumes.csv`.
3. `03a` puis `03b` (masques experts, indépendants de l'étape 2).
4. `03c` nécessite les sorties de `02b` : ajoutez-les en entrée du notebook.

## Données

- **Base** : BraTS 2019 (Multimodal Brain Tumor Segmentation Challenge, MICCAI), Task 1, 335 patients (259 HGG, 76 LGG).
- **Source utilisée** : dataset Kaggle `aryashah2k/brain-tumor-segmentation-brats-2019` (environ 27 Go).
- Chaque patient : 4 modalités (FLAIR, T1, T1ce, T2) en NIfTI, 240 × 240 × 155 voxels de 1 mm³, plus un masque expert (étiquettes 0, 1, 2, 4).
- **Survie** : `survival_data.csv`, 210 patients (HGG).

Les données ne sont pas incluses dans ce dépôt (taille et licence) : téléchargez-les depuis Kaggle ou le site officiel BraTS.

## Installation

```bash
git clone <url-du-depot>
cd <nom-du-depot>
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

PyTorch : pour un GPU local, installez la version CUDA adaptée depuis https://pytorch.org avant `pip install -r requirements.txt`.

### Sur Kaggle
1. Créez un notebook et choisissez **GPU T4** (ou 2 × T4 pour `02b`).
2. Ajoutez en entrée le dataset BraTS 2019 cité plus haut.
3. Pour `03c`, ajoutez aussi la sortie du notebook `02b` (poids `.pt`, `config_et_split.json`).
4. Activez Internet seulement si `segmentation-models-pytorch` doit être installé.
5. Pensez à *Save Version* pour conserver `/kaggle/working`.

Les chemins sont détectés automatiquement (recherche de `name_mapping.csv` et des fichiers `unet_*_best.pt`). En local, renseignez `DATA_ROOT` dans la cellule de configuration.

## Méthodes en bref

**Segmentation**
- Entrée : 4 canaux normalisés (z-score sur le cerveau), recadrage 192 puis redimensionnement 160 (Kaggle).
- Modèles : U-Net 2D from scratch (7,76 M paramètres) et U-Net à encodeur ResNet34 ImageNet (24,44 M).
- Perte : entropie croisée + Dice multiclasse sans le fond. Métrique : Dice par région WT, TC, ET.
- Entraînement : taux d'apprentissage cosine avec warm-up, précision mixte, augmentations (retournements, intensité ±10 %), checkpoints atomiques `last.pt` et `best.pt`.

**Survie**
- Paramètres dans la tumeur : volumes et ratios, statistiques de premier ordre (T1ce, FLAIR), entropie, texture GLCM sur 5 coupes, plus âge et type de résection.
- Classes : court (moins de 300 j), moyen (300 à 450 j), long (plus de 450 j).
- Évaluation : validation croisée à 5 plis, répétée 5 fois dans `03c`, avec baselines (majorité, âge seul).

## Limites
- 210 patients seulement pour la survie, tous HGG, et des facteurs cliniques absents des images.
- Segmentation moins bonne sur les bas grades (LGG).
- U-Net 2D : pas de contexte 3D.
- La plupart des patients de la survie ont servi à entraîner le U-Net ; l'analyse sur les 41 patients jamais vus est indicative.

## Pistes d'amélioration
U-Net 3D ou 2,5D, augmentation de données ciblée sur les LGG, modèles de survie censurée (Cox), davantage de paramètres radiomiques.

## Poids des modèles
Les fichiers `.pt` ne sont pas versionnés. Déposez-les dans les **Releases** GitHub ou avec **Git LFS**, puis indiquez ici le lien de téléchargement.

## Références
- B. H. Menze et al., « The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS) », *IEEE TMI*, 2015.
- S. Bakas et al., « Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features », *Scientific Data*, 2017.
- S. Bakas et al., « Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge », arXiv:1811.02629, 2018.
- O. Ronneberger et al., « U-Net: Convolutional Networks for Biomedical Image Segmentation », MICCAI, 2015.

## Licence
À définir (par exemple MIT pour le code). Les données BraTS restent soumises à leurs propres conditions d'utilisation.
