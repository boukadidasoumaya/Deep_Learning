## Exercice 0 : Mise en place

J'ai vérifié mon environnement avec le script `ex0.sh`.

![](images/ex0.png)

| Composant | Version / matériel |
|---|---|
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.2+cu132 |
| TensorBoard | 2.21.0 |
| GPU | NVIDIA H100 NVL (100 Go) |

Le GPU prend en charge la précision mixte bf16.

## Exercice 1 : Pré-entraîner SimCLR sans étiquettes

### 1. Vérification de la perte NT-Xent

J'ai testé la fonction NT-Xent avec N = 256 et τ = 0,2.

![](images/ex1_nt_xent.png)

| Situation | Perte NT-Xent |
|---|---:|
| Deux vues identiques | 1,5690 |
| Vues indépendantes | 6,3559 |
| Toutes les vues égales | 6,2364 |
| Référence théorique log(511) | 6,2364 |

- **Vues identiques :** la perte est faible, car la similarité entre les positifs est maximale.
- **Vues indépendantes :** la perte est élevée, car les positifs ne se distinguent pas des négatifs.
- **Toutes les vues égales :** les similarités sont identiques. La perte vaut donc log(2N − 1) = 6,2364, conformément au résultat théorique.

Pour N = 512, la perte initiale mesurée est de 6,8997, très proche de log(1023) = 6,9305. Le modèle distingue encore peu les positifs des négatifs au début de l'entraînement.

### 2. Dimensions des logits et consommation mémoire

Pour N = 512, les deux vues produisent 1024 représentations.

La matrice des logits est de dimension 1024 × 1024. Chaque ancre possède un positif et 1022 négatifs, après exclusion de la diagonale.

En fp32 :

1024 × 1024 × 4 = 4 194 304 octets = 4 Mio.

| Mesure | Mémoire |
|---|---:|
| Matrice des logits | 4 Mio |
| Pic mémoire GPU | 2,64 Go |

La matrice représente seulement 0,16 % du pic mémoire. Le reste est principalement occupé par les activations du ResNet-18, les gradients, les paramètres et les états de l'optimiseur.

### 3. Courbes TensorBoard et convergence

![Perte d'entraînement SimCLR](images/ex1_loss.png)

![Précision k-NN SimCLR](images/ex1_knn.png)

La perte diminue de 5,4539 à 3,0804, tandis que la précision k-NN passe de 62,06 % à l'époque 5 à 78,04 % à l'époque 30.

Entre les époques 25 et 30, la perte passe de 3,1897 à 3,0804 et le k-NN de 76,87 % à 78,04 %.

Les deux métriques continuent donc de progresser en fin d'entraînement. Un pré-entraînement plus long pourrait améliorer les résultats.

### 4. Proportion de faux négatifs

CIFAR-10 contient 10 classes équilibrées. Environ 10 % des négatifs appartiennent donc à la même classe que l'ancre.

1022 × 0,1 ≈ 102 faux négatifs par ancre.

Cela peut limiter les performances, car SimCLR cherche à éloigner des images pourtant proches sur le plan sémantique.

### 5. Absence de masquage de la diagonale

La similarité d'une représentation normalisée avec elle-même vaut 1 et son gradient est nul.

Sans masquage, un terme exp(1/τ) serait ajouté au dénominateur de NT-Xent. Cela augmenterait artificiellement la perte sans que le modèle puisse réduire cette auto-similarité.

## Exercice 2 : Évaluer les représentations apprises

### 1. Comparaison avec 100 % des étiquettes

J'ai évalué les encodeurs gelés avec le k-NN et une sonde linéaire dans l'espace h.

| Encodeur | Époques | k-NN (%) | Sonde (%) | Tête supervisée (%) |
|---|---:|---:|---:|---:|
| Aléatoire | 0 | 39,01 | 42,64 | — |
| Mon SimCLR | 30 | 78,00 | 81,10 | — |
| Enseignant | 10 | 66,87 | 73,15 | — |
| Enseignant | 25 | 70,34 | 75,93 | — |
| Enseignant | 50 | 72,64 | 77,00 | — |
| Enseignant | 100 | 71,40 | 77,51 | — |
| Enseignant | 200 | 75,03 | 79,57 | — |
| Enseignant | 500 | 87,53 | 88,87 | — |
| Supervisé 100 % | 30 | 92,71 | 92,70 | 92,60 |
| Supervisé 10 % | 30 | 65,70 | 67,98 | 64,56 |

Le modèle supervisé à 100 % obtient les meilleurs résultats. Cependant, mon SimCLR atteint déjà 81,10 % avec la sonde linéaire, sans utiliser d'étiquettes pendant le pré-entraînement.

Pour le dernier modèle, le pré-entraînement supervisé utilise 10 % des étiquettes, mais l'évaluation gelée en utilise 100 %.

### 2. Influence de la durée du pré-entraînement

![Influence du nombre d'époques](images/ex2_epochs.png)

La précision de la sonde linéaire de l'enseignant passe de 73,15 % à 88,87 % entre les époques 10 et 500. Le k-NN progresse également, malgré une légère baisse à l'époque 100.

Mon SimCLR à 30 époques dépasse le checkpoint de l'enseignant à 25 époques de 7,66 points en k-NN et de 5,17 points en sonde linéaire.

Cela s'explique notamment par le calendrier cosinus du taux d'apprentissage : mon entraînement termine son calendrier à 30 époques, tandis que celui de l'enseignant est prévu sur 500 époques.

Les checkpoints de l'enseignant appartiennent donc à un même entraînement, et non à des entraînements indépendants.

### 3. Comparaison des espaces h et z

| Modèle | Sonde h (%) | Sonde z (%) | Écart (points) |
|---|---:|---:|---:|
| Mon SimCLR | 81,10 | 76,12 | 4,98 |
| Enseignant 10 | 73,15 | 66,23 | 6,92 |
| Enseignant 25 | 75,93 | 68,68 | 7,25 |
| Enseignant 50 | 77,00 | 71,17 | 5,83 |
| Enseignant 100 | 77,51 | 71,04 | 6,47 |
| Enseignant 200 | 79,57 | 74,83 | 4,74 |
| Enseignant 500 | 88,87 | 87,50 | 1,37 |

L'espace h est systématiquement meilleur pour la classification, ce qui confirme les observations de l'article SimCLR.

La projection z est spécialisée dans l'objectif contrastif et peut supprimer certaines informations utiles à la classification, contrairement à h.

### 4. Comparaison à budget égal

| Critère | SimCLR | Supervisé 100 % |
|---|---:|---:|
| Nombre d'époques | 30 | 30 |
| Nombre théorique de vues traitées | 3 000 000 | 1 500 000 |
| Durée mesurée | 9,0 min | 3,9 min |
| Sonde linéaire | 81,10 % | 92,70 % |

À nombre d'époques égal, SimCLR traite deux fois plus de vues et dure environ 2,31 fois plus longtemps.

Cependant, SimCLR utilise un H100 et le supervisé une L4. Les durées incluent également les évaluations.

Une comparaison rigoureuse du coût nécessite donc le même GPU et le même protocole de mesure.

### 5. Influence de la quantité d'étiquettes

| Encodeur | Labels | k-NN (%) | Sonde (%) |
|---|---:|---:|---:|
| Aléatoire | 10 % | 32,27 | 37,74 |
| Aléatoire | 1 % | 24,89 | 26,45 |
| Mon SimCLR | 10 % | 74,05 | 77,44 |
| Mon SimCLR | 1 % | 67,91 | 68,90 |
| Enseignant 500 | 10 % | 85,76 | 87,33 |
| Enseignant 500 | 1 % | 80,88 | 80,70 |

Le modèle supervisé entraîné avec 10 % des étiquettes atteint 64,56 % avec sa propre tête.

Le SimCLR de l'enseignant atteint 87,33 % avec 10 % des étiquettes, soit un gain de 22,77 points. Même avec seulement 1 %, il atteint 80,70 %.

L'apprentissage auto-supervisé est donc particulièrement intéressant lorsque les images non annotées sont nombreuses et les annotations coûteuses, à condition de disposer d'un budget de calcul suffisant.

### 6. Performances de l'encodeur aléatoire

L'encodeur aléatoire atteint 39,01 % en k-NN et 42,64 % en sonde linéaire, contre 10 % pour le hasard.

Même sans entraînement, les convolutions peuvent conserver des informations sur les couleurs, les textures et les structures locales. Le k-NN et la sonde linéaire exploitent ces informations pour distinguer certaines classes.

## Exercice 3 : Température et augmentations

### 1. Comparaison des six configurations

J'ai réalisé six entraînements de 10 époques avec un batch de 256 et la même graine.

| Configuration | τ | k-NN (%) | Alignement | Uniformité | Perte finale |
|---|---:|---:|---:|---:|---:|
| abl-ref | 0,2 | 70,19 | 0,3566 | -3,6965 | 2,6971 |
| abl-tau005 | 0,05 | 67,63 | 0,3767 | -3,4433 | 0,7130 |
| abl-tau05 | 0,5 | 66,97 | 0,2796 | -3,2921 | 4,6796 |
| abl-tau1 | 1,0 | 62,25 | 0,2391 | -2,7925 | 5,4327 |
| abl-nocolor | 0,2 | 45,90 | 0,1596 | -3,8430 | 2,0166 |
| abl-nocrop | 0,2 | 43,32 | 0,0202 | -3,9248 | 1,6042 |

La référence obtient le meilleur k-NN (70,19 %). Un meilleur alignement ou une meilleure uniformité dans z ne garantit donc pas une meilleure classification dans h.

### 2. Effet de la température

Une température faible donne davantage de poids aux négatifs difficiles, mais peut aussi accentuer l'effet des faux négatifs.

Une température élevée réduit l'importance des négatifs difficiles et rend les représentations moins discriminantes.

Dans mes expériences, τ = 0,2 offre le meilleur compromis.

Les pertes finales ne sont pas directement comparables, car τ modifie les logits s_ij/τ. Par exemple, τ = 0,05 donne une perte plus faible (0,7130), mais un k-NN inférieur à la référence.

### 3. Effet des augmentations

Sans distorsion de couleur, le k-NN diminue de 24,29 points. Le modèle peut utiliser les couleurs comme raccourci pour reconnaître les paires positives.

Sans recadrage, le k-NN diminue de 26,87 points. Le modèle peut reconnaître les paires à partir de leur structure spatiale sans apprendre suffisamment le contenu des images.

Les augmentations empêchent donc ces raccourcis et favorisent l'apprentissage de représentations sémantiques.

### 4. Généralisation à 500 époques

Les résultats obtenus après 10 époques ne garantissent pas les mêmes conclusions après 500 époques, car les configurations peuvent converger à des vitesses différentes.

Il faudrait répéter les six expériences sur 500 époques, avec un calendrier du taux d'apprentissage adapté et plusieurs graines.

Coût estimé pour une graine :

16,7 × 500 / 10 = 835 minutes, soit 13 h 55 de calcul GPU.

Avec trois graines, le coût serait d'environ 41 h 45. Cette estimation suppose un coût moyen par époque constant.

### 5. Taille du batch et accumulation de gradients

| Configuration | Batch réel | Batch effectif | Négatifs | k-NN (%) | Perte | Mémoire (Go) |
|---|---:|---:|---:|---:|---:|---:|
| abl-b64 | 64 | 64 | 126 | 69,74 | 1,4962 | 0,82 |
| abl-b64-acc4 | 64 | 256 | 126 | 69,40 | 1,5188 | 0,87 |
| abl-ref | 256 | 256 | 510 | 70,19 | 2,6971 | 1,42 |

L'accumulation de gradients reproduit un batch effectif de 256 pour la mise à jour des paramètres, mais la perte NT-Xent reste calculée séparément sur chaque micro-batch.

Chaque ancre ne dispose donc que de 126 négatifs au lieu de 510.

Le véritable batch de 256 obtient le meilleur k-NN. L'accumulation réduit cependant la mémoire de 38,73 %.

Elle ne remplace donc pas exactement un grand batch pour InfoNCE. Les faibles écarts de précision doivent être confirmés avec plusieurs graines.

### 6. Comparaison des durées

| Configuration | Dernière époque (s) | Durée totale (min) |
|---|---:|---:|
| abl-ref | 21,0 | 2,7 |
| abl-tau005 | 19,7 | 3,6 |
| abl-tau05 | 12,7 | 3,0 |
| abl-tau1 | 17,4 | 2,4 |
| abl-nocolor | 11,0 | 2,0 |
| abl-nocrop | 15,6 | 3,0 |
| abl-b64 | 21,1 | 2,7 |
| abl-b64-acc4 | 20,8 | 3,8 |

Sans distorsion de couleur, la durée de la dernière époque diminue de 47,62 %. Sans recadrage, elle diminue de 25,71 %.

Ces augmentations sont principalement réalisées sur le CPU. Leur coût peut ralentir l'alimentation du GPU, ce qui suggère un goulot d'étranglement dans la préparation des données.

Cependant, `epoch_s` mesure uniquement la dernière époque. Un profilage CPU/GPU serait nécessaire pour confirmer cette hypothèse.

## Exercice 4 : Recherche d'images sur CUB-200

### 1. Vérification des pertes et comparaison des performances

| Test | Résultat |
|---|---:|
| Triplet aléatoire | 0,353352 |
| Ancres actives | 100 % |
| Triplet classes séparées | 0,0 |
| Perte ArcFace | 13,420139 |
| Gradients ArcFace finis | True |

Pour des classes parfaitement séparées, la distance positive est nulle (à l'epsilon numérique près) et la distance négative vaut √2.

Avec une marge de 0,2 :

L = max(0, 0 − √2 + 0,2) = 0.

Le résultat est conforme à la théorie. Le test ArcFace confirme également que les gradients sont finis.

| Méthode | R@1 (%) | R@2 (%) | R@4 (%) | R@8 (%) |
|---|---:|---:|---:|---:|
| ImageNet | 47,84 | 60,55 | 73,26 | 83,85 |
| Triplet | 46,00 | 58,85 | 70,97 | 81,52 |
| ArcFace | 48,82 | 61,17 | 73,19 | 82,38 |

ArcFace améliore le Recall@1 d'ImageNet de 0,98 point, tandis que Triplet le réduit de 1,84 point.

ImageNet reste meilleur en Recall@4 et Recall@8. Le fine-tuning n'améliore donc pas systématiquement les représentations.

### 2. Courbes d'apprentissage et ancres actives

![Perte Triplet](images/ex4_loss_triplet.png)

La perte Triplet diminue d'environ 0,2304 à 0,1310.

![Perte ArcFace](images/ex4_loss_arcface.png)

La perte ArcFace diminue d'environ 12,6818 à 1,6054. Les deux pertes diminuent, mais leurs valeurs ne sont pas directement comparables.

![Recall@1 de validation](images/ex4_recall1.png)

| Méthode | Meilleure époque | Meilleur R@1 val (%) | R@1 final (%) |
|---|---:|---:|---:|
| Triplet | 13 | 85,57 | 85,49 |
| ArcFace | 5 | 86,58 | 83,81 |

Pour ArcFace, la perte continue de diminuer alors que le Recall@1 de validation se dégrade après son maximum. Cela suggère un sur-apprentissage.

![Proportion d'ancres actives](images/ex4_active_frac.png)

La proportion d'ancres actives reste proche de 100 % pendant les huit premières époques, puis diminue jusqu'à 69,97 %.

Le modèle apprend progressivement à respecter la contrainte de marge. Les ancres qui la respectent ne contribuent plus à la perte.

### 3. Généralisation aux classes inconnues

| Méthode | R@1 train (%) | R@1 val (%) | R@1 test (%) |
|---|---:|---:|---:|
| ImageNet | 60,98 | 86,41 | 47,84 |
| Triplet | 83,43 | 85,57 | 46,00 |
| ArcFace | 87,29 | 86,58 | 48,82 |

Triplet et ArcFace améliorent fortement les résultats sur les espèces d'entraînement, mais peu sur les espèces inconnues.

L'écart entraînement-test atteint 37,43 points pour Triplet et 38,47 points pour ArcFace, contre 13,14 pour ImageNet.

Ces écarts montrent les limites de généralisation, mais dépendent aussi de la difficulté des ensembles : la validation contient 20 espèces contre 100 pour le test.

La perte d'entraînement ne suffit donc pas pour choisir la meilleure époque. Je sélectionne le checkpoint à partir du Recall@1 de validation, sans utiliser le test.

### 4. Biais lié au recouvrement ImageNet et CUB

Certaines images de CUB figurent également dans ImageNet. Le réseau pré-entraîné a donc potentiellement déjà vu des images de validation ou de test.

Les trois méthodes sont concernées, car elles utilisent toutes les poids ImageNet. Leurs performances absolues peuvent être surestimées.

Pour éviter ce biais, il faudrait utiliser un jeu de pré-entraînement sans recouvrement avec CUB, ou retirer les images communes des ensembles d'évaluation, tout en conservant la séparation par espèces.

### 5. Influence de la graine et de la marge

| Méthode | Graine | R@1 val (%) | R@1 test (%) |
|---|---:|---:|---:|
| Triplet | 0 | 85,57 | 46,00 |
| Triplet | 1 | 85,23 | 46,20 |
| ArcFace | 0 | 86,58 | 48,82 |
| ArcFace | 1 | 87,25 | 47,45 |

La variation entre les graines est de 0,20 point pour Triplet et de 1,37 point pour ArcFace.

L'avantage d'ArcFace sur Triplet est de 2,82 points avec la graine 0 et de 1,25 point avec la graine 1.

ArcFace est meilleur pour les deux graines, mais son avantage avec la graine 1 est inférieur à sa propre variation entre les graines. Deux expériences ne suffisent donc pas pour conclure à une supériorité statistiquement significative.

| Marge ArcFace | R@1 val (%) | R@1 test (%) |
|---|---:|---:|
| 0,3 | 86,58 | 48,82 |
| 0,5 | 86,24 | 48,68 |

Une marge plus élevée impose une séparation plus stricte, mais peut compliquer l'apprentissage.

Je retiens la marge 0,3, car elle obtient le meilleur Recall@1 de validation.

### 6. Influence du taux d'apprentissage

| Configuration | LR backbone | R@1 val (%) | R@1 test (%) | R@2 (%) | R@4 (%) | R@8 (%) |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet | — | 86,41 | 47,84 | 60,55 | 73,26 | 83,85 |
| Triplet | 0,0001 | 85,57 | 46,00 | 58,85 | 70,97 | 81,52 |
| Triplet LR réduit | 0,00003 | 85,91 | 48,99 | 61,90 | 73,67 | 83,22 |
| ArcFace | 0,0001 | 86,58 | 48,82 | 61,17 | 73,19 | 82,38 |
| ArcFace LR réduit | 0,00003 | 87,42 | 50,42 | 62,96 | 74,65 | 84,22 |

La réduction du taux d'apprentissage améliore le Recall@1 de test de 2,99 points pour Triplet et de 1,60 point pour ArcFace.

Les performances sur les classes d'entraînement diminuent, mais la généralisation s'améliore. Un taux trop élevé peut donc altérer les représentations générales apprises sur ImageNet.

Le faible gain initial s'explique en partie par ce réglage, mais aussi par le nombre limité d'espèces d'entraînement, leur similarité visuelle et la qualité de la référence ImageNet.

Pour améliorer les résultats, je testerais le gel du backbone, le dégel progressif des couches, différentes dimensions d'embeddings et plusieurs graines.

Je retiens ArcFace avec une marge de 0,3 et un LR de 3 × 10⁻⁵, car il obtient le meilleur Recall@1 de validation (87,42 %). Il atteint 50,42 % sur le test, soit 2,58 points de plus qu'ImageNet, en 1,6 minute.


## Exercice 5 : Visualiser et analyser les échecs

### 1. Visualisation des représentations de CIFAR-10

J'ai utilisé t-SNE en 2D avec une perplexité de 30, un learning rate de 10 et sans supervision de la projection.

**Encodeur aléatoire**

![Encodeur aléatoire](images/cifar_random.png)

**SimCLR — 30 époques**

![SimCLR 30](images/cifar_simclr-e30.png)


**SimCLR — 500 époques**

![SimCLR 500](images/cifar_teacher_ep500.png)


**Encodeur supervisé**

![Encodeur supervisé](images/cifar_sup_e30.png)

- **Aléatoire :** les classes sont fortement mélangées.
- **SimCLR 30 :** des groupes commencent à apparaître, mais les chats et les chiens restent notamment mélangés.
- **SimCLR 500 :** les classes sont mieux séparées, même si certaines confusions persistent entre animaux.
- **Supervisé :** les groupes sont plus homogènes et mieux séparés grâce à l'utilisation des étiquettes pendant l'entraînement.

Contrairement aux scores k-NN et à la sonde linéaire de l'exercice 2, ces visualisations permettent d'identifier les classes qui se mélangent et d'observer l'organisation locale des représentations.

### 2. Visualisation des représentations de CUB-200

**Triplet**

![CUB Triplet](images/cub_triplet.png)

**ArcFace**

![CUB ArcFace](images/cub_arcface.png)

Avec Triplet, plusieurs espèces restent mélangées dans les mêmes voisinages. Avec ArcFace, certains voisinages sont plus homogènes, notamment pour White Pelican et Horned Puffin.

Cette observation est cohérente avec les résultats de l'exercice 4.

| Méthode | Recall@1 | Recall@4 | Recall@8 |
|---|---:|---:|---:|
| Triplet | 46,00 % | 70,97 % | 81,52 % |
| ArcFace | 48,82 % | 73,19 % | 82,38 % |

ArcFace généralise légèrement mieux aux espèces inconnues, mais les deux méthodes présentent encore des confusions.

### 3. Analyse des cas d'échec

**Triplet**

![Échecs Triplet](images/failures_triplet.png)

**ArcFace**

![Échecs ArcFace](images/failures_arcface.png)

| Méthode | Nombre d'échecs | Taux d'échec |
|---|---:|---:|
| Triplet | 3 196 / 5 924 | 53,95 % |
| ArcFace | 3 034 / 5 924 | 51,22 % |

J'ai identifié plusieurs causes possibles d'échec à partir des images :

| Catégorie | Observation et hypothèse | Solution proposée |
|---|---|---|
| Espèces similaires | Confusion entre des espèces présentant des plumages, des silhouettes et des couleurs similaires. | Utiliser des négatifs difficiles et des images de meilleure résolution. |
| Pose et cadrage | Les oiseaux sont photographiés sous différents angles, parfois en vol. | Diversifier les augmentations. |
| Arrière-plan | La végétation et les branches peuvent influencer les représentations. | Recadrer les images autour des oiseaux. |
| Occultation | Certaines parties des oiseaux sont cachées par des branches. | Utiliser des augmentations simulant des occultations. |
| Dimorphisme sexuel | Cause possible, mais non confirmée sur ces images. | Diversifier les exemples de chaque espèce. |
| Autres | Variations de luminosité et de couleurs. | Diversifier les conditions d'entraînement. |

ArcFace produit 162 échecs de moins que Triplet. Cependant, les deux méthodes rencontrent des difficultés à distinguer les espèces visuellement proches. La ressemblance entre espèces semble être une cause importante des erreurs observées.
### 4. Limites de t-SNE et UMAP

t-SNE et UMAP réduisent la dimension des représentations en privilégiant la conservation des voisinages locaux.

Cependant :

- Les distances entre les groupes ne reflètent pas nécessairement les distances réelles.
- La taille et la densité des groupes peuvent être déformées.
- Les résultats dépendent des paramètres et de l'initialisation.

Ces visualisations doivent donc être interprétées avec prudence et complétées par les métriques quantitatives, notamment le Recall@k.

## Synthèse finale

### 1. Tableaux comparatifs

Les tableaux suivants regroupent les résultats expérimentaux obtenus avec `summarize.py`.

### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.2 |
| triplet | triplet | 15 | 13 | 0 | 0.2 | 30.0 | 0.3 | 0.8557 | 0.46 | 0.5885 | 0.7097 | 0.8152 | 0.8343 | 1.8 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8658 | 0.4882 | 0.6117 | 0.7319 | 0.8238 | 0.8729 | 1.8 |
| triplet-s1 | triplet | 15 | 6 | 1 | 0.2 | 30.0 | 0.3 | 0.8523 | 0.462 | 0.5982 | 0.7206 | 0.8219 | 0.7594 | 1.3 |
| arcface-s1 | arcface | 15 | 4 | 1 | 0.2 | 30.0 | 0.3 | 0.8725 | 0.4745 | 0.6008 | 0.7203 | 0.8145 | 0.8427 | 1.4 |
| arcface-m05 | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.5 | 0.8624 | 0.4868 | 0.6074 | 0.7205 | 0.8229 | 0.8624 | 1.7 |
| triplet-lr3e5 | triplet | 15 | 11 | 0 | 0.2 | 30.0 | 0.3 | 0.8591 | 0.4899 | 0.619 | 0.7367 | 0.8322 | 0.7489 | 1.8 |
| arcface-lr3e5 | arcface | 15 | 8 | 0 | 0.2 | 30.0 | 0.3 | 0.8742 | 0.5042 | 0.6296 | 0.7465 | 0.8422 | 0.8476 | 1.6 |

### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep10 | simclr | 10 | z | 1.0 | 0.6465 | 0.6623 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep25 | simclr | 25 | z | 1.0 | 0.6845 | 0.6868 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep50 | simclr | 50 | z | 1.0 | 0.7156 | 0.7117 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep100 | simclr | 100 | z | 1.0 | 0.6906 | 0.7104 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep200 | simclr | 200 | z | 1.0 | 0.7301 | 0.7483 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | z | 1.0 | 0.8717 | 0.875 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 1.0 | 0.657 | 0.6798 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 20.5 | 9.0 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 21.0 | 2.7 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 19.7 | 3.6 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 12.7 | 3.0 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 17.4 | 2.4 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 11.0 | 2.0 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 15.6 | 3.0 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 21.1 | 2.7 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 20.8 | 3.8 | 0.87 |

### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.9 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.6 |

Les temps correspondent aux durées mesurées pendant les exécutions. Le coût de pré-entraînement des checkpoints de l'enseignant n'a pas été mesuré. Les entraînements SimCLR et supervisés utilisent également des GPU différents.

### 2. Analyse globale des résultats

- **Convergence de SimCLR :** après 30 époques, la perte diminue de 6,8997 à la première itération à 3,0804 en moyenne sur la dernière époque. La sonde linéaire atteint 81,10 %, contre 88,87 % pour le checkpoint de 500 époques.
- **Température :** parmi les valeurs testées, τ = 0,2 donne la meilleure précision k-NN (70,19 %).
- **Augmentations :** la suppression de la distorsion de couleur ou du recadrage réduit la précision à 45,90 % et 43,32 %. Ces augmentations sont donc essentielles.
- **Taille du batch :** l'accumulation de gradients ne remplace pas un véritable grand batch, car elle n'augmente pas le nombre de négatifs utilisés dans chaque calcul de la perte.
- **Triplet :** la proportion d'ancres actives diminue de 100 % à 69,97 %, ce qui montre qu'une partie des triplets respecte progressivement la marge.
- **ArcFace :** avec un taux d'apprentissage de 3 × 10⁻⁵, ArcFace obtient le meilleur Recall@1 (50,42 %), contre 47,84 % pour ImageNet.
- **Visualisations :** les captures t-SNE montrent une meilleure séparation des classes après entraînement, mais certaines classes visuellement proches restent mélangées.

### 3. Recommandation pour une entreprise

Pour une entreprise disposant d'un million d'images non annotées et de 5 000 images annotées, je recommande un pré-entraînement auto-supervisé, suivi d'une adaptation supervisée avec les images annotées.

Mes résultats montrent que SimCLR à 500 époques atteint une précision de 87,33 % avec seulement 10 % des étiquettes, contre 64,56 % pour un entraînement directement supervisé avec cette même quantité d'étiquettes.

Pour construire un moteur de recherche de produits similaires, je choisirais ArcFace si des identités ou catégories de produits sont disponibles. Cette méthode obtient le meilleur Recall@1 dans mes expériences, avec un temps d'entraînement de 1,6 minute sur CUB.

Le pré-entraînement SimCLR est cependant plus coûteux : 9 minutes pour 30 époques sur CIFAR-10, contre 3,9 minutes pour le supervisé, sur des GPU différents. À l'échelle d'un million d'images, il faudrait mesurer le coût réel avant de fixer le budget de calcul. Le pré-entraînement reste intéressant si les représentations sont ensuite réutilisées pour plusieurs tâches.