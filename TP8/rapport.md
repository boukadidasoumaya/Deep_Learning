## Exercice 0 – Mise en place

- **PyTorch (torch)** : 2.14.1+cu130
- **FAISS** : 1.16.1
- **NumPy** : 2.4.6
- **GPU** : NVIDIA L4 (23,7 Go)
- 
![alt text](images/ex0.png)

**Résultat du test FAISS :**

Les résultats de FAISS sont identiques à ceux de `torch.topk` pour les 1 000 requêtes testées. Le temps d'exécution est de **10,3 ms** pour les 1 000 requêtes.

## Exercice 1 – Préparer MovieLens-1M

### Question 1.1 

Le jeu de données contient :
- **Utilisateurs :** 6 040
- **Films :** 3 706
- **Interactions :** 1 000 209
- **Densité :** 0,0447
- **Interactions par utilisateur :** minimum 20, médiane 96, maximum 2 314.
- **Part des interactions des 20 % de films les plus vus :** 65,2 %.

Cette forte concentration montre que les utilisateurs regardent beaucoup les mêmes films populaires. Il sera donc difficile de battre une recommandation basée uniquement sur la popularité, car elle permet déjà de retrouver une grande partie des interactions.

### Question 1.2 

**53,2 %** des interactions consécutives d'un même utilisateur ont exactement la même date. Pour **42,1 %** des utilisateurs, les deux derniers films ont également la même date.

Dans ce cas, il est impossible de savoir lequel des deux films a réellement été vu en dernier. Le « dernier film vu » est donc ambigu.

J'utilise l'identifiant du film pour départager les interactions ayant la même date. Ce départage doit être déterministe afin de garantir le même ordre à chaque exécution et d'obtenir des résultats reproductibles.

Pour le modèle séquentiel SASRec (exercice 5), ces ex æquo peuvent introduire un ordre artificiel entre des films vus au même moment. Le modèle risque alors d'apprendre des relations temporelles qui ne correspondent pas au véritable ordre de visionnage.

### Question 1.3 

En conservant toutes les notes, j'obtiens :
- 6 040 utilisateurs ;
- 3 706 films ;
- 1 000 209 interactions ;
- une densité de 0,0447 ;
- entre 20 et 2 314 interactions par utilisateur, avec une médiane de 96 ;
- 65,2 % des interactions concentrées sur les 20 % de films les plus vus.

Avec le seuil de 4 étoiles (`data_r4`), j'obtiens :
- 6 038 utilisateurs ;
- 3 533 films ;
- 575 281 interactions ;
- une densité de 0,0270 ;
- entre 1 et 1 435 interactions par utilisateur, avec une médiane de 58 ;
- 72,8 % des interactions concentrées sur les 20 % de films les plus vus.

Le seuil de 4 étoiles réduit donc le nombre d'interactions d'environ 42,5 % et renforce la concentration sur les films populaires.

Sans seuil, chaque film noté est considéré comme une interaction positive, même avec une note de 1 étoile. Avec un seuil de 4 étoiles, seules les notes de 4 ou 5 sont considérées comme positives.

Cela change aussi l'évaluation : sans seuil, je mesure la capacité du modèle à retrouver les films avec lesquels l'utilisateur a interagi. Avec le seuil, je mesure sa capacité à recommander des films que l'utilisateur a appréciés.

Je choisis de conserver toutes les notes, conformément à la consigne du TP. Cela permet de garder davantage d'interactions et de représenter l'ensemble des historiques de consommation, plutôt que de limiter les données aux films bien notés.


## Exercice 2 – Évaluer correctement, et la baseline popularité

### 1. Modèle Popularity

Sur l'ensemble du catalogue, j'obtiens les résultats suivants :

| Métrique | Résultat |
|---|---:|
| Recall@10 | 0.0353 |
| NDCG@10 | 0.0173 |
| Recall@20 | 0.0636 |
| NDCG@20 | 0.0244 |



### 2. Comparaison avec 100 négatifs échantillonnés

Avec 100 négatifs échantillonnés, j'obtiens un HR@10 de **0.4363**, alors que le Recall@10 calculé sur tout le catalogue est de **0.0353**.

L'écart est important car les deux métriques ne sont pas calculées dans les mêmes conditions. Avec les 100 négatifs, le modèle classe le film cible parmi seulement 101 films. Sur tout le catalogue, il doit le classer parmi les 3 706 films.

L'échantillonnage rend donc le classement beaucoup plus facile. Par exemple, un film classé 200e dans le catalogue complet peut être compté comme une réussite au Hit@10 dans 96 % des cas après échantillonnage. Même un film classé 400e peut être compté comme une réussite dans 35 % des cas.

Le HR@10 avec 100 négatifs donne donc une vision trop optimiste des performances. Il ne reflète pas correctement la qualité du classement sur tout le catalogue. C'est pourquoi il est préférable d'évaluer les recommandations sur l'ensemble des films.


### 3. Popularité sans filtrage des films déjà vus



| Métrique | Avec filtrage | Sans filtrage |
|---|---:|---:|
| Recall@10 | 0.0353 | 0.0164 |
| NDCG@10 | 0.0173 | 0.0085 |
| Recall@20 | 0.0636 | 0.0363 |
| NDCG@20 | 0.0244 | 0.0135 |

Les performances diminuent lorsque les films déjà vus ne sont pas retirés. En effet, les films populaires déjà regardés par les utilisateurs peuvent occuper les premières positions du classement. Cela empêche de recommander de nouveaux films pertinents.

### 4. Modèle constant et gestion des ex aequo

Avec le modèle constant, tous les films reçoivent le même score. Les résultats obtenus avec les ex aequo comptés contre le modèle sont :

- Recall@10 : **0**
- NDCG@10 : **0**
- Recall@20 : **0**
- NDCG@20 : **0**

Tous les films étant à égalité, le modèle ne parvient pas à distinguer le film cible des autres films.

Avec `--ties optimistic`, les ex aequo sont ignorés dans le calcul du rang. Le film cible est alors considéré comme étant devant les autres films ayant le même score.

Un modèle réel pouvant produire beaucoup d'ex aequo est un modèle de recommandation basé sur des scores arrondis ou quantifiés.

### 5. Métriques de popularité et de diversité

Pour le modèle Popularity, j'obtiens :

| Métrique | Résultat |
|---|---:|
| Popularité moyenne (`avg_pop`) | 0.4163 |
| Couverture (`coverage`) | 0.0534 |
| Pourcentage de recommandations populaires (`pct_popular`) | 1.0 |
| Delta GAP N | 2.8355 |
| Delta GAP D | 1.6637 |
| Delta GAP B | 1.0338 |

La couverture est de 5,34 % : le modèle recommande seulement une petite partie du catalogue. Toutes les recommandations sont considérées comme populaires (`pct_popular = 1.0`).




## Exercice 3 – Two-Tower, négatifs in-batch et FAISS

### 1. Vérification de la perte

J'obtiens les résultats suivants :

| Test | Perte |
|---|---:|
| Utilisateur = film | 0.0492 |
| Vecteurs indépendants | 6.9315 |
| Tous égaux | 6.2383 |
| Un film deux fois | 0.0000 |
| LogQ uniforme | 0.0492 |

Lorsque l'utilisateur et le film ont le même vecteur, la perte est très faible, car leur similarité est maximale.

Avec des vecteurs indépendants, la perte est supérieure à log(B) = 6.2383. Les similarités sont aléatoires : le film positif ne se distingue donc pas des négatifs. Certains négatifs obtiennent même des scores supérieurs au film positif, ce qui augmente la perte.

Lorsque tous les vecteurs sont égaux, tous les scores sont identiques. La perte est donc égale à log(B).

Le test avec un même film deux fois donne une perte nulle. Le masque évite de considérer la deuxième apparition du film comme un négatif.

Enfin, la correction logQ uniforme ne change pas la perte, car elle soustrait la même constante à tous les scores.


| Modèle | Recall@10 | NDCG@10 | HR@10_s100 | Popularité moyenne | Couverture | ΔGAP N | ΔGAP D | ΔGAP B | Meilleure époque | Durée |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularité (Ex2) | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | — |
| sm | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.43 min |
| sm-logq | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.40 min |
| sm-logq-feat | 0.0823 | 0.0409 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.61 min |
| sm-logq-t05 | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.46 min |

### 2. Courbes de validation

![alt text](images/ex3.png)
Les courbes de validation montrent que le modèle `sm` obtient les performances les plus faibles.

L'ajout de la correction logQ améliore nettement le NDCG@10. Le modèle `sm-logq-feat` obtient le meilleur résultat à la dernière époque, avec un NDCG@10 de 0.0463.

Le modèle `sm-logq-t05` obtient un résultat légèrement inférieur (0.0425), mais présente une évolution différente liée au changement de température.

Globalement, la correction logQ améliore les performances des recommandations par rapport au modèle de base.

### 3. Effet de la correction logQ

Je compare les modèles sm et sm-logq.

Avec logQ, le Recall@10 passe de 0.0434 à 0.0790 et le NDCG@10 de 0.0204 à 0.0394. La précision est donc nettement améliorée.

La popularité moyenne augmente de 0.0493 à 0.1948, tandis que la couverture diminue de 0.9957 à 0.5626.

Les négatifs in-batch sont des articles populaires, car les films les plus vus apparaissent plus souvent dans les batches. La correction logQ tient compte de cette fréquence et réduit la pénalisation répétée de ces articles lorsqu'ils apparaissent comme négatifs. Dans mes résultats, cela permet au modèle de mieux recommander les films populaires, ce qui augmente la précision mais réduit la diversité des recommandations.


### 4. Effet des features

Je compare sm-logq et sm-logq-feat.

Le Recall@20 global reste presque identique : il passe de 0.1387 à 0.1386. En revanche, le Recall@20_tail passe de 0.0533 à 0.0570.

Les features apportent donc une légère amélioration pour les films moins populaires, mais n'améliorent pas le Recall@20 moyen.

Ce résultat est lié au problème de cold-start : lorsqu'un film possède peu d'interactions, les informations sur ses caractéristiques, comme son genre ou son année, peuvent aider le modèle à mieux le représenter. Cependant, le gain observé reste limité.


### 5. Recherche avec FAISS

Les listes obtenues avec FAISS sont identiques à celles de PyTorch pour 100 % des utilisateurs. Le Recall@10 obtenu avec FAISS est de 0.0790.

La recherche en lot prend 605.1 ms pour 6040 utilisateurs, soit 100.2 µs par utilisateur. Pour une requête seule, elle prend 0.313 ms.

Le script recherche k = 2323 voisins, car il doit récupérer suffisamment de films pour retirer ceux que chaque utilisateur a déjà vus. Le nombre maximal de films déjà vus est de 2313. Cette sur-sélection augmente le nombre de résultats à traiter et le coût de la recherche et du filtrage.

Un index exact suffit ici car le catalogue contient seulement 3706 films. La recherche exhaustive reste rapide et garantit les meilleurs résultats. Pour un catalogue de dix millions d'articles, elle serait beaucoup plus coûteuse en temps et en calcul. Un index approximatif serait alors plus adapté.


### 6. Bonus : index IVF

Lorsque nprobe augmente, le rappel de l'index IVF s'améliore. Avec nprobe = 1, il est de 0.4183. Il atteint 0.9835 avec nprobe = 16 et 1.0000 avec nprobe = 64.

La latence reste autour de 3 µs par requête pour les valeurs de nprobe comprises entre 1 et 16. Elle passe à 6.8 µs avec nprobe = 64.

Je choisirais nprobe = 16, car il offre un bon compromis entre rapidité et précision : le rappel atteint 98.35 % avec une latence de 2.8 µs par requête.


## Exercice 4 : Comparaison des fonctions de perte

### 1. Comparaison des pertes sur trois graines

Les résultats sont présentés sous forme de moyenne et d'écart-type sur trois graines (0, 1 et 2).

| Perte | Recall@10 | NDCG@10 | Popularité moyenne |
|---|---:|---:|---:|
| BCE | 0.0662 ± 0.0035 | 0.0317 ± 0.0017 | 0.2227 |
| BPR | 0.0630 ± 0.0008 | 0.0312 ± 0.0006 | 0.1697 |
| Softmax | 0.0437 ± 0.0020 | 0.0206 ± 0.0002 | 0.0480 |
| Softmax + logQ | **0.0810 ± 0.0017** | **0.0396 ± 0.0002** | 0.1949 |

La perte Softmax + logQ obtient les meilleurs résultats en Recall@10 et NDCG@10. La softmax seule obtient les résultats les plus faibles. BCE et BPR ont des performances proches, avec un léger avantage pour BCE.

Les écarts entre les graines sont relativement faibles. Les différences entre Softmax et les autres pertes, ainsi que le gain apporté par logQ, sont plus importants que les variations entre graines. En revanche, la différence entre BCE et BPR est faible et reste du même ordre que certaines variations entre graines.

### 2. Nombre de négatifs par positif

- **BCE :** un négatif uniforme par positif.
- **BPR :** un négatif uniforme par positif. La perte compare directement le score du film positif à celui du négatif.
- **Softmax :** chaque positif est comparé aux autres films du batch, soit environ `B - 1` négatifs pour un batch de taille `B`.
- **Softmax + logQ :** même nombre de négatifs que Softmax, avec une correction liée à la fréquence d'apparition des films.

La séance 7 a montré que le nombre et la qualité des négatifs influencent le classement. BCE et BPR n'utilisent qu'un seul négatif par positif, alors que Softmax utilise les autres éléments du batch. Cependant, la softmax seule obtient ici les moins bons résultats. La correction logQ améliore nettement ses performances en tenant compte de la fréquence des films utilisés comme négatifs.

### 3. Évolution des paires faciles avec BPR

![alt text](images/ex4.png)
Pour la première graine, la proportion de paires faciles évolue comme suit :

| Époque | Paires faciles |
|---:|---:|
| 1 | 0.679 |
| 5 | 0.884 |
| 10 | 0.901 |
| 15 | 0.905 |
| 20 | 0.907 |

La proportion de paires faciles augmente rapidement pendant l'entraînement, puis se stabilise autour de 90 %. Cela signifie que le modèle arrive à distinguer correctement la majorité des films positifs et négatifs échantillonnés.

Ce phénomène est lié aux triplets faciles étudiés en séance 7 : lorsque le négatif est déjà moins bien classé que le positif, il apporte peu d'information pour améliorer le modèle.

Pour remédier à ce problème, je pourrais utiliser du *hard negative mining*, c'est-à-dire sélectionner des négatifs plus difficiles, mais toujours pertinents, afin de rendre l'apprentissage plus efficace.

### 4. Comparaison avec HR@10_s100

| Perte | HR@10_s100 |
|---|---:|
| BCE | 0.6654 ± 0.0088 |
| BPR | 0.6518 ± 0.0023 |
| Softmax | 0.5257 ± 0.0048 |
| Softmax + logQ | **0.6987 ± 0.0021** |

Le classement reste le même avec HR@10_s100 : Softmax + logQ arrive en première position, suivie de BCE, BPR et Softmax.

Les résultats sont donc cohérents avec Recall@10 et NDCG@10 dans cette expérience. Cependant, comme l'expliquent Krichene et Rendle (2020), les métriques calculées avec un nombre limité de négatifs échantillonnés peuvent donner un classement différent de celui obtenu avec une évaluation sur tout le catalogue. Le résultat dépend notamment du nombre et de la méthode d'échantillonnage des négatifs.

## Exercice 5 : SASRec

### 1. Comparaison de SASRec avec les modèles précédents

Je compare SASRec avec le meilleur modèle Two-Tower (`sm-logq-feat`) et le modèle de popularité, en utilisant le même découpage des données.

| Modèle | Recall@10 | NDCG@10 | Popularité moyenne | Couverture |
|---|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.4163 | 0.0534 |
| Two-Tower (`sm-logq-feat`) | 0.0823 | 0.0409 | 0.1927 | 0.5820 |
| SASRec (`ce`) | **0.3253** | **0.1895** | 0.1297 | 0.6775 |

SASRec obtient de meilleures performances que les deux modèles précédents. Son Recall@10 et son NDCG@10 sont nettement supérieurs. Il propose également des recommandations moins populaires et couvre une plus grande partie du catalogue.

Cette amélioration vient notamment de sa capacité à prendre en compte l'ordre des films dans l'historique de chaque utilisateur.

**Évolution du NDCG@10 sur l'ensemble de validation :**

![Courbe de validation SASRec](images/ex5.png)

La courbe montre une progression rapide au début de l'entraînement, puis une stabilisation autour de 0.20. Le meilleur résultat est obtenu à l'époque 190, avec un NDCG@10 de 0.2022.

### 2. Ablation de l'ordre des séquences

Lorsque je mélange l'ordre des films dans les séquences à chaque époque, les performances diminuent fortement.

| Modèle | Recall@10 | NDCG@10 |
|---|---:|---:|
| SASRec (`ce`) | 0.3253 | 0.1895 |
| SASRec (`shuffled`) | 0.0712 | 0.0357 |

Le mélange de l'ordre fait perdre une grande partie du gain obtenu avec SASRec. Le modèle a donc besoin de l'ordre chronologique pour apprendre les préférences et les habitudes des utilisateurs.

Cela rejoint l'observation de l'exercice 1.2 : 42.1 % des utilisateurs ont les deux dernières interactions avec le même horodatage. Pour ces utilisateurs, l'ordre entre ces deux films n'est pas forcément fiable. Malgré cela, l'ordre reste très informatif pour la majorité des séquences.

### 3. Masque de remplissage (*padding mask*)

J'ai comparé le modèle normal (`ce`) avec le modèle utilisant `src_key_padding_mask` (`padmask`).

| Modèle | Loss à la première époque | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| `ce` | 7.6635 | 0.3253 | 0.1895 |
| `padmask` | 7.6632 | 0.0091 | 0.0045 |

Les pertes initiales sont presque identiques. Cependant, les performances de `padmask` sont beaucoup plus faibles.

Le test de `test_padmask.py` montre que :

- En mode entraînement (`train`), aucune valeur NaN n'est détectée, sur CPU comme sur GPU.
- En mode évaluation (`eval`), des valeurs NaN apparaissent sur toutes les positions de la première séquence, sur CPU comme sur GPU.

Cela vient du padding à gauche combiné au masque causal et au masque de padding. À la première position, aucun élément n'est accessible pour l'attention. Le chemin d'exécution utilisé en évaluation produit alors des valeurs NaN.

Cela explique les très mauvaises performances de `padmask` : les représentations utilisées pour certaines recommandations sont invalides en évaluation.

La dernière partie de `rank_of_target` vérifie si le score du film cible est fini. Si ce n'est pas le cas, elle lui attribue le dernier rang possible (`scores.size(1)`). Sans cette vérification, un score NaN pourrait produire un rang incorrect, généralement -1 avec le mode pessimiste. Le film serait alors considéré à tort comme très bien classé. Cette vérification évite donc de fausser les métriques d'évaluation.

### 4. Vérification de la recherche avec FAISS

Les résultats de FAISS sont identiques à ceux de `torch.topk` pour 100 % des utilisateurs. Le Recall@10 obtenu est de 0.3253.

La recherche prend 716.2 ms pour les 6040 utilisateurs, soit 118.6 µs par utilisateur. Pour une seule requête, elle prend 0.379 ms.

L'utilisation de `IndexFlatIP` est adaptée même si les vecteurs ne sont pas normalisés. En effet, cet index calcule le produit scalaire entre les vecteurs. C'est exactement le calcul utilisé par le modèle avec `self.hidden(seq) @ self.item.weight.T`.

La normalisation serait nécessaire pour utiliser la similarité cosinus, mais elle n'est pas nécessaire ici puisque le modèle utilise le produit scalaire.

## Rapport final

### 1. Tableau général des résultats

Les résultats sont présentés avec le protocole *leave-last-out*. Pour BCE et BPR, je présente la moyenne des trois graines (0, 1 et 2). EASE est également ajouté au tableau, avec λ = 300, qui donne le meilleur NDCG@10 sur la validation.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 | Pop. moyenne | Couverture | GAP niche | GAP divers | GAP blockbuster | Durée (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — |
| Two-Tower `sm` | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 0.43 |
| Two-Tower `sm-logq` | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 0.40 |
| Two-Tower `sm-logq-feat` | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 0.61 |
| Two-Tower `sm-logq-t05` | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 0.46 |
| Two-Tower BCE | 0.0662 | 0.0317 | 0.1150 | 0.0439 | 0.6654 | 0.2227 | 0.4862 | 0.4842 | 0.4253 | 0.3786 | 0.49 |
| Two-Tower BPR | 0.0630 | 0.0312 | 0.1138 | 0.0439 | 0.6518 | 0.1697 | 0.5873 | -0.0455 | 0.0807 | 0.1550 | 0.45 |
| EASE (λ = 300) | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6877 | 0.2314 | 0.3748 | 0.5909 | 0.5055 | 0.3541 | — |
| SASRec `ce` | **0.3253** | **0.1895** | **0.4301** | **0.2160** | **0.8290** | 0.1297 | 0.6775 | -0.2031 | -0.1650 | -0.1720 | 1.24 |

La popularité dure environ 3,2 secondes à l'exécution. EASE dure environ 12,9 secondes à l'exécution complète. Ces deux durées ne correspondent pas à des entraînements classiques. Les durées de BCE et BPR sont les moyennes des trois entraînements.

### 2. Biais de popularité

Les GAP mesurent l'écart entre la popularité moyenne des films recommandés et celle des films consommés par chaque groupe.

- Un GAP positif indique une amplification de la popularité.
- Un GAP négatif indique que le modèle recommande des films moins populaires que ceux consommés habituellement.
- Un GAP proche de zéro indique que le modèle respecte davantage le profil de popularité du groupe.

Le modèle de popularité présente les biais les plus importants, particulièrement pour le groupe niche (GAP = 2.8355). Il recommande uniquement des films populaires et sa couverture est très faible (5.34 %).

EASE présente également des GAP positifs pour les trois groupes. Il amplifie donc la popularité, surtout pour les groupes niche (0.5909) et divers (0.5055). Sa couverture est de 37.48 %.

Le Two-Tower sans correction logQ présente des GAP négatifs pour les trois groupes et une couverture presque totale (99.57 %). L'ajout de logQ améliore la précision, mais augmente les GAP et réduit la couverture.

SASRec obtient les meilleurs résultats en précision, avec des GAP négatifs pour les trois groupes et une couverture de 67.75 %. Il recommande donc des films moins populaires que ceux consommés habituellement par les utilisateurs.

Cependant, le meilleur modèle en NDCG n'est pas forcément le moins biaisé. Par exemple, BPR présente des GAP plus proches de zéro que SASRec pour les trois groupes. À l'inverse, le modèle `sm` présente des GAP négatifs importants en valeur absolue, ce qui signifie qu'il recommande des films beaucoup moins populaires que ceux consommés habituellement par les utilisateurs.

Il faut donc prendre en compte à la fois la précision, la couverture et les GAP pour comparer les modèles.

### 3. Coupure temporelle globale

La coupure temporelle globale contient :

- 523 utilisateurs de validation.
- 1 180 utilisateurs de test.
- 171 utilisateurs de test sans historique d'entraînement, soit 14.49 %.

Les résultats des trois modèles sont les suivants :

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 | Pop. moyenne | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularité | 0.0568 | **0.0309** | 0.0949 | **0.0405** | 0.4805 | 0.3400 | 0.0399 |
| Two-Tower + logQ | 0.0398 | 0.0193 | 0.0746 | 0.0280 | 0.4559 | 0.1431 | 0.6082 |
| SASRec | 0.0568 | 0.0271 | **0.1000** | 0.0381 | **0.5788** | **0.1009** | 0.4660 |

Le classement change par rapport au *leave-last-out*. Avec ce dernier, SASRec était largement meilleur. Avec la coupure globale, la popularité obtient le meilleur NDCG@10, suivie de SASRec puis du Two-Tower.

La coupure globale représente mieux un déploiement réel, car elle respecte une séparation temporelle commune et permet d'évaluer le système sur des utilisateurs sans historique d'entraînement.

Le Two-Tower basé sur les identifiants ne peut pas apprendre une représentation personnalisée pour un utilisateur sans interactions d'entraînement. SASRec ne dispose pas non plus de séquence historique pour personnaliser ses recommandations.

Une solution de repli basée sur la popularité est donc nécessaire pour ces utilisateurs.

### 4. Comparaison des métriques échantillonnées

Le classement selon `HR@10_s100` n'est pas toujours le même que celui obtenu avec NDCG@10 sur tout le catalogue.

Avec les modèles Two-Tower, `sm-logq` obtient un HR@10_s100 de 0.7008, supérieur à celui de `sm-logq-feat` (0.6944), alors que `sm-logq-feat` obtient un meilleur NDCG@10 (0.0409 contre 0.0394).

EASE obtient également un NDCG@10 de 0.0476, supérieur à celui des modèles Two-Tower, mais son HR@10_s100 (0.6877) reste inférieur à celui de `sm-logq` (0.7008).

Pour BCE et BPR, le classement est proche avec les deux types de métriques. Softmax + logQ arrive en première position avec HR@10_s100 comme avec NDCG@10.

Avec SASRec, le modèle `ce` obtient les meilleurs résultats avec les deux métriques sur le protocole *leave-last-out*.

Avec la coupure temporelle globale, le classement change également. Sur tout le catalogue, la popularité obtient le meilleur NDCG@10 (0.0309), devant SASRec (0.0271) et Two-Tower (0.0193). En revanche, avec HR@10_s100, SASRec arrive en première position (0.5788), devant la popularité (0.4805) et Two-Tower (0.4559).

Les métriques échantillonnées ne reproduisent donc pas toujours le classement obtenu sur tout le catalogue. Je privilégie les métriques calculées sur l'ensemble du catalogue pour comparer les modèles.

### 5. Architecture recommandée pour une plateforme de streaming

Pour une plateforme avec 10 millions de films et une latence maximale de 50 ms par requête, je recommande une architecture en plusieurs étapes :

1. **Génération des candidats :** utiliser un modèle Two-Tower pour récupérer rapidement quelques centaines de films pertinents parmi les 10 millions. FAISS permet d'accélérer cette recherche.
2. **Classement :** utiliser un modèle plus précis, comme un modèle basé sur les interactions utilisateur-film, pour classer les candidats.
3. **Réordonnancement :** appliquer des règles supplémentaires pour diversifier les recommandations et éviter de proposer uniquement les films les plus populaires.

Pour l'entraînement, je recommande d'utiliser une loss BPR ou Softmax avec correction logQ, ainsi que des négatifs difficiles (*hard negatives*) pour améliorer la qualité des recommandations.

L'évaluation doit être faite avec un découpage temporel global, afin de simuler une situation réelle de déploiement. Je suivrais notamment Recall@10, NDCG@10, la couverture du catalogue et les métriques de biais de popularité.

Pour respecter la contrainte de latence, je propose le budget suivant :
- Recherche FAISS : 10 à 15 ms.
- Classement : 20 à 25 ms.
- Réordonnancement : 5 à 10 ms.

**Le budget total des trois étapes doit rester inférieur ou égal à 50 ms, en incluant les autres traitements nécessaires.**

### 6. Bonus : EASE

J'ai testé EASE avec plusieurs valeurs de régularisation : λ = 100, 300, 1000 et 3000.

La valeur λ = 300 donne le meilleur NDCG@10 sur la validation, avec 0.0492.

Sur le jeu de test, EASE obtient :

- Recall@10 : 0.0972.
- NDCG@10 : 0.0476.
- Recall@20 : 0.1642.
- NDCG@20 : 0.0644.
- HR@10_s100 : 0.6877.
- Couverture : 0.3748.

EASE dépasse les variantes Two-Tower, BCE et BPR en NDCG@10. Il reste cependant derrière SASRec, qui exploite l'ordre des interactions dans l'historique des utilisateurs.

Cette expérience montre qu'un modèle linéaire peut être très compétitif face à des modèles neuronaux plus complexes. Il est donc important de comparer plusieurs approches et de ne pas supposer qu'un modèle plus complexe sera forcément meilleur.

EASE présente toutefois des GAP positifs pour les trois groupes, ce qui montre qu'il amplifie la popularité par rapport aux profils des utilisateurs.

Les résultats de NCF ne figurent pas dans mes expériences présentées ici. Je ne peux donc pas faire de comparaison chiffrée directe avec ce modèle.