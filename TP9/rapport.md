# Exercice 0 — Environnement

- PyTorch : `2.14.1+cu130`
- Transformers : `5.27.1`
- Chronos : `2.3.2`
- GPU : NVIDIA L4 (23,7 Go)

**Résultat de Chronos-2-small :**

```text
Quantiles (1, 24, 3), MAE médiane 0.017 (amplitude 1), 770 ms sur CPU
```

La MAE est faible : le modèle reproduit correctement la sinusoïde.

# Exercice 1 — Exploration des données

### 1. Échelles

La consommation moyenne varie fortement selon les clients :

- Minimum : **2,46 kW**.
- Médiane : **147,5 kW**.
- Maximum : **50 133 kW**.

Une MAE globale serait dominée par les gros consommateurs. Il faut donc normaliser les erreurs par client.

### 2. Saisonnalités

La consommation est faible la nuit (minimum vers 4 h) et atteint son maximum vers 19 h.

La différence semaine/week-end est modérée : **1,009** en semaine contre **0,976** le week-end.

Je choisis une période de **24 heures** pour la naïve saisonnière et l'échelle de la MASE, car le cycle journalier domine.

### 3. Changements d'heure

Le passage à l'heure d'été provoque une chute inhabituelle de la consommation normalisée à 1 h (0,16 à 0,20). Au passage à l'heure d'hiver, elle est plus élevée (1,05 à 1,12).

Ces valeurs ne doivent pas être interprétées comme une variation réelle de la consommation. Elles peuvent être liées à la représentation des heures locales lors du changement d'heure. Une correction fiable nécessite les horodatages UTC ou les informations exactes de fuseau horaire. Je ne les corrige donc pas sans ces informations.

### 4. Zéros

**6 clients sur 321** ont plus de 10 % d'heures à zéro. Cela peut correspondre à un arrêt d'activité, un compteur muet ou des données manquantes.

Pour une série constante, l'échelle de la MASE est nulle : la métrique devient alors indéfinie.

**Source des données :** ElectricityLoadDiagrams20112014,
Artur Trindade, UCI Machine Learning Repository, 2015.
[DOI : 10.24432/C58C86](https://doi.org/10.24432/C58C86).
Licence : CC BY 4.0.

# Exercice 2 — Backtesting sans fuite

### 1. Création des fenêtres

J'ai créé les fenêtres de validation et de test pour les trois plis.

![Fenêtres d'évaluation](images/ex2.png)

L'empreinte `sha` garantit que tous les modèles utilisent les mêmes fenêtres et permet de vérifier la comparabilité des résultats.

### 2. Normalisation

**Pourquoi ne pas normaliser sur toute la série ?**

Cela utiliserait des informations futures dans l'entraînement. La moyenne et l'écart-type doivent être calculés uniquement sur les données d'entraînement.

**Peut-on utiliser cette normalisation en production ?**

Non. Les valeurs futures ne sont pas disponibles en production.

**RevIN provoque-t-il une fuite ?**

Non. RevIN normalise chaque fenêtre à partir de son contexte passé. Il complète la normalisation par pli, sans la rendre inutile.

### 3. Chevauchement entre contexte et blocs

Ce chevauchement n'est pas une fuite. Pour prévoir le lendemain, le modèle peut utiliser les consommations déjà observées, même si elles appartiennent à la validation ou au test. Il ne reçoit jamais les valeurs qu'il doit prédire.

### 4. Pourquoi ne pas tirer les fenêtres au hasard ?

Les fenêtres voisines partagent beaucoup de données. Un tirage aléatoire pourrait placer des fenêtres très proches dans l'entraînement et le test, ce qui donnerait des résultats trop optimistes.

Je conserve donc un découpage chronologique : entraînement sur le passé, puis validation et test sur le futur.

# Exercice 3 — Baselines et métriques

### 1. Résultats des baselines

| Pli | Baseline | MASE | CRPS |
|:---:|---|---:|---:|
| 1 | Naïve | 3,057 | 0,2541 |
| 1 | Naïve saisonnière (24 h) | **0,919** | **0,0639** |
| 1 | Naïve saisonnière (168 h) | 1,101 | 0,0905 |
| 2 | Naïve | 3,742 | 0,2803 |
| 2 | Naïve saisonnière (24 h) | **0,992** | **0,0590** |
| 2 | Naïve saisonnière (168 h) | 1,300 | 0,0784 |
| 3 | Naïve | 3,419 | 0,2339 |
| 3 | Naïve saisonnière (24 h) | 1,265 | 0,0891 |
| 3 | Naïve saisonnière (168 h) | **1,163** | **0,0768** |

La naïve saisonnière 24 h est meilleure sur les plis 1 et 2. La version 168 h gagne sur le pli 3.

La version 24 h peut se tromper entre un jour de semaine et un week-end. La version 168 h peut se tromper lorsque le profil du même jour de la semaine précédente a changé.

### 2. MASE et WQL

La MASE de la naïve 24 h n'est pas exactement égale à 1, car son échelle est calculée sur l'entraînement et son erreur sur le test.

Une MASE de 0,8 signifie que l'erreur représente 80 % de celle de la référence saisonnière.

Le WQL donne plus de poids aux gros consommateurs, car il est normalisé par la somme des consommations. La MASE moyenne donne un poids égal à chaque fenêtre après normalisation.

### 3. Pourquoi la naïve est-elle mauvaise ?

La naïve répète la dernière valeur pendant 24 heures. Elle ignore les variations horaires : une consommation nocturne est donc répétée pendant la journée.

### 4. Couverture à 80 %

| Pli | Naïve | Naïve 168 h | Naïve 24 h |
|:---:|---:|---:|---:|
| 1 | 76,6 % | 73,0 % | 77,8 % |
| 2 | 80,6 % | 79,2 % | 82,1 % |
| 3 | 70,7 % | 76,5 % | 75,3 % |

La couverture varie autour de 80 %. Cela peut s'expliquer par une différence entre les erreurs de validation et de test, ainsi que par les variations des erreurs selon l'heure.

Aucun croisement de quantiles n'a été observé pour les baselines.

# Exercice 4 — Modèles de prévision

### 1. Du CI 4 au CI 9

| Élément | CI 4 – Modèle de langage | CI 9 – Prévision électrique |
|---|---|---|
| Entrée | Tokens | Consommations numériques |
| Sortie | Scores du vocabulaire | 9 quantiles sur 24 heures |
| Perte | Cross-entropy | Pinball loss |
| Prédiction | Caractère suivant | 24 heures directement |

Contrairement au CI 4, le modèle prédit ici les 24 prochaines heures en une seule passe, sans génération autoregressive.

**Calcul des paramètres du LSTM :**

- Embedding : $1 \times 64 + 64 = 128$.
- LSTM : $4 \times 256 \times (64 + 256 + 2) = 329\,728$.
- Couche de sortie : $256 \times 216 + 216 = 55\,512$.
- RevIN : 2 paramètres.

**Total : 385 370 paramètres**, comme indiqué par `train.py`.

### 2. TCN

Le champ réceptif du modèle est de **509 heures**, ce qui couvre le contexte de 336 heures.

Avec les six premières dilatations (1, 2, 4, 8, 16 et 32) et deux convolutions de taille 3 par bloc :

$$
R = 1 + 2(3-1)(1+2+4+8+16+32) = 253
$$

Six blocs suffisent donc déjà à couvrir une semaine (168 heures).

### 3. PatchTST

Avec un contexte de 336 heures, des patches de taille 16 et un pas de 8 :

$$
N = \frac{336-16}{8}+1 = 41
$$

L'encodeur traite 41 tokens au lieu de 336. Le coût de l'attention est donc réduit d'environ :

$$
\left(\frac{336}{41}\right)^2 \approx 67
$$

La tête de prédiction contient environ **1 133 784 paramètres**, soit la majorité des paramètres du modèle.

### 4. Indépendance par canal

Pour le pli 1, il y a 19 176 heures d'entraînement.

Nombre de fenêtres par client :

$$
19\,176 - 336 - 24 + 1 = 18\,817
$$

Pour 321 clients :

$$
18\,817 \times 321 = 6\,040\,257
$$

Un modèle partagé permet d'apprendre des tendances communes entre les clients. En revanche, il ne prend pas directement en compte leurs relations.

### 5. Résultats

| Pli | Modèle | MASE | CRPS |
|:---:|---|---:|---:|
| 1 | Naïve saisonnière 24 h | 0,919 | 0,0639 |
| 1 | DLinear | 0,816 | 0,0604 |
| 1 | LSTM | 0,963 | 0,0691 |
| 1 | TCN | 0,861 | 0,0633 |
| 1 | PatchTST | **0,789** | **0,0572** |
| 2 | Naïve saisonnière 24 h | 0,992 | 0,0590 |
| 2 | DLinear | 0,892 | 0,0568 |
| 2 | LSTM | 1,046 | 0,0645 |
| 2 | TCN | 0,939 | 0,0584 |
| 2 | PatchTST | **0,855** | **0,0509** |
| 3 | Naïve saisonnière 24 h | 1,265 | 0,0891 |
| 3 | DLinear | 1,055 | 0,0727 |
| 3 | LSTM | 1,179 | 0,0754 |
| 3 | TCN | 1,090 | 0,0719 |
| 3 | PatchTST | **0,999** | **0,0658** |

PatchTST obtient les meilleurs résultats sur les trois plis. DLinear et TCN dépassent également la naïve saisonnière 24 h. Le LSTM est moins performant que cette baseline.

**Meilleur pas d'entraînement :**

| Modèle | Pli 1 | Pli 2 | Pli 3 |
|---|---:|---:|---:|
| DLinear | 2000 | 1800 | 2000 |
| LSTM | 2000 | 2000 | 2000 |
| TCN | 2000 | 2000 | 2000 |
| PatchTST | 2000 | 1400 | 2000 |

Dans 10 cas sur 12, le meilleur résultat est atteint au dernier pas. Le budget de 2 000 pas pourrait donc être insuffisant.

### 6. Effet des fuites

Comparaison des expériences DLinear sur le pli 1 :

| Expérience | MASE | CRPS | Couverture |
|---|---:|---:|---:|
| Référence | 0,816 | **0,0603** | 77,5 % |
| Fuite du scaler | 0,817 | 0,0604 | 77,9 % |
| Fuite des fenêtres | **0,813** | 0,0607 | 79,9 % |

Les résultats sont très proches. Les fuites n'apportent pas d'amélioration significative. RevIN peut réduire l'effet de la fuite du scaler, et seule une partie des fenêtres tirées aléatoirement contient des observations du test.

Une fuite reste une erreur méthodologique, même si son effet sur les métriques est faible, car elle utilise des informations indisponibles au moment réel de la prévision.

# Exercice 5 — Chronos-2 en zéro-shot

### 1. Protocole

J'ai évalué les trois modèles sans entraînement sur nos données, en conservant :

- Les mêmes fenêtres de test.
- Un contexte de 336 heures.
- Un horizon de 24 heures.
- Les mêmes neuf quantiles et les mêmes métriques.

Chronos-2 effectue lui-même la normalisation des séries.

Le contexte de 336 heures garantit une comparaison avec les mêmes informations historiques. Le test à 2 048 heures est présenté séparément, car il donne davantage de contexte à Chronos-2-small.

### 2. Résultats

| Modèle | Pli | MASE | CRPS | Couverture 80 % |
|---|:---:|---:|---:|---:|
| Chronos-2-small | 1 | 0,731 | 0,0516 | 76,2 % |
| Chronos-2-small | 2 | 0,798 | 0,0490 | 76,0 % |
| Chronos-2-small | 3 | 0,987 | 0,0644 | 72,2 % |
| Chronos-2 | 1 | **0,716** | **0,0507** | 77,5 % |
| Chronos-2 | 2 | **0,758** | **0,0460** | 78,1 % |
| Chronos-2 | 3 | **0,878** | **0,0574** | 74,7 % |
| Chronos-2-synth | 1 | 0,802 | 0,0576 | 75,0 % |
| Chronos-2-synth | 2 | 0,841 | 0,0519 | 76,2 % |
| Chronos-2-synth | 3 | 1,011 | 0,0647 | 72,1 % |

Chronos-2 obtient les meilleurs résultats sur les trois plis. Chronos-2-small reste proche avec environ quatre fois moins de paramètres.

Chronos-2 et Chronos-2-small dépassent PatchTST sur les trois plis.
La comparaison de Chronos-2-synth avec PatchTST est mitigée.
Il obtient un meilleur MASE uniquement sur le pli 2 et un meilleur
CRPS uniquement sur le pli 3.

Les couvertures restent sous 80 % : les intervalles sont trop confiants.

### 3. Contamination du pré-entraînement

La table 6 de l'article d'Ansari et al. (2025) indique que **Electricity** a été utilisé pour le pré-entraînement de Chronos-2 : 370 séries aux fréquences 15 min, 1 h, 1 jour et 1 semaine ([article, table 6](https://arxiv.org/abs/2510.15821)).

Notre TP utilise aussi Electricity, avec 321 clients horaires. Il existe donc un risque de contamination, ce qui invite à interpréter les bons résultats avec prudence.

Chronos-2-synth, pré-entraîné uniquement sur des données synthétiques, obtient de moins bons résultats. Cela suggère un avantage du pré-entraînement sur des séries réelles, sans permettre de mesurer précisément l'effet de la contamination.

La présence d'Electricity dans le pré-entraînement ne prouve toutefois pas que nos fenêtres de test exactes ont été vues par le modèle.

### 4. Coût

Temps d'inférence pour 1 000 fenêtres :

| Modèle | Matériel | Temps |
|---|---|---:|
| Chronos-2-small | CPU | 3,70 s |
| Chronos-2-small | NVIDIA L4 | 0,48 à 1,19 s |
| Chronos-2 | NVIDIA L4 | 1,20 s |
| Chronos-2-synth | NVIDIA L4 | 1,21 s |

Chronos-2 ne nécessite aucun entraînement sur nos données.

Comparaison avec les temps d'entraînement cumulés sur les trois plis de l'exercice 4 :

| Modèle | Paramètres | Temps d'entraînement |
|---|---:|---:|
| DLinear | 145 586 | 14,6 s |
| LSTM | 385 370 | 76,1 s |
| TCN | 175 002 | 58,2 s |
| PatchTST | 1 538 650 | 32,5 s |

Chronos-2 offre de bonnes performances sans entraînement spécifique, mais son inférence est plus coûteuse que celle des modèles déjà entraînés.

### Bonus : contexte de 2 048 heures

J'ai testé Chronos-2-small avec un contexte de 2 048 heures au lieu de 336 heures.

| Pli | Contexte | MASE | CRPS | Couverture | Largeur |
|:---:|---:|---:|---:|---:|---:|
| 1 | 336 h | 0,731 | 0,0516 | 76,2 % | 0,185 |
| 1 | 2 048 h | **0,705** | **0,0497** | 74,9 % | 0,162 |
| 2 | 336 h | 0,798 | 0,0490 | 76,0 % | 0,169 |
| 2 | 2 048 h | **0,761** | **0,0462** | 74,7 % | 0,156 |
| 3 | 336 h | 0,987 | 0,0644 | 72,2 % | 0,168 |
| 3 | 2 048 h | **0,984** | 0,0651 | 71,6 % | 0,161 |

Le contexte de 2 048 heures améliore le MASE sur les trois plis et le CRPS sur les deux premiers. Les intervalles sont plus étroits, mais leur couverture diminue.

Le gain est intéressant, mais reste limité et ne concerne pas toutes les métriques.

# Exercice 6 — Prévision probabiliste et synthèse 

### 1. Calibration des intervalles

La couverture cible est de 80 %.

| Modèle | Couverture | Largeur 80 % |
|---|---:|---:|
| Chronos-2 | 76,7 % | 0,170 |
| Chronos-2-small | 74,8 % | 0,174 |
| Chronos-2-synth | 74,4 % | 0,193 |
| PatchTST | 77,4 % | 0,201 |
| DLinear | 77,2 % | 0,290 |
| LSTM | 76,2 % | 0,258 |
| TCN | **80,0 %** | 0,260 |
| Naïve 24 h | 78,4 % | 0,233 |
| Naïve 168 h | 76,3 % | 0,304 |
| Naïve | 76,0 % | 0,925 |

Le TCN est le mieux calibré en moyenne. Les autres modèles ont une couverture inférieure à 80 % : ils sont trop confiants. Aucun n'est globalement trop prudent.

À couverture proche, Chronos-2 produit les intervalles les plus étroits (0,170), mais sa couverture reste inférieure à la cible.

### 2. Croisements de quantiles

| Modèle | Croisements |
|---|---:|
| DLinear | 9,08 % |
| PatchTST | 4,24 % |
| LSTM | 2,71 % |
| TCN | 0,80 % |
| Chronos-2 | 0,14 % |
| Chronos-2-small | 0,11 % |
| Chronos-2-synth | 0,13 % |
| Baselines | 0 % |

Les modèles entraînés prédisent les quantiles avec des sorties distinctes, sans garantir leur ordre. Des croisements peuvent donc apparaître.

Chronos-2 en produit très peu, probablement grâce à sa méthode de génération des quantiles, qui préserve mieux leur ordre.

Le tri des quantiles dans `save_preds` ne dégrade pas la perte pinball totale : pour un même ensemble de valeurs, les associer dans l'ordre croissant aux niveaux de quantiles croissants minimise ou conserve cette perte. En revanche, ce tri masque les croisements produits initialement par le modèle.

### 3. CRPS d'une prévision ponctuelle
Pour une prévision ponctuelle, la distribution est concentrée sur une seule valeur $\hat y$.

En utilisant la formule :

$$
\mathrm{CRPS}(F,y)=\mathbb{E}|X-y|-\frac{1}{2}\mathbb{E}|X-X'|
$$

Comme $X=X'=\hat y$, le deuxième terme est nul. Donc :

$$
\boxed{\mathrm{CRPS}(F,y)=|y-\hat y|}
$$

Le CRPS généralise donc l'erreur absolue. Il permet de comparer les prévisions ponctuelles et probabilistes avec la même métrique. Un modèle probabiliste doit toutefois bien représenter l'incertitude pour obtenir un bon score.

### 4. Analyse du graphique de prévision

![alt text](images/prevision_2014-12-15_MT_297.png)

Les modèles suivent globalement bien la consommation observée.

La largeur des intervalles varie selon l'heure pour DLinear, PatchTST et les modèles Chronos. Elle s'adapte donc à l'incertitude des prévisions. Pour `snaive24`, elle reste presque constante.

Les baselines utilisent les mêmes quantiles de résidus pour toutes les heures. Elles ne prennent donc pas en compte les variations d'incertitude selon l'heure.

Sur cette fenêtre, `snaive24` obtient le meilleur CRPS (4,7 kWh), suivi de Chronos-2 (4,8 kWh). Ce résultat concerne un seul client et un seul jour : il ne représente pas les performances globales.



# Rapport final

## 1. Protocole et tableau général

J'ai évalué les modèles sur **3 plis**, avec un contexte de 336 heures (\(L=336\)) et un horizon de 24 heures (\(H=24\)). Chaque pli contient 8 988 fenêtres de test.

La normalisation est calculée uniquement sur les données d'entraînement. Les modèles neuronaux utilisent RevIN. Chronos effectue sa propre normalisation.

Les modèles entraînés utilisent un budget maximal de 2 000 pas, avec sélection du meilleur résultat sur la validation. Ils ont été exécutés sur NVIDIA H100 NVL. Chronos utilise une NVIDIA L4 et les baselines sont évaluées sur CPU.

| Modèle | Plis | MASE | Gain MASE | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 3 | 0,784 ± 0,069 | +25,4 % | **0,0514 ± 0,0047** | 76,7 % | 0,170 | 0,14 % |
| Chronos-2-small | 3 | 0,839 ± 0,108 | +20,7 % | 0,0550 ± 0,0067 | 74,8 % | 0,174 | 0,11 % |
| Chronos-2-synth | 3 | 0,885 ± 0,090 | +16,0 % | 0,0581 ± 0,0052 | 74,4 % | 0,193 | 0,13 % |
| PatchTST | 3 | 0,881 ± 0,087 | +16,3 % | 0,0580 ± 0,0061 | 77,4 % | 0,201 | 4,24 % |
| DLinear | 3 | 0,921 ± 0,100 | +12,6 % | 0,0633 ± 0,0068 | 77,2 % | 0,290 | 9,08 % |
| TCN | 3 | 0,964 ± 0,095 | +8,5 % | 0,0645 ± 0,0056 | **80,0 %** | 0,260 | 0,80 % |
| LSTM | 3 | 1,062 ± 0,089 | -1,1 % | 0,0697 ± 0,0045 | 76,2 % | 0,258 | 2,71 % |
| Naïve 24 h | 3 | 1,059 ± 0,149 | 0,0 % | 0,0707 ± 0,0132 | 78,4 % | 0,233 | 0 % |
| Naïve 168 h | 3 | 1,188 ± 0,083 | -14,3 % | 0,0819 ± 0,0061 | 76,3 % | 0,304 | 0 % |
| Naïve | 3 | 3,406 ± 0,280 | -226,7 % | 0,2561 ± 0,0190 | 76,0 % | 0,925 | 0 % |

Le gain MASE est calculé par rapport à la naïve saisonnière 24 h. Les valeurs après ± représentent l'écart-type entre les plis.

Chronos-2 obtient le meilleur CRPS. PatchTST est le meilleur modèle entraîné. Le TCN est le mieux calibré, avec une couverture de 80 %.

Le test bonus avec 2 048 heures donne un CRPS de 0,0537 et un gain MASE de 22,9 %. Il améliore légèrement les résultats de Chronos-2-small avec 336 heures.

## 2. Coût et précision

Le coût total est calculé en additionnant le temps d'entraînement et le temps d'inférence sur les 26 964 fenêtres des trois plis.

Le gain CRPS est calculé par rapport à la naïve saisonnière 24 h (CRPS = 0,0707).

| Modèle | Paramètres | Entraînement (s) | Inférence (s/1 000) | Coût total (s) | Gain CRPS |
|---|---:|---:|---:|---:|---:|
| Chronos-2 | 119 477 664 | 0 | 1,2045 | 32,48 | +27,3 % |
| Chronos-2-small (GPU) | 27 934 624 | 0 | 0,7187 | 19,38 | +22,2 % |
| Chronos-2-small (CPU) | 27 934 624 | 0 | 3,6955 | 99,65 | +22,2 % |
| Chronos-2-small (2048 h) | 27 934 624 | 0 | 1,8865 | 50,87 | +24,0 % |
| Chronos-2-synth | 118 985 888 | 0 | 1,2085 | 32,59 | +17,8 % |
| PatchTST | 1 538 650 | 32 | 0,0030 | 32,08 | +18,0 % |
| DLinear | 145 586 | 15 | 0,0003 | 15,01 | +10,5 % |
| TCN | 175 002 | 58 | 0,0105 | 58,28 | +8,8 % |
| LSTM | 385 370 | 76 | 0,0062 | 76,17 | +1,4 % |
| Naïve 24 h | 0 | 0 | 0,0034 | 0,09 | 0 % |
| Naïve 168 h | 0 | 0 | 0,0032 | 0,09 | -15,8 % |
| Naïve | 0 | 0 | 0,0200 | 0,54 | -262,2 % |

![Coût total contre CRPS](images/cout_total_vs_crps_tp9.png)

Chronos-2 offre le meilleur CRPS, avec une amélioration de 27,3 %. Chronos-2-small est plus rapide et conserve un bon niveau de précision.

PatchTST apporte une amélioration de 18 % avec un temps d'inférence très faible. DLinear est encore plus rapide, mais moins précis.

Les écarts entre modèles sont parfois proches des écarts entre plis. Les différences entre les meilleurs modèles doivent donc être interprétées avec prudence. En revanche, les baselines naïves sont nettement moins performantes.

*Les coûts sont indicatifs : les modèles ont été exécutés sur des matériels différents (H100 NVL, L4 et CPU).*

*Note : le temps d'inférence de Chronos-2-small sur CPU a été mesuré uniquement sur le pli 1. Les 99,65 secondes correspondent à une extrapolation sur les trois plis, et non à une mesure directe.*

## 3. Recommandation pour un fournisseur d'électricité

Je recommande **PatchTST** pour une première mise en production.

Il obtient les meilleurs résultats parmi les modèles entraînés, avec un CRPS de 0,0580, et son inférence est très rapide. Il constitue un bon compromis pour prévoir la consommation de 300 000 clients.

Je mettrais en place le protocole suivant :

- Prévoir chaque soir les 24 prochaines heures à partir des 336 dernières heures.
- Réentraîner le modèle régulièrement, par exemple chaque semaine, avec les données les plus récentes.
- Recalibrer les intervalles sur une période récente pour atteindre une couverture proche de 80 %.
- Surveiller les erreurs, le CRPS, la couverture, la largeur des intervalles et les données manquantes.
- Détecter les changements de consommation (dérive) et déclencher une alerte ou un réentraînement si les performances se dégradent.

Si les données des clients sont présentes dans le pré-entraînement de Chronos-2, je vérifierais les risques de contamination avant de l'utiliser. Si sa licence interdit l'usage commercial, je ne pourrais pas le déployer. Je conserverais alors PatchTST ou DLinear, après vérification des licences du code et des dépendances.

## 4. Limites

Cette étude présente plusieurs limites :

- **Trois plis seulement** : les résultats peuvent dépendre des périodes choisies.
- **Une seule graine** : je ne mesure pas la variabilité liée à l'initialisation.
- **Aucun réglage d'hyperparamètres** : certains modèles pourraient être améliorés.
- **Contamination possible** : Electricity figure dans le pré-entraînement de Chronos-2, mais le chevauchement exact avec nos fenêtres de test n'est pas connu.
- **Taille des données** : l'expérience porte sur 321 clients, alors que le fournisseur en possède 300 000.

Les résultats montrent clairement que la naïve simple est peu performante et que Chronos-2 obtient le meilleur CRPS sur nos trois plis. En revanche, le classement précis des meilleurs modèles doit être confirmé avec plusieurs graines, davantage de plis et un réglage des hyperparamètres.

## 5. Bonus : contexte de 2 048 heures

Avec 2 048 heures de contexte, Chronos-2-small obtient un MASE moyen de 0,817 et un CRPS de 0,0537, contre 0,839 et 0,0550 avec 336 heures.

Le contexte plus long améliore légèrement la précision, mais la couverture diminue de 74,8 % à 73,7 %. Les intervalles restent donc trop confiants.