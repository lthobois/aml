# Atelier 3 — Comparer les familles d’algorithmes

**Résultat attendu**

Comparez plusieurs familles sur des problèmes distincts. Vous obtiendrez des prédictions de survie et de spam, des groupes de points et deux estimations du maximum d’ozone à comparer.

**Préparation**

Les données locales sont dans le dossier `Atelier/AZL_Ateliers` du kit AZL.

**Jeux de données de l’atelier**

Une régression prédit une valeur numérique. Une classification prédit une catégorie, par exemple « survivant » ou « non survivant ». Un regroupement (clustering) forme des groupes d’observations proches sans réponse connue à l’avance. Chaque jeu est présenté en détail à sa première utilisation.

| Jeu | Question posée | Type de problème | Utilisé en |
| --- | --- | --- | --- |
| `dataset_ozone` (atelier 1) | Quel sera le pic d’ozone d’une journée ? | Régression | Thématiques 1, 3 et 4 |
| `Titanic.csv` | Un passager a-t-il survécu au naufrage ? | Classification binaire | Thématique 2 |
| `Spambase.csv` | Un courriel est-il indésirable ? | Classification binaire | Thématique 2 |
| `kmeans.csv` | Quels points forment des groupes ? | Regroupement | Thématique 3 |

Le jeu `dataset_ozone`, le brouillon **Pipeline Ozone**, l’expérience `azuml<id>expozone`, le cluster `azuml<id>clu1` et les fichiers `Titanic.csv`, `Spambase.csv` et `kmeans.csv`. Il faut pouvoir déployer sur le calcul du laboratoire.

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les fichiers de données au format CSV (Comma-Separated Values) contiennent des champs séparés par des virgules. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Reprenez les noms et suffixes de votre espace de travail. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A3` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

**Se repérer dans Azure Machine Learning Studio**

La rubrique « Se repérer dans les interfaces Azure » de l’[atelier 1](Atelier01_Interface.md) détaille le vocabulaire et les manipulations de base. Les repères essentiels pour cet atelier sont les suivants :

- « Connectez-vous à votre environnement Azure ML » signifie : ouvrez `https://ml.azure.com` avec le compte du laboratoire et choisissez `azuml<id>ws`. Le nom de l’espace actif figure en haut à droite.
- Le menu de gauche donne accès aux espaces **ML automatisé**, **Données**, **Concepteur**, **Points de terminaison** et **Calcul**. S’il n’affiche que des icônes, cliquez sur **☰** en haut à gauche.
- « Chargez dans un Dataset » signifie : créez une ressource de données tabulaire depuis **Données → Ressources de données → + Créer**, comme à l’étape A1-1.2.3.
- « Créez une nouvelle expérience » ou « créez un pipeline » dans le concepteur signifie : ouvrez **Concepteur**, vérifiez que l’onglet des composants classiques prédéfinis est sélectionné et cliquez sur la vignette **+**. Renommez le brouillon avec le bouton **Modifier** (icône de crayon) à côté de son titre.
- « Recherchez et ajoutez » un module signifie : saisissez son nom dans le champ de recherche de l’onglet **Composant**, puis glissez-le dans la zone de travail. Les ports d’entrée sont en haut d’un composant et les ports de sortie en bas. Survolez un port pour lire son nom.
- Le panneau des paramètres s’ouvre par un double clic sur le composant. Le « sélecteur de colonnes » correspond au lien **Modifier la colonne**, validé par **Enregistrer**.
- « Exécutez l’expérience » signifie : cliquez sur **Configurer & soumettre**, sélectionnez une expérience existante, par exemple `azuml<id>exec1`, choisissez le cluster de calcul `azuml<id>clu1`, puis **Vérifier + envoyer → Envoyer**. Ouvrez le travail par **Afficher les détails** et attendez l’état **Terminé**.
- « Visualisez les résultats » d’un module signifie : dans le travail terminé, double-cliquez sur le module, ouvrez **Sorties + journaux**, puis l’icône **Aperçu des données** de la sortie voulue. Le graphe d’un travail est en lecture seule : les modifications se font dans le brouillon, accessible par **Concepteur → Brouillons de pipeline**.

## 1. Lancer les régressions automatisées

### 1.1. Prédire MaxO3 en minimisant la racine de l’erreur quadratique moyenne normalisée

**Jeu de données — dataset_ozone (rappel de l’atelier 1)**

- **Une ligne** : une journée de l’été 2001. Il y a 112 lignes.
- **Question posée** : prévoir **MaxO3**, le pic d’ozone de la journée en microgrammes par mètre cube, à partir des températures, de la nébulosité et du vent du jour, ainsi que du pic de la veille **MaxO3v**.
- **Type de problème** : régression.
- **Ce qui change** : à l’atelier 1, vous avez choisi vous-même l’algorithme. Ici, le ML automatisé essaie de nombreux algorithmes et réglages, puis les classe selon une métrique choisie. Les deux essais montrent que le choix de la métrique change le classement.
- **Point d’attention** : `dataset_ozone` contient encore la colonne **Date**, retirée à l’atelier 1 par un composant du pipeline. Le ML automatisé peut donc s’en servir. La thématique 4 vérifie si la date influence la prévision.

- **A3-1.1.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **ML automatisé**.

- **A3-1.1.2** Cliquez sur le bouton **+ Nouveau travail ML automatisé**. L’assistant présente ses pages dans une colonne à gauche : paramètres de base, type de tâche et données, paramètres de la tâche, calcul, puis vérification. Renseignez chaque page, cliquez sur **Suivant**, puis envoyez le travail depuis la dernière page. Les paramètres de configuration supplémentaires et les limites s’ouvrent dans un volet latéral : validez-le avec **Enregistrer**. Entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom de travail : **azuml\<id\>ozonemlauto**
  - Nom de l'expérience : **Sélectionner un nom existant**
  - Expérience existante : **azuml\<id\>expozone**
  - Sélectionner le type de tâche : **Régression**
  - Sélectionner le jeu de données : **dataset_ozone**
  - Colonne cible : **MaxO3**
  - Voir des paramètres de configuration supplémentaires : **Cliquez**
  - Métrique principale : **NormalizedRootMeanSquaredError**
  - Limites : **Cliquez**
  - Durée d'expiration de l'expérience (minutes) : **60**
  - Type de validation : **Automatique**
  - Données de test : **Fractionnement train-test**
  - Pourcentage de test des données : **20**
  - Sélectionner le type de calcul : **Serverless**
  - Type de machine virtuelle : **Processeur**
  - Niveau de la machine virtuelle : **Dédiée**
  - Taille de la machine virtuelle : **Standard_D4s_v3**
  - Nombre d'instances : **1**

- **A3-1.1.3** Pendant cette première exécution, configurez le second essai. La préparation du calcul et la finalisation peuvent porter le temps total au-delà de la limite d’entraînement de 60 minutes.

### 1.2. Relancer la régression avec R² et réserver 20 % des données au test

Le second essai exclut notamment les k plus proches voisins (K-Nearest Neighbors, KNN). Les deux réglages produisent des métriques de sélection différentes. Pour comparer les modèles entre essais, évaluez-les avec la même métrique sur les mêmes observations. Si le laboratoire fournit un jeu de test ozone séparé, utilisez-le pour les deux essais et excluez ses lignes des données d’entraînement. Deux fractionnements automatiques à 20 % ne garantissent pas un test commun.

- **A3-1.2.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **ML automatisé**.

- **A3-1.2.2** Observez que le précédent ML Automatisé est en cours d'exécution. Sa ligne dans la liste indique son état. Cliquez sur **Actualiser** si elle n’apparaît pas encore.

- **A3-1.2.3** Cliquez sur le bouton **+ Nouveau travail ML automatisé**, puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom du travail : **azuml\<id\>auto2**
  - Nom de l'expérience : **Créer**
  - Nom de la nouvelle expérience : **azuml\<id\>exec2**
  - Sélectionner la tâche et les paramètres : **Régression**
  - Sélectionner le jeu de données : **dataset_ozone**
  - Colonne cible : **MaxO3**
  - Voir des paramètres de configuration supplémentaires : **Cliquez**
    - Métrique principale : **R2Score**
    - Algorithmes bloqués : **ElasticNet, KNN, LightGBM**
  - Limites : **Cliquez**
    - Délai d'expiration de l'expérience (minutes) : **60**
  - Données de test : **Fractionnement train-test**
    - Pourcentage de test des données : **20**
  - Sélectionner le type de calcul : **Cluster de calcul**
  - Sélectionner Azure ML cluster de calcul : **azuml\<id\>clu1**

- **A3-1.2.4** Poursuivez les autres essais pendant le calcul. Vous reviendrez aux résultats après la création du cluster d’inférence.

## 2. Classer les passagers et les courriels

### 2.1. Importer Titanic.csv et inspecter les colonnes

- **A3-2.1.1** Dans le menu de gauche, cliquez sur **Données**.

**Jeu de données — Titanic.csv**

- **Origine** : liste des passagers du paquebot Titanic, qui a fait naufrage en avril 1912. Ce fichier est la partie d’entraînement du concours d’initiation de Kaggle, une plateforme de compétitions en science des données. Il compte 891 passagers et 12 colonnes.
- **Une ligne** : un passager.
- **Question posée** : peut-on prédire la survie d’un passager à partir de sa classe, de son sexe, de son âge, de sa famille à bord et du prix de son billet ? La priorité donnée aux femmes et aux enfants lors de l’évacuation, et l’accès aux canots selon la classe, rendent ces informations utiles.
- **Cible** : **Survived**, qui vaut 1 si le passager a survécu et 0 sinon. On compte 342 survivants, soit 38 % des passagers.
- **Type de problème** : classification binaire, car la cible ne prend que deux valeurs.
- **Variables écartées** : **PassengerId**, **Name** et **Ticket** identifient un passager sans apporter d’information généralisable. **Cabin** est vide pour 687 passagers. **Embarked** n’est pas retenue dans cet exercice.
- **Points d’attention** :
  - **Age** manque pour 177 passagers : ces valeurs seront remplacées par la médiane.
  - **Sex** contient du texte : elle sera déclarée catégorielle.
- **Ce que vous observerez** : dans **Evaluate Model**, la part de passagers correctement classés et la matrice de confusion, qui croise classes réelles et classes prédites. Un modèle qui répondrait toujours « non survivant » aurait raison pour 62 % des passagers : un modèle utile doit faire mieux.

Les colonnes du fichier sont définies comme suit :

- **PassengerId**: Identifiant unique pour chaque passager.
- **Survived**: Indique si le passager a survécu (1) ou non (0).
- **Pclass**: Classe du billet (1, 2, ou 3).
- **Name**: Nom du passager.
- **Sex**: Sexe du passager.
- **Age**: Âge du passager.
- **SibSp**: Nombre de frères/sœurs ou époux/épouses à bord.
- **Parch**: Nombre de parents ou enfants à bord.
- **Ticket**: Numéro du billet.
- **Fare**: Tarif payé.
- **Cabin**: Numéro de cabine.
- **Embarked**: Port d'embarquement (C = Cherbourg; Q = Queenstown; S = Southampton).

- **A3-2.1.2** Dans l'onglet **Ressources de données**, cliquez sur le bouton **+ Créer**. Renseignez chaque page de l’assistant, cliquez sur **Suivant**, puis sur **Créer** à la dernière page. Entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom : **dataset_titanic**
  - Type de données : interfaces de programmation (Application Programming Interfaces, API) du service, option **Types de données (à partir des API Azure ML v1) \\ Tabulaire**
  - Source pour votre ressource de données : **À partir de fichiers locaux**
  - Sélectionner ou créer un magasin de données : **workspaceblobstore**
  - Sélectionner les fichiers de votre jeu de données :
    - Charger \\ Charger des fichiers : **Titanic.csv**
  - Paramètres :
    - Format de fichier : **Délimité**
    - Délimiteur : **Virgule**
    - Codage : **UTF-8** (Unicode Transformation Format, codage sur 8 bits)
    - En-têtes de colonne : **Tous les fichiers ont les mêmes en-têtes**
    - Ignorer les lignes : **Aucun**

- **A3-2.1.3** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Concepteur**.

- **A3-2.1.4** Vérifiez que l’onglet des composants classiques prédéfinis est sélectionné, puis cliquez sur la vignette **+** pour créer un nouveau pipeline.

La description ci-dessous va vous permettre de créer l'expérience suivante :

![Préparation et classification des passagers du Titanic](Images/Atelier03/titanic.png)

### 2.2. Préparer les variables et entraîner la régression logistique sur Survived

- **A3-2.2.1** Dans la liste des ressources à gauche, dans l'onglet **Données**, glissez **dataset_titanic** dans la zone de travail.

- **A3-2.2.2** Recherchez et ajoutez le module **Select Columns in Dataset**. Connectez la sortie du **Dataset** **dataset_titanic** à l'entrée du module **Select Columns in Dataset**.

- **A3-2.2.3** Sélectionnez le module **Select Columns in Dataset**. Dans le panneau des paramètres à droite de l'écran :
  - Column : **Survived, Pclass, Sex, Age, SibSp, Parch et Fare** (7 colonnes)

- **A3-2.2.4** Exécutez l'expérience. Ce premier essai sur `azuml<id>clu1` permet de vérifier la sélection de colonnes avant d’ajouter les étapes suivantes.

- **A3-2.2.5** Recherchez et ajoutez le module **Edit Metadata**. Connectez la sortie du module **Select Column in Dataset** à l'entrée du module **Edit Metadata**.

- **A3-2.2.6** Sélectionnez le module **Edit Metadata**. Dans le panneau de ses propriétés, cliquez sur le bouton **Modifier la colonne**. Tapez la variable **Sex**, puis cliquez sur **Enregistrer**.

- **A3-2.2.7** Sur le panneau des propriétés du module **Edit Metadata**, choisissez la valeur **Categorical** pour le paramètre **Categorical**. Cette opération permet de transformer la variable **Sex** de type String (de type chaîne de caractères) vers le type **Categorical**.

- **A3-2.2.8** Recherchez et ajoutez le module **Clean Missing Data**. Connectez la sortie du module **Edit Metadata** à l'entrée du module **Clean Missing Data**. Dans le panneau de ses propriétés, tapez la variable **Age**.

- **A3-2.2.9** Toujours dans le panneau des propriétés du module **Clean Missing Data**, affectez la valeur **Replace with median** au paramètre **Cleaning mode**.

- **A3-2.2.10** Exécutez l'expérience et visualisez les résultats à la sortie du module **Clean Missing Data**. Dans l’aperçu, cliquez sur la colonne **Age** : ses statistiques à droite ne doivent plus signaler de valeur manquante.

- **A3-2.2.11** Recherchez et ajoutez le module **Split Data**. Connectez la sortie du module **Clean Missing Data** à l'entrée de ce module et choisissez la valeur **0.8** pour le paramètre **Fraction of rows in the first output dataset**.

- **A3-2.2.12** Recherchez et ajoutez le module **Train Model**. Connectez la sortie à gauche du module **Split Data** à l'entrée à droite du module **Train Model**. Tapez la variable **Survived** dans le paramètre **Label column**.

- **A3-2.2.13** Recherchez et ajoutez le module **Two-Class Logistic Regression**. Connectez la sortie de ce module à l'entrée à gauche du module **Train Model**.

Les paramètres du module **Two-Class Logistic Regression**, que nous venons d'ajouter à l'expérience, sont définis comme suit :

- **Optimization tolerance :** permet de spécifier un seuil pour décider de la convergence de l'algorithme. Si l'algorithme ne réussit plus à améliorer le meilleur modèle trouvé jusqu'alors avec une valeur supérieure ou égale à ce paramètre, alors la convergence sera établie et l'algorithme s'arrête.
- **L1 regularization weight :** le rôle de ce paramètre est similaire au rôle du paramètre L2 regularization weight du module Linear Regression vu précédemment sur la prévision de la pollution d'air en ozone. La seule différence réside dans la formule de l'erreur à ajouter à l'erreur globale.
- **L2 regularization weight :** ce paramètre est le même que le paramètre du même nom du module Linear Regression.

Les autres paramètres sont les mêmes que pour l'algorithme **Linear Regression** introduit dans le chapitre précédent.

### 2.3. Évaluer la classification et préparer Titanic - WebService

- **A3-2.3.1** Recherchez et ajoutez le module **Score Model**. Connectez la sortie à droite du module **Split Data** à l'entrée à droite du module **Score Model**. Connectez également la sortie du module **Train Model** à l'entrée à gauche du module **Score Model**.

- **A3-2.3.2** Recherchez et ajoutez le module **Evaluate Model** et connectez la sortie du module **Score Model** à l'entrée de ce module.

- **A3-2.3.3** Exécutez l'expérience.

- **A3-2.3.4** Cliquez sur la sortie du module **Evaluate Model** et visualisez les résultats.

- **A3-2.3.5** Passez en revue les informations des graphiques et données affichées.

- **A3-2.3.6** Depuis le travail terminé, choisissez **Afficher plus de commandes → Créer un pipeline d’inférence → Pipeline d’inférence en temps réel**. **Afficher plus de commandes** correspond au bouton **...** de la barre d’actions, en haut de la page du travail. Un nouveau brouillon s’ouvre dans le concepteur. Nommez-le **Titanic - WebService** avec le bouton **Modifier** à côté de son titre.

- **A3-2.3.7** Dans le sélecteur de la branche d’échantillon, gardez **Pclass, Sex, Age, SibSp, Parch et Fare**. Reliez **Web Service Input** avant **Edit Metadata**. Conservez **Apply Transformation** pour appliquer à **Age** la médiane apprise et gardez le modèle entraîné raccordé à **Score Model**.

- **A3-2.3.8** Retirez **Evaluate Model** et raccordez **Score Model** à **Web Service Output**. Le tableau de scores contient **Scored Labels**, la valeur prédite de **Survived**. Pour renvoyer seulement la classe, ajoutez **Select Columns in Dataset** sur cette liaison et gardez **Scored Labels**.

- **A3-2.3.9** Si le modèle généré est déclaré invalide à la soumission, enregistrez, rouvrez le brouillon et cliquez sur **Valider** avant de soumettre. Exécutez sur `azuml<id>clu1`. Ouvrez la tâche terminée et vérifiez la présence de **Scored Labels** dans les sorties.

### 2.4. Importer Spambase.csv sans en-tête et cibler Column58

Comparez deux configurations d’une forêt aléatoire (**Random Forest**). Chaque forêt agrège les prédictions de plusieurs arbres de décision.

**Jeu de données — Spambase.csv**

- **Origine** : jeu public [Spambase de l’Université de Californie à Irvine](https://archive.ics.uci.edu/dataset/94/spambase). Il contient 4 601 courriels, dont 1 813 indésirables (spams), soit 39 %.
- **Une ligne** : un courriel, résumé par 58 nombres. Le texte d’origine n’est pas fourni : seules des statistiques calculées sur ce texte sont disponibles.
- **Question posée** : peut-on reconnaître automatiquement un courriel indésirable à partir de la fréquence de certains mots et caractères, et de l’usage des majuscules ?
- **Contenu des colonnes** :
  - Les 48 premières colonnes donnent les fréquences de mots en pourcentage de 0 à 100.
  - Les six suivantes donnent les fréquences de caractères en pourcentage de 0 à 100.
  - Les trois suivantes décrivent les suites de majuscules consécutives. Elles donnent leur longueur moyenne, la longueur maximale et le nombre total de lettres majuscules.
  - La dernière colonne vaut 1 pour un courriel indésirable et 0 pour les autres.
- **Cible** : la dernière colonne. Le fichier n’a pas de ligne d’en-tête : Azure ML nomme les colonnes **Column1** à **Column58**, et la cible devient **Column58**.
- **Type de problème** : classification binaire.
- **Ce que vous observerez** : l’effet du nombre et de la profondeur des arbres sur la qualité de détection, mesurée sur le même lot de test. Les deux erreurs n’ont pas le même coût : classer un vrai courriel en indésirable le fait disparaître de la boîte de réception, alors qu’un spam non détecté reste seulement gênant.

- **A3-2.4.1** Connectez-vous sur votre environnement **Azure ML** et créez un nouveau pipeline à l'aide du concepteur et donnez-lui le nom **Détection de spam**. Créez d’abord le jeu de données de l’étape suivante si vous préférez le trouver directement dans l’onglet **Données** de la bibliothèque.

- **A3-2.4.2** Chargez le jeu de données du fichier **Spambase.csv** dans un **Dataset** appelé **dataset_spambase**. Attention, lorsque vous sélectionnez ce fichier, indiquez que c'est un fichier csv sans en-têtes : dans la page des paramètres de l’assistant, choisissez l’option sans en-tête du champ **En-têtes de colonne**. Les colonnes reçoivent alors les noms **Column1** à **Column58**, visibles dans l’aperçu de cette page. Si la première ligne de données sert de noms de colonnes, revenez à cette page avec **Précédent**.

- **A3-2.4.3** Ajoutez **Split Data** après `dataset_spambase`. Fixez la fraction du premier lot à `0.5`, activez le fractionnement aléatoire et fixez sa graine à `0`. Réutilisez ces réglages et ce jeu de données dans les deux essais.

- **A3-2.4.4** Recherchez et ajoutez un module **Train Model**. Connectez la sortie à gauche du module **Split Data** à l'entrée à droite du module **Train Model**.

- **A3-2.4.5** Sélectionnez le module **Train Model** et lancez le sélecteur de colonnes situé dans le panneau des propriétés. Dans la nouvelle fenêtre qui s'affiche, sélectionnez la variable **Column58**.

### 2.5. Évaluer une forêt de cinq arbres de profondeur cinq

- **A3-2.5.1** Recherchez et ajoutez un module **Two-Class Decision Forest**. Connectez la sortie de ce module à l'entrée à gauche du module **Train Model**.

Ce module agrège les scores des arbres de la forêt aléatoire. Voici les paramètres qui sont propres à ce module :

- Resampling method : ce paramètre indique comment seront créés les arbres individuels. Il peut prendre l'un des deux paramètres suivants :
  - Bagging : cette valeur indique que chaque arbre sera construit à partir d'un échantillon d'observations différent.
  - Replicate : ce paramètre indique que tous les arbres seront créés à partir du même échantillon. Bien sûr, les arbres seront différents les uns des autres, car la méthode de split utilisée au niveau des nœuds est différente.
- Number of decision trees : indique le nombre d'arbres de décision à construire.
- Maximum depth of the decision trees : indique le nombre maximum de nœuds entre la racine d'un arbre et une feuille.
- Number of random splits per node indique le nombre de séparations aléatoires candidates examinées à chaque nœud.
- Minimum number of samples per leaf node : le nombre minimum d'observations au niveau des feuilles.

- **A3-2.5.2** Afin d'avoir un rendu visuel simple, fixez les paramètres comme suit :
  - Number of decision trees : **5**. Cela indique que nous souhaitons construire cinq arbres de décision. Pour prédire si un e-mail est un spam ou pas, le modèle combine les scores des cinq arbres.
  - Maximum depth of the decision trees : **5**. Cela indique que le nombre de nœuds maximum entre la racine d'un arbre et chaque feuille de cet arbre est de cinq.

- **A3-2.5.3** Laissez les autres paramètres avec les valeurs par défaut.

- **A3-2.5.4** Ajoutez **Score Model**. Reliez **Train Model** au port du modèle et la sortie droite de **Split Data** au port des données de test.

- **A3-2.5.5** Recherchez et ajoutez un module **Evaluate Model**. Connectez la sortie du module **Score Model** à l'entrée du module **Evaluate Model**.

- **A3-2.5.6** Exécutez l'expérience en cliquant sur le bouton **Configurer & soumettre** et en nommant le travail **Détection de spam (Depth 5)**

- **A3-2.5.7** Visualisez les résultats à la sortie du module **Evaluate Model**.

- **A3-2.5.8** Passez en revue les informations des graphiques et données affichées.

### 2.6. Comparer avec dix arbres de profondeur maximale 57

- **A3-2.6.1** Revenez à l'expérience dans Azure ML. Modifiez les paramètres comme suit :
  - Number of decision trees : **10**. Cela indique que nous souhaitons construire dix arbres de décision. Pour prédire si un e-mail est un spam ou pas, le modèle combine les scores des dix arbres.
  - Maximum depth of the decision trees : **57**. Cette valeur borne la profondeur des arbres indépendamment du nombre de variables prédictives.

- **A3-2.6.2** Exécutez l'expérience en cliquant sur le bouton **Configurer & soumettre** et en nommant le travail **Détection de spam (Depth 57)**

- **A3-2.6.3** Visualisez les résultats à la sortie du module **Evaluate Model**.

Comparez les deux scores sur les mêmes données de test. Les deux réglages font varier le nombre d’arbres et la profondeur. Pour isoler l’effet de la profondeur, refaites une comparaison en gardant le nombre d’arbres fixe.

## 3. Regrouper des points et comparer deux régressions

### 3.1. Affecter les observations de kmeans.csv à des groupes avec la graine 1

**Jeu de données — kmeans.csv**

- **Origine** : six points fictifs à deux coordonnées, sans ligne d’en-tête. Azure ML nomme les colonnes **Column1** et **Column2**.
- **Les points** : (2, 4), (4, 4), (2, 2) et (4, 2) forment un carré à gauche. (10, 2) et (10, 4) forment un couple isolé à droite.
- **Question posée** : l’algorithme retrouve-t-il seul ces groupes de points proches ?
- **Type de problème** : regroupement, ou apprentissage non supervisé. Il n’y a pas de colonne cible : l’algorithme ne connaît aucune réponse et cherche seulement des points proches les uns des autres.
- **Pourquoi un si petit jeu** : avec six points, vous pouvez vérifier le résultat à la main. Avec deux groupes, le découpage naturel sépare le carré du couple. Le point de départ choisi au hasard, fixé par la graine, peut conduire à un autre découpage : comparez le résultat obtenu au découpage attendu.

Pour illustrer l'algorithme k-means dans l'environnement Azure ML, veuillez suivre les étapes ci-dessous :

- **A3-3.1.1** Connectez-vous à votre environnement Azure ML.

- **A3-3.1.2** Créez une nouvelle expérience Machine Learning et donnez-lui le nom **Algorithme k-means**.

- **A3-3.1.3** Chargez dans un Dataset les données du fichier **kmeans.csv** sous le nom **dataset_kmeans**. Attention, lorsque vous sélectionnez ce fichier, indiquez que c'est un fichier csv sans en-têtes, comme pour `dataset_spambase`. L’aperçu doit afficher les colonnes **Column1** et **Column2**.

- **A3-3.1.4** Recherchez le **Dataset dataset_kmeans** et ajoutez-le dans l'expérience.

- **A3-3.1.5** Recherchez et ajoutez le module **K-Means Clustering** à l'expérience. Ce module est l'algorithme k-means qui sera exécuté sur le Dataset de cet exemple. Ces paramètres sont définis comme suit :
  - Create trainer mode : ce paramètre est le même que celui du même nom du module Linear Regression vu au chapitre La régression linéaire et polynomiale. Pour rappel, il sert à indiquer si le programme doit se lancer une seule fois avec des paramètres fixes, ou bien si l'algorithme doit se lancer plusieurs fois avec une combinaison de paramètres différente à chaque lancement.
  - Number of Centroids : ce paramètre indique le nombre de clusters souhaités.
  - Initialization : ce paramètre indique la méthode à utiliser pour l'initialisation des centres.
  - Random number seed : le nombre aléatoire à utiliser avec la méthode d'initialisation choisie avec le paramètre Initialization. Les résultats peuvent être très différents en fonction de la valeur de ce paramètre.
  - Metric : la fonction de distance à utiliser.
  - Iterations : le nombre d'itérations maximum.
  - Assign Label Mode : ce paramètre indique comment traiter les colonnes de type label.

- **A3-3.1.6** Fixez **Number of Centroids** à **2**, **Initialization** à **Random** et **Random number seed** à **1**.

- **A3-3.1.7** Laissez les autres paramètres avec leur valeur par défaut.

- **A3-3.1.8** Recherchez et ajoutez le module **Train Clustering Model**.

- **A3-3.1.9** Connectez la sortie du Dataset **dataset_kmeans** à l'entrée à droite du module **Train Clustering Model**. Connectez également la sortie du module **K-Means Clustering** à l'entrée à gauche du module **Train Clustering Model**.

- **A3-3.1.10** Sélectionnez le module **Train Clustering Model** et sélectionnez les deux colonnes **Column1** et **Column2** puis validez.

- **A3-3.1.11** Recherchez et ajoutez le module **Convert to Dataset**. Connectez la sortie à droite du module **Train Clustering Model** à l'entrée du module **Convert to Dataset**.

- **A3-3.1.12** Exécutez l'expérience avec **Configurer & soumettre → Vérifier + envoyer → Envoyer**.

- **A3-3.1.13** Cliquez sur la sortie du module **Convert to Dataset** et visualisez les résultats.

Les deux premières colonnes sont les données de notre exemple. Les autres colonnes sont définies comme suit :

Avec deux groupes, la sortie comporte six lignes et cinq colonnes, dont **Column1** et **Column2**.

- Assignments : indique le numéro de cluster assigné à chaque observation. Dans cet exemple, il y a deux clusters, le premier cluster est représenté par la valeur 0 et le deuxième cluster est représenté par la valeur 1.
- DistancesToClusterCenter no.0 : cette colonne indique la distance de chaque observation au centre du cluster numéro 0.
- DistancesToClusterCenter no.1 : cette colonne indique la distance de chaque observation au centre du cluster numéro 1.

Dans les résultats du module Convert to Dataset, le nombre de colonnes dont le nom commence par DistanceToClusterCenter est égal au nombre de clusters construits. À chaque cluster est associée une colonne DistanceToClusterCenter no.X. avec le suffixe X qui prend la valeur qui représente le numéro du cluster.

- **A3-3.1.14** Pour avoir une idée des distances entre les observations et un cluster, il suffit de sélectionner la colonne avec le nom DistanceToClusterCenter no.X associé à ce cluster et de visualiser les graphiques correspondants. Par exemple, pour visualiser les courbes associées aux distances entre les six observations de l'exemple et le premier cluster, il suffit de sélectionner la colonne DistancesToClusterCenter no.0 et l'histogramme de distribution des distances sera automatiquement affiché à droite de cette fenêtre.

### 3.2. Ajouter une régression par réseau de neurones au pipeline ozone

Ce pipeline reprend `dataset_ozone` et la question de l’atelier 1 : prévoir le pic d’ozone **MaxO3**. Les deux modèles reçoivent les mêmes lignes d’entraînement et sont évalués sur les mêmes lignes de test. Seul l’algorithme change, ce qui rend la comparaison équitable.

- **A3-3.2.1** Connectez-vous à votre environnement Azure ML.

- **A3-3.2.2** Dans **Concepteur → Brouillons de pipeline**, ouvrez **Pipeline Ozone**, puis utilisez **Cloner** dans la barre d’actions, ou sous **...** si le bouton n’est pas visible. Renommez la copie **Pipeline Ozone - comparaison** avec le bouton **Modifier** et vérifiez ce titre avant toute modification, pour ne pas altérer l’original. Ajoutez **Neural Network Regression** dans cette copie et conservez le fractionnement et la branche linéaire.

Ce module correspond à l'algorithme Réseau de neurones et ces paramètres sont définis comme suit :

- Create trainer mode : ce paramètre peut prendre l'une des deux valeurs Single Parameter ou Parameter Range. La première valeur indique que les valeurs des paramètres du réseau de neurones sont fixes et la deuxième valeur indique que vous souhaitez tester plusieurs valeurs différentes pour les différents paramètres du réseau de neurones et que vous voulez automatiser les différentes exécutions avec ces différents paramètres. La suite de cette section montre comment utiliser ces deux valeurs.
- Hidden layer specification : ce paramètre donne le type de connexion entre les nœuds du réseau de neurones.
- Number of hidden nodes : ce paramètre donne le nombre de nœuds dans la couche cachée.
- Learning rate : ce paramètre donne la valeur du paramètre d'apprentissage.
- Number of learning iterations : ce paramètre donne le nombre d'itération de l'algorithme sur les données d'apprentissage.
- The initial learning weights diameter : ce paramètre donne la valeur des poids du réseau de neurones à l'état initial.
- The momentum : ce paramètre donne le poids des itérations passées à appliquer sur les itérations en cours
- Shuffle examples : cette option mélange l’ordre des observations entre les itérations.

- **A3-3.2.3** Pour notre exemple, renseignez ces paramètres comme suit :
  - Create trainer mode : **Single Parameter**
  - Hidden layer specification : **Fully-connected case**
  - Number of hidden nodes : **10**
  - Learning rate : **0.005**
  - Number of learning iterations :**100**
  - The momentum : **0**
  - Shuffle examples : **Vrai**
  - Random number seed : **1**

- **A3-3.2.4** Ajoutez le module **Train Model**, configurez le module avec la colonne **MaxO3**.

- **A3-3.2.5** Connectez la sortie du module **Neural Network Regression** à l'entrée à gauche du nouveau module **Train Model**.

- **A3-3.2.6** Connectez la sortie à gauche du module préexistant **Split Data** à l'entrée à droite du module **Train Model**.

- **A3-3.2.7** Recherchez et ajoutez le module **Score Model**.

- **A3-3.2.8** Connectez la sortie à droite du module préexistant **Split Data** à l'entrée à droite du nouveau module **Score Model**, et la sortie du module **Train Model** à l'entrée à gauche du module **Score Model**.

- **A3-3.2.9** Reliez la sortie du nouveau **Score Model** au port droit de **Evaluate Model**. Gardez la régression linéaire au port gauche.

Voici le pipeline que vous devez obtenir :

![Comparaison de la régression linéaire et du réseau de neurones](Images/Atelier03/comparaison-ozone.png)

- **A3-3.2.10** Exécutez l'expérience avec **Configurer & soumettre → Vérifier + envoyer → Envoyer**.

- **A3-3.2.11** Observez les résultats de la branche **Neural Network** ainsi que ceux du module **Evaluate Model**.

## 4. Déployer et tester le modèle automatisé

### 4.1. Créer le cluster d’inférence aks2

- **A3-4.1.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Calcul**.

- **A3-4.1.2** Dans l'onglet **Clusters Kubernetes**, cliquez sur le bouton **Nouveau** pour créer un nouveau cluster **AksCompute**, comme pour `azuml<id>aks1` à l’étape A1-3.1.2, puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Service Kubernetes : **Créer nouveau**
  - Localisation : **France Central**
  - Taille de machine virtuelle : **Standard_D4s_v3**
  - Nom du calcul : **azuml\<id\>aks2**
  - Objectif du cluster : **Dev/Test**
  - Nombre de nœuds : **2**

Continuez l'atelier le temps que le cluster se déploie. La création peut durer plusieurs dizaines de minutes. Le cluster est utilisable lorsque l’onglet **Clusters Kubernetes** affiche l’état **Réussi**.

### 4.2. Examiner les essais automatisés et déployer le modèle sur aks2

- **A3-4.2.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **ML automatisé**.

- **A3-4.2.2** Vérifiez que l'exécution du ML automatisé est terminée. Si plusieurs travaux figurent dans la liste, repérez **azuml\<id\>ozonemlauto** dans la colonne du nom d’affichage.

- **A3-4.2.3** Cliquez sur le nom du travail pour afficher ses informations, puis parcourez les différents onglets en haut de la page :
  - Vue d'ensemble
  - Garde-fous des données
    - Cliquez sur Voir les détails supplémentaires si présent
  - Modèles
    - Voir les détails de l'algorithme en tête de liste
  - Sorties + journaux
  - Exécutions enfants
    - Parcourez plusieurs entités et comparez leurs paramètres

- **A3-4.2.4** Dans l’onglet **Modèles**, cliquez sur le nom de l’algorithme en tête de liste pour ouvrir la fiche du meilleur modèle. Dans cette fiche, choisissez **Déployer → Service web**. Le volet de déploiement s’ouvre à droite. Sélectionnez les paramètres suivants, puis cliquez sur **Déployer**.
  - Nom **azuml\<id\>endpoint2**
  - Type de calcul **AksCompute**
  - Calcul **azuml\<id\>aks2**
  - Authentification activée et type **Authentification basée sur un jeton**

- **A3-4.2.5** Dans le menu de gauche, ouvrez **Points de terminaison**, onglet **Points de terminaison en temps réel**. Si le service n’apparaît pas, utilisez **Détails du déploiement** dans la notification ou ouvrez le lien du service dans le résumé du modèle.

- **A3-4.2.6** Affichez les propriétés du point de terminaison en temps réel **azuml\<id\>endpoint2** et parcourez les informations affichées.

- **A3-4.2.7** Attendez l’état **Healthy** dans la fiche. Si la notification signale un dépassement de délai, actualisez la fiche sans lancer un second déploiement tant que la première opération est en cours.

### 4.3. Tester deux requêtes identiques sauf pour Date

Les deux appels utilisent le même objet JSON (JavaScript Object Notation), un format textuel de données structurées. Seule **Date** change. L’onglet **Test** du Studio ne prend pas en charge les déploiements classiques v1.

- **A3-4.3.1** Relevez l’adresse du service et son schéma dans **Détails**. L’onglet **Consommer** de la fiche affiche aussi l’adresse et les informations d’authentification. Vérifiez le nom de l’entrée et le type de **Date**. Si le service fournit uniquement une adresse HTTP, comparez les deux corps de requête sans les envoyer et poursuivez l’atelier.

- **A3-4.3.2** Si le laboratoire fournit une adresse HTTPS (Hypertext Transfer Protocol Secure), adaptez le nom de l’entrée `data` au schéma publié et exécutez le script suivant dans Windows PowerShell. Dans Windows PowerShell ISE (Integrated Scripting Environment, environnement de script intégré), ouvert depuis le menu **Démarrer**, collez le script dans le volet supérieur puis appuyez sur **F5**. Saisissez le jeton valide à l’invite de mot de passe.

```powershell
$adresse = Read-Host "Adresse HTTPS du service AutoML"
$uri = [uri] $adresse
if (-not $uri.IsAbsoluteUri -or $uri.Scheme -ne "https") {
    throw "Le service doit fournir une adresse HTTPS avant l’envoi du jeton."
}
$token = (Get-Credential -UserName AzureML -Message "Jeton dans le champ du mot de passe").GetNetworkCredential().Password
$headers = @{ Authorization = "Bearer $token" }
$row = [ordered]@{
    Date = 0
    T9 = 15.6
    T12 = 18.5
    T15 = 18.4
    Ne9 = 4
    Ne12 = 4
    Ne15 = 8
    Vx9 = 0.6946
    Vx12 = -1.7101
    Vx15 = -0.6946
    MaxO3v = 84
}

foreach ($date in @(0, 20010601)) {
    $row.Date = $date
    $body = @{ Inputs = @{ data = @($row) }; GlobalParameters = @{} } |
        ConvertTo-Json -Depth 6

    try {
        $prediction = Invoke-RestMethod -Uri $uri -Method Post -Headers $headers `
            -ContentType "application/json" -Body $body -MaximumRedirection 0 -ErrorAction Stop
        [pscustomobject]@{ Date = $date; Reponse = ($prediction | ConvertTo-Json -Depth 8 -Compress) }
    }
    catch {
        Write-Warning ("Date {0} — {1}" -f $date, $_.Exception.Message)
    }
}
```

- **A3-4.3.3** Si une valeur est refusée, examinez le message de validation. Deux réponses différentes montrent un effet pour cette observation. Deux réponses identiques laissent ouverte la possibilité d’un effet sur d’autres observations.

## Vérification finale

Dans **Evaluate Model**, comparez uniquement les branches qui partagent les mêmes observations de test. Vérifiez aussi l’affectation des points à un groupe et, si le service HTTPS était disponible, les réponses du service ozone. Si la comparaison est vide, contrôlez les deux entrées du composant. Essayez ensuite une autre graine pour examiner la stabilité des groupes.

**Fin de séance**

Arrêtez les calculs individuels inutilisés : dans **Calcul → Instances de calcul**, cochez `azuml<id>vm1` puis cliquez sur **Arrêter**. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
