# Atelier 4 — Traiter les anomalies, les images et les données tabulaires

**Résultat attendu**

Entraînez des modèles sur des classes déséquilibrées, comparez deux classifieurs et préparez une classification d’images. Vous contrôlerez les erreurs de chaque modèle et intégrerez du code Python au pipeline ozone.

**Préparation**

Les données locales sont dans le dossier `Atelier/AZL_Ateliers` du kit AZL.

**Jeux de données de l’atelier**

Une classification prédit une catégorie, par exemple « fraude » ou « transaction normale ». Une régression prédit une valeur numérique. Chaque jeu est présenté en détail à sa première utilisation.

| Jeu | Question posée | Type de problème | Utilisé en |
| --- | --- | --- | --- |
| `creditcard.csv` | Une transaction par carte est-elle frauduleuse ? | Classification binaire très déséquilibrée | 1.1 |
| `carddata.csv` | Un homme suivi pendant sept ans développe-t-il une maladie coronarienne ? | Classification binaire | 1.2 à 1.4 |
| Photos du dossier `MultiClass - DogsCats` | Quelle étiquette attribuer à chaque photo : chat, chien ou incertain ? | Étiquetage manuel d’images | Thématique 2 |
| **Animal Images Dataset** | Quel animal figure sur une photo ? | Classification d’images à plusieurs classes | 3.1 et 3.2 |
| `dataset_ozone` (atelier 1) | Quel sera le pic d’ozone d’une journée ? | Régression | 3.3 |

Les fichiers `creditcard.csv` et `carddata.csv`, le brouillon **Pipeline Ozone**, un accès temporaire en lecture aux images du laboratoire et le cluster d’inférence de l’atelier 3. Utilisez uniquement des données d’exercice. L’exemple médical sert à comparer des algorithmes.

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les fichiers de données au format CSV (Comma-Separated Values) contiennent des champs séparés par des virgules. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Reprenez les noms et suffixes de votre espace de travail. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A4` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

**Se repérer dans Azure Machine Learning Studio**

La rubrique « Se repérer dans les interfaces Azure » de l’[atelier 1](Atelier01_Interface.md) détaille le vocabulaire et les manipulations de base. Les repères essentiels pour cet atelier sont les suivants :

- « Connectez-vous à votre environnement Azure ML » signifie : ouvrez `https://ml.azure.com` avec le compte du laboratoire et choisissez `azuml<id>ws`. Le nom de l’espace actif figure en haut à droite.
- Le menu de gauche donne accès aux espaces **Données**, **Concepteur**, **Étiquetage des données**, **Points de terminaison** et **Calcul**. S’il n’affiche que des icônes, cliquez sur **☰** en haut à gauche.
- « Chargez dans un Dataset » signifie : créez une ressource de données tabulaire depuis **Données → Ressources de données → + Créer**, comme à l’étape A1-1.2.3. Renseignez chaque page de l’assistant, cliquez sur **Suivant**, puis sur **Créer** à la dernière page.
- Un nouveau pipeline se crée dans **Concepteur** : vérifiez que l’onglet des composants classiques prédéfinis est sélectionné et cliquez sur la vignette **+**. Renommez le brouillon avec le bouton **Modifier** (icône de crayon) à côté de son titre. Vos jeux de données figurent dans l’onglet **Données** de la bibliothèque.
- « Recherchez et ajoutez » un module signifie : saisissez son nom dans le champ de recherche de l’onglet **Composant**, puis glissez-le dans la zone de travail. Les ports d’entrée sont en haut d’un composant et les ports de sortie en bas. Survolez un port pour lire son nom.
- Le panneau des paramètres s’ouvre par un double clic sur le composant. Le « sélecteur de colonnes » ou « sélecteur de variables » correspond au lien **Modifier la colonne**, validé par **Enregistrer**.
- « Exécutez l’expérience » signifie : cliquez sur **Configurer & soumettre**, sélectionnez une expérience existante, par exemple `azuml<id>exec1`, choisissez le cluster de calcul `azuml<id>clu1`, puis **Vérifier + envoyer → Envoyer**. Ouvrez le travail par **Afficher les détails** et attendez l’état **Terminé**.
- « Visualisez les résultats » d’un module signifie : dans le travail terminé, double-cliquez sur le module, ouvrez **Sorties + journaux**, puis l’icône **Aperçu des données** de la sortie voulue. Le graphe d’un travail est en lecture seule : les modifications se font dans le brouillon, accessible par **Concepteur → Brouillons de pipeline**.

## 1. Comparer des modèles de classification

### 1.1. Détecter les fraudes par machine à vecteurs de support (Support Vector Machine, SVM)

La réalisation d'une expérience Azure ML avec un algorithme SVM suit globalement les mêmes étapes que pour les expériences des modules précédents.

Un jeu de données issu du site kaggle.com sera utilisé. Il s'agit d'un Dataset du monde réel contenant 284 807 transactions par carte de crédit. Parmi ces transactions, 492 représentent des fraudes. Vous trouverez ce jeu de données dans le fichier creditcard.csv disponible en téléchargement sur le site : <https://www.kaggle.com/eikedehling/exploring-class-imbalance-resampling-and-weights/data> ou dans le répertoire des fichiers de l'atelier.

Ce jeu de données est défini par 28 variables anonymes qui sont les résultats d'une ACP (Analyse en Composantes Principales - Méthode statistique utilisée pour réduire la dimensionnalité des données tout en conservant l'essentiel de leur variance) réalisée sur les données d'origines, plus trois autres variables Time, Amount et Class définies comme suit :

- Time : représente le temps en secondes passé depuis la première transaction du Dataset.
- Amount : indique la somme d'argent concernée par la transaction.
- Class : c'est la variable binaire à expliquer. Elle indique si la transaction est frauduleuse ou pas. Elle vaut 0 si la transaction est normale, sinon elle vaut 1 si la transaction est frauduleuse.

**Jeu de données — creditcard.csv**

- **Origine** : transactions réalisées par des porteurs de cartes européens sur deux jours de septembre 2013, publiées pour la recherche par l’Université libre de Bruxelles sur Kaggle, une plateforme de compétitions en science des données.
- **Une ligne** : une transaction par carte de crédit.
- **Question posée** : peut-on repérer automatiquement les transactions frauduleuses, pour les bloquer ou les faire vérifier avant qu’elles ne coûtent à la banque et au porteur ?
- **Cible** : **Class**, qui vaut 1 pour une fraude et 0 pour une transaction normale. Les 492 fraudes représentent 0,17 % des 284 807 transactions.
- **Type de problème** : classification binaire très déséquilibrée. La classe recherchée est rarissime, comme dans la plupart des problèmes de détection d’anomalies.
- **Pourquoi des variables anonymes** : **V1** à **V28** sont issues de l’ACP décrite ci-dessus. Elles protègent la confidentialité des porteurs. Leur sens métier est donc inconnu, mais elles restent exploitables par un modèle.
- **Variable écartée** : **Time** mesure seulement l’écart avec la première transaction du fichier. Elle n’a pas de sens pour une transaction future.
- **Ce que vous observerez** : la part des fraudes réellement détectées, appelée rappel, et le nombre de fausses alertes. Le pourcentage global de bonnes réponses ne suffit pas, comme l’explique la fin de cette action.

Voici les étapes en détail pour la réalisation de cette expérience Azure ML pour la détection des transactions frauduleuses de cartes de crédit :

- **A4-1.1.1** Connectez-vous sur votre environnement Azure ML.

- **A4-1.1.2** Chargez dans un Dataset le fichier **creditcard.csv** et nommez le **dataset_creditcard**. Le fichier pèse environ 150 Mo : le chargement peut durer plusieurs minutes. Gardez l’onglet du navigateur ouvert jusqu’à la fin de la création.

- **A4-1.1.3** Créez un nouveau pipeline dans le **Concepteur** et glissez **dataset_creditcard** depuis l’onglet **Données** de la bibliothèque. Recherchez et ajoutez le module **Select Columns in Dataset**.

- **A4-1.1.4** Connectez la sortie du module **dataset_creditcard** à l'entrée du module **Select Columns in Dataset**.

- **A4-1.1.5** Dans le panneau des propriétés de module **Select Columns in Dataset**, lancez le sélecteur de colonnes et sélectionnez toutes les variables sauf la variable **Time**. Utilisez la sélection par règles : partez de toutes les colonnes et ajoutez une règle d’exclusion sur le nom **Time**.

- **A4-1.1.6** Recherchez et ajoutez le module **Split Data** à l'expérience. Renseignez le paramètre **Fraction of rows in the first output dataset** de ce module avec la valeur **0.75**, pour utiliser 75 % des données pour l'entraînement du modèle et 25 % pour le tester.

- **A4-1.1.7** Connectez la sortie du module **Select Columns in Dataset** à l'entrée du module **Split Data**.

- **A4-1.1.8** Recherchez et ajoutez à l'expérience le module **Train Model**. Puis, connectez la sortie à gauche du module **Split Data** à l'entrée à droite du module **Train Model**.

- **A4-1.1.9** Sélectionnez le module **Train Model** et lancez le sélecteur de variables. Sélectionnez la variable **Class**.

- **A4-1.1.10** Recherchez et ajoutez le module **Two-Class Support Vector Machine**.

Ce module représente un modèle SVM qui n'est pas encore entraîné. Le module **Train Model** sera justement utilisé pour entraîner ce modèle SVM sur le jeu de données **dataset_creditcard**. Les paramètres de ce module sont définis comme suit :

- Number of iterations : ce paramètre indique le nombre d'itérations que l'algorithme doit effectuer sur le jeu de données pour construire le modèle.
- Lambda : ce paramètre indique la valeur à utiliser pour la sanction des grandes valeurs des paramètres du modèle pour défavoriser la construction des modèles complexes. Il est comparable avec le paramètre L1 regularization weight de l'algorithme de la régression logistique.
- Project to the unit sphere : indique si les coefficients du modèle doivent être normalisés ou pas.

- **A4-1.1.11** Connectez la sortie du module **Two-Class Support Vector Machine** à l'entrée du module **Train Model**.

- **A4-1.1.12** Recherchez et ajoutez le module **Score Model**. Connectez la sortie du module **Train Model** à l'entrée à gauche du **Module Score Model**. Connectez la sortie à droite du module **Split Data** à l'entrée à droite du module **Score Model**.

- **A4-1.1.13** Recherchez et ajoutez le module **Evaluate Model**. Connectez la sortie du module **Score Model** à l'entrée du module **Evaluate Model**.

- **A4-1.1.14** Exécutez l'expérience.

- **A4-1.1.15** Cliquez sur la sortie du module **Evaluate Model** pour visualiser les résultats.

La courbe ROC (Receiver Operating Characteristic) compare les taux de vrais et de faux positifs selon le seuil. Examinez l’aire sous la courbe (Area Under the Curve, AUC), puis le rappel et le score F1, qui combine la précision et le rappel, à un seuil donné.

Un modèle qui classe systématiquement chaque transaction comme normale obtient une forte proportion de réponses exactes (accuracy), tout en manquant toutes les fraudes.

Dans **Evaluate Model**, partez du seuil `0.5` et vérifiez la matrice de confusion. Si le rappel vaut zéro, aucune fraude n’a été détectée. Dans ce cas, une précision affichée à 1 peut coïncider avec zéro prédiction positive. Déplacez le seuil puis observez comment le nombre de fraudes détectées et celui des fausses alertes évoluent.

### 1.2. Identifier les variables de carddata.csv

**Jeu de données — carddata.csv**

- **Origine** : étude épidémiologique d’Evans County, en Géorgie (États-Unis). Elle a suivi 609 hommes pendant sept ans et sert d’exemple classique pour enseigner la prédiction d’un risque médical. Il s’agit ici de données d’exercice, sans usage médical.
- **Une ligne** : un homme, décrit par ses mesures au début du suivi.
- **Question posée** : peut-on prédire, à partir de l’âge, du cholestérol, de la tension, du tabac et de l’électrocardiogramme, qui développera une maladie coronarienne pendant le suivi ?
- **Cible** : **chd**, abréviation de *coronary heart disease* (maladie coronarienne). Elle vaut 1 si la maladie est survenue et 0 sinon. On compte 71 malades, soit 12 % des hommes suivis.
- **Type de problème** : classification binaire déséquilibrée.
- **Variables écartées** : **id** identifie un homme sans valeur prédictive. L’exercice écarte aussi **smk**.
- **Point d’attention** : **ch** et **cc** combinent d’autres colonnes : catécholamine et forte pression pour **ch**, catécholamine et cholestérol pour **cc**. Elles répètent une partie de l’information déjà présente.
- **Ce que vous observerez** : deux algorithmes entraînés et testés sur les mêmes lignes, puis comparés dans le même **Evaluate Model**. Avec 12 % de malades, la capacité à repérer les malades compte davantage que le pourcentage global de bonnes réponses.

- **A4-1.2.1** Ouvrez **carddata.csv** et repérez la cible **chd** dans les douze variables décrites ci-dessous. Identifiez les deux valeurs qui indiquent la présence ou l’absence de la maladie.

Les données utilisées sont le résultat d'un suivi médical sur sept ans de 609 hommes. Pour chaque homme sont associées 12 variables, une variable à prédire et 11 variables explicatives. Bien sûr, dans ce jeu de données d'apprentissage et de test, la variable à prédire est également renseignée. Voici la définition de ces 12 variables :

- id : identifiant unique d'un homme.
- chd : la variable à expliquer. Cette variable prend la valeur 1 pour indiquer que la maladie est présente, sinon, elle prend la valeur 0.
- cat : si elle vaut 1, alors la catécholamine a été détectée élevée. Sinon elle vaut 0.
- age : indique l'âge d'un homme.
- chl : indique le taux de cholestérol.
- smk : elle vaut 1 si l'individu est fumeur, elle vaut 0 sinon.
- ecg : si elle vaut 1, alors un électrocardiogramme anormal a été réalisé sur l'individu, elle vaut 0 sinon.
- dbp : indique la pression artérielle diastolique.
- sbp : indique la pression artérielle systolique.
- hpt : elle vaut 1 pour indiquer la présence d'une forte pression sanguine chez l'individu, sinon elle vaut 0.
- ch : Cette variable vaut 1 si l'individu a présenté un niveau élevé de catécholamine et une forte pression sanguine. Elle vaut 0 si l'individu n'a présenté ni un niveau élevé de catécholamine ni une forte pression sanguine.
- cc : Cette variable rapporte donc le niveau de cholestérol uniquement pour les hommes ayant présenté un niveau élevé de catécholamine.

### 1.3. Comparer un SVM et un réseau de neurones sur la cible chd

Comparez deux branches sur une partition commune. L’une entraîne une machine à vecteurs de support, l’autre un réseau de neurones. Les deux prédisent la variable **chd**.

Pour réaliser l'expérience Azure ML, suivez les étapes ci-dessous :

- **A4-1.3.1** Connectez-vous à votre environnement Azure ML.

- **A4-1.3.2** Chargez dans un Dataset le fichier **carddata.csv** et donnez-lui le nom **dataset_carddata**. Ajoutez ce Dataset dans une expérience appelée **SVM Détection de maladie** : créez un nouveau pipeline dans le **Concepteur**, renommez-le ainsi avec le bouton **Modifier**, puis glissez **dataset_carddata** dans la zone de travail.

- **A4-1.3.3** Visualisez le Dataset pour vérifier que les données sont bien chargées sans erreur. Vous devez avoir 609 lignes et 12 colonnes. Dans **Données → Ressources de données**, cliquez sur **dataset_carddata** puis sur l’onglet **Explorer**, ou double-cliquez sur le jeu dans le concepteur puis utilisez l’icône **Aperçu des données** de l’onglet **Sorties**.

- **A4-1.3.4** Recherchez et ajoutez le module **Select Columns in Dataset**. Connectez la sortie du module **dataset_carddata** à l'entrée du module **Select Columns in Dataset**.

- **A4-1.3.5** Dans le panneau des propriétés du module **Select Columns in Dataset**, sélectionnez toutes les variables sauf **id** et **smk**.

- **A4-1.3.6** Recherchez et ajoutez le module **Split Data** et renseignez le paramètre **Fraction of rows in the first output dataset** avec la valeur **0.75**. Connectez la sortie du module **Select Columns in Dataset** à l'entrée du module **Split Data**.

- **A4-1.3.7** Recherchez et ajoutez le module **Two-Class Support Vector Machine**.

- **A4-1.3.8** Recherchez et ajoutez le module **Train Model**. Connectez la sortie du module **Two-Class Support Vector Machine** à l'entrée à gauche du module **Train Model**.

- **A4-1.3.9** Connectez la sortie à gauche du module **Split Data** à l'entrée à droite du module **Train Model**.

- **A4-1.3.10** Sélectionnez le module **Train Model** et lancez le sélecteur de variables. Sélectionnez la variable **chd** et validez.

- **A4-1.3.11** Recherchez et ajoutez le module **Score Model**. Connectez la sortie du module **Train Model** à l'entrée à gauche du module **Score Model** et connectez la sortie à droite du module **Split Data** à l'entrée à droite du module **Score Model**.

- **A4-1.3.12** Recherchez et ajoutez le module **Evaluate Model**. Connectez la sortie du module **Score Model** à l'entrée à gauche du module **Evaluate Model**.

- **A4-1.3.13** Recherchez et ajoutez le module **Two-Class Neural Network**.

- **A4-1.3.14** Recherchez et ajoutez le module **Train Model**. Connectez la sortie du module **Two-Class Neural Network** à l'entrée à gauche du module **Train Model**. Connectez la sortie à gauche du module **Split Data** à l'entrée à droite du module **Train Model**. Lancez le sélecteur de variable du module **Train Model** et sélectionnez la variable **chd**.

- **A4-1.3.15** Recherchez et ajoutez un module **Score Model**. Connectez la sortie du module **Train Model** à l'entrée à gauche du module **Score Model** et connectez la sortie à droite du module **Split Data** à l'entrée à droite du module **Score Model**.

- **A4-1.3.16** Connectez la sortie du module **Score Model** à l'entrée à droite du module **Evaluate Model**.

Le fait d'utiliser le même module **Evaluate Model** permet de comparer facilement les deux modèles.

- **A4-1.3.17** Après l'exécution de l'expérience, analysez les résultats.

Sur les courbes ROC, identifiez le SVM par le libellé **Jeu de données avec score (port gauche)** et le réseau de neurones par **Jeu de données avec score à comparer (port droit)**.

Lorsque l'on regarde la courbe de rappel-précision, il est souhaitable que l'algorithme ait à la fois une précision élevée et un rappel élevé. Cependant, la plupart des algorithmes d'apprentissage automatique impliquent souvent un compromis entre les deux. Une bonne courbe précision-rappel (PR) a une plus grande AUC (aire sous la courbe). Dans cet exemple, le SVM paraît plus pertinent. Vérifiez ce classement sur votre partition.

Outre l'objectif de vous familiariser avec l'utilisation d’Azure ML, le but de cet exemple est de montrer la différence potentielle entre deux algorithmes. Le data scientist pourra obtenir des résultats produisant de meilleures performances que ceux obtenus dans l'exemple en faisant plusieurs tests avec différents paramétrages.

### 1.4. Optimiser les hyperparamètres sur une copie du pipeline

Pour le modèle précèdent, plusieurs changements de paramètres sont possibles afin de rechercher un modèle présentant de meilleure performance que ceux obtenus. Par exemple, au niveau du module **Select Columns in Dataset**, certaines variables peuvent être ajoutées ou supprimées de l'étude. Le module **Tune Model Hyperparameters** peut remplacer le module **Train Model** pour lancer plusieurs tests avec différents paramétrages.

Nous allons donc tester l'utilisation du module **Tune Model Hyperparameters**.

- **A4-1.4.1** Connectez-vous à Azure Machine Learning Studio.

- **A4-1.4.2** Dans **Concepteur → Brouillons de pipeline**, ouvrez **SVM Détection de maladie**, puis utilisez **Cloner** comme sur l’illustration ci-dessous. Renommez la copie **SVM Détection de maladie - Optimisation** avec le bouton **Modifier** et vérifiez ce titre avant toute modification, pour ne pas altérer l’original.

![Option de duplication du pipeline dans le concepteur](Images/Atelier04/clonage.png)

- **A4-1.4.3** Conservez `dataset_carddata`, son filtre, **Split Data** et la branche SVM de référence. Remplacez la branche neuronale par **Two-Class Support Vector Machine → Tune Model Hyperparameters → Score Model**. Fournissez le lot d’apprentissage au réglage, reliez la sortie **Trained best model** au port modèle de **Score Model**, puis utilisez le même lot de test que pour la référence. Raccordez cette nouvelle prédiction au port droit d’**Evaluate Model**.

- **A4-1.4.4** Dans **Tune Model Hyperparameters**, sélectionnez la colonne cible **chd** par nom. Si le sélecteur n’accepte que l’index, utilisez **1** avec l’ordre des colonnes obtenu après exclusion de **id** et **smk**.

- **A4-1.4.5** Observez les paramètres du module **Tune Model Hyperparameters** sans les modifier.

- **A4-1.4.6** Lancez l'expérimentation puis analysez les courbes de résultats.

- **A4-1.4.7** Comparez les courbes à celles du pipeline initial sur le même lot de test. À rappel égal, une meilleure précision indique moins de fausses alertes parmi les prédictions positives.

## 2. Étiqueter les photos de chiens et de chats

### 2.1. Ouvrir les ressources de données du studio

**Données — photos du dossier MultiClass - DogsCats**

- **Origine** : 200 photos de chiens et de chats, stockées dans un conteneur public d’exemples de Microsoft. Le laboratoire en fournit l’accès en lecture.
- **Une donnée** : un fichier image, sans aucune étiquette.
- **Question posée** : quelle étiquette donner à chaque photo : **Cat**, **Dog** ou **Uncertain** pour une image ambiguë ? Un modèle de classification apprend à partir d’exemples déjà étiquetés. Cette thématique produit ces étiquettes, appelées vérité de terrain.
- **Type de problème** : étiquetage manuel, préalable à une classification d’images à plusieurs classes. Aucun modèle n’est entraîné dans cette thématique.
- **Point d’attention** : la qualité des étiquettes conditionne celle du futur modèle. Une erreur d’étiquetage devient une erreur apprise : la revue des annotations sert à la corriger.
- **Ce que vous obtiendrez** : un jeu d’images étiquetées, exporté comme jeu de données Azure Machine Learning et prêt pour un entraînement.

- **A4-2.1.1** Connectez-vous à votre espace de travail **Azure Machine Learning Studio**.

- **A4-2.1.2** Sélectionnez votre abonnement et l'espace de travail que vous avez créé. Sur la page d’accueil de `https://ml.azure.com`, cliquez sur `azuml<id>ws` dans la liste des espaces de travail. Si un autre espace est déjà ouvert, cliquez sur son nom en haut à droite pour changer.

### 2.2. Connecter le magasin de données au conteneur d’images

Utilisez une signature d’accès partagé (Shared Access Signature, SAS) de lecture valable pour le conteneur. En cas de refus, contrôlez son périmètre et son expiration. Sans accès, passez à **A4-3.1**. Le jeu étiqueté et son export sont attendus seulement si le laboratoire fournit le jeton.

Les magasins de données Azure Machine Learning permettent de stocker les informations de connexion, comme votre identifiant d'abonnement et votre autorisation de jeton. Vous utilisez ici un magasin de données pour vous connecter au compte de stockage qui contient les images de ce tutoriel.

- **A4-2.2.1** Dans le menu de gauche de votre espace de travail, sélectionnez **Données**.

- **A4-2.2.2** Sélectionnez ensuite l'onglet **Magasins de données** puis cliquez sur le bouton **+ Créer**.

- **A4-2.2.3** Remplissez le formulaire avec les paramètres suivants :
  - Nom du magasin de données : **azuml\<id\>label**
  - Type de magasin de données : **Stockage Blob Azure**
  - Méthode de sélection du compte : **Entrer manuellement**.
  - Adresse web (Uniform Resource Locator, URL) : **https://azureopendatastorage.blob.core.windows.net/openimagescontainer**
  - Type d'authentification : **Jeton SAS**.
  - Jeton SAS : **saisissez le jeton temporaire fourni pour le laboratoire**. Conservez-le hors des fichiers de travail et des captures.

- **A4-2.2.4** Sélectionnez **Créer** pour créer le magasin de données. Il apparaît ensuite dans l’onglet **Magasins de données**. Cliquez sur son nom puis sur **Parcourir** pour vérifier que le dossier **MultiClass - DogsCats** est visible. Un message d’autorisation refusée indique un jeton expiré ou incomplet.

### 2.3. Créer un projet de classification d’images

- **A4-2.3.1** Dans le menu de gauche de votre espace de travail, sélectionnez **Étiquetage des données**. Si le menu n’affiche que des icônes, cliquez sur **☰** en haut à gauche pour lire les libellés.

- **A4-2.3.2** Cliquez sur le bouton **+ Créer**.

- **A4-2.3.3** Utilisez l'entrée suivante pour le formulaire **Détails du projet** :
  - Nom du projet : **azuml\<id\>image**
  - Type de média : **Image**
  - Type de tâche d'étiquetage : **Classification d'images (plusieurs classes)**

- **A4-2.3.4** Sélectionnez **Suivant** pour poursuivre la création du projet

- **A4-2.3.5** Sélectionnez **Suivant** pour continuer. Vous n'utiliserez pas de fournisseurs externes pour cet atelier.

### 2.4. Associer le dossier DogsCats et régler l’actualisation

- **A4-2.4.1** Dans le formulaire **Sélectionner ou créer un jeu de données**, sélectionnez + **Créer**.

- **A4-2.4.2** Utilisez les éléments suivants pour le formulaire **Créer une ressource de données**:
  - Nom : **images-for-process**
  - Type : **Dossier (uri_folder)**
  - Source : **À partir du stockage Azure**
  - Sélectionner un magasin de données : **azuml\<id\>label**
  - Chemin de stockage : **MultiClass - DogsCats/**

- **A4-2.4.3** Dans le formulaire **Sélectionner ou créer un jeu de données**, sélectionnez **images-for-process** et cliquez sur **Suivant**.

Si vous envisagez d'ajouter de nouvelles images à votre jeu de données, l'actualisation incrémentielle recherche ces nouvelles images et les ajoute à votre projet. Lorsque vous activez cette fonctionnalité, le projet recherche régulièrement de nouvelles images. Comme vous n'allez pas ajouter de nouvelles images au magasin de données pour cet atelier, laissez cette fonctionnalité désactivée.

- **A4-2.4.4** Sélectionnez **Suivant** pour continuer.

### 2.5. Définir les classes Cat, Dog et Uncertain et ajouter les consignes

- **A4-2.5.1** Dans le formulaire **Classes d'étiquettes**, ajoutez les étiquettes suivantes :
  - Cat
  - Dog
  - Uncertain

- **A4-2.5.2** Sélectionnez **Suivant** quand vous avez ajouté toutes les étiquettes.

Dans le formulaire Instructions d'étiquetage, vous pouvez indiquer un lien vers un site web qui fournit des instructions détaillées pour vos étiqueteurs. Nous allons laisser cette valeur vide pour cet atelier.

- **A4-2.5.3** Saisissez **Atelier d’étiquetage - Chats & Chiens** comme description de la tâche.

- **A4-2.5.4** Sélectionnez **Suivant**.

- **A4-2.5.5** Dans la section **Contrôle qualité**, sélectionnez **Suivant**.

- **A4-2.5.6** Dans la section **Étiquetage assisté par ML**, décochez la case. L'étiquetage assisté par ML requiert plus de données que ce que vous allez utiliser dans cet atelier.

- **A4-2.5.7** Sélectionnez **Créer un projet**.

Cette page ne s'actualise pas toujours automatiquement. Après une pause, actualisez manuellement la page jusqu'à ce que l'état du projet indique **Créé**.

### 2.6. Étiqueter et soumettre les images par page

Vous avez maintenant configuré vos ressources Azure et un projet d'étiquetage de données. Il est temps d'ajouter des étiquettes à vos données.

- **A4-2.6.1** Dans **Machine Learning Studio**, sélectionnez **Étiquetage des données** sur le côté gauche pour rechercher votre projet.

- **A4-2.6.2** Sélectionnez le lien **azuml\<id\>image** pour le projet puis cliquez sur le bouton **Données d'étiquette**. L’outil d’étiquetage affiche une page d’images, les classes à droite et le bouton **Envoyer** en bas.

- **A4-2.6.3** Dans la barre de menu, sélectionnez le nombre d'images que vous souhaitez étiqueter en une seule fois. Vous devez étiqueter toutes ces images avant de pouvoir continuer. Changez de disposition uniquement quand vous avez une nouvelle page de données non étiquetées. Tout changement de disposition a pour effet d'effacer le travail de balisage en cours de la page.

- **A4-2.6.4** Sélectionnez une ou plusieurs images, puis une balise à appliquer à la sélection. La balise s'affiche sous l'image. Continuez de sélectionner et de baliser toutes les images de la page. Pour sélectionner toutes les images affichées simultanément, choisissez Tout sélectionner. Pour appliquer une balise, sélectionnez au moins une image.

Conseil : Vous pouvez sélectionner les neuf premières étiquettes à l'aide des touches numériques du clavier.

- **A4-2.6.5** Une fois que toutes les images de la page sont balisées, sélectionnez **Envoyer** pour envoyer ces étiquettes.

Une fois que vous avez envoyé les étiquettes relatives aux données disponibles, Azure actualise la page en affichant un nouvel ensemble d'images provenant de la file d'attente de travail.

- **A4-2.6.6** Répétez l'opération pour deux ou trois pages maximum (Les données ne seront pas utilisées ultérieurement).

### 2.7. Examiner les annotations et rejeter les erreurs

- **A4-2.7.1** Dans **Machine Learning Studio**, sélectionnez Étiquetage des données sur le côté gauche pour rechercher votre projet.

- **A4-2.7.2** Sélectionnez le lien du nom du projet.

Le tableau de bord affiche la progression de votre projet.

- **A4-2.7.3** En haut de la page, sélectionnez **Données**.

- **A4-2.7.4** Sur le côté gauche, sélectionnez **Examiner les étiquettes** pour afficher vos images balisées.

- **A4-2.7.5** Lorsque vous n'êtes pas d'accord avec une étiquette, sélectionnez l'image, puis Rejeter en bas de la page. Les balises sont supprimées et l'image est replacée dans la file d'attente des images sans étiquette.

### 2.8. Exporter les annotations en jeu de données Azure Machine Learning

Les formats proposés comprennent les valeurs séparées par des virgules (Comma-Separated Values, CSV) et le format d’annotations Common Objects in Context (COCO).

Vous pouvez exporter les données d'étiquette à tout moment. Il arrive souvent que les utilisateurs exportent plusieurs fois et entraînent des modèles différents, au lieu d'attendre que toutes les images soient étiquetées.

Vous pouvez exporter les étiquettes d'image au format CSV, COCO ou en tant que jeu de données Azure Machine Learning. Le format du jeu de données permet de l'utiliser facilement pour l'entraînement dans Azure Machine Learning.

- **A4-2.8.1** Dans **Machine Learning Studio**, sélectionnez Étiquetage des données sur le côté gauche pour rechercher votre projet.

- **A4-2.8.2** Sélectionnez le lien du nom du projet.

- **A4-2.8.3** Sélectionnez **Exporter** et choisissez **Azure ML dataset**.

L'état de l'exportation s'affiche juste en dessous du bouton **Exporter**.

- **A4-2.8.4** Une fois que les étiquettes sont correctement exportées, sélectionnez **Données** sur le côté gauche pour afficher les résultats.

## 3. Classer les images et intégrer Python

### 3.1. Distinguer les transformations d’entraînement et d’inférence

- **A4-3.1.1** Connectez-vous à Azure Machine Learning Studio.

**Jeu de données — Animal Images Dataset**

- **Origine** : jeu d’exemple fourni avec le concepteur, dans la catégorie **Sample data** de la bibliothèque. Les photos d’animaux y sont déjà rangées par classe.
- **Une donnée** : une photo et l’animal qu’elle représente.
- **Question posée** : un modèle peut-il apprendre à reconnaître automatiquement l’animal présent sur une photo ?
- **Type de problème** : classification d’images à plusieurs classes. Le modèle **DenseNet** est un réseau de neurones conçu pour l’analyse d’images.
- **Découpage** : les deux **Split Data** produisent trois lots. Le lot d’entraînement sert à apprendre, le lot de validation à suivre l’apprentissage et le lot de test à mesurer la qualité finale sur des photos jamais vues.
- **Point d’attention** : les images sont transformées avant d’entrer dans le modèle. Les transformations diffèrent entre l’entraînement et l’inférence, d’où les deux modes d’**Apply Image Transformation**.
- **Ce que vous observerez** : la matrice de confusion montre, pour chaque classe réelle, la classe prédite. Elle révèle les animaux que le modèle confond. Les classes du jeu figurent sur ses axes.

Ce pipeline utilise **Animal Images Dataset**. Vous pouvez l’exécuter même si l’accès au dossier DogsCats ou l’export des annotations manque.

- **A4-3.1.2** Créez un nouveau pipeline nommé **Image classification** et ajoutez **Animal Images Dataset** depuis **Composant → Sample data** : dans l’onglet **Composant**, développez la catégorie **Sample data** ou saisissez `Animal` dans le champ de recherche. Construisez le graphe ci-dessous. Conservez les réglages par défaut de DenseNet, des deux fractionnements et de l’entraînement.

![Entraînement et évaluation du classifieur d’images](Images/Atelier04/classification.png)

- **A4-3.1.3** Sur le premier **Apply Image Transformation**, réglez **Mode** sur **For training**. Raccordez-le au port d’images d’entraînement de **Train PyTorch Model**.

- **A4-3.1.4** Réglez **For inference** sur les deux autres transformations. Reliez la branche de validation au port de validation de **Train PyTorch Model** et la branche de test à l’entrée **Dataset** de **Score Image Model**.

- **A4-3.1.5** Soumettez l’exécution sur `azuml<id>clu1` avec **Configurer & soumettre → Vérifier + envoyer → Envoyer**.

- **A4-3.1.6** Comparez les données de sortie des étapes directement dans le concepteur. Ouvrez le travail terminé, double-cliquez sur chaque étape et utilisez **Sorties + journaux**.

- **A4-3.1.7** Dans les informations de sorties du module **Evaluate Model**, affichez le fichier **left_port_confusion_matrix\_\<...\>.png** dans la partie **Autres sorties** de l'onglet **Sorties + Journaux**.

![Matrice de confusion obtenue après classification des images](Images/Atelier04/confusion.png)

### 3.2. Publier le service de classification et le tester avec une image

- **A4-3.2.1** Depuis le travail **Image classification** terminé, choisissez **Afficher plus de commandes → Créer un pipeline d’inférence → Pipeline d’inférence en temps réel**. Nommez le brouillon **Image classification - WebService**.

- **A4-3.2.2** Supprimez **Evaluate Model**. Conservez la transformation préenregistrée, la liaison de **Web Service Input** au port image d’**Apply Image Transformation** et celle de **Score Image Model** à **Web Service Output**.

- **A4-3.2.3** Validez puis soumettez le brouillon sur `azuml<id>clu1`. Ouvrez la tâche terminée et vérifiez la sortie **Scored dataset**.

- **A4-3.2.4** Depuis la tâche terminée, choisissez **Afficher plus de commandes → Déployer**. **Afficher plus de commandes** correspond au bouton **...** de la barre d’actions, en haut de la page du travail. Nommez le service **azuml\<id\>endpoint3** et sélectionnez **AksCompute → azuml\<id\>aks2**. Ouvrez **Détails du déploiement** depuis la notification si nécessaire. Attendez l’état **Healthy** et actualisez la fiche si Studio signale un dépassement de délai.

- **A4-3.2.5** Si le laboratoire fournit une adresse HTTPS (Hypertext Transfer Protocol Secure), relevez dans le schéma du service le nom de l’entrée, les champs où placer l’image et le nom de la sortie. L’onglet **Test** du Studio ne permet pas de lancer l’appel v1. Utilisez la méthode PowerShell d’[A1-3.4](Atelier01_Interface.md#34-tester-la-prédiction-depuis-windows-powershell) et adaptez le corps de la requête au schéma du service. Si le schéma demande du Base64, encodez localement une photo d’exercice autorisée avec la commande ci-dessous. Si seule une adresse HTTP est disponible, contrôlez **Scored dataset** dans Designer et reportez l’appel authentifié.

```powershell
$imageBase64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path -LiteralPath 'chat.jpg').Path))
```

### 3.3. Cloner le pipeline ozone et examiner les composants Python

Ce pipeline reprend `dataset_ozone` et la question de l’atelier 1 : prévoir **MaxO3**, le pic d’ozone d’une journée d’été, à partir de la météo du jour et du pic de la veille. Les données, le fractionnement et la question ne changent pas. Seule la façon d’écrire le modèle change : il est codé en Python avec scikit-learn, bibliothèque Python d’apprentissage automatique, au lieu d’un composant prédéfini. La prédiction obtenue reste donc comparable à celle de l’atelier 1.

- **A4-3.3.1** Clonez le brouillon **Pipeline Ozone** de l’atelier 1 sous le nom **azuml\<id\>pipeline-ozone-python**. Ouvrez-le par **Concepteur → Brouillons de pipeline**, utilisez **Cloner**, puis renommez la copie avec le bouton **Modifier** avant de la modifier.

- **A4-3.3.2** Remplacez **Linear Regression** par **Create Python Model** et collez le script ci-dessous. Reliez le modèle à **Train Model**, avec **MaxO3** comme cible, puis conservez le lot de test sur **Score Model**. Remplacez **Evaluate Model** par **Execute Python Script** et reliez **Score Model** à son entrée **Dataset1**. Pour remplacer un module, sélectionnez-le, appuyez sur **Suppr**, ajoutez le nouveau module puis refaites les liaisons. Le script se colle dans la zone de code du panneau des paramètres de **Create Python Model**.

![Insertion des deux composants Python dans le pipeline ozone](Images/Atelier04/python-ozone.png)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

class AzureMLModel:
    def __init__(self):
        self.model = LinearRegression()
        self.features = []

    def train(self, df_train, df_label):
        self.features = list(df_train.columns)
        self.model.fit(df_train[self.features], df_label.to_numpy().ravel())

    def predict(self, df):
        values = self.model.predict(df[self.features])
        return pd.DataFrame({"Scored Labels": values}, index=df.index)
```

- **A4-3.3.3** Gardez le script par défaut dans **Execute Python Script** pour transmettre le tableau. Comparez les interfaces `train` et `predict` de **Create Python Model** avec `azureml_main`, qui reçoit et renvoie des tableaux dans **Execute Python Script**.

- **A4-3.3.4** Exécutez le pipeline.

- **A4-3.3.5** Dans **Sorties + journaux**, repérez le modèle produit par **Create Python Model** et vérifiez **Scored Labels** dans la sortie d’**Execute Python Script**.

Pour aller plus loin, vous pouvez suivre l'exemple suivant :

<https://learn.microsoft.com/fr-fr/azure/machine-learning/component-reference/create-python-model?view=azureml-api-2>

## Vérification finale

Retrouvez les deux courbes de comparaison, la matrice de confusion et la sortie Python. Si le jeton de lecture était disponible, vérifiez aussi les étiquettes exportées. Si les classes semblent inversées, vérifiez la colonne cible et le branchement des ports. Pour approfondir, examinez les erreurs qui persistent après optimisation.

**Fin de séance**

Arrêtez les calculs individuels inutilisés : dans **Calcul → Instances de calcul**, cochez `azuml<id>vm1` puis cliquez sur **Arrêter**. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
