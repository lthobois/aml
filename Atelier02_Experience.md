# Atelier 2 — Créer une expérience de préparation des données

**Résultat attendu**

Préparez des données bruitées avant l’entraînement. Vous produirez un pipeline dont les sorties permettent de contrôler chaque correction, puis deux partitions de données.

**Préparation**

Les données locales sont dans le dossier `Atelier/AZL_Ateliers` du kit AZL.

**Jeu de données de l’atelier**

Cet atelier ne cherche pas encore à prédire : il prépare des données avant tout entraînement. Le jeu est présenté en détail avant son analyse.

| Jeu | Question posée | Type de problème | Utilisé en |
| --- | --- | --- | --- |
| `DirtyDataset.csv` | Quels défauts de qualité faut-il corriger avant d’entraîner un modèle ? | Préparation des données, avec une classe binaire Var5 | Thématiques 1 à 3 |

L’espace de travail de l’atelier 1, les droits de création de calcul et les fichiers `DirtyDataset.csv` et `DirtyDatasetClean.txt`. Ouvrez-les avec un éditeur de texte.

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les fichiers de données au format CSV (Comma-Separated Values) contiennent des champs séparés par des virgules. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Reprenez les noms et suffixes de votre espace de travail. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A2` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

**Se repérer dans Azure Machine Learning Studio**

La rubrique « Se repérer dans les interfaces Azure » de l’[atelier 1](Atelier01_Interface.md) détaille le vocabulaire et les manipulations de base. Les repères essentiels pour cet atelier sont les suivants :

- Ouvrez le studio par `https://ml.azure.com` avec le compte du laboratoire, puis choisissez `azuml<id>ws` dans la liste des espaces de travail. Le nom de l’espace actif figure en haut à droite.
- Le menu de gauche donne accès aux espaces **Données**, **Concepteur**, **Travaux** et **Calcul**. S’il n’affiche que des icônes, cliquez sur **☰** en haut à gauche.
- Dans le concepteur, l’onglet **Composant** de la bibliothèque contient les traitements, appelés aussi **modules**. Son champ de recherche filtre la liste. Glissez un composant dans la zone de travail pour l’ajouter.
- Les ports d’entrée sont en haut d’un composant et les ports de sortie en bas. Survolez un port pour lire son nom. Pour relier deux composants, faites glisser un port de sortie jusqu’à un port d’entrée.
- Un double clic sur un composant ouvre ses paramètres à droite. Le lien **Modifier la colonne** ouvre la sélection des colonnes, validée par **Enregistrer**.
- Un **brouillon** de pipeline reste modifiable. Chaque soumission crée un **travail** (job), une exécution en lecture seule rangée dans une **expérience**. Pour corriger puis relancer, revenez au brouillon par **Concepteur → Brouillons de pipeline**.
- Cliquez sur **Actualiser** dans la page lorsqu’un état ou une liste ne semble pas évoluer.

## 1. Préparer les données et le calcul

### 1.1. Comparer DirtyDataset.csv au corrigé de nettoyage

**Jeu de données — DirtyDataset.csv**

- **Origine** : petit fichier artificiel construit pour l’exercice. Il compte 9 lignes et 6 colonnes nommées **Var1** à **Var6**, sans signification métier.
- **Une ligne** : une observation fictive. **Var1** à **Var4** sont numériques. **Var5** vaut 0 ou 1 et joue le rôle de classe à prédire dans un futur modèle. **Var6** contient du texte libre.
- **Question posée** : quels défauts empêcheraient un modèle d’apprendre correctement ? Les données réelles contiennent presque toujours des colonnes inexploitables, des valeurs manquantes, des valeurs aberrantes, des lignes en double et des classes mal représentées. Ce fichier réunit un exemple de chacun de ces défauts.
- **Pourquoi le traiter** : un modèle apprend aussi les erreurs de ses données. Un défaut non traité fait échouer un composant ou fausse les résultats sans message d’erreur.
- **Ce que vous observerez** : chaque défaut est corrigé par un composant dédié du concepteur. Vous comparerez les aperçus avant et après chaque composant : nombre de lignes, nombre de colonnes et valeurs modifiées.
- **Corrigé** : `DirtyDatasetClean.txt` liste les défauts présents. Ouvrez-le seulement après votre propre analyse.

- **A2-1.1.1** À l’aide d'un tableur ou d'un éditeur de texte, analysez le fichier **DirtyDataset.csv** et identifiez les nettoyages devant être réalisés. Sous Windows, le Bloc-notes affiche le contenu brut : faites un clic droit sur le fichier, puis **Ouvrir avec → Bloc-notes**. Deux virgules consécutives signalent une valeur manquante. Un tableur peut reformater certaines valeurs à l’ouverture.

- **A2-1.1.2** Pour vérifier votre analyse, ouvrez le fichier **DirtyDatasetClean.txt**.

### 1.2. Créer le cluster de calcul clu1

L’accès distant par terminal sécurisé (Secure Shell, SSH) reste désactivé.

- **A2-1.2.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Calcul**.

- **A2-1.2.2** Dans l'onglet **Clusters de calcul**, cliquez sur le bouton **Nouveau** pour créer un nouveau cluster de machines virtuelles de traitement puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Localisation : **France Central**
  - Niveau de la machine virtuelle : **Dédié**
  - Type de machine virtuelle : **Processeur**
  - Taille de machine virtuelle : **Sélectionner parmi toutes les options \\ Standard_D2_v3**
  - Nom du calcul : **azuml\<id\>clu1**
  - Nombre minimal de nœuds : **0**
  - Nombre maximal de nœuds : **1**
  - Secondes d'inactivités avant le scale down : **120**
  - Activer l'accès SSH : **Désactiver**

  Les réglages sont répartis sur deux pages de l’assistant : utilisez **Suivant**, puis **Créer**. Le cluster affiche ensuite l’état **Réussi** avec zéro nœud. C’est normal : aucun nœud ne fonctionne tant qu’aucun travail n’est soumis. Au premier travail, le démarrage d’un nœud prend quelques minutes.

Pendant la création du cluster, préparez l’import des données.

### 1.3. Importer DirtyDataset.csv dans dataset_dirty

- **A2-1.3.1** Dans le menu de gauche, cliquez sur **Données**, puis, dans l’onglet **Ressources de données**, sur **+ Créer**. Selon la version du studio, ce bouton s’intitule **Créer un jeu de données \\ Des fichiers locaux**. Procédez comme pour `dataset_ozone` à l’étape A1-1.2.3 : renseignez chaque page, cliquez sur **Suivant**, puis sur **Créer** à la dernière page. Entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom : **dataset_dirty**
  - Type de données : **Tabulaire**, dans le groupe des types issus de la version 1 du service
  - Sélectionner ou créer un magasin de données : **workspaceblobstore**
  - Sélectionner les fichiers de votre jeu de données :
    - Charger \\ Charger des fichiers : **DirtyDataset.csv**
  - Format de fichier : **Délimité**
  - Délimiteur : **Virgule**
  - Codage : **UTF-8** (Unicode Transformation Format, codage sur 8 bits)
  - En-têtes de colonne : **Tous les fichiers ont les mêmes en-têtes**
  - Ignorer les lignes : **Aucun**

- **A2-1.3.2** Dans la liste des jeux de données, cliquez sur **dataset_dirty**, puis sur l'onglet **Explorer** et vérifiez que le jeu de données est conforme aux attentes.

## 2. Nettoyer les observations

### 2.1. Déposer dataset_dirty dans le concepteur

- **A2-2.1.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Concepteur**.

- **A2-2.1.2** Vérifiez que l’onglet des composants classiques prédéfinis est sélectionné, puis cliquez sur la vignette **+** pour créer un nouveau pipeline. Les composants de cet atelier n’existent pas dans l’autre onglet.

- **A2-2.1.3** Dans la bibliothèque à gauche, ouvrez l’onglet **Données**, puis glissez **dataset_dirty** dans la zone de travail. Dans certaines versions, les jeux de données figurent dans le groupe **Datasets** de la bibliothèque.

### 2.2. Conserver les cinq variables Var1 à Var5

Le module **Select Columns in Dataset** sert à la suppression de variables. Il prend en entrée un Dataset puis, il supprime certaines colonnes de ce Dataset et retourne le reste des colonnes sous forme d'un autre Dataset.

- **A2-2.2.1** Dans la liste des modules, recherchez le module **Select Columns in Dataset**, glissez-le dans la zone de travail et liez son entrée à la sortie du dataset **dataset_dirty**.

- **A2-2.2.2** Dans le panneau des paramètres du module **Select Columns in Dataset**, configurez les paramètres suivants :
  - Select columns : **Var1,Var2,Var3,Var4,Var5**

  Cliquez sur **Modifier la colonne**, choisissez la sélection par nom, saisissez ou cochez les cinq noms, puis cliquez sur **Enregistrer**.

### 2.3. Remplacer les valeurs manquantes par la moyenne et tester le calcul

Le premier essai inclut volontairement une colonne déjà filtrée. Le journal permet de repérer cette incohérence.

Le module **Clean Missing Data** sert à traiter les valeurs manquantes. Les valeurs manquantes peuvent être traitées de différentes façons. Par exemple, une valeur manquante d'une variable numérique peut être remplacée par la valeur moyenne ou par la valeur de la médiane de cette même variable.

- **A2-2.3.1** Dans la liste des modules, recherchez le module **Clean Missing Data**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Select Columns in Dataset**.

- **A2-2.3.2** Dans le panneau des paramètres du module **Clean Missing Data**, configurez les paramètres suivants :
  - Column to be cleaned : **Var1,Var2,Var3,Var4,Var5,Var6**
  - Minimum missing value ratio : **0.0**
  - Maximum missing value ratio : **1.0**
  - Cleaning mode : **Replace with mean**
  - Generate missing value indicator column : **False**
  - Cols with all missing values : **Remove**

- **A2-2.3.3** Cliquez sur **Configurer & soumettre**, en haut à droite de la zone de travail. Soumettez une première tâche nommée **Nettoyage DirtyDataset - contrôle Var6** avec les réglages ci-dessous. Le nom de la tâche se saisit dans le champ du nom d’affichage du travail. Passez les pages de l’assistant avec **Suivant**, puis cliquez sur **Vérifier + envoyer** et **Envoyer**.
  - Nom de la nouvelle expérience : **azuml\<id\>exec1**
  - Continuer en cas d'échec de l'étape : **Coché**
  - Sélectionner le type de calcul : **Cluster de calcul**
  - Sélectionner Azure ML cluster de calcul : **azuml\<id\>clu1**

- **A2-2.3.4** Ouvrez le travail par **Afficher les détails** dans le bandeau vert, ou par **Concepteur → Tâches du pipeline**. Attendez la fin du travail. Le composant en échec porte une croix rouge. C’est le résultat attendu de ce premier essai.

- **A2-2.3.5** Ouvrez **Clean Missing Data** dans la tâche en échec. Cherchez `ColumnNotFound` et `Var6` dans **Vue d’ensemble** ou **Sorties + journaux → user_logs → std_log.txt**. Retirez **Var6**, écartée au filtrage, puis relancez sur **Var1** à **Var5** dans la même expérience. Pour relancer, revenez à l’onglet du brouillon ou ouvrez-le par **Concepteur → Brouillons de pipeline**. Modifiez la colonne de **Clean Missing Data**, puis utilisez **Configurer & soumettre** en sélectionnant l’expérience existante **azuml\<id\>exec1**.

- **A2-2.3.6** Une fois le nouveau travail terminé, ouvrez-le et double-cliquez sur **Clean Missing Data**. Dans le panneau de droite, cliquez sur l'onglet **Sorties + journaux**, dans le groupe **Sorties de données**, cliquez sur l'icône **Aperçu des données** pour le **Cleaned dataset**. Le graphe d’un travail ne se modifie pas : les étapes suivantes se poursuivent dans le brouillon.

### 2.4. Retirer les doublons avec Remove Duplicate Rows

Le module **Remove Duplicate Rows** est dédié à la suppression des lignes répétées d'un Dataset. Avec ce module, la comparaison de deux lignes peut être réalisée en se basant uniquement sur un sous ensemble de variables. Deux lignes peuvent être considérées comme répétitives si elles ont les mêmes valeurs pour les variables sélectionnées pour la comparaison.

- **A2-2.4.1** Dans la liste des modules, recherchez le module **Remove Duplicate Rows**, glissez-le dans la zone de travail et liez son entrée à la sortie de gauche (Cleaned dataset : DataFrameDirectory) du module **Clean Missing Data**.

- **A2-2.4.2** Dans le panneau des paramètres du module **Remove Duplicate Rows**, configurez les paramètres suivants :
  - Key column selection filter expression : **Var1,Var2,Var3,Var4,Var5**

### 2.5. Plafonner Var2 à 20 et créer un indicateur

Le module **Clip Values** sert à détecter les valeurs aberrantes des variables puis à les remplacer ou à les supprimer.

- **A2-2.5.1** Ajoutez **Clip Values** et raccordez son entrée à l’unique sortie **Results dataset** de **Remove Duplicate Rows**.

- **A2-2.5.2** Dans le panneau des paramètres du module **Clip values**, configurez les paramètres suivants :
  - Set of thresholds : **ClipPeaks**
  - Upper threshold : **Constant**
  - Constant value for upper threshold : **20**
  - Substitute value for peaks : **Threshold**
  - Overwrite flag : **True**
  - Add indicator columns : **True**
  - List of columns : **Var2**

### 2.6. Retirer la colonne indicatrice après le contrôle

- **A2-2.6.1** Dans la liste des modules, recherchez le module **Select Columns in Dataset**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Clip values**.

- **A2-2.6.2** Dans le panneau des paramètres du module **Select Columns in Dataset**, configurez les paramètres suivants :
  - Select columns : **Var1,Var2,Var3,Var4,Var5**

### 2.7. Convertir Var5 en booléen dans Edit Metadata

Le module **Edit Metadata** permet de transformer les types de variables. Ce module reçoit en entrée un Dataset, il opère une transformation sur les types d'un sous-ensemble de colonnes sélectionnées au préalable parmi les colonnes du Dataset à l'entrée, et il retourne un nouveau Dataset. Ce nouveau Dataset contient toutes les colonnes du Dataset à l'entrée avec les types de certaines variables modifiés.

- **A2-2.7.1** Dans la liste des modules, recherchez le module **Edit Metadata**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Select Columns in Dataset**.

- **A2-2.7.2** Dans le panneau des paramètres du module **Edit Metadata**, configurez les paramètres suivants :
  - Column : **Var5**
  - Data type : **Boolean**
  - Categorical : **Unchanged**
  - Fields : **Unchanged**

## 3. Transformer et fractionner les données

### 3.1. Produire les statistiques avec Summarize Data

Le module **Summarize Data** permet d'obtenir des mesures statistiques sur toutes les variables dans une même vue.

- **A2-3.1.1** Dans la liste des modules, recherchez le module **Summarize Data**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Edit Metadata**.

### 3.2. Normaliser Var1 à Var4 par centrage et réduction

Le module **Normalize Data** permet de pallier aux problèmes d'échelles dans lesquelles les variables sont exprimées, une solution est de procéder à la normalisation de ces variables. Normaliser une variable revient à appliquer une transformation sur toutes les observations de cette variable, afin de les exprimer dans une échelle indépendante des unités de mesure.

- **A2-3.2.1** Dans la liste des modules, recherchez le module **Normalize Data**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Edit Metadata**.

- **A2-3.2.2** Dans le panneau des paramètres du module **Normalize Data**, configurez les paramètres suivants :
  - Transformation method : **ZScore**
  - Use 0 for constant columns when checked : **True**
  - Columns to transform : **Var1,Var2,Var3,Var4**

### 3.3. Rééquilibrer Var5 par suréchantillonnage synthétique

La méthode SMOTE (Synthetic Minority Over-sampling Technique) génère des exemples de la classe minoritaire. Ici, vous observez son effet avant le fractionnement. Pour évaluer un vrai modèle, isolez d’abord le test et réservez le suréchantillonnage aux données d’entraînement.

Le module **SMOTE** permet de pallier au problème de déséquilibre de certaines valeurs, il propose de générer des observations artificielles en utilisant les observations déjà existantes. Les nouvelles observations générées ne sont pas des simples réplications de celles déjà existantes.

- **A2-3.3.1** Dans la liste des modules, recherchez le module **SMOTE**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Normalize Data**.

- **A2-3.3.2** Dans le panneau des paramètres du module **SMOTE**, configurez les paramètres suivants :
  - Label column : **Var5**
  - SMOTE percentage : **100**
  - Number of nearest neighbors : **1**
  - Random seed : **0**

### 3.4. Fractionner les lignes en deux lots de 80 % et 20 %

Le module **Split Data** sert à diviser les données en deux Dataset. Une première partie est utilisée pour l'entraînement d'un modèle et une deuxième partie pour tester ce modèle.

- **A2-3.4.1** Ajoutez **Split Data** et reliez-le directement à la sortie de **Normalize Data**. **SMOTE** reste une branche parallèle. Pour évaluer un modèle sur un test indépendant, fractionnez avant de suréchantillonner le seul lot d’entraînement.

- **A2-3.4.2** Dans le panneau des paramètres du module **Split Data**, configurez les paramètres suivants :
  - Splitting mode : **Split Rows**
  - Fraction of rows in the first output dataset : **0.8**
  - Randomized split : **True**
  - Random seed : **0**
  - Stratified split : **False**

Voici le résultat de l'expérimentation à créer :

![Chaîne de nettoyage et fractionnement des observations](Images/Atelier02/nettoyage.png)

### 3.5. Exécuter le pipeline sur clu1 et comparer les sorties

- **A2-3.5.1** Cliquez sur **Configurer & soumettre**. Sélectionnez l’expérience existante, nommez le travail **Nettoyage DirtyDataset** et choisissez **Vérifier + envoyer → Envoyer**.
  - Expérience existante **azuml\<id\>exec1**
  - Cluster de calcul **azuml\<id\>clu1**

- **A2-3.5.2** Attendez la fin du travail.

- **A2-3.5.3** Dans les sorties, ouvertes par un double clic sur chaque composant puis **Sorties + journaux → Sorties de données → Aperçu des données**, vérifiez **11 lignes et 5 colonnes** pour **SMOTE**, puis **7 lignes et 2 lignes** pour les sorties gauche et droite de **Split Data**, chacune avec **5 colonnes**.

## Vérification finale

Comparez les effectifs et les colonnes avant et après chaque transformation. Var5 doit rester la cible et les deux sorties de **Split Data** doivent reconstituer le nombre de lignes reçu. Si une transformation échoue, examinez les types en entrée. Pour aller plus loin, comparez la distribution de Var2 avant et après écrêtage.

**Fin de séance**

Arrêtez les calculs individuels inutilisés : dans **Calcul → Instances de calcul**, cochez `azuml<id>vm1` puis cliquez sur **Arrêter**. Le cluster `azuml<id>clu1` libère seul son nœud après deux minutes d’inactivité. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
