# Atelier 1 — Prendre en main Azure Machine Learning

**Résultat attendu**

Construisez un pipeline de régression et un service qui prévoit le maximum d’ozone MaxO3 à partir de mesures météorologiques.

**Préparation**

Les données locales sont dans le dossier `Atelier/AZL_Ateliers` du kit AZL.

**Jeu de données de l’atelier**

Une régression prédit une valeur numérique, par exemple une concentration. Le jeu est présenté en détail au moment de son import.

| Jeu | Question posée | Type de problème | Utilisé en |
| --- | --- | --- | --- |
| `Ozone.csv` | Quel sera le pic d’ozone d’une journée, connaissant la météo du jour et le pic de la veille ? | Régression | Thématiques 1 à 3, puis ateliers 3 et 4 |

Un abonnement de laboratoire autorisant la création du groupe de ressources, du calcul et du déploiement, le fichier `Ozone.csv` et Windows PowerShell avec son environnement de script intégré (Integrated Scripting Environment, ISE).

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les fichiers de données au format CSV (Comma-Separated Values) contiennent des champs séparés par des virgules. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Si un nom doit être unique dans Azure, ajoutez un suffixe court en lettres minuscules et chiffres, par exemple `azuml07ask4b`. Réutilisez le nom retenu pendant toute la session. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A1` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

**Se repérer dans les interfaces Azure**

Les ateliers utilisent deux interfaces web, ouvertes dans un navigateur avec le compte du laboratoire. Les libellés cités correspondent à l’affichage en français. Si l’interface s’affiche dans une autre langue, ouvrez **Paramètres** (icône d’engrenage en haut à droite) et changez la langue. Les noms des composants du concepteur, comme **Split Data**, restent en anglais dans toutes les langues.

| Interface | Adresse | Usage dans la formation |
| --- | --- | --- |
| Portail Azure | `https://portal.azure.com` | Créer et administrer les ressources de l’abonnement. Vous l’utilisez seulement en 1.1. |
| Azure Machine Learning Studio | `https://ml.azure.com` | Toutes les autres manipulations : données, calculs, pipelines, travaux, modèles et services. |

Le vocabulaire suivant revient dans toutes les consignes :

- **Abonnement** : contrat de facturation qui porte les ressources et les quotas du laboratoire.
- **Groupe de ressources** : conteneur logique qui rassemble les ressources d’un même projet. Supprimer un groupe supprime tout son contenu.
- **Région** : zone géographique des centres de données où les ressources sont créées, ici France Centre.
- **Espace de travail** : ressource Azure Machine Learning qui rassemble vos données, calculs, pipelines, travaux, modèles et points de terminaison.
- **Calcul** : machines qui exécutent les traitements. L’instance de calcul est un poste personnel. Le cluster de calcul démarre des nœuds à la demande pour les travaux puis les libère. Le cluster Kubernetes héberge les services publiés.
- **Pipeline** et **brouillon** : enchaînement de composants construit dans le concepteur. Le brouillon reste modifiable.
- **Travail** (job) et **expérience** : un travail est une exécution d’un pipeline ou d’un script. L’expérience regroupe plusieurs travaux sous un même nom pour les comparer.
- **Point de terminaison** : adresse web à laquelle un modèle publié répond aux requêtes.

Dans le portail Azure :

- La barre de recherche en haut de la page retrouve un service ou une ressource par son nom.
- Une création suit un assistant à onglets. Renseignez l’onglet **Informations de base**, laissez les autres onglets par défaut sauf consigne contraire, puis cliquez sur **Vérifier + créer**. Après le contrôle, cliquez sur **Créer**.
- L’icône de cloche (**Notifications**) en haut à droite suit les déploiements. Le bouton **Accéder à la ressource** ouvre la ressource créée.

Dans Azure Machine Learning Studio :

- Le menu de gauche donne accès aux espaces cités dans les consignes : **Notebooks**, **ML automatisé**, **Concepteur**, **Données**, **Travaux**, **Modèles**, **Points de terminaison**, **Calcul**, etc. S’il n’affiche que des icônes, cliquez sur l’icône **☰** (trois traits) en haut à gauche pour afficher les libellés.
- Le nom de l’espace de travail actif figure en haut à droite. Cliquez dessus pour changer d’espace. Vérifiez qu’il s’agit de `azuml<id>ws` avant chaque création.
- Les états et les listes ne se mettent pas toujours à jour seuls. Utilisez le bouton **Actualiser** de la page avant de conclure à un blocage.
- Un bouton **...** (**Afficher plus de commandes**) regroupe les actions qui ne tiennent pas dans la barre. Sur un écran étroit, cherchez-y un bouton introuvable.

Dans le **Concepteur** :

- La bibliothèque à gauche propose l’onglet **Données**, qui contient vos jeux de données, et l’onglet **Composant**, qui contient les traitements. Les consignes appellent indifféremment ces traitements **modules** ou **composants**. Le champ de recherche en haut de la bibliothèque filtre la liste.
- La zone de travail, au centre, reçoit les éléments par glisser-déposer. La molette de la souris agrandit ou réduit l’affichage. Un glisser sur une zone vide déplace la vue.
- Chaque composant possède des ports, de petits cercles sur ses bords. Les ports d’entrée sont en haut et les ports de sortie en bas. Survolez un port pour lire son nom, par exemple **Results dataset1**. « Entrée gauche » ou « sortie droite » désigne la position du port sur ce bord.
- Pour relier deux composants, cliquez sur un port de sortie, maintenez le bouton et faites glisser jusqu’au port d’entrée visé. Une flèche matérialise la liaison. Pour supprimer un composant ou une liaison, sélectionnez-le et appuyez sur **Suppr**.
- Un double clic sur un composant ouvre le panneau des paramètres à droite. Pour choisir des colonnes, cliquez sur **Modifier la colonne**, sélectionnez ou saisissez les noms, puis cliquez sur **Enregistrer**.
- Après la soumission, le travail s’affiche dans une page distincte du brouillon. Son graphe est en lecture seule et indique l’état de chaque composant. Pour modifier puis relancer, revenez au brouillon par **Concepteur → Brouillons de pipeline**.

## 1. Préparer les ressources Azure

### 1.1. Créer le groupe et l’espace de travail en France Centre

L’espace de travail regroupera les données, les calculs et les expériences. Le stockage localement redondant (Locally Redundant Storage, LRS) est le choix proposé pour cet exercice.

- **A1-1.1.1** Connectez-vous avec votre compte Azure à partir du portail : **https://portal.azure.com**.

- **A1-1.1.2** Dans la barre de recherche du portail, saisissez **Groupes de ressources** et ouvrez ce service. Cliquez sur **+ Créer**, renseignez les valeurs suivantes, puis cliquez sur **Vérifier + créer** et **Créer** :
  - Abonnement : **votre abonnement de laboratoire**
  - Groupe de ressources : **azuml\<id\>rg**
  - Région : **(Europe) France Centre**

- **A1-1.1.3** Dans la barre de recherche du portail, saisissez **Azure Machine Learning** et ouvrez ce service. Cliquez sur **+ Créer → Nouvel espace de travail**. Les quatre ressources associées sont proposées sous leur champ par un lien **Créer nouveau** : cliquez dessus pour saisir le nom indiqué. La méthode de connectivité figure dans l’onglet **Réseau**. Laissez les propriétés non spécifiées par défaut :
  - Abonnement : **votre abonnement de laboratoire**
  - Groupe de ressources : **azuml\<id\>rg**
  - Nom de l'espace de travail : **azuml\<id\>ws**
  - Région : **(Europe) France Centre**
  - Compte de stockage : **Créer**
    - Nom : **azuml\<id\>as**
    - Réplication : **Stockage localement redondant (LRS)**
  - Coffre de clés : **Créer**
    - Nom : **azuml\<id\>kv**
  - Application Insights : **Créer**
    - Nom : **azuml\<id\>ai**
  - Registre de conteneurs : **Créer**
    - Nom : **azuml\<id\>cr**
    - Référence : **Standard**
  - Méthode de connectivité : **Point de terminaison public (tous les réseaux)**

- **A1-1.1.4** Cliquez sur **Vérifier + créer**, puis sur **Créer**. Suivez le déploiement dans **Notifications** (icône de cloche). Lorsque la page indique que le déploiement est terminé, cliquez sur **Accéder à la ressource** : la page **Vue d’ensemble** de l’espace de travail s’affiche. En cas d’échec de validation, le message en haut de l’assistant désigne l’onglet et le champ à corriger, souvent un nom déjà utilisé dans Azure.

### 1.2. Importer Ozone.csv dans dataset_ozone sans Vent ni Pluie

- **A1-1.2.1** Dans la page **Vue d’ensemble** de l’espace de travail **azuml\<id\>ws**, cliquez sur le bouton **Lancer le studio**. Le studio s’ouvre dans un nouvel onglet. Vous pourrez y revenir directement par `https://ml.azure.com` en choisissant `azuml<id>ws` dans la liste des espaces de travail.

- **A1-1.2.2** Dans le menu de gauche du studio, cliquez sur **Données**.

**Jeu de données — Ozone.csv**

- **Origine** : relevés quotidiens de météorologie et de pollution d’une station de mesure, du 1er juin au 30 septembre 2001. Ce jeu classique sert à enseigner la régression. Il compte 112 lignes et 14 colonnes.
- **Une ligne** : une journée d’été.
- **Question posée** : peut-on prévoir le pic d’ozone d’une journée à partir de la météo du jour et du pic de la veille ? L’ozone de basse altitude se forme sous l’effet du soleil et de la chaleur. Un pic élevé déclenche des alertes de qualité de l’air : le prévoir permet d’informer la population à l’avance.
- **Cible** : **MaxO3**, concentration maximale d’ozone de la journée, en microgrammes par mètre cube. Elle varie de 42 à 166, avec une moyenne proche de 90.
- **Type de problème** : régression, car la cible est une valeur numérique continue.
- **Variables explicatives** :
  - **T9**, **T12** et **T15** : température à 9 h, 12 h et 15 h, en degrés Celsius.
  - **Ne9**, **Ne12** et **Ne15** : nébulosité à 9 h, 12 h et 15 h, c’est-à-dire la part du ciel couverte par les nuages, notée de 0 (ciel clair) à 8 (ciel couvert).
  - **Vx9**, **Vx12** et **Vx15** : vent à 9 h, 12 h et 15 h, exprimé par sa composante sur l’axe est-ouest.
  - **MaxO3v** : pic d’ozone de la veille. L’ozone persiste d’un jour à l’autre : cette variable est souvent l’une des plus explicatives.
- **Variables écartées** :
  - **Vent** (Nord, Sud, Est, Ouest) et **Pluie** (Sec, Pluie) sont qualitatives. La régression linéaire de l’atelier n’utilise que des nombres : décochez-les à l’import.
  - **Date** identifie la journée sans apporter d’information généralisable à une autre année. Le composant de sélection de colonnes la retire ensuite.
- **Ce que vous observerez** : la qualité de la prévision sur des journées non vues à l’entraînement, mesurée par **Evaluate Model** (erreur moyenne et coefficient de détermination), puis un service qui renvoie une prévision pour une nouvelle journée.
- **Suite du parcours** : le même jeu sert à l’atelier 3 pour comparer d’autres algorithmes et à l’atelier 4 pour écrire le modèle en Python.

Le fichier est encodé en UTF-8 (Unicode Transformation Format, codage sur 8 bits). Le menu utilise les interfaces de programmation (Application Programming Interfaces, API) de la version 1.

- **A1-1.2.3** Dans l'onglet **Ressources de données**, cliquez sur le bouton **+ Créer**. L’assistant comporte plusieurs pages : renseignez chacune, cliquez sur **Suivant** en bas de page, puis sur **Créer** à la dernière page de vérification. Entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom : **dataset_ozone**
  - Type de données : **Types de données (à partir des API Azure ML v1) \\ Tabulaire**
  - Source pour votre ressource de données : **À partir de fichiers locaux**
  - Sélectionner ou créer un magasin de données : **workspaceblobstore**
  - Sélectionner les fichiers de votre jeu de données :
    - Charger \\ Charger des fichiers : **Ozone.csv**
  - Paramètres :
    - Format de fichier : **Délimité**
    - Délimiteur : **Virgule**
    - Codage : **UTF-8**
    - En-têtes de colonne : **Tous les fichiers ont les mêmes en-têtes**
    - Ignorer les lignes : **Aucun**
  - Schéma : **Décochez les variables Vent et Pluie**

- **A1-1.2.4** Dans la liste des jeux de données, cliquez sur le nom **dataset_ozone**, puis sur l'onglet **Explorer** et vérifiez que le jeu de données est conforme aux attentes (Absence des colonnes **Vent** et **Pluie**). Si le jeu n’apparaît pas encore, cliquez sur **Actualiser**. Si **Vent** et **Pluie** sont présentes, recréez le jeu de données en les décochant à la page **Schéma**.

### 1.3. Créer et planifier l’instance de calcul vm1

La planification se lit dans le fuseau sélectionné, exprimé par rapport au temps universel coordonné (UTC). Ajustez-la aux horaires autorisés du laboratoire.

- **A1-1.3.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Calcul**. Les onglets de cette page séparent les instances de calcul, les clusters de calcul et les clusters Kubernetes.

- **A1-1.3.2** Dans l'onglet **Instances de calcul**, cliquez sur le bouton **Nouveau** pour créer une nouvelle machine virtuelle de traitement puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom du calcul : **azuml\<id\>vm1**
  - Type de machine virtuelle : **Processeur**
  - Taille de machine virtuelle : **Standard_DS3_v2**
  - Ajouter une planification :
    - Fuseau horaire : **(UTC+01:00) Brussels, Copenhagen, Madrid, Paris**
    - Démarre l'instance de calcul : **Lundi au Vendredi à 9h**
    - Arrêter l'instance de calcul : **Dimanche au Samedi à 17h30**

  Les options de planification se trouvent sur une page suivante de l’assistant : utilisez **Suivant** pour l’atteindre, puis **Créer** à la dernière page. La création prend plusieurs minutes. Cliquez sur **Actualiser** jusqu’à l’état **En cours d’exécution**. Une instance démarrée est facturée même sans travail, d’où la planification d’arrêt.

## 2. Construire le pipeline ozone

### 2.1. Créer un pipeline dans le concepteur et explorer dataset_ozone

- **A1-2.1.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Concepteur**.

- **A1-2.1.2** Sur la page d’accueil du concepteur, vérifiez que l’onglet des composants classiques prédéfinis est sélectionné, puis cliquez sur la vignette **+** pour créer un nouveau pipeline. Les composants de cet atelier n’existent pas dans l’autre onglet. La zone de travail vide s’ouvre avec la bibliothèque à gauche.

- **A1-2.1.3** Dans la liste des ressources à gauche, dans l'onglet **Données**, glissez **dataset_ozone** dans la zone de travail.

- **A1-2.1.4** Sélectionnez l'objet **dataset_ozone**, affichez le volet de droite s'il ne l'est pas (double clic), cliquez sur l'onglet **Sorties**, puis cliquez sur l'icône **Aperçu des données**. Survolez les icônes pour afficher leur nom. Dans l’aperçu, cliquez sur un nom de colonne pour afficher ses statistiques à droite.

- **A1-2.1.5** Naviguez dans l'environnement pour découvrir les informations proposées sur votre jeu de données :
  - Histogramme
  - Type
  - Max
  - Min
  - Boite à moustache
  - ...

### 2.2. Écarter Date avec Select Columns in Dataset

- **A1-2.2.1** Dans la liste des modules à gauche, dans l'onglet **Composant**, saisissez `Select Columns` dans le champ de recherche, glissez le module **Select Columns in Dataset** dans la zone de travail et liez son entrée à la sortie du dataset **dataset_ozone** : faites glisser le port situé sous **dataset_ozone** jusqu’au port situé au-dessus du module.

- **A1-2.2.2** Dans le panneau des paramètres du module **Select Columns in Dataset** (Double clic sur le composant), configurez les paramètres suivants :
  - Select columns : **Toutes sauf Date**

  Cliquez sur **Modifier la colonne**. Dans la fenêtre, choisissez la sélection par règles, partez de toutes les colonnes, ajoutez une règle d’exclusion sur le nom de colonne **Date**, puis cliquez sur **Enregistrer**. Le panneau doit résumer la sélection sans **Date**.

### 2.3. Réserver 80 % des lignes à l’entraînement avec la graine 0

- **A1-2.3.1** Dans la liste des modules, recherchez le module **Split Data**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Select Columns in Dataset**.

- **A1-2.3.2** Dans le panneau des paramètres du module **Split Data**, configurez les paramètres suivants :
  - Splitting mode : **Split Rows**
  - Fraction of rows in the first output dataset : **0.8**
  - Randomized split : **True**
  - Random seed : **0**
  - Stratified split : **False**

### 2.4. Entraîner la régression linéaire sur MaxO3 par les moindres carrés

- **A1-2.4.1** Dans la liste des modules, recherchez le module **Train Model** et glissez-le dans la zone de travail et liez son entrée droite (Dataset : DataFrameDirectory) à la sortie gauche (Results dataset1 : DataFrameDirectory) du module **Split Data**.

- **A1-2.4.2** Dans le panneau des paramètres du module **Train Model**, configurez les paramètres suivants :
  - Label column : **MaxO3**
  - Model explanations : **False**

- **A1-2.4.3** Dans la liste des modules, recherchez le module **Linear Regression**, glissez-le dans la zone de travail et liez sa sortie à l'entrée gauche (Untrained model : UntrainedModelDirectory) du module **Train Model**.

- **A1-2.4.4** Dans le panneau des paramètres du module **Linear Regression**, configurez les paramètres suivants :
  - Solution method : **Ordinary Least Squares**
  - L2 regularization weight : **0.001**
  - Include intercept term : **True**

### 2.5. Calculer les prédictions de test avec Score Model

- **A1-2.5.1** Dans la liste des modules, recherchez le module **Score Model**, glissez-le dans la zone de travail et liez son entrée gauche (Trained model : ModelDirectory) à la sortie du module **Train model**.

- **A1-2.5.2** Liez la sortie de droite (Results dataset2 : DataFrameDirectory) du module **Split Data** à l'entrée droite (Dataset : DataFrameDirectory) du module **Score Model**.

- **A1-2.5.3** Dans le panneau des paramètres du module **Score Model**, configurez les paramètres suivants :
  - Append score columns to output : **True**

### 2.6. Relier les scores à Evaluate Model

- **A1-2.6.1** Dans la liste des modules, recherchez le module **Evaluate model**, glissez-le dans la zone de travail et liez son entrée gauche (Scored dataset : DataFrameDirectory) à la sortie du module **Score Model**.

### 2.7. Organiser le graphe et enregistrer Pipeline Ozone

- **A1-2.7.1** Dans la barre d'actions en bas de la zone d'expérience, dans le menu **...**, cliquez sur le bouton **Disposition automatique** (Eclair).

Voici l'expérience que vous avez créée :

![Pipeline d’entraînement et d’évaluation de la régression ozone](Images/Atelier01/pipeline-ozone.png)

- **A1-2.7.2** Le brouillon porte un nom généré automatiquement, de la forme `Pipeline-Created-on-<date>`. Cliquez sur le bouton **Modifier** (icône de crayon) à côté de ce titre, en haut de la zone de travail, pour entrer les paramètres suivants :
  - Nom du brouillon : **Pipeline Ozone**
  - Description du brouillon : **Calcul de la concentration d'ozone de la veille**

### 2.8. Soumettre le pipeline sur vm1 et inspecter les sorties

Vérifiez dans **Calcul → Instances de calcul** que `azuml<id>vm1` affiche **En cours d’exécution**. Si elle reste indisponible, créez `azuml<id>clu1` en suivant [A2-1.2](Atelier02_Experience.md#12-créer-le-cluster-de-calcul-clu1), puis choisissez **Cluster de calcul** dans l’assistant de soumission. Réutilisez ce cluster à l’atelier 2.

Contrôlez chaque sortie même si le pipeline continue après une erreur. La colonne de prédiction doit être présente avant de publier le modèle.

- **A1-2.8.1** Dans l'espace de travail, cliquez sur le bouton **Configurer & soumettre** en haut à droite. L’assistant comporte plusieurs pages : le calcul se choisit sur la page des paramètres d’exécution. Entrez les paramètres suivants :
  - Nom de l'expérience : **Créer nouveau**
  - Nom de la nouvelle expérience : **azuml\<id\>expozone**
  - Nom d'affichage de la nouvelle expérience : **Pipeline Ozone**
  - Sélectionner le type de calcul : **Instance de calcul**.
  - Sélectionner Azure ML instance de calcul : **azuml\<id\>vm1**.
  - Continuer en cas d'échec de l'étape : **True**

- **A1-2.8.2** Cliquez sur le bouton **Vérifier + envoyer** puis sur le bouton **Envoyer**.

- **A1-2.8.3** Une fois le travail initié, dans le bandeau vert qui vient d'apparaître en haut de la zone de travail, cliquez sur **Afficher les détails** pour voir l'entraînement en cours d'exécution. Si le bandeau a disparu, ouvrez **Concepteur → Tâches du pipeline**.

- **A1-2.8.4** Attendez la fin de l’exécution. Le premier travail peut rester plusieurs minutes en préparation. L’état global s’affiche en haut de la page et chaque composant indique son propre état : une coche pour une étape réussie, une croix pour une étape en échec. Cliquez sur **Actualiser** si l’affichage ne progresse pas.

- **A1-2.8.5** En double cliquant sur chaque étape, vérifiez les sorties obtenues à chaque étape à partir de l'onglet **Sorties + journaux** du panneau de droite. La section **Sorties de données** propose l’icône **Aperçu des données**. En cas d’échec, l’onglet **Vue d’ensemble** de l’étape affiche le message d’erreur.

## 3. Publier et interroger le modèle

### 3.1. Créer le cluster Kubernetes aks1 avec un nœud de test

Pour l’appel authentifié, utilisez la configuration TLS (Transport Layer Security) fournie par le laboratoire. Si elle est absente, la validation de la sortie se fait dans le concepteur.

- **A1-3.1.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Calcul**.

- **A1-3.1.2** Dans l'onglet **Clusters Kubernetes**, cliquez sur le bouton **+ Nouveau**, puis sur **AksCompute** pour créer un nouveau cluster Azure Kubernetes Service puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Service Kubernetes : **Créer nouveau**
  - Localisation : **France Central**
  - Taille de machine virtuelle : **Standard_A2m_v2**
  - Nom du calcul : **azuml\<id\>aks1**
  - Objectif du cluster : **Dev/Test**
  - Nombre de nœuds : **1**

Pendant la création du cluster, préparez le pipeline d’inférence. La création d’un cluster Kubernetes peut durer plusieurs dizaines de minutes. Attendez que l’onglet **Clusters Kubernetes** affiche l’état **Réussi** avant le déploiement.

### 3.2. Construire le pipeline d’inférence sans MaxO3 et renvoyer Scored Labels

- **A1-3.2.1** Dans le menu de gauche d’**Azure Machine Learning Studio**, cliquez sur **Travaux** puis sur le nom de l’expérience **azuml\<id\>expozone**.

- **A1-3.2.2** Cliquez ensuite sur le nom **Pipeline Ozone** pour retrouver l'expérimentation du modèle précèdent.

- **A1-3.2.3** Dans l'espace de travail, dans la barre des actions (en haut), cliquez sur le bouton **Créer un pipeline d'inférence \\ Pipeline d'inférence en temps réel** (Celui-ci peut être caché selon la résolution de l'écran et sera présent sous le bouton d'extension du menu représenté par trois points).

- **A1-3.2.4** Renommez le pipeline en **Pipeline Ozone - Inférence**, puis enregistrez.

- **A1-3.2.5** Un nouvel onglet de brouillon s’ouvre dans le concepteur, avec le titre **Pipeline d’inférence en temps réel** au-dessus de la zone de travail. Le brouillon généré contient généralement **Web Service Input**. Réutilisez ce composant, ou ajoutez-le s’il est absent. Reliez sa sortie à l’entrée **Dataset** de **Score Model**. Conservez le modèle entraîné sur l’autre entrée.

- **A1-3.2.6** Dans le sélecteur relié à `dataset_ozone`, excluez **Date** et **MaxO3**. Conservez cette branche d’échantillon vers **Score Model** pour fournir les données à l’exécution dans le concepteur.

- **A1-3.2.7** Supprimez le module **Evaluate Model**.

- **A1-3.2.8** Supprimez le lien entre le module **Score Model** et **Web Service Output**.

- **A1-3.2.9** Dans la liste des modules, recherchez le module **Select Columns in Dataset**, glissez-le dans la zone de travail et liez son entrée à la sortie du module **Score Model**.

- **A1-3.2.10** Dans le panneau des paramètres du module **Select Columns in Dataset**, configurez les paramètres suivants :
  - Select columns : **Scored Labels**

- **A1-3.2.11** Liez la sortie du module **Select Columns in Dataset** à l'entrée du module **Web Service Output**.

Ceci doit donner le pipeline suivant :

![Entrée du service et sortie Scored Labels du pipeline ozone](Images/Atelier01/inference-ozone.png)

- **A1-3.2.12** Enregistrez puis cliquez sur **Valider**. Si la soumission signale que le modèle généré est invalide, rouvrez le brouillon depuis **Concepteur → Brouillons de pipeline**, validez et soumettez de nouveau.

- **A1-3.2.13** Dans l'espace de travail, cliquez sur le bouton **Configurer & soumettre** et entrez les valeurs suivantes avant de cliquer sur le bouton **Envoyer** :
  - Expérience existante : **azuml\<id\>expozone**
  - Sélectionner le type de calcul : **Instance de calcul**
  - Select Azure ML instance de calcul : **azuml\<id\>vm1**
  - Continuer en cas d'échec de l'étape : **True**

- **A1-3.2.14** Ouvrez la tâche depuis **Afficher les détails** ou **Concepteur → Tâches du pipeline**.

- **A1-3.2.15** Attendez l’état **Terminé** puis ouvrez le dernier sélecteur de colonnes dans **Sorties + journaux → Sorties de données**.

- **A1-3.2.16** Vérifiez que l’aperçu contient une seule colonne, **Scored Labels**.

### 3.3. Déployer le service ozonews sur aks1

- **A1-3.3.1** Ouvrez la tâche **Pipeline Ozone - Inférence** terminée, puis **Afficher plus de commandes → Déployer**. Configurez un nouveau point de terminaison en temps réel.
  - Déployer un nouveau point de terminaison en temps réel : **Sélectionnez**
  - Nom : **azuml\<id\>ozonews**
  - Type de calcul : **AksCompute**
  - Nom du calcul : **azuml\<id\>aks1**

- **A1-3.3.2** Dans le menu de gauche, ouvrez **Points de terminaison**, onglet **Points de terminaison en temps réel**. Si le service classique n’apparaît pas dans la liste, ouvrez **Détails du déploiement** depuis la notification du Studio.

- **A1-3.3.3** Ouvrez **Détails** pour le service **azuml\<id\>ozonews**. Vérifiez le calcul choisi, l’adresse de scoring et l’état du déploiement.

- **A1-3.3.4** Attendez l’état **Healthy**. Si Studio signale un dépassement du délai, actualisez la fiche du service avant de relancer. En cas de capacité insuffisante sur `aks1`, vérifiez qu’il est démarré. Si le refus persiste, poursuivez avec la sortie du pipeline et réessayez sur `azuml<id>aks2` après sa création à l’atelier 3.

### 3.4. Tester la prédiction depuis Windows PowerShell

- **A1-3.4.1** Dans **Détails**, relevez l’adresse du service (Representational State Transfer, REST). L’onglet **Consommer** de la même fiche affiche aussi cette adresse et la clé primaire, avec un bouton de copie. Le test intégré de Studio ne prend pas en charge les déploiements classiques v1. Utilisez l’adresse sécurisée du laboratoire en HTTPS (Hypertext Transfer Protocol Secure). Si Studio affiche seulement une adresse HTTP, utilisez l’aperçu **Scored Labels** de l’étape A1-3.2.16 et reportez l’appel authentifié.

- **A1-3.4.2** Ouvrez Windows PowerShell ISE depuis le menu **Démarrer** en saisissant `PowerShell ISE`. Collez le script ci-dessous dans le volet de script, en haut de la fenêtre, puis appuyez sur **F5** pour l’exécuter. Les invites s’affichent dans des fenêtres de saisie. Adaptez `input1` et le nom de la sortie au schéma publié. Saisissez l’adresse à la première invite et la clé primaire à l’invite de mot de passe.

```powershell
# Adresse du service
$adresse = Read-Host "Adresse HTTP du service"
$url = [uri] $adresse
$apiKey = (Get-Credential -UserName "AzureML" -Message "Clé primaire dans le champ du mot de passe").GetNetworkCredential().Password
# Préparer le corps de la requête
$requestBody = @"
{
  "Inputs": {
    "input1": [
      {
        "T9": 15.6,
        "T12": 18.5,
        "T15": 18.4,
        "Ne9": 4,
        "Ne12": 4,
        "Ne15": 8,
        "Vx9": 0.6946,
        "Vx12": -1.7101,
        "Vx15": -0.6946,
        "MaxO3v": 84
      }
    ]
  }
}
"@
# Configurer l'en-tête de la requête avec votre clé d'API
$headers = @{
    "Authorization" = "Bearer $apiKey"
    "Content-Type" = "application/json"
}
# Envoyer la requête POST
$response = Invoke-RestMethod -Uri $url -Method Post -Body $requestBody -Headers $headers -MaximumRedirection 0
# Afficher la réponse
$response.Results.WebServiceOutput0
```

- **A1-3.4.3** Si le point de terminaison HTTPS est disponible, lancez le script et observez la réponse.

Le champ **Scored Labels** contient la valeur prédite de **MaxO3**.

## Vérification finale

Dans **Score Model**, vérifiez que les lignes de test portent une prédiction. La sortie du pipeline d’inférence doit contenir **Scored Labels**. Si le service HTTPS est disponible, vérifiez qu’il renvoie cette colonne sans recevoir MaxO3. En cas de rejet, comparez les noms et types de champs au schéma publié. Essayez ensuite une autre température en conservant les autres entrées.

**Fin de séance**

Arrêtez les calculs individuels inutilisés : dans **Calcul → Instances de calcul**, cochez `azuml<id>vm1` puis cliquez sur **Arrêter**. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
