# Atelier 1 — Prendre en main Azure Machine Learning

**Résultat attendu**

Construisez un pipeline de régression et un service qui prévoit le maximum d’ozone MaxO3 à partir de mesures météorologiques.

**Préparation**

Les données locales sont dans le dossier `Atelier/AZL_Ateliers` du kit AZL.

Un abonnement de laboratoire autorisant la création du groupe de ressources, du calcul et du déploiement, le fichier `Ozone.csv` et Windows PowerShell avec son environnement de script intégré (Integrated Scripting Environment, ISE).

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les fichiers de données au format CSV (Comma-Separated Values) contiennent des champs séparés par des virgules. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Si un nom doit être unique dans Azure, ajoutez un suffixe court en lettres minuscules et chiffres, par exemple `azuml07ask4b`. Réutilisez le nom retenu pendant toute la session. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A1` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

## 1. Préparer les ressources Azure

### 1.1. Créer le groupe et l’espace de travail en France Centre

L’espace de travail regroupera les données, les calculs et les expériences. Le stockage localement redondant (Locally Redundant Storage, LRS) est le choix proposé pour cet exercice.

- **A1-1.1.1** Connectez-vous avec votre compte Azure à partir du portail : **https://portal.azure.com**.

- **A1-1.1.2** À partir de la liste des services Azure, créez la ressource **Groupe de ressource** suivante :
  - Abonnement : **votre abonnement de laboratoire**
  - Groupe de ressources : **azuml\<id\>rg**
  - Région : **(Europe) France Centre**

- **A1-1.1.3** À partir de la liste des services Azure, créez la ressource **Azure Machine Learning \\ Nouvel espace de travail** suivante en laissant les propriétés non spécifiées par défaut :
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

- **A1-1.1.4** Patientez le temps que l'espace de travail soit créé.

### 1.2. Importer Ozone.csv dans dataset_ozone sans Vent ni Pluie

- **A1-1.2.1** Dans l'espace de travail **azuml\<id\>ws**, cliquez sur le bouton **Lancer le studio**.

- **A1-1.2.2** Dans l'espace de travail, naviguez vers l'espace **Données**.

Nous allons utiliser le fichier source **Ozone.csv**, ses variables sont définies comme suit :

- MaxO3 est la variable à prédire.
- Les variables T9, T12 et T15 correspondent respectivement à des prélèvements de température à 9 h, 12 h et 15 h.
- Les variables Ne9, Ne12 et Ne15 correspondent respectivement à des prélèvements de nébulosité à 9 h, 12 h et 15 h.
- Les variables Vx9, Vx12 et Vx15 correspondent respectivement à des prélèvements de vent à 9 h, 12 h et 15 h.
- **Vent** et **Pluie** sont des variables qualitatives. Décochez-les à l’import. Le composant de sélection de colonnes retire ensuite **Date**.
- La variable Date qui correspond aux dates des prélèvements. Comme pour les deux variables Vent et Pluie, cette variable ne sera pas utilisée lors du calcul du modèle.

Le fichier est encodé en UTF-8 (Unicode Transformation Format, codage sur 8 bits). Le menu utilise les interfaces de programmation (Application Programming Interfaces, API) de la version 1.

- **A1-1.2.3** Dans l'onglet **Ressources de données**, cliquez sur le bouton **+ Créer**, puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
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

- **A1-1.2.4** Dans la liste des jeux de données, cliquez sur **dataset_ozone**, puis sur l'onglet **Explorer** et vérifiez que le jeu de données est conforme aux attentes (Absence des colonnes **Vent** et **Pluie**).

Enfin, la variable **MaxO3v** correspond à la mesure maximum de la concentration d'ozone de la veille.

### 1.3. Créer et planifier l’instance de calcul vm1

La planification se lit dans le fuseau sélectionné, exprimé par rapport au temps universel coordonné (UTC). Ajustez-la aux horaires autorisés du laboratoire.

- **A1-1.3.1** Dans l'espace de travail **Azure Machine Learning Studio**, naviguez vers l'espace **Calcul**.

- **A1-1.3.2** Dans l'onglet **Instances de calcul**, cliquez sur le bouton **Nouveau** pour créer une nouvelle machine virtuelle de traitement puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Nom du calcul : **azuml\<id\>vm1**
  - Type de machine virtuelle : **Processeur**
  - Taille de machine virtuelle : **Standard_DS3_v2**
  - Ajouter une planification :
    - Fuseau horaire : **(UTC+01:00) Brussels, Copenhagen, Madrid, Paris**
    - Démarre l'instance de calcul : **Lundi au Vendredi à 9h**
    - Arrêter l'instance de calcul : **Dimanche au Samedi à 17h30**

## 2. Construire le pipeline ozone

### 2.1. Créer un pipeline dans le concepteur et explorer dataset_ozone

- **A1-2.1.1** Dans l'espace de travail **Azure Machine Learning Studio**, naviguez vers l'espace **Concepteur**.

- **A1-2.1.2** Cliquez sur le bouton **+** pour créer une nouvelle expérience de Machine learning.

- **A1-2.1.3** Dans la liste des ressources à gauche, dans l'onglet **Données**, glissez **dataset_ozone** dans la zone de travail.

- **A1-2.1.4** Sélectionnez l'objet **dataset_ozone**, affichez le volet de droite s'il ne l'est pas (double clic), cliquez sur l'onglet **Sorties**, puis cliquez sur l'icône **Aperçu des données**.

- **A1-2.1.5** Naviguez dans l'environnement pour découvrir les informations proposées sur votre jeu de données :
  - Histogramme
  - Type
  - Max
  - Min
  - Boite à moustache
  - ...

### 2.2. Écarter Date avec Select Columns in Dataset

- **A1-2.2.1** Dans la liste des modules à gauche, dans l'onglet **Composant**, recherchez le module **Select Columns in Dataset**, glissez le module dans la zone de travail et liez son entrée à la sortie du dataset **dataset_ozone**.

- **A1-2.2.2** Dans le panneau des paramètres du module **Select Columns in Dataset** (Double clic sur le composant), configurez les paramètres suivants :
  - Select columns : **Toutes sauf Date**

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

- **A1-2.7.2** Dans l'espace de travail, cliquez sur le bouton **Modifier** à côté du titre du pipeline pour entrer les paramètres suivants :
  - Nom du brouillon : **Pipeline Ozone**
  - Description du brouillon : **Calcul de la concentration d'ozone de la veille**

### 2.8. Soumettre le pipeline sur vm1 et inspecter les sorties

Vérifiez dans **Calcul → Instances de calcul** que `azuml<id>vm1` affiche **En cours d’exécution**. Si elle reste indisponible, créez `azuml<id>clu1` en suivant [A2-1.2](Atelier02_Experience.md#12-créer-le-cluster-de-calcul-clu1), puis choisissez **Cluster de calcul** dans l’assistant de soumission. Réutilisez ce cluster à l’atelier 2.

Contrôlez chaque sortie même si le pipeline continue après une erreur. La colonne de prédiction doit être présente avant de publier le modèle.

- **A1-2.8.1** Dans l'espace de travail, cliquez sur le bouton **Configurer & soumettre** en haut à droite pour entrer les paramètres suivants :
  - Nom de l'expérience : **Créer nouveau**
  - Nom de la nouvelle expérience : **azuml\<id\>expozone**
  - Nom d'affichage de la nouvelle expérience : **Pipeline Ozone**
  - Sélectionner le type de calcul : **Instance de calcul**.
  - Sélectionner Azure ML instance de calcul : **azuml\<id\>vm1**.
  - Continuer en cas d'échec de l'étape : **True**

- **A1-2.8.2** Cliquez sur le bouton **Vérifier + envoyer** puis sur le bouton **Envoyer**.

- **A1-2.8.3** Une fois le travail initié, dans la ligne verte qui vient d'apparaitre, cliquez sur **Afficher les détails** pour voir l'entraînement en cours d'exécution.

- **A1-2.8.4** Attendez la fin de l’exécution.

- **A1-2.8.5** En double cliquant sur chaque étape, vérifiez les sorties obtenues à chaque étape à partir de l'onglet **Sorties + journaux**.

## 3. Publier et interroger le modèle

### 3.1. Créer le cluster Kubernetes aks1 avec un nœud de test

Pour l’appel authentifié, utilisez la configuration TLS (Transport Layer Security) fournie par le laboratoire. Si elle est absente, la validation de la sortie se fait dans le concepteur.

- **A1-3.1.1** Dans l'espace de travail **Azure Machine Learning Studio**, naviguez vers l'espace **Calcul**.

- **A1-3.1.2** Dans l'onglet **Clusters Kubernetes**, cliquez sur le bouton **+ Nouveau**, puis sur **AksCompute** pour créer un nouveau cluster Azure Kubernetes Service puis entrez les valeurs suivantes en laissant les propriétés non spécifiées par défaut :
  - Service Kubernetes : **Créer nouveau**
  - Localisation : **France Central**
  - Taille de machine virtuelle : **Standard_A2m_v2**
  - Nom du calcul : **azuml\<id\>aks1**
  - Objectif du cluster : **Dev/Test**
  - Nombre de nœuds : **1**

Pendant la création du cluster, préparez le pipeline d’inférence. Attendez la disponibilité du cluster avant le déploiement.

### 3.2. Construire le pipeline d’inférence sans MaxO3 et renvoyer Scored Labels

- **A1-3.2.1** Dans l'espace de travail **Azure Machine Learning Studio**, naviguez vers l'espace **Travaux (jobs)** puis cliquez sur **azuml\<id\>expozone**.

- **A1-3.2.2** Cliquez ensuite sur le nom **Pipeline Ozone** pour retrouver l'expérimentation du modèle précèdent.

- **A1-3.2.3** Dans l'espace de travail, dans la barre des actions (en haut), cliquez sur le bouton **Créer un pipeline d'inférence \\ Pipeline d'inférence en temps réel** (Celui-ci peut être caché selon la résolution de l'écran et sera présent sous le bouton d'extension du menu représenté par trois points).

- **A1-3.2.4** Renommez le pipeline en **Pipeline Ozone - Inférence**, puis enregistrez.

- **A1-3.2.5** Le brouillon généré contient généralement **Web Service Input**. Réutilisez ce composant, ou ajoutez-le s’il est absent. Reliez sa sortie à l’entrée **Dataset** de **Score Model**. Conservez le modèle entraîné sur l’autre entrée.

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

- **A1-3.3.2** Ouvrez **Points de terminaison**. Si le service classique n’apparaît pas dans la liste, ouvrez **Détails du déploiement** depuis la notification du Studio.

- **A1-3.3.3** Ouvrez **Détails** pour le service **azuml\<id\>ozonews**. Vérifiez le calcul choisi, l’adresse de scoring et l’état du déploiement.

- **A1-3.3.4** Attendez l’état **Healthy**. Si Studio signale un dépassement du délai, actualisez la fiche du service avant de relancer. En cas de capacité insuffisante sur `aks1`, vérifiez qu’il est démarré. Si le refus persiste, poursuivez avec la sortie du pipeline et réessayez sur `azuml<id>aks2` après sa création à l’atelier 3.

### 3.4. Tester la prédiction depuis Windows PowerShell

- **A1-3.4.1** Dans **Détails**, relevez l’adresse du service (Representational State Transfer, REST). Le test intégré de Studio ne prend pas en charge les déploiements classiques v1. Utilisez l’adresse sécurisée du laboratoire en HTTPS (Hypertext Transfer Protocol Secure). Si Studio affiche seulement une adresse HTTP, utilisez l’aperçu **Scored Labels** de l’étape A1-3.2.16 et reportez l’appel authentifié.

- **A1-3.4.2** Dans Windows PowerShell, utilisez le script ci-dessous. Adaptez `input1` et le nom de la sortie au schéma publié. Saisissez la clé primaire à l’invite de mot de passe.

```powershell
# Adresse du service
$adresse = Read-Host "Adresse HTTPS du service"
$url = [uri] $adresse
if (-not $url.IsAbsoluteUri -or $url.Scheme -ne "https") {
    throw "Le service doit fournir une adresse HTTPS avant l’envoi de la clé."
}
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

Arrêtez les calculs individuels inutilisés. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
