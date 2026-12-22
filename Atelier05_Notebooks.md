# Atelier 5 — Exécuter des scripts et des notebooks Jupyter

**Résultat attendu**

Testez un script sur une instance puis suivez une exécution distante. Vous retrouverez la progression de l’entraînement du réseau de neurones dans les journaux et explorerez un carnet de classification d’images.

**Préparation**

L’instance `azuml<id>vm1`, le cluster `azuml<id>clu1` et un environnement compatible avec le kit de développement logiciel (Software Development Kit, SDK) Azure Machine Learning pour Python v1, PyTorch et torchvision. L’exemple Conda de cet atelier cible Python 3.8.10 avec PyTorch 2.4.1 et torchvision 0.19.1. Le carnet de démarrage utilise le noyau **Python 3.10 - AzureML** sur l’instance. Prévoyez l’accès au jeu d’images du Canadian Institute for Advanced Research (CIFAR-10), réparti en dix classes.

**Jeux de données de l’atelier**

Les deux jeux sont téléchargés par le code : aucun fichier n’est à importer. Une classification d’images prédit la catégorie d’une image parmi une liste fixée. Chaque jeu est présenté en détail à sa première utilisation.

| Jeu | Question posée | Type de problème | Utilisé en |
| --- | --- | --- | --- |
| CIFAR-10 | Quel objet figure sur une petite image en couleur ? | Classification d’images à dix classes | Thématique 2 |
| MNIST (Modified National Institute of Standards and Technology) | Quel chiffre a été écrit à la main ? | Classification d’images à dix classes | Thématique 3 |

Utilisez Azure Machine Learning (Azure ML), le service d’apprentissage automatique de Microsoft, avec le compte et les quotas du laboratoire. Les menus correspondent à l’environnement v1. Si un composant manque, examinez les exemples et les sorties décrites avant de poursuivre les étapes indépendantes.

Remplacez `<id>` par votre numéro de participant à deux chiffres, par exemple `07` pour `azuml07ws`. Reprenez les noms et suffixes de votre espace de travail. Les objets internes sans numéro restent dans votre espace dédié.

En cas de blocage, indiquez la référence en gras. Le préfixe `A5` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

**Se repérer dans l’espace Notebooks**

La rubrique « Se repérer dans les interfaces Azure » de l’[atelier 1](Atelier01_Interface.md) détaille le vocabulaire et les manipulations de base du studio. Ouvrez `https://ml.azure.com` avec le compte du laboratoire, choisissez `azuml<id>ws`, puis cliquez sur **Notebooks** dans le menu de gauche. S’il n’affiche que des icônes, cliquez sur **☰** en haut à gauche.

- **Volet Fichiers**, à gauche : arborescence de vos dossiers et fichiers. L’onglet **Fichiers** contient vos fichiers, l’onglet **Échantillons** les exemples fournis par Microsoft. Le bouton **+** en haut du volet crée un fichier ou un dossier. Le bouton **...** à droite d’un nom propose les actions sur cet élément. L’icône **Actualiser** recharge l’arborescence.
- **Éditeur**, à droite : un clic sur un fichier l’ouvre dans un onglet. Le sélecteur de calcul, en haut de l’éditeur, indique la machine qui exécute le code. Il doit afficher `azuml<id>vm1` à l’état **En cours d’exécution**.
- **Terminal** : le bouton **Enregistrer et exécuter le script dans le terminal** lance le fichier Python ouvert. L’icône **Ouvrir le terminal**, dans la barre d’outils, ouvre un terminal Linux sur l’instance. Vérifiez le dossier courant avec `pwd`, puis placez-vous dans votre dossier de travail avec `cd`.
- **Notebook** (carnet Jupyter) : document composé de cellules de code et de texte. Le noyau, choisi en haut à droite, désigne l’environnement Python qui exécute les cellules. Exécutez une cellule avec le bouton ▷ à sa gauche ou avec **Maj + Entrée**.
- Les scripts soumis sur un calcul distant créent des **travaux**, visibles dans **Travaux** avec leurs journaux sous **Sorties + journaux**.

## 1. Exécuter un premier script Python

### 1.1. Créer get-started/src/hello.py dans le studio

- **A5-1.1.1** Connectez-vous à votre environnement Azure ML puis naviguez jusque l'espace **Notebooks**, dans le menu de gauche.

- **A5-1.1.2** Dans la barre d'outils **Fichiers**, en haut du volet de gauche, sélectionnez **+**, puis **Créer un dossier**. Le dossier se crée dans votre dossier utilisateur, qui porte votre nom de compte.

- **A5-1.1.3** Nommez le dossier **get-started**.

- **A5-1.1.4** À droite du nom du dossier, utilisez **...** pour créer un autre dossier sous **get-started**.

- **A5-1.1.5** Nommez le nouveau dossier **src**.

- **A5-1.1.6** À droite du dossier **src**, utilisez **...** pour créer un fichier dans le dossier **src**.

- **A5-1.1.7** Nommez le fichier **hello.py**. Changez le **Type de fichier** en Python **(*.py)**.

- **A5-1.1.8** Copiez ce code dans votre fichier :

```python
# src/hello.py
print("Hello world!")
```

### 1.2. Vérifier le message dans le terminal de vm1

- **A5-1.2.1** Vérifiez que l'instance de calcul sélectionnée est bien **azuml\<id\>vm1**, dans le sélecteur de calcul situé en haut de l’éditeur de **hello.py**.

Vous pouvez exécuter votre code localement, ce qui signifie dans le cas présent sur l'instance de calcul. L'exécution locale du code présente l'avantage de pouvoir déboguer le code en mode interactif.

- **A5-1.2.2** Si l’instance est arrêtée, utilisez **Démarrer le calcul** et attendez sa disponibilité.

- **A5-1.2.3** Sélectionnez le bouton **Enregistrer et exécuter le script dans le terminal** pour exécuter le script.

- **A5-1.2.4** Vous voyez la sortie du script dans la fenêtre du terminal au moment où elle s'ouvre. Le terminal s’ouvre dans un onglet sous l’éditeur ou à côté de celui-ci. Fermez l'onglet, puis sélectionnez Terminer pour fermer la session.

### 1.3. Configurer run-hello.py pour cibler vm1

Exécutez les scripts de contrôle depuis **get-started** pour que le chemin relatif `./src` corresponde au dossier de code.

Un script de contrôle vous permet d'exécuter votre script hello.py sur différentes ressources de calcul. Vous utilisez le script de contrôle pour contrôler comment et où votre code de machine learning est exécuté.

- **A5-1.3.1** Sélectionnez **...** à la fin du dossier **get-started** pour créer un fichier. Créez un fichier Python appelé **run-hello.py**, puis copiez/collez le code suivant dans ce fichier :

```python
# get-started/run-hello.py
from azureml.core import Workspace, Experiment, Environment, ScriptRunConfig
ws = Workspace.from_config()
experiment = Experiment(workspace=ws, name='day1-experiment-hello')
config = ScriptRunConfig(source_directory='./src', script='hello.py', compute_target='azuml<id>vm1')
run = experiment.submit(config)
aml_url = run.get_portal_url()
print(aml_url)
```

Voici une description du fonctionnement du script de contrôle :

- ws = Workspace.from_config() : L'espace de travail se connecte à votre espace de travail Azure Machine Learning, afin que vous puissiez communiquer avec vos ressources Azure Machine Learning.
- experiment = Experiment( ... ) : L'expérience offre un moyen simple d'organiser plusieurs exécutions sous un nom unique. Plus tard, vous pourrez voir comment les expériences facilitent la comparaison des mesures entre des dizaines d'exécutions.
- config = ScriptRunConfig( ... ) : ScriptRunConfig encapsule votre code hello.py et le transmet à votre espace de travail. Comme son nom l'indique, vous pouvez utiliser cette classe pour configurer la manière dont vous souhaitez que votre script s'exécute dans Azure Machine Learning. Il spécifie également la cible de calcul sur laquelle le script s'exécutera. Dans ce code, la cible est l’instance `azuml<id>vm1` de l’atelier 1.
- run = experiment.submit(config) : Soumet votre script. Cette soumission est appelée une exécution. Un Run encapsule une seule exécution de votre code. Utilisez une exécution pour surveiller la progression du script, capturer la sortie, analyser les résultats, visualiser les métriques, etc.
- aml_url = run.get_portal_url() : L'objet run fournit un handle sur l'exécution de votre code. Surveillez la progression depuis Azure Machine Learning Studio avec l’adresse affichée par le script Python.

### 1.4. Soumettre hello.py et contrôler le journal distant

- **A5-1.4.1** Remplacez `<id>` par votre numéro dans **run-hello.py** et enregistrez. Ouvrez **run-hello.py**, puis choisissez **Enregistrer et exécuter le script dans le terminal**. Ce script soumet `src/hello.py` sur `azuml<id>vm1`. Depuis le terminal, placez-vous dans **get-started** puis lancez `python run-hello.py`. Si `pwd` n’affiche pas un chemin terminé par `get-started`, utilisez `cd` avec le chemin de ce dossier.

- **A5-1.4.2** Ouvrez le lien du travail dans le studio et connectez-vous avec le compte du laboratoire si nécessaire. Le lien s’affiche à la dernière ligne du terminal. Si un clic ne l’ouvre pas, copiez-le dans un nouvel onglet du navigateur. Sinon, ouvrez **Travaux** dans le menu de gauche, puis l’expérience **day1-experiment-hello**.

Dans la page qui s'ouvre, vous voyez l'état d'exécution.

- **A5-1.4.3** Quand l'état de l'exécution est **Terminé**, sélectionnez **Sorties + journaux** en haut de la page.

- **A5-1.4.4** Ouvrez **user_logs → std_log.txt** et vérifiez `Hello world!`. Si le travail expose les journaux hérités, cherchez le message dans **azureml-logs → 70_driver_log.txt**.

## 2. Entraîner le réseau de neurones avec PyTorch

### 2.1. Définir le réseau convolutif dans src/model.py

- **A5-2.1.1** Définissez tout d'abord l'architecture du réseau neuronal dans un fichier **model.py**.

- **A5-2.1.2** Créez un fichier **model.py** dans le sous-dossier **src**, avec le bouton **...** à droite de **src**. Copiez ce code dans le fichier :

```python
import torch.nn as nn
import torch.nn.functional as F
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

- **A5-2.1.3** Dans la barre d'outils, sélectionnez **Enregistrer pour enregistrer le fichier**. Fermez l'onglet si vous le souhaitez.

### 2.2. Écrire la boucle d’entraînement dans src/train.py

**Jeu de données — CIFAR-10**

- **Origine** : jeu de référence en vision par ordinateur, publié avec le soutien du Canadian Institute for Advanced Research (CIFAR). Il compte 60 000 images en couleur de 32 × 32 pixels, dont 50 000 pour l’entraînement et 10 000 pour le test. Le script utilise les 50 000 images d’entraînement.
- **Une donnée** : une petite image et sa classe.
- **Les dix classes** : avion, automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau et camion, avec 6 000 images chacune.
- **Question posée** : un réseau de neurones convolutif, spécialisé dans l’analyse d’images, peut-il apprendre à reconnaître l’objet principal d’une image ?
- **Type de problème** : classification d’images à dix classes.
- **Objectif réel de la thématique** : la qualité du modèle n’est pas évaluée ici. L’enjeu est d’exécuter un entraînement sur un calcul distant et d’en suivre la progression dans les journaux.
- **Ce que vous observerez** : la perte mesure l’erreur du modèle sur les images vues. Elle doit diminuer au fil de l’entraînement. Le script traite les images par lots de 4, soit 12 500 lots par époque. Une époque correspond à un passage complet sur les images. Le script affiche la perte moyenne tous les 2 000 lots : 6 lignes par époque, 12 au total.
- **Point d’attention** : le téléchargement représente environ 170 Mo. Il a lieu à chaque exécution sur un calcul qui ne l’a pas encore en cache.

Préparez le script d’entraînement sous **src**. Il télécharge les images CIFAR-10 avec `torchvision.datasets` et entraîne le réseau pendant deux époques par descente de gradient stochastique (Stochastic Gradient Descent, SGD), avec une perte d’entropie croisée.

- **A5-2.2.1** Créez un script train.py dans le sous-dossier src :

```python
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from model import Net
# download CIFAR 10 data
trainset = torchvision.datasets.CIFAR10(
    root="../data",
    train=True,
    download=True,
    transform=torchvision.transforms.ToTensor(),
)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=4, shuffle=True, num_workers=2
)
if __name__ == "__main__":
    # define convolutional network
    net = Net()
    # set up pytorch loss / optimizer
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    # train the network
    for epoch in range(2):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            # unpack the data
            inputs, labels = data
            # zero the parameter gradients
            optimizer.zero_grad()
            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            # print statistics
            running_loss += loss.item()
            if i % 2000 == 1999:
                loss = running_loss / 2000
                print(f"epoch={epoch + 1}, batch={i + 1:5}: loss {loss:.2f}")
                running_loss = 0.0
    print("Finished Training")
```

### 2.3. Tester train.py localement et vérifier le téléchargement

- **A5-2.3.1** Sur l’instance, ouvrez **train.py** puis choisissez **Enregistrer et exécuter le script dans le terminal**. Dans un terminal déjà ouvert dans **get-started**, exécutez `cd src` puis `python train.py`. Cette commande place le téléchargement sous `get-started/data`.

- **A5-2.3.2** Une fois le script exécuté, sélectionnez **Actualiser** au-dessus des dossiers de fichiers. Vous verrez le nouveau dossier de données appelé **get-started/data**. Développez ce dossier pour voir les données téléchargées.

### 2.4. Définir les dépendances Conda dans pytorch-env.yml

Le fichier de configuration YAML (YAML Ain’t Markup Language) décrit les paquets et leurs sources. Conservez l’indentation.

Azure Machine Learning fournit le concept d'environnement pour représenter un environnement Python reproductible et versionné afin d'exécuter des expériences. La création d'un environnement à partir d'un environnement Conda ou pip local est simple.

Tout d'abord, vous allez créer un fichier avec les dépendances du package.

- **A5-2.4.1** Créez un fichier dans le dossier **get-started** appelé **pytorch-env.yml** :

```yaml
name: pytorch-env
channels:
  - pytorch
  - defaults
dependencies:
  - python=3.8.10
  - pytorch=2.4.1
  - torchvision=0.19.1
  - cpuonly
```

- **A5-2.4.2** Dans la barre d'outils, sélectionnez **Enregistrer** pour enregistrer le fichier. Fermez l'onglet si vous le souhaitez.

Le canal officiel fournit cette paire pour une exécution sur processeur. [Versions précédentes de PyTorch](https://pytorch.org/get-started/previous-versions/).

### 2.5. Configurer run-pytorch.py pour soumettre le travail à clu1

La différence entre le script de contrôle ci-dessous et celui utilisé pour soumettre « Hello World » consiste en l'ajout de quelques lignes pour définir l'environnement.

- **A5-2.5.1** Créez un fichier Python dans le dossier **get-started** appelé **run-pytorch.py**. Après le collage, remplacez `<id>` par votre numéro dans le nom du cluster :

```python
# run-pytorch.py
from azureml.core import Workspace
from azureml.core import Experiment
from azureml.core import Environment
from azureml.core import ScriptRunConfig
if __name__ == "__main__":
    ws = Workspace.from_config()
    experiment = Experiment(workspace=ws, name='python-experiment-train')
    config = ScriptRunConfig(source_directory='./src',
        script='train.py',
        compute_target='azuml<id>clu1')
    # set up pytorch environment
    env = Environment.from_conda_specification(
        name='pytorch-env',
        file_path='pytorch-env.yml'
    )
    config.run_config.environment = env
    run = experiment.submit(config)
    aml_url = run.get_portal_url()
    print(aml_url)
```

- env = ... : Fait référence au fichier de dépendance que vous avez créé ci-dessus.
- config.run_config.environment = env : Ajoute l'environnement à ScriptRunConfig.

### 2.6. Exécuter le script et consulter les journaux de construction et de calcul

- **A5-2.6.1** Ouvrez **run-pytorch.py**, puis choisissez **Enregistrer et exécuter le script dans le terminal**. Depuis un terminal ouvert dans **get-started**, utilisez `python run-pytorch.py`.

- **A5-2.6.2** Vous verrez un lien dans la fenêtre du terminal qui s'ouvre. Sélectionnez le lien pour afficher l'exécution. Sinon, ouvrez **Travaux** dans le menu de gauche, puis l’expérience **python-experiment-train**.

Suivez l’état du travail dans le studio. La première exécution inclut la construction d’une image Docker à partir de l’environnement PyTorch.

- **A5-2.6.3** Dans **Sorties + journaux**, onglet de la page du travail qui présente les journaux sous forme d’arborescence de dossiers, ouvrez le journal de construction de l’image, par exemple **azureml-logs → 20_image_build_log.txt** s’il est disponible. Si l’image est réutilisée, passez au journal de l’entraînement.

- **A5-2.6.4** Lorsque l'état de l'exécution est **Terminé**, sélectionnez **Sorties + journaux**.

- **A5-2.6.5** Ouvrez **user_logs → std_log.txt**, ou **azureml-logs → 70_driver_log.txt** pour le format hérité. Vérifiez les pertes par lot et le message `Finished Training`. Si torchvision signale une incompatibilité binaire, contrôlez la paire de versions du fichier Conda et reconstruisez l’environnement.

## 3. Explorer un notebook de classification

### 3.1. Cloner les exemples du kit v1 et exécuter le carnet de démarrage

**Jeu de données — MNIST**

- **Origine** : base de chiffres manuscrits issue des archives du National Institute of Standards and Technology des États-Unis, d’où son nom Modified National Institute of Standards and Technology (MNIST). Elle compte 70 000 images en niveaux de gris de 28 × 28 pixels, dont 60 000 pour l’entraînement et 10 000 pour le test. Le carnet la télécharge depuis le catalogue de données ouvertes d’Azure.
- **Une donnée** : l’image d’un chiffre de 0 à 9 et le chiffre qu’elle représente.
- **Question posée** : un modèle peut-il reconnaître le chiffre écrit sur une image ? C’est le principe de la lecture automatique des codes postaux ou des montants de chèques.
- **Type de problème** : classification d’images à dix classes, une par chiffre.
- **Modèle utilisé** : le carnet traite chaque image comme une liste de 784 valeurs de pixels (28 × 28) et entraîne un modèle de régression logistique de scikit-learn, bibliothèque Python d’apprentissage automatique. MLflow, outil libre de suivi des expériences, enregistre les mesures et le modèle.
- **Ce que vous observerez** : un échantillon d’images avec leur étiquette, la part d’images correctement reconnues sur le lot de test, puis le modèle inscrit dans **Modèles**.

- **A5-3.1.1** Sélectionnez l'espace de travail que vous avez créé.

- **A5-3.1.2** Sur la gauche, sélectionnez **Notebooks**.

- **A5-3.1.3** En haut, sélectionnez l’onglet **Échantillons**.

- **A5-3.1.4** Dans **Échantillons**, ouvrez **SDK v1**.

- **A5-3.1.5** Sélectionnez le **...** à droite du dossier **tutorials**, puis sélectionnez **Cloner**.

- **A5-3.1.6** Sélectionnez votre dossier pour cloner le dossier des **tutorials**.

- **A5-3.1.7** Ouvrez le dossier **tutorials** qui a été cloné dans votre section **Fichiers** utilisateur.

- **A5-3.1.8** Sélectionnez le fichier **quickstart-azureml-in-10mins.ipynb** dans votre dossier **compute-instance-quickstarts/quickstart-azureml-in-10mins**.

- **A5-3.1.9** Sélectionnez le calcul `azuml<id>vm1` en haut du carnet, puis le noyau **Python 3.10 - AzureML** dans le sélecteur de noyau en haut à droite. Utilisez **S’authentifier** si le Studio le demande. Exécutez la cellule **Import Data**. Si `azureml.opendatasets` est introuvable, préparez les dépendances dans un environnement isolé depuis le terminal de **vm1**.

  ```bash
  python -m venv --system-site-packages "$HOME/azl-mnist-venv"
  "$HOME/azl-mnist-venv/bin/python" -m pip install azureml-opendatasets==1.62.0
  ```

  Si le noyau dédié au laboratoire est disponible, sélectionnez-le. Sinon, avec le noyau **Python 3.10 - AzureML**, ajoutez ces lignes au début de la cellule **Import Data** du carnet cloné, avant l’import de `MNIST`. Puis réexécutez la cellule.

  ```python
  import sys
  from pathlib import Path

  packages = (
      Path.home() / "azl-mnist-venv" / "lib"
      / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
  )
  if not packages.is_dir():
      raise RuntimeError(f"Vérifiez l’installation de l’environnement dans {packages}.")
  sys.path.insert(0, str(packages))

  import azureml

  azureml.__path__ = [str(packages / "azureml"), *azureml.__path__]
  ```

- **A5-3.1.10** Exécutez les cellules de visualisation, d’entraînement avec MLflow et d’inscription du modèle. Dans **Modèles**, retrouvez `sklearn_mnist_model`. La publication sur Azure Container Instances (ACI) est une extension facultative. Utilisez un environnement de service compatible avec les dépendances de l’entraînement. Si la fiche indique **Unhealthy**, consultez les journaux de déploiement et arrêtez l’attente de la cellule. La vérification principale s’arrête à l’inscription du modèle.

## Vérification finale

Le terminal et le journal distant doivent contenir `Hello world!`. Le journal de l’entraînement doit afficher les pertes puis `Finished Training`. En cas d’échec, contrôlez le dossier courant, le nom du calcul et les dépendances. Comparez ensuite les pertes de deux lots successifs. Dans le carnet, vérifiez l’affichage des chiffres manuscrits et la présence du modèle dans **Modèles**.

**Fin de séance**

Arrêtez les calculs individuels inutilisés : dans **Calcul → Instances de calcul**, cochez `azuml<id>vm1` puis cliquez sur **Arrêter**. Conservez les ressources nécessaires aux ateliers suivants. La suppression des ressources est facultative et irréversible. Limitez-la à vos propres ressources de laboratoire après le dernier exercice.
