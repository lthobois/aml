# Atelier 6 — Repérer les ressources pour exploiter un modèle

**Résultat attendu**

Repérez les ressources nécessaires à l’exploitation des modèles d’apprentissage automatique (Machine Learning Operations, MLOps) avec Azure DevOps. À la fin du repérage, vous saurez où retrouver la procédure, le projet exemple et les identités applicatives.

**Préparation**

Un navigateur et, pour consulter les inscriptions d’applications, un compte de lecture dans le tenant Microsoft Entra du laboratoire. Cette activité se fait en lecture seule.

**Se repérer dans les sites consultés**

- **Microsoft Learn** : site de documentation de Microsoft. Le sommaire à gauche situe la page dans la documentation. La rubrique des prérequis figure en début d’article.
- **GitHub** : site d’hébergement de code. La page d’un dépôt liste ses dossiers et fichiers. Cliquez sur un nom de dossier pour l’ouvrir et utilisez le chemin affiché au-dessus de la liste pour remonter. Le fichier `README.md`, affiché sous la liste, présente le dossier. Aucune connexion n’est nécessaire pour consulter un dépôt public.
- **Centre d’administration Microsoft Entra** : console de gestion des identités, accessible avec le compte du laboratoire. Le **tenant** désigne l’annuaire d’identités de l’organisation : comptes, groupes et applications. Une **inscription d’application** déclare une identité qu’un programme, par exemple un pipeline de déploiement, utilise pour accéder aux ressources Azure.

En cas de blocage, indiquez la référence en gras. Le préfixe `A6` identifie cet atelier. Les trois nombres qui suivent désignent le thème, l’action et la tâche.

## 1. Identifier les ressources du projet

### 1.1. Retrouver le tutoriel, le projet Azure DevOps et les applications inscrites

- **A6-1.1.1** Ouvrez le tutoriel Microsoft et repérez les prérequis de la [procédure](https://learn.microsoft.com/fr-fr/azure/machine-learning/how-to-setup-mlops-azureml).

- **A6-1.1.2** Ouvrez le [dépôt archivé de démonstration](https://github.com/Azure/mlops-v2-ado-demo) et repérez les dossiers **infra**, **mlops** et **data-science** dans la liste des fichiers du dépôt. La procédure de déploiement du tutoriel nécessite des droits supplémentaires. L’exercice s’arrête au repérage.

- **A6-1.1.3** Dans [Microsoft Entra, inscriptions d’applications](https://entra.microsoft.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade/quickStartType~/null/sourceType/Microsoft_AAD_IAM), retrouvez la liste des applications accessibles sans modifier les inscriptions. Connectez-vous avec le compte du laboratoire si la page le demande. L’onglet **Applications détenues** ne montre que vos propres inscriptions : ouvrez l’onglet **Toutes les applications** pour voir la liste complète. Si votre compte appartient à plusieurs tenants, vérifiez celui du laboratoire en haut à droite, sous le nom du compte.

## Vérification finale

Le tutoriel décrit la démarche, le dépôt fournit les fichiers du projet et Microsoft Entra permet de consulter les applications inscrites. Un accès refusé au tenant ne remet pas en cause la consultation des deux ressources publiques.
