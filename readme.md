# Système de Reconnaissance Faciale Sécurisée



Modes : Authentification – Identification – Watchlist (Temps réel)



## LANCEMENT



Le code a été exécuté sur Python 3.13  
Ouvrir une invite de commande dans ce dossier et exécuter \*pip install -r requirements.txt\* pour télécharger les libraries nécessaires  
Lancer \*server.py\* et accéder à http://localhost:8080



Pour exécuter les fichiers d'évaluation:  
Télécharger le dataset LFW dans ce dossier au lien suivant https://www.kaggle.com/datasets/jessicali9530/lfw-dataset puis supprimer de \*lfw\_allnames.csv\* la première ligne



## Présentation générale



Nous avons implémenté un système biométrique de reconnaissance faciale sécurisé en temps réel, reposant sur des deep embeddings extraits à l’aide du modèle FaceNet512 via la bibliothèque DeepFace.



Le système couvre trois scénarios biométriques fondamentaux :



Identification (1:N)  
Authentification / Vérification (1:1)  
Watchlist (surveillance de personnes d’intérêt)



L’ensemble est intégré dans une application web légère basée sur un serveur HTTP Python, utilisant une base de données SQLite chiffrée pour le stockage des données biométriques.



## Architecture globale du système



Le projet est structuré autour des composants suivants :



├── server.py : Serveur HTTP et logique biométrique temps réel  
├── bdd.py : Gestion de la base de données sécurisée  
├── evaluation\_identification\_watchlist.py : Évaluation expérimentale et choix du seuil pour le module identification/ watchlist  
├── evaluation\_authentification.py : Évaluation expérimentale et choix du seuil pour le module authentification  
├── welcome.html : Page d’accueil  
├── authentication.html : Interface du mode authentification  
├── identification.html : Interface du mode identification / watchlist  
├── DB.sqlite3 : Base de données locale (créée lors du lancement)



## Fonctionnement du serveur (server.py)



3.1 Serveur HTTP



Serveur basé sur HTTPServer et BaseHTTPRequestHandler   Accessible via : http://localhost:8080 après avoir lancé server.py



3.2 Capture vidéo et traitement temps réel



Acquisition vidéo depuis la webcam via OpenCV
Extraction des visages avec : MTCNN (détection), Anti-spoofing DeepFace (liveness)  
Filtrage strict : confidence ≥ 0.9, antispoof\_score ≥ 0.9



3.3 Extraction et normalisation des embeddings



Modèle : FaceNet512
Prétraitement : Égalisation d’histogramme (YCrCb), Normalisation L2 des embeddings  
Distance utilisée : Distance cosinus



3.4 Identification (1:N)



Comparaison de l’embedding du visage détecté avec tous les embeddings de la base  
Sélection du plus proche voisin (Nearest Neighbor)  
Seuil d’identification : DISTANCE\_THRESHOLD = 0.4



Si aucune correspondance : Création automatique d’une nouvelle identité et Enrôlement avec augmentation de données



&#x09;

3.5 Authentification (1:1)



L’utilisateur revendique une identité (claimed\_id)  
Une seule face est acceptée  
Comparaison avec les embeddings enregistrés pour cette identité  
Seuil d’authentification : AUTH\_THRESHOLD = 0.37  
Résultat : ACCEPT ou REFUSE



3.6 Augmentation de données biométriques



Afin d’améliorer la robustesse intra-classe, plusieurs transformations sont appliquées :



Symétrie horizontale, Rotations légères, Variation luminosité / contraste, Zoom, Rotation aléatoire
Ces embeddings augmentés sont stockés sans image associée.



3.7 Routes HTTP principales



Route \*	Fonction

/ \* Page d’accueil

/id \* Interface identification / watchlist

/auth \* Interface authentification

/state \* Analyse temps réel (identification)

/verify \* Vérification 1:1

/delete	 \* Suppression d’une identité

/classify \* Attribution d’un nom ou fusion d’identités

/watchlist \* Ajout / suppression de la watchlist



## Gestion de la base de données (bdd.py)



4.1 Base SQLite



Trois tables principales :   Person: ID, Nom (optionnel)
Embedding: Embedding chiffré, Image associée (optionnelle)
WatchList: Liste des personnes surveillées



&#x09;

4.2 Sécurisation des données biométriques



Chiffrement symétrique avec Fernet  
Sérialisation via pickle  
Les embeddings et images ne sont jamais stockés en clair



4.3 Fonctions principales



Création / suppression d’identités
Ajout d’embeddings
Classification par nom ou fusion d’identités
Gestion de la watchlist
Récupération sécurisée des embeddings



5\. Évaluation expérimentale des 3 modes (evaluation\_identification\_watchlist.py et evaluation\_authentification.py)



5.1 Base de données utilisée



LFW (Labeled Faces in the Wild)



Sélection :

&#x09;- pour l'identification/ watchlist: 10 identités watchlist, 100 identités non-watchlist (pour imiter les conditions réelles où les personnes recherchées représentent une faible proportion)

&#x09;- pour l'authentication: 10 identités



5.2 Métriques évaluées



Distances : Euclidienne, Manhattan, Cosinus   Analyse : Distances intra-classe, Distances inter-classe



5.3 Indicateurs de performance



\- pour l'identification/ watchlist:



&#x09;TPIR : True Positive Identification Rate



&#x09;FNIR : False Negative Identification Rate



&#x09;FPIR : False Positive Identification Rate



&#x09;MIR : Misidentification Rate



\- pour l'authentication:



&#x09;FAR : False Acceptance Rate



&#x09;FRR : False Rejection Rate



5.4 Choix du seuil



Les résultats montrent que la distance cosinus présente les meilleurs résultats, avec un seuil de 0.4 pour l'identification/ watchlist et un seuil de 0.37 pour l'authentification



## Interfaces Web



welcome.html: Page d’entrée avec choix du mode  
authentication.html: Interface de vérification 1:1  
identification.html: Interface d’identification et de gestion de la watchlist



Les interfaces communiquent avec le serveur via des requêtes HTTP et affichent les flux vidéo en Base64.

