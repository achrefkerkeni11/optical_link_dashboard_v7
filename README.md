# Dashboard de simulation d'une liaison optique — V7

Cette version améliore la visualisation du schéma et du profil de puissance.

## Contenu
- Schéma animé plus lisible de la liaison optique.
- Fibre visuellement plus claire avec propagation lumineuse et réflexions internes.
- Schéma qui s'adapte à la distance choisie.
- Profil de puissance avec pente d'atténuation, pertes ponctuelles et petites réflexions locales.
- Petite légende explicative de lecture de la courbe.
- Calcul du seuil minimal, du débit maximal et de la distance maximale fonctionnelle.
- Export CSV des résultats détaillés.

## Lancement
python -m pip install -r requirements.txt
streamlit run app.py
