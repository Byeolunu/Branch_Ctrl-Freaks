# Soumission VeriClaim

VeriClaim est un prototype local d'analyse de sinistres automobiles. La demonstration utilise des dossiers synthetiques et produit des extractions, des citations contractuelles verifiees et un EvidenceStore structure.

Le journal des changements et verifications se trouve dans [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

## Architecture du programme : cible et version actuelle

Le diagramme complet du flux executable, avec chaque module et chaque ecart par rapport a la cible de [ARCHITECTURE.md](ARCHITECTURE.md), est ajoute dans ce document de reference. Resume pour la soutenance :

| Bloc de l'architecture cible | Etat reel dans cette version |
|---|---|
| Validation et orchestrateur | Normalisation/validation du claim et workflow Python deterministe sequentiel. Classification limitee aux types de fichiers et aux noms d'attachments. |
| Image, PDF, formulaire/audio | Formulaire et PDF/TXT executes par le workflow. Agents image et audio separes; le CLI importe seulement leurs resultats JSON pre-calcules lorsqu'ils sont fournis. |
| EvidenceStore | Construit, puis valide par Pydantic et le JSON Schema; sources image/audio ne sont presentes que si leurs resultats ont ete fournis. |
| Raisonneur contractuel | Retrieval + LLM local optionnel, clauses citees et verifiees. Il s'execute avant le store final et ne recoit que les faits formulaire/police, pas les champs PDF ni les observations image/audio: la frontiere EvidenceStore cible n'est pas complete. |
| Agregateur fraude | Regles deterministes simples sur ecart de montants et periode de police; score heuristique, sans decision de fraude ni routage automatique. |
| Auditeur, arbitre, revue, lettre | Auditeur seulement partiel (issues manquantes/flags); arbitre aveugle, routage runtime de revue humaine, interface et generation de lettre absents. |


## Checklist de rendu

- [x] **Installation et execution :** les instructions permettent d'installer le prototype et de lancer le workflow local, sans service cloud obligatoire.
- [x] **Traitement d'un dossier complet :** le CLI traite le claim de demonstration et genere les extractions, l'analyse contractuelle et l'EvidenceStore.
- [x] **Contrat de preuve :** l'EvidenceStore est structure et valide avec [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json); les tests correspondants se trouvent dans [tests/test_workflow.py](tests/test_workflow.py).
- [x] **Analyse contractuelle explicable :** les clauses citees sont verifiees par rapport au texte source. La demonstration retourne une abstention `undetermined`, et non une acceptation du sinistre.
- [x] **Risque de fraude explicable :** le Fraud Aggregator calcule un indicateur deterministe de priorite de revue, sans le presenter comme une probabilite ou une accusation.
- [x] **Cas degrade :** les tests couvrent notamment les pieces manquantes et les entrees invalides; les situations ambigues appellent une revue humaine.
- [x] **Evaluation :** les resultats des quatre cas synthetiques et de la baseline image Naiscorp sur VehiDE sont presentes avec leurs limites.
- [x] **Limites operationnelles :** les mesures disponibles de latence et de cout externe sont rapportees avec les limites multimodales, de revue et de generalisation.
- [ ] **Presentation :** une demonstration orale de 5 a 8 minutes reste a preparer et a chronometrer.
- [ ] **Donnees et licences :** confirmer avant remise finale l'absence de donnees personnelles/secrets et verifier les licences des jeux de donnees et modeles tiers.

## Prototype et demonstration reproductible

Le flux reel est decrit dans [ARCHITECTURE.md](ARCHITECTURE.md), avec un diagramme du workflow executable et une comparaison etape par etape avec l'architecture cible. En bref : le CLI orchestre le formulaire et le PDF/TXT, recherche dans le contrat avec un LLM local optionnel, importe si demande des sorties image/audio pre-calculees, construit un EvidenceStore valide, puis calcule quelques signaux de revue deterministes. Les agents image/audio sont executables separement; le workflow claim ne les lance pas lui-meme.

Commande de demonstration utilisee :

```powershell
python -m vericlaim.main --claim data\sample-claim\claim.json --question "Does the policy cover this incident?" --out outputs/demo
```

La derniere execution archivee a termine avec `status: success`, sans warning, et a produit un EvidenceStore de 19 evidences. La reponse contractuelle est `undetermined`/abstention avec les citations C-01 et C-03 verifiees. Le claim utilise maintenant `POL-SYN-AUTO-001`, present dans `policies.json`, et les dates de police sont accessibles. Le statut `success` indique que le flux s'est execute; il ne constitue pas une decision d'acceptation.

**Limite ** le raisonnement cite C-03 comme si des preuves manquaient, alors qu'un devis est bien fourni. La citation elle-meme est exacte, mais son application dans l'explication est discutable. Le systeme valide les citations, pas la justesse complete de chaque phrase du raisonnement. Le resultat actuel reste donc `undetermined` et necessite une revue humaine.




## Evaluation et resultats disponibles

### Cas synthetiques du workflow

[results/evaluation.json](results/evaluation.json) rapporte quatre cas de developpement issus de `data/synthetic-dataset/expected-results.json` :

- exactitude rapportee des decisions, du routage et du niveau de risque de fraude : 1.00 pour chacun des quatre cas ;
- couverture des citations requises et validite des citations rapportees : 1.00 ;
- taux de revue humaine rapporte : 0.50 ;
- latence rapportee : 0.0042 s en moyenne et 0.0062 s au p95 ;
- cout externe rapporte : 0 EUR par cas.

Ces nombres sont ceux du fichier de resultats present dans le depot. Le script qui genere ce rapport n'est pas present; ils ne constituent donc pas une evaluation independamment reproductible a partir de ce seul depot. Le rapport lui-meme precise qu'il s'agit de fixtures de developpement visibles, pas d'un holdout independant ni d'un benchmark de production. Le cout nul est le cout externe rapporte, pas le cout total du calcul local, du materiel ou de la formation.

Les tests de workflow dans [tests/test_workflow.py](tests/test_workflow.py) executent les quatre claims et valident la structure EvidenceStore. Ils couvrent aussi des cas de devis manquant, d'incoherence de montants et de claim invalide. Les resultats de tests ne remplacent pas une mesure sur un jeu independant.

### Baseline de detection image Naiscorp

Le rapport [results/image-agent/naiscorp/evaluation.json](results/image-agent/naiscorp/evaluation.json) concerne le modele pre-entraine `Naiscorp/car-damage-detection`, et non le modele YOLO entraine par le projet. Il rapporte une evaluation sur les chemins de validation VehiDE : 2 322 images traitees sur 2 324, deux images illisibles et 6 030 instances annotees.

- mAP@IoU 0.50 : 0.462 ;
- mAP moyen IoU 0.50 a 0.95 : 0.271 ;
- au seuil de confiance 0.50 et IoU 0.50 : precision 0.518, rappel 0.395, F1 0.448.

Les polygones VIA sont convertis en boites englobantes alignees sur les axes; la forme des dommages est perdue. Il s'agit du split de validation VehiDE, pas d'un test independant. Le modele provient d'un jeu d'entrainement distinct dont les metriques sur VehiDE n'etaient pas fournies par son entrainement; les valeurs ci-dessus sont celles de l'evaluation locale archivee dans ce depot.

## Limites, risques et ressources a prevoir

- **Police et decision :** le claim de demo reference maintenant `POL-SYN-AUTO-001`, dont la periode est presente. Le raisonneur s'abstient neanmoins parce que la coherence du dommage avec le recit n'est pas etablie. Une reponse `success` indique que le workflow s'est execute, pas que le claim est couvert.
- **Justesse du raisonnement :** la derniere reponse cite correctement C-01 et C-03, mais applique la clause sur les preuves manquantes alors qu'un devis est present. La citation exacte est necessaire, mais elle ne suffit pas a valider l'interpretation du LLM.
- **Artefacts historiques :** `results/decisions/` et `results/evidence-stores/` contiennent des sorties distinctes du workflow CLI actuel. Ne pas les presenter comme la sortie courante sans expliquer leur provenance.
- **Fraude :** le score est une heuristique deterministe fondee sur des ecarts explicites, notamment montant declare/devis et dates de police. Ce n'est ni une probabilite, ni une constatation d'intention, ni un detecteur de fraude entraine.
- **Multimodal :** le workflow accepte des resultats image et audio pre-calcules. L'execution des agents et leur entrainement ne sont pas encore une inference integree de bout en bout dans cette commande.
- **Image :** poursuivre l'entrainement/ajustement du detecteur YOLO sur les annotations VehiDE, puis comparer sur le meme protocole de validation et conserver un jeu de test independant. Les ressources necessaires sont un environnement PyTorch/CUDA compatible si l'entrainement GPU est retenu, du stockage pour les images/labels et checkpoints, ainsi que du temps pour verifier les annotations et analyser les erreurs par classe. Le depot ne fournit pas de budget ni de duree de formation fiables; ne pas en annoncer sans mesure.
- **Mesures d'exploitation :** la latence et le cout du rapport quatre-cas ne doivent pas etre generalises a des dossiers reels, a l'inference image/audio ou a une execution LLM distante. Aucun cout total de calcul/formation n'est fourni.
- **Arbitrage :** aucun arbitre autonome separe, auditeur de coherence complet, routage automatique vers revue humaine ou lettre de sortie n'est present dans le workflow claim. Le reasonneur retourne une analyse contractuelle candidate et l'EvidenceStore est le format de preuves; la frontiere EvidenceStore seule n'est pas encore imposee a tous les agents aval.
- **Donnees et licences :** les claims de demonstration sont synthetiques. Le jeu VehiDE et les checkpoints tiers ont des conditions distinctes; verifier et presenter leurs licences avant redistribution.

## Questions de soutenance

**Quelle partie est deterministe et quelle partie est probabiliste ?**

L'orchestration, la validation des schemas et les regles du Fraud Aggregator sont du code deterministe. Le raisonnement contractuel peut appeler un LLM local ou compatible OpenAI. Les detections image/audio reposent sur des modeles statistiques; leurs JSON peuvent etre importes comme observations candidates.

**Comment empechez-vous l'arbitre d'utiliser une piece brute ?**

Cette version ne livre pas encore d'arbitre autonome separe. Le workflow construit et valide un EvidenceStore, mais le Contract Reasoner est execute avant sa creation finale et recoit les clauses ainsi que les faits normalises de formulaire/police. Presenter le store comme le contrat de preuve disponible, pas comme une isolation complete deja prouvee.

**Comment detectez-vous une citation inventee ?**

La reponse expose un objet `verification` et une reference de source pour les clauses verifiees; dans la demonstration, C-01 pointe vers `auto-policy-synthetic.md#C-01`. Montrer cette validation et l'EvidenceStore, et eviter d'affirmer que toute conclusion est correcte uniquement parce que la citation existe.

**Quels cas doivent passer en revue humaine ?**

Au minimum : informations ou pieces importantes manquantes, contradictions, dates de police inconnues, extraction invalide, citations non verifiees et observations image/audio incertaines. Le prototype expose quelques signaux et abstentions, mais ne route pas automatiquement tous ces cas et ne fournit pas d'interface de revue.

**Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?**

Le depot contient un rapport quatre-cas de developpement et un rapport de detection Naiscorp sur VehiDE. Il ne contient pas de holdout independant pour les decisions, de cout total de calcul/formation, ni de mesure representative de la latence LLM et des agents image/audio en production. Les faux positifs/faux negatifs et la robustesse sur des dossiers reels restent a mesurer.
