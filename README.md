# VeriClaim Hackathon

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
src/vericlaim/
  agents/                 Agents form, PDF, image, audio, contract, fraud
  core/                   Orchestrateur et workflow deterministes
  evidence/               Modeles, construction, validation, persistance
  evaluation/             Metriques des modeles et evaluation
  intelligence/           OCR, retrieval, RAG et clients LLM locaux
  utils/                  Parsing et fonctions partagees
scripts/                  Entrainement Modal et outils de developpement
contracts/                Schemas JSON d'echange
tests/                    Tests automatises
data/                     Echantillons synthetiques et instructions datasets
```

Le package et les dependances sont declares dans `pyproject.toml`. Installez uniquement les groupes utiles : `pip install -e ".[llm]"` pour le pipeline contractuel avec Ollama/LM Studio, `pip install -e ".[vision]"` pour YOLO, `pip install -e ".[voice]"` pour la transcription audio, et `pip install -e ".[naiscorp]"` pour le modele tiers. `pip install -e ".[llm,vision,voice]"` installe les trois ensembles. Les fichiers `requirements-*.txt` gardent des raccourcis compatibles pour les instructions existantes.

Le detail des changements et des controles effectues est dans [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Integration EvidenceStore, contrat et risque

Le workflow deterministe existant collecte les faits du formulaire et des PDF, puis construit un EvidenceStore valide par Pydantic et par `contracts/evidence-store.schema.json`. Les resultats JSON deja produits par les agents image et audio peuvent etre raccordes par nom de fichier joint :

```powershell
pip install -e ".[llm]"
$env:VERICLAIM_LLM_BACKEND = "lmstudio"
$env:VERICLAIM_LLM_BASE_URL = "http://localhost:1234/v1"
# Dans LM Studio : charger Nemotron puis demarrer le serveur local (port 1234).
# VERICLAIM_MODEL est optionnel : sans lui, le premier modele expose par /v1/models est utilise.
python -c "from vericlaim.intelligence.llm_client import check_llm; print(check_llm())"
python -m vericlaim.main --claim data/sample-claim/claim.json `
  --image-results results/image-agent/naiscorp/json `
  --audio-results results/voice-agent `
  --question "La garantie s'applique-t-elle a ce sinistre ?" `
  --out outputs/demo
```

Les dossiers de resultats image/audio sont optionnels. Seuls les resultats dont le nom d'image/audio correspond a une piece jointe du claim sont importes. `--no-llm` garde la recherche et la validation des citations, mais force le raisonneur contractuel a s'abstenir. Le backend par defaut reste Ollama (`VERICLAIM_LLM_BACKEND=ollama`, `OLLAMA_HOST`, `VERICLAIM_MODEL`). Pour LM Studio, le client utilise son API OpenAI compatible sur `http://localhost:1234/v1`; le modele est l'identifiant expose par LM Studio, pas le chemin de son dossier GGUF. Pour un serveur Bionic ou un autre serveur compatible, choisir `VERICLAIM_LLM_BACKEND=openai_compatible` et definir `VERICLAIM_LLM_BASE_URL` selon son endpoint.

LM Studio documente les sorties JSON par schema via `/v1/chat/completions` et le SDK OpenAI. Verifier que le modele charge accepte cette fonctionnalite; la documentation signale que les petits modeles, notamment sous 7B, peuvent ne pas la prendre en charge. Dans ce cas, la validation locale VeriClaim fera abstention si la sortie ne respecte pas le schema. [Documentation LM Studio sur les sorties structurees](https://github.com/lmstudio-ai/docs/blob/main/1_developer/3_openai-compat/structured-output.md).

Le score du Fraud Aggregator est un indicateur deterministe de priorite de revue, pas une probabilite ni un constat de fraude. Il ne declenche actuellement que des controles de cohérence sur l'ecart montant declare/devis et sur la date du sinistre par rapport a la periode de police. Les preuves image/audio restent des observations candidates et peuvent imposer une revue humaine via `consistency.issues`.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.
