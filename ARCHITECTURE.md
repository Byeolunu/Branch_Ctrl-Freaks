# Architecture de reference

```text
Dossier entrant
    |
    v
Validation -> Classification -> Orchestrateur deterministe
                                |        |        |
                                v        v        v
                         Image agent  PDF agent  Form/audio agent
                                \        |        /
                                 v       v       v
                              EvidenceStore
                                  |
                 +----------------+----------------+
                 v                                 v
          Raisonneur contrat                 Agregateur fraude
                 |                                 |
                 +----------------+----------------+
                                  v
                         Auditeur de coherence
                                  |
                         Arbitre aveugle
                                  |
                    Decision ou revue humaine
                                  |
                         Lettre de sortie
```

## Regle d'architecture

Le coordinateur est du code. Il determine les etapes, les retries et les etats d'erreur. Un modele de langage ne doit pas decider dynamiquement quelles etapes de controle sont necessaires.

## Frontiere EvidenceStore

Les specialistes lisent les pieces qui correspondent a leur role et ecrivent des preuves structurees. L'arbitre recoit uniquement le contenu valide de l'EvidenceStore. Le test minimal consiste a executer l'arbitre avec les pieces brutes indisponibles.

## Etats d'erreur minimaux

- `invalid_input` : dossier incomplet ou type de fichier non supporte ;
- `low_quality` : image, audio ou document inutilisable ;
- `extraction_failed` : extraction partielle ou en echec ;
- `citation_invalid` : preuve citee absente de l'EvidenceStore ;
- `needs_human_review` : ambiguite, risque eleve ou confiance insuffisante.

## Technologies possibles

Python, Pydantic, FastAPI, pytest, Next.js et TypeScript sont recommandes mais non obligatoires. LiteLLM, Transformers, Supabase et Langfuse sont des options. Une solution sans cloud est recevable si elle est reproductible.

## Architecture effectivement implementee

Le diagramme de reference ci-dessus est la cible. Le flux executable actuel est plus court et sequentiel :

```mermaid
flowchart TD
    A[Claim JSON] --> O[CLI + Orchestrateur deterministe]
    O --> B[Form Agent: normalisation et validation]
    O --> D[PDF Agent: PDF/TXT/MD, PyMuPDF et extraction de champs]
    O --> P[Lookup de la police dans policies.json]
    O --> C[Chunking et retrieval du contrat]
    K[Contrat + question CLI] --> C
    C --> R[Contract Reasoner: Ollama ou serveur OpenAI-compatible local]
    B --> R
    P --> R
    R --> CV[Validation exacte des citations; une tentative de correction]
    O --> I[Import JSON image pre-calcule, si demande]
    O --> AU[Import JSON audio pre-calcule, si demande]
    B --> EB[Evidence Builder]
    D --> EB
    P --> EB
    CV --> EB
    I --> EB
    AU --> EB
    EB --> F[Fraud Aggregator deterministe]
    F --> V[Pydantic + JSON Schema + unicite des evidence_id]
    V --> S[EvidenceStore JSON]
    S --> X[form-extraction, document-extraction, rag-answer, evidence-store]
```

Le Contract Reasoner s'execute avant la construction finale de l'EvidenceStore. Il recoit les clauses du contrat, les faits normalises du formulaire et le record de police; il ne lit pas les fichiers bruts et ne recoit pas non plus les champs extraits du devis ni les observations image/audio. Les sorties de citations valides sont ensuite ajoutees au EvidenceStore. Le Fraud Aggregator recoit les preuves structurees construites par l'Evidence Builder. Cette limite explique pourquoi le raisonneur ne peut pas verifier seul la coherence du dommage declare avec le devis et les photos.

Les agents image et audio ne sont pas lances automatiquement par cette commande de claim. L'agent image (YOLO, YOLO-World ou Naiscorp) et l'agent vocal (faster-whisper et extraction de candidats) s'executent separement. Le workflow principal peut importer leurs fichiers JSON de resultats si leur nom de fichier correspond a une piece jointe.

## Correspondance entre la cible et le depot

| Etape de la cible | Etat dans le depot | Implementation actuelle / ecart |
|---|---|---|
| Validation du dossier | Partielle | Le Form Agent normalise le claim et valide dates, montants, champs et attachments. Le workflow retourne `invalid_input` ou `extraction_failed` pour certains echecs. |
| Classification | Partielle | Les suffixes servent a router PDF/TXT/MD vers le PDF Agent et a faire correspondre les JSON image/audio aux attachments. Aucun classifieur general de dossier n'est implemente. |
| Orchestrateur deterministe | Implemente | `core/workflow.py` execute les etapes de facon sequentielle; il n'y a pas d'orchestration parallele. |
| Agent image | Agent separe; import partiel | YOLO prepare/train/predict, YOLO-World et Naiscorp ont des runners distincts. Le workflow peut importer leurs JSON mais ne lance pas les modeles lui-meme. |
| Agent PDF | Implemente | Extraction de PDF/TXT/MD, champs de devis par regles, OCR optionnel via Tesseract. |
| Agent formulaire | Implemente | Extraction et normalisation du claim JSON. |
| Agent audio | Agent separe; import partiel | Voice Agent fait la transcription locale et extrait des candidats horodates. Le workflow n'importe que ses JSON; il n'appelle pas la transcription. |
| EvidenceStore | Implemente | Construction depuis le formulaire, les documents, les resultats image/audio fournis et les citations contractuelles valides. Validation Pydantic, schema JSON et IDs uniques avant sauvegarde. |
| Raisonneur contrat | Implemente avec limite d'architecture | Retrieval de clauses, generation locale optionnelle via Ollama/LM Studio, schema structure et verification des citations exactes. Il recoit directement des faits de formulaire/police avant que le store final existe, mais pas les champs PDF ni les observations image/audio; la frontiere stricte EvidenceStore de la cible n'est donc pas encore respectee pour cet agent. |
| Agregateur fraude | Implemente, elementaire | Regles deterministes pour ecart important entre montant declare et devis, et sinistre hors periode de police. Le score est une priorite de revue heuristique, pas une probabilite ni une decision de fraude. |
| Auditeur de coherence | Partiel | Le builder note devis manquant et documents inutilisables; les flags voix sont ajoutes aux issues. Aucun auditeur transversal ne compare systematiquement formulaire, photos, devis, audio et police. |
| Arbitre aveugle | Non implemente | Pas de composant autonome qui lit uniquement l'EvidenceStore et decide lorsque les sources brutes sont indisponibles. |
| Decision ou revue humaine | Partiel | Le Contract Reasoner peut retourner `covered`, `not_covered` ou `undetermined`. C'est une analyse contractuelle candidate, pas une decision finale; le score fraude ne declenche pas de routage de revue dans le workflow. |
| Lettre de sortie | Non implemente dans le workflow | Des fichiers JSON historiques contiennent des champs `draft_letter_fr`, mais le CLI actuel ne genere pas cette lettre. |
| Interface/API de revue | Non implemente | Pas de portail humain ou d'interface de revue livree dans ce package. |

### Etats exposes et etats non encore pilotes

Le pipeline expose notamment `success`, `validation_error`, `invalid_input`, `extraction_failed` et les statuts de qualite des extractions. `success` signifie que le traitement a abouti et que l'EvidenceStore a ete ecrit; cela ne signifie pas que le sinistre est couvert. La coherence est actuellement souvent `ambiguous` avec `NOT_EVALUATED`, car l'auditeur complet n'existe pas. Les etats cibles `needs_human_review` et le routage `fraud_review` ne sont pas encore produits par un arbitre runtime.

La sortie de demonstration du 11 decembre 2026 a retourne `status: success`, 19 evidences, aucune warning, et une reponse contractuelle `undetermined` avec citations C-01 et C-03 validees. Le raisonnement invoque toutefois a tort une exigence de revue pour pieces manquantes alors qu'un devis est present. Cela illustre une limite importante : validation d'une citation exacte ne garantit pas que toute l'explication du LLM soit correcte; une revue humaine reste necessaire.
