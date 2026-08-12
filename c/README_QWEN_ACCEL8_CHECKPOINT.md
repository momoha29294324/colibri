# README du checkpoint final Qwen/Colibrì — ACCEL8

Ce document archive le checkpoint GOLD du moteur Qwen3 MoE optimisé pour Apple
Silicon. Les poids ne sont volontairement pas inclus dans Git : ils doivent être
retéléchargés puis reconvertis.

## Checkpoint

- Modèle : `Qwen3-30B-A3B-Instruct-2507`
- Snapshot : checkpoint Hugging Face local converti au format Colibrì Q4
- Moteur final : `c/qwen3moe-accel8.FROZEN.c` (identique à
  `c/qwen3moe-accel8.c` au gel)
- Configuration GOLD : `cache=10`, `bits=4`, soit `./qwen3moe-accel8 10 4`
- `MMAP=1` est le défaut ACCEL8 ; `MMAP=0` revient au chemin de copie ACCEL7.

Les sources ACCEL1 à ACCEL8 et le journal ont été conservés pour documenter
l'évolution technique. Les exécutables compilés, poids, caches et environnements
Python ne font pas partie du checkpoint Git.

## Dépendances et compilation

Prérequis : macOS sur Apple Silicon, Xcode Command Line Tools, Homebrew et
`libomp`. Le moteur lie Apple Accelerate pour les SGEMV denses.

```sh
xcode-select --install
brew install libomp
cd c
./scripts/build-qwen3moe-accel8.sh
```

Le script compile le source gelé avec `clang -O3`, OpenMP, `libomp` et le
framework Accelerate. Les en-têtes nécessaires (`st.h`, `json.h`, `compat.h`,
`sample.h`, `tok.h` et les tables Unicode) sont suivis dans le même repo.

## Exécution de référence

Le snapshot reconverti est attendu par défaut ici :

```text
$HOME/Models/qwen3-30b-a3b-2507-colibri-q4
```

Commande validée, depuis `c/` :

```sh
printf '%s\n' "Explique le fonctionnement d'un moteur électrique en environ 200 mots." | \
  CHAT=1 \
  TEMP=0 \
  CTX=2048 \
  MAX_NEW=256 \
  SNAP="$HOME/Models/qwen3-30b-a3b-2507-colibri-q4" \
  ./qwen3moe-accel8 10 4
```

Pour un chat interactif, omettre le `printf` et saisir une ligne par tour.

## Performances validées

Mesures sur machine calme, 10 cœurs (4 P + 6 E), 24 Go de mémoire unifiée :

- ACCEL7 : environ **8,15 tok/s** dans le dernier A/B officiel.
- ACCEL8 : environ **9,72 tok/s**, soit environ **19 %** de gain sur ACCEL7.
- ACCEL8 : environ **26,34 s** de décodage pour 256 tokens.
- Prefill : environ **5,03 s**.
- Cache experts : environ **51 %**.
- Swap : **0**.
- Sortie validée bit-exacte par SHA/diff face au checkpoint précédent.

Le journal `c/qwen3moe-accel-journal.md` contient les séries détaillées, profils,
expériences rejetées et validations intermédiaires. Ses mesures antérieures
(médiane ACCEL8 9,22 contre 7,86 tok/s) sont compatibles avec le dernier A/B
officiel ci-dessus, réalisé dans une fenêtre quiet-machine distincte.

## Optimisations principales

- Apple Accelerate / SGEMV pour le décodage dense.
- Fusion gate/up et quantification d'activation partagée pour les experts.
- Chargement asynchrone des experts hors du chemin critique.
- Tuning coordonné de l'équipe OpenMP et du nombre de loaders.
- Cache LRU d'experts, avec `cache=10` retenu pour l'équilibre vitesse/mémoire.
- Mapping direct (`mmap`) des experts depuis les shards.
- Calcul en place sur les pages du page cache, sans copies `pread` inutiles.
- Validation SHA256 et `diff` bit-exacts après les changements de chemin mémoire.

## Restauration des poids

Option A — reconversion depuis un checkpoint Hugging Face déjà présent :

```sh
cd c
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/convert_qwen3moe.py \
  --model /chemin/vers/Qwen3-30B-A3B-Instruct-2507 \
  --out "$HOME/Models/qwen3-30b-a3b-2507-colibri-q4" \
  --bits 4
```

Option B — téléchargement et conversion progressive depuis Hugging Face :

```sh
cd c
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/convert_qwen3moe.py \
  --repo Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --out "$HOME/Models/qwen3-30b-a3b-2507-colibri-q4" \
  --bits 4 \
  --min-free-gb 35
```

Le chemin `--repo` est reprenable : il traite les shards source un par un et
supprime chaque copie temporaire après extraction. Vérifier la licence et
l'accès au modèle au moment de la restauration. Une fois la conversion terminée,
recompiler ACCEL8 puis relancer la commande de référence.

## Outils locaux archivés

- `c/tools/convert_qwen3moe.py` : conversion Qwen3 MoE vers les shards Colibrì.
- `c/tools/sgemv_exact_probe.c` : validation du découpage SGEMV bit-exact.
- `c/tools/expert_read_probe.c` : mesures `pread`, page cache et `mmap`.
- `c/tools/qwen-local-server/` : serveur HTTP local sans dépendance externe.
- `c/tools/qwen-vscode/` : extension VS Code `moscale.qwen-local-chat`, scripts
  d'empaquetage et tests inclus.
- `c/tools/make_qwen3moe_bench_model.py` : générateur de fixture minimale suivi
  dans le repo ; les poids générés ne sont pas archivés.

Tests rapides du serveur et de l'extension :

```sh
node c/tools/qwen-local-server/test/unit.js
node c/tools/qwen-vscode/test/headless.js
```

Le smoke test complet nécessite le binaire et les poids restaurés :

```sh
node c/tools/qwen-local-server/test/smoke.js
```

## Limites connues

- Optimisation très spécialisée pour Apple Silicon et Apple Accelerate.
- Performances sensibles à la pression mémoire et à l'état du page cache.
- Chat local bufferisé : pas de streaming token par token.
- Checkpoint principalement testé avec `CTX=2048`.
- Une seule génération locale à la fois via le serveur.
- Les poids du modèle ne sont pas inclus dans GitHub.
