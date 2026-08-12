# Journal d'optimisation — Qwen3-30B-A3B / Colibrì / Apple Silicon

Machine : 10 cœurs (4 P + 6 E), 24 GB RAM unifiée, modèle 30 GB sur SSD interne.
Modèle : `~/Models/qwen3-30b-a3b-2507-colibri-q4` — 48 layers, 128 experts, top-k 8,
hidden 2048, moe_inter 768. Un expert = 4,5 MiB (`merged_weight` int8) + 14 KiB de scales.

Benchmark : `CHAT=1 TEMP=0 MAX_NEW=256 CTX=2048`, prompt
« Explique le fonctionnement d'un moteur électrique en environ 200 mots. »

Référence intouchée : `qwen3moe-accel2.c` / `qwen3moe-accel2`.

---

## Profil initial — ACCEL2, cache=14 (thread principal, `sample` 30 s de decode)

| poste | part |
|---|---|
| `load_expert_merged` → `pread` (bloquant) | **36,2 %** |
| `libBLAS` (SGEMV dense f32) | 38,2 % |
| attente barrière OpenMP | 15,9 % |
| calcul int8 des experts (part du maître) | ~3 % |

Mesure d'I/O physique : **62,7 GB lus au SSD** pour ~167 GB de lectures logiques
→ ~62 % des `pread` servis par le page cache, ~38 % réellement au SSD, **à queue
depth 1 et strictement sérialisés avec le calcul**.

---

## EXP 1 — ACCEL3 : hint de readahead groupé du top-K

**Hypothèse.** Le top-K est connu dès la sortie du routeur ; prévenir le noyau des
8 experts avant le premier `pread` bloquant laisse leurs lectures se recouvrir.

**Changement.** `expert_prefetch_hint()` / `expert_cached()` ; `F_RDADVISE`
(`posix_fadvise WILLNEED`) sur les experts non cachés, émis en tête de la boucle MoE.

**Mesure** (3 couples appariés, ordre alterné) : 4,74/4,76 → 5,25/5,25 tok/s = **+10,5 %**.
Prefill 6,22 s → 5,28 s.

**Correction.** SHA256 identique.

**Profil.** `pread` 36,2 % → 28,2 %, mais **`__fcntl` apparaît à 6,3 %** : le hint est
lui-même payé par le thread principal.

**VERDICT : KEEP, mais supplanté par EXP 2** (qui sort l'I/O du thread principal
au lieu de la préchauffer depuis celui-ci).

---

## EXP 2 — ACCEL4 : pool de chargement d'experts asynchrone

**Hypothèse.** Plutôt que d'accélérer l'I/O sur le chemin critique, l'en retirer.

**Changement.** Champ `Slot.inuse` ; `elp_claim_batch()` réserve les K slots d'un
coup sous mutex (les hits sont protégés de l'éviction par le lot lui-même), les
misses partent vers un pool de threads (`LOADERS`, défaut 4) ; le maître calcule
expert 0,1,2… et ne bloque que sur celui dont la lecture n'a pas atterri.
Ordre de calcul et ordre d'accumulation inchangés.

**Mesure** (round-robin 3 voies × 2) : accel2 4,75 → accel4 **5,875 tok/s = +23,7 %**.
Sweep `LOADERS` : 2→5,70 ; 4→5,83 ; 6→5,86 ; 8→5,83 (plateau dès 4).

**Correction.** SHA256 identique.

**Profil.** `pread` sur le thread principal : **36,2 % → 0 %**. Nouveau dominant :
`libBLAS` 49,6 %, barrière OpenMP 19,3 %, I/O résiduelle 18,9 %.

**VERDICT : KEEP.**

---

## EXP 3 — ACCEL5 : SGEMV dense parallélisé par bandes de lignes — REJETÉ

**Hypothèse.** Les projections denses f32 (q/k/v/o, routeur, lm_head) déplacent
4,9 GB de poids par token et Accelerate exécute `cblas_sgemv` **sur le seul thread
appelant** : un cœur sature ses ~29 GB/s pendant que neuf attendent.

**Mesure.** 6,45 tok/s (+10 % sur accel4).

**Correction.** **SHA256 DIFFÉRENT.** Divergence dès le caractère 122, texte
entièrement différent ensuite (les deux sorties restent cohérentes — c'est un
`argmax` qui bascule, effet papillon du décodage glouton).

**VERDICT : REJECT.** Conservé comme `qwen3moe-accel5.c` à titre documentaire
uniquement. Ne doit pas remplacer le checkpoint validé.

---

## EXP 4 — ACCEL6 : SGEMV par bandes **auto-vérifié**

**Diagnostic** (`tools/sgemv_exact_probe.c`, banc isolé) : q_proj, k/v_proj et
lm_head restent exacts jusqu'à 10 bandes ; **seul o_proj (I=4096) diverge à ≥ 6
bandes** (2,1e-4 relatif sur 1671 lignes / 2048). Accelerate change de noyau
interne sous une certaine hauteur de bande, ce qui change l'ordre de la réduction.

**Changement.** Au lieu de coder en dur un seuil dépendant d'une heuristique
Accelerate non documentée, le moteur le **prouve** : au premier appel d'une forme
(I, O, alignement), il calcule la référence pleine hauteur, fait décroître le
nombre de bandes et adopte le plus grand qui reproduit la référence octet pour
octet ; sinon appel unique. Bit-exactitude garantie par construction.

Choix retenus à l'exécution :
`lm_head 151936×2048 → 6 bandes` · `q 4096×2048 → 6` · `k/v 512×2048 → 6` ·
`o_proj 2048×4096 → 4` (bridé automatiquement).

**Mesure** (3 couples appariés) : accel2 4,86 ± 0,01 → accel6 **6,46 ± 0,04 = +32,9 %**.
Coût de la bit-exactitude vs accel5 : 1,7 %.

**Correction.** SHA256 identique.

**VERDICT : KEEP.**

---

## EXP 5 — ACCEL7 : budget de threads auto-configuré

**Hypothèse.** L'équipe OpenMP et le pool de chargement se disputent les mêmes
cœurs, et un token traverse ~1000 régions parallèles courtes : l'équipe s'endort
entre deux et paie un réveil à chaque fois (`__psynch_cvwait` = 33,7 % du maître).

**Mesure du partage** (`KMP_BLOCKTIME=infinite`) :
6/4 → **6,89** · 7/3 → 6,86 · 6/3 → 6,85 · 5/5 → 6,73 · 8/2 → 6,49 · 10/4 → **5,01**.
→ le total OMP + loaders doit égaler le nombre de cœurs ; la sur-souscription
coûte 27 %.

**Changement.** `thread_budget_init()` : équipe OpenMP = cœurs − loaders, et
spin-wait (`kmp_set_blocktime`) ; les deux cèdent devant `OMP_NUM_THREADS` /
`KMP_BLOCKTIME` / `OMP_WAIT_POLICY` si l'appelant les fixe. Aucune arithmétique
touchée : chaque boucle parallèle partitionne des lignes de sortie indépendantes,
donc le résultat est invariant au nombre de threads.

**Correction.** SHA256 identique.

**VERDICT : KEEP.**

---

## Sweep de cache sur ACCEL7 — l'optimum s'est déplacé

Les défauts étant désormais recouverts par le calcul, un cache plus petit libère
de la RAM pour le page cache de l'OS, qui sert les lectures plus vite.

| cache | tok/s | hit | RSS |
|---|---|---|---|
| 8 | 7,44 | 39,1 % | 8,06 GB |
| 9 | 7,66 | 46,2 % | 8,25 GB |
| **10** | **7,88** | 51,0 % | 8,47 GB |
| 11 | 7,85 | 54,3 % | 8,68 GB |
| 12 | 7,82 | 57,1 % | 8,88 GB |
| 14 (ancien optimum) | 6,84 | 61,9 % | 7,66 GB |
| 16 | 6,88 | 66,0 % | 8,02 GB |
| 18 | 6,57 | 69,6 % | 8,44 GB |

Départage 10 vs 11 (3 paires appariées) : égalité statistique en vitesse ;
**cache=10 retenu pour sa RSS inférieure** (8,48 vs 8,68 GB).

---

## Profil final — ACCEL7 cache=10 (thread principal)

| poste | part |
|---|---|
| BLAS SGEMV dense — part propre du maître (1 bande / 6) | 44,8 % |
| **attente I/O expert résiduelle** | 26,8 % |
| OpenMP fork/join + spin | 12,7 % |
| matmuls int8 experts — part du maître | 11,3 % |

Pistes restantes non explorées (aucune mesurée) : recouvrement inter-layer du
premier expert (le seul qui ne peut pas être préchargé dans le lot courant) ;
réduction du nombre de régions parallèles en fusionnant gate/up/silu/down en une
seule ; noyaux i8mm/SMMLA (`-mcpu=native`, exact car entier).

---
---

# ACCEL8 — l'attente I/O n'était pas un problème d'ordonnancement

ACCEL7 est GELÉ (`qwen3moe-accel7.FROZEN.c`). Toutes les expériences ci-dessous
vivent dans `qwen3moe-accel8.c`, avec `STATS=1` (comptabilité du thread
principal + des loaders, coût mesuré < 1 %, aucun effet sur l'arithmétique).

## Profil de départ — ACCEL7 cache=10, mesuré et non plus estimé

`sample` gonfle le décodage (32,4 s → 41,5 s) et fausse donc les parts. Les
compteurs internes (`STATS=1`, coût réel 32,84 s vs 32,44 s) donnent :

| poste | s | part du decode |
|---|---|---|
| hors-MoE (attention + denses + lm_head) | 15,6 | 47,6 % |
| **`elp_wait` — attente I/O expert** | **10,81** | **32,9 %** |
| calcul des experts (part du maître) | 6,38 | 19,4 % |

Côté loaders : 48 199 chargements, `enq→done` **1,00 ms**, dont 4,5 MB
**0,801 ms** et le `.qs` de 14 KB **0,036 ms** ; loaders occupés **31 %**.
3,92 défauts par lot (48 layers × 256 tokens = 12 288 lots).

Fait décisif : **71,7 % de l'attente se produit alors que 2,13 experts déjà
résidents attendent d'être calculés** — mais 2,13 × 0,065 ms = 0,14 ms de
travail disponible contre 0,89 ms d'attente. Le calcul disponible dans un layer
ne peut pas couvrir la latence de lecture, quel que soit l'ordre.

## EXP 1 — ACCEL8 : lectures d'expert en BANDES (striping) — REJETÉ

**Hypothèse.** Les ~3,9 défauts d'un lot partent ensemble vers 4 loaders, donc
ils **atterrissent tous en même temps** (1,00 ms) alors que le maître les
consomme dans l'ordre k. Découper chaque lecture en `STRIPE` tranches empilées
dans l'ordre k ferait terminer l'expert 0 en ~1/STRIPE du temps, puis le 1, etc.

**Changement.** File de tranches `(ELoad*, chunk, nchunk)` ; le dernier chunk
publie le slot. Mêmes octets, même tampon, même ordre d'accumulation.

**Mesure.** L'ordonnancement fait exactement ce qui était prévu — `wait_ms` par
position k passe de très déséquilibré (2513 2222 1676 … 615) à **plat**
(1150 1156 1128 … 1924), et les complétions rapides explosent (5046 lectures en
128-256 µs contre 13). Mais :

| STRIPE | tok/s | `elp_wait` | MB/s par loader |
|---|---|---|---|
| 1 (= ACCEL7) | 7,89 | 10,81 s | 5616 |
| 2 | 7,68 | 10,74 s | 4677 |
| 4 | 7,60 | 10,80 s | 3774 |

**`elp_wait` est invariant à ±0,7 % : l'attente n'est pas un problème d'ordre.**
Le striping ne fait que déplacer le blocage de la tête vers la queue du lot, et
coûte 30 % de débit de copie (4 threads écrivant le même tampon de 4,5 MB se
gênent). **VERDICT : REJECT.** Corollaire gratuit : l'ordonnancement
« prêts d'abord » aurait le même plafond — non implémenté.

## EXP 1b — prefetch cross-layer (PILOT) — REJETÉ, deux fois

`PILOT` existait déjà mais était désactivé. Il ne change que le contenu du
cache, jamais le routage : SHA256 identique dans tous les cas.

| config | tok/s | cache | `elp_wait` |
|---|---|---|---|
| ACCEL7 | 7,89 | 51,0 % | 10,81 s |
| `PILOT=1` (11ᵉ thread) | 7,56 | 56,1 % | 8,92 s |
| `PILOT=1 LOADERS=3 OMP_NUM_THREADS=6` (budget constant) | 7,65 | 56,5 % | 8,89 s |

Le mécanisme marche : +5,5 points de hit, −1,9 s d'attente. Mais même **à budget
de threads constant** il perd, car le coût se déplace : hors-MoE **+1,68 s**
(la prédiction — un SGEMV de gate de 1 MB, une rmsnorm et un top-K sur 128
experts, 12 288 fois) et calcul des experts **+0,85 s** (la bande passante
consommée par les lectures spéculatives manque au calcul). Les défauts sont
précisément les experts dont la route *change* : ce sont les plus durs à
prédire. **VERDICT : REJECT.**

## EXP 1c — profondeur du pool de loaders — REJETÉ

`LOADERS=6 OMP_NUM_THREADS=6` (équipe de calcul identique au GOLD) : **7,88 tok/s**,
`elp_wait` 10,61 s. Le délai de file tombe de 0,161 à 0,059 ms, la latence de
lecture ne bouge pas. 4 loaders suffisaient déjà. **VERDICT : REJECT.**

## Le vrai bilan : on est limité par les octets, pas par la latence

`tools/expert_read_probe.c` (banc isolé, sur les vrais shards) :

| chemin | ms / expert de 4,72 MB | débit |
|---|---|---|
| `pread` 1 thread, page cache chaud | 0,243–0,298 | 15,8–19,4 GB/s |
| `pread` 1 thread, **F_NOCACHE (vrai SSD, QD1)** | 0,755 | 6,2 GB/s |
| mapping résident, lecture en place | **0,120** | **39,2 GB/s** |
| `mmap` + memcpy | 0,077 | 61,0 GB/s |
| memcpy RAM→RAM | 0,062 | 76,7 GB/s |

Un `pread` chaud isolé coûte 0,25 ms mais 0,80 ms dans le moteur : le reste est
de la **contention mémoire** avec les 6 threads de calcul. Comptabilité par
token à 7,9 tok/s : denses f32 4,9 GB + poids int8 des experts 1,81 GB + copies
des `pread` 1,77 GB (lecture + écriture) ≈ **8,5 GB/token ≈ 67 GB/s**, et les
deux chemins de calcul tournent déjà à 72–80 GB/s. **Le moteur est limité par la
bande passante mémoire.** Tout ce qui ne réduit pas les octets déplacés est
plafonné — ce qui explique les trois rejets ci-dessus.

Or 1,77 GB/token des 8,5 sont du **pur gaspillage** : les octets sont déjà en
RAM, dans le page cache, et le moteur les copie pour les lire.

## EXP 2 — ACCEL8 : experts calculés EN PLACE depuis un mapping — KEEP

**Hypothèse.** Supprimer la copie. Un slot cesse de posséder un tampon et pointe
dans un `mmap` du shard ; « charger » un expert devient un pré-défaut de pages,
« l'évincer » devient un `madvise`. Capacité du cache, ordre LRU, pool de
loaders, protocole claim/wait : inchangés. Les matmuls reçoivent les mêmes
octets dans le même ordre.

**Premier jet : catastrophe (3,42 tok/s).** Toucher 288 pages une par une
transforme un expert froid en 288 lectures aléatoires de 16 KB — l'histogramme
montre 5 600 chargements à 8–32 ms. Mon banc n'avait mesuré que des défauts
*mineurs* (pages déjà dans l'UBC), et j'avais extrapolé à tort au cas froid.

**Correctif : demander la plage entière au noyau avant de la toucher**
(`posix_fadvise WILLNEED` → `F_RDADVISE` sur macOS, une lecture séquentielle
dans l'UBC), après quoi tous les défauts sont mineurs. **9,16 tok/s.**

**Mesure — 3 paires appariées, ordre alterné :**

| paire | ACCEL7 | ACCEL8 | gain |
|---|---|---|---|
| 1 (A→B) | 7,97 | 9,37 | +17,6 % |
| 2 (B→A) | 7,79 | 9,42 | +20,9 % |
| 3 (A→B) | 7,07 | 8,44 | +19,4 % |

Confirmation finale dans une même fenêtre : 9,24 / **8,06** / 9,20.
Médiane sur 8 exécutions : **9,22 vs 7,86 tok/s ≈ +17 %**. `elp_wait`
10,81 → 6,85 s ; `enq→done` 1,00 → 0,69 ms ; decode 32,8 → 27,7 s.

**Correction.** SHA256 **complet** identique sur les 8 exécutions
(`54989be1…e734fc`), `diff` à 0 octet sur 1039 octets de texte généré.

**Mémoire — le point à lire attentivement.** `ru_maxrss` passe de 6,8 à
**15,6 GB** et c'est trompeur : ce sont des pages **propres, adossées au
fichier**, que l'OS peut jeter gratuitement. Le chiffre que macOS impute
réellement à la pression mémoire **baisse** :

| | ACCEL7 | ACCEL8 |
|---|---|---|
| `phys_footprint` | 8,62 GB | **6,51 GB** |
| `vm.swapusage` | 0,00 M | **0,00 M** |

−2,1 GB, parce que les 2,27 GB de copies anonymes du cache LRU disparaissent.
Un `[mem]` a été ajouté à la ligne `[bench]` pour ne plus juger sur `ru_maxrss`.

**Honnêteté sur l'éviction.** `MADV_FREE_REUSABLE` est **refusé (-1)** sur un
mapping fichier `MAP_PRIVATE`, et `MADV_DONTNEED` est accepté mais consultatif
pour les pages fichier sur Darwin : la résidence est donc pilotée par le
*reclaim* de l'OS, pas par le LRU du moteur. C'est sans danger ici (pages
propres → jetées, jamais swappées : swap = 0 sur 14 exécutions), mais le LRU ne
borne plus la résidence, seulement ce que le moteur mappe activement.

**VERDICT : KEEP.** Config gagnante : `./qwen3moe-accel8 10 4` (MMAP=1 est le
défaut ; `MMAP=0` rebascule sur le chemin de copie d'ACCEL7).

## Profil d'ACCEL8 (thread principal)

| poste | ACCEL7 | ACCEL8 |
|---|---|---|
| attente I/O expert (`__psynch_cvwait`) | 26,5 % | **20,5 %** |
| barrière/spin OpenMP | 12,7 % | 13,9 % |
| BLAS SGEMV dense | ~45 % | dominant |

Les octets restants sont ceux que le mission interdit de toucher (denses f32).
Pistes non mesurées : fusionner `gate/up + silu + down` en une seule région
parallèle par expert (−384 fork/join par token, exact car chaque thread possède
ses lignes de sortie) ; noyaux i8mm/SMMLA.
