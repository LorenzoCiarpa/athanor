# Guida al codice di athanor, versione solo CPU (step 1–5, C1–C5)

Questa guida accompagna il branch `cpu-only` e serve a capire **in quale file è implementata ogni cosa** e **come i pezzi si parlano**. Il codice è quello della fine dello step 5, più gli step C1 (il prefill su tutti i core) C2 (il prefill alla velocità di llama.cpp: AVX-512, il prodotto scalare bf16, `athanor bench`) e C3 (il decode alla velocità di llama.cpp): niente GPU, tutto in C11 su CPU.

I numeri di riga nei link valgono per il codice dello step C3 e vanno aggiornati quando il codice cambia. I nomi delle funzioni sono il riferimento più stabile: cercali con `grep -n nome_funzione -r src tools`.

Come usarla:

1. Leggi la sezione 1 (la mappa) e la 2 (il viaggio di un messaggio): ti danno lo scheletro.
2. Poi segui la sezione 8, uno step alla volta: per ogni step leggi i file indicati e lancia gli esperimenti.
3. Le sezioni 3–7 sono lo zoom sui singoli blocchi: tornaci quando leggi quel codice.

---

## 1. La mappa: livelli e cartelle

Il programma è un solo eseguibile, `build/athanor`. Il codice è diviso in livelli, e **le dipendenze vanno solo verso il basso**: un livello include solo i livelli sotto di lui.

```
 tools/               athanor.c (main), inspect.c, chat.c        ← i comandi
   │
 src/model/           model.h: il CONTRATTO tra chi usa un modello e la famiglia
   │                  registry.c, state.c, text.c
   │
 src/models/qwen35/   l'UNICA cartella che sa cos'è Qwen3.5:
   │                  config, pesi, forward pass, chat template, parser
   │
 src/ops/             le operazioni numeriche (matmul, norme, attention, ...)
 src/text/            tokenizer BPE e Unicode (comune a tutti i modelli)
   │
 src/core/            memoria (arene), tensori, file, JSON, safetensors, thread
```

Le regole che spiegano la forma del codice (sono in `AGENTS.md`):

- **Nessun nome di modello fuori da `src/models/`.** `tools/chat.c` non sa di parlare con Qwen. Passa sempre dal contratto `src/model/model.h`.
- **Ogni op ha un riferimento `_ref`**: scalare, accumula in fp32, è ovviamente corretto e non viene mai ottimizzato. È la "verità" contro cui si confronta tutto il resto: la versione veloce `_fast` e, dallo step 7, i kernel GPU.
- **Niente `malloc` nei percorsi caldi.** Tutta la memoria passa dalle arene di `src/core/arena.c`.
- **Niente librerie esterne**: solo libc, libm e pthread.

Cartelle che a questo punto contengono **solo un README** (sono il piano per gli step futuri, non codice): `src/backend`, `src/infer`, `src/net`, `src/quant`, `src/ablit`, `src/train`, `include`.

---

## 2. Il viaggio di un messaggio, da `athanor chat` alla risposta

Questa è la sezione più importante: segue una domanda dall'avvio fino all'ultima parola della risposta. Ogni riga dice **quale funzione, in quale file**.

### 2.1 Avvio: aprire il modello

```
athanor chat models/Qwen3.5-0.8B
   │
   ▼
main ............................................. tools/athanor.c:29
   │  tabella dei comandi: "chat" → ath_cmd_chat
   ▼
ath_cmd_chat ..................................... tools/chat.c:477
   │
   ├─ ath_model_open ............................. src/model/registry.c:191
   │    ├─ load_config: legge config.json ........ src/core/json.c (ath_json_parse)
   │    ├─ find_family: chiede a ogni famiglia
   │    │    "è tuo?" → ath_qwen35_match ......... src/models/qwen35/config.c:27
   │    ├─ ath_safetensors_open: mmap dei file ... src/core/safetensors.c:486
   │    │    (i pesi NON vengono copiati: il sistema operativo
   │    │     li carica dal disco la prima volta che li si legge)
   │    ├─ family->load = load ................... src/models/qwen35/family.c:43
   │    │    ├─ ath_qwen35_config_parse .......... config.c:239   dimensioni e schema dei layer
   │    │    ├─ ath_qwen35_bind .................. weights.c:227   ogni tensore → un ath_param
   │    │    └─ declare_states ................... family.c:12     KV, conv, ricorrente
   │    └─ check_coverage ........................ registry.c:152
   │         ogni tensore del checkpoint è usato, oppure ignorato con un motivo
   │
   ├─ ath_model_tokenizer ........................ src/model/text.c:12
   │    └─ ath_tokenizer_load .................... src/text/bpe.c:387   legge tokenizer.json
   ├─ ath_state_init (state e snap) .............. src/model/state.c:63
   ├─ ath_pool_init: i thread .................... src/core/threads.c:87
   └─ run: il ciclo della conversazione .......... tools/chat.c:432
```

### 2.2 Un turno: dal testo ai token

```
run .............................................. tools/chat.c:432
   │  legge una riga (read_message), la aggiunge alla history
   ▼
turn ............................................. tools/chat.c:258
   │
   ├─ ath_model_chat → ath_qwen35_chat ........... src/models/qwen35/text.c:363
   │    applica il chat template a TUTTA la conversazione e produce il testo:
   │    "<|im_start|>user\nCiao<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
   │
   └─ ath_tokenizer_encode ....................... src/text/bpe.c:488
        ├─ cerca i token speciali nel testo (<|im_start|>, <think>, ...)
        └─ per ogni pezzo fra due speciali: encode_segment ........ bpe.c:445
             ├─ ath_nfc: normalizzazione Unicode ................... src/text/unicode.c:164
             ├─ t->split = ath_qwen35_pretokenize .................. qwen35/text.c:177
             │    divide in "parole" (la regex del tokenizer, scritta a mano)
             └─ bpe_piece: unisce i byte per rango di merge ........ bpe.c:421
```

### 2.3 Il forward pass: dai token ai logits

```
prefill .......................................... tools/chat.c:170
   │  riusa lo stato già calcolato se il prompt inizia con gli stessi token
   │  (oppure ripristina la copia "snap", oppure riparte da zero)
   ▼
feed ............................................. tools/chat.c:158
   ▼
ath_model_forward ................................ src/model/state.c:155
   │  controlla gli argomenti, chiama la famiglia, avanza n_past
   ▼
ath_qwen35_forward ............................... src/models/qwen35/forward.c:264
   │
   ├─ ath_embed_ref: token id → vettore [1024] .... src/ops/embed.c:5
   ├─ per ognuno dei 24 layer: layer() ............ forward.c:242       (sezione 3)
   │    ├─ ath_rmsnorm_ref
   │    ├─ attention() oppure gated_deltanet() .... forward.c:101 / :162
   │    ├─ ath_add_ref (residuo)
   │    ├─ ath_rmsnorm_ref
   │    ├─ mlp() .................................. forward.c:224
   │    └─ ath_add_ref (residuo)
   ├─ ath_rmsnorm_ref finale
   └─ ath_matmul_fast con la tabella di embedding  → logits [1, 248320] in fp32
```

### 2.4 La generazione: dai logits alla risposta

```
turn, ciclo di generazione ....................... tools/chat.c:298-309
   │
   ├─ ath_sample_ref: sceglie il prossimo token ... src/ops/sample.c:61
   │    (temperature, top-k, top-p, min-p; il numero casuale u
   │     viene da ath_rng_uniform ................. src/core/rng.c:34)
   ├─ se è <|im_end|> o <|endoftext|>: fine del turno
   ├─ ath_tokenizer_token: id → byte del token .... src/text/bpe.c:520
   ├─ ath_model_parse → ath_qwen35_parse .......... qwen35/text.c:825
   │    separa testo, ragionamento (<think>...</think>)
   │    e chiamate a tool (<tool_call>...</tool_call>)
   ├─ show: stampa a schermo ...................... tools/chat.c:206
   └─ feed(un token) → di nuovo il forward pass (decode)
```

Il **prefill** (tutto il prompt in una chiamata) e il **decode** (un token alla volta) passano per **la stessa funzione**, `ath_qwen35_forward`. Cambia solo `T`, il numero di token della chiamata. Le posizioni vanno da `n_past` a `n_past + T − 1`.

---

## 3. Zoom: un layer del modello

Le dimensioni di Qwen3.5-0.8B vengono da `config.json`:

| Dimensione | Valore |
| --- | --- |
| hidden | 1024 |
| layer | 24: tre Gated DeltaNet e poi un'attention, ripetuto 6 volte (18 + 6) |
| vocabolario | 248320 token |
| MLP intermedio | 3584 |
| attention | 8 teste query, 2 teste KV, head_dim 256, RoPE sui primi 64 canali, theta 10⁷ |
| Gated DeltaNet | 16 teste, dk = dv = 128, convoluzione di lunghezza 4 |
| embedding | condiviso con l'output (tie_embeddings) |

### 3.1 Il layer: `layer()` in forward.c:242

```
x [T, 1024]  (il "residual stream")
 │
 ├──► rmsnorm(x, input_layernorm) ──► mixer ──┐      mixer = attention (layer 3, 7, 11, ...)
 │                                            │            o Gated DeltaNet (gli altri)
 x = x + ◄────────────────────────────────────┘
 │
 ├──► rmsnorm(x, post_attention_layernorm) ──► mlp ──┐
 │                                                   │
 x = x + ◄───────────────────────────────────────────┘
```

L'RMSNorm di Qwen3.5 è **centrata in zero**: y = x / √(media(x²) + ε) · (1 + w). Per questo `ath_rmsnorm_ref` (src/ops/norm.c:186) riceve `w_offset = 1`.

### 3.2 Full attention: `attention()` in forward.c:101

```
xn [T,1024]
 ├─ q_proj [4096×1024] ──► per testa: 256 di query + 256 di gate ── copy_cols separa q e gate
 ├─ k_proj [512×1024]  ──► k [T, 2, 256]
 └─ v_proj [512×1024]  ──► v scritti DIRETTAMENTE nella KV cache alle posizioni P..P+T−1

 q, k ─► rmsnorm per testa (q_norm, k_norm) ─► RoPE sui primi 64 canali (ath_rope_ref, rope.c:66)
         le k ruotate vanno nella KV cache

 ath_attn_fast (attn.c:456): softmax causale su TUTTE le posizioni 0..S−1 della cache,
                           scala 1/√256; 8 teste query condividono 2 teste KV (GQA, 4 a 1);
                           le coppie (query, testa) sono divise fra i thread, e ognuna è
                           calcolata da attend() (attn.c:64) come in ath_attn_ref
 o × sigmoid(gate) ─► ath_sigmoid_mul_ref (act.c:125)
 o_proj [1024×2048] ─► y
```

### 3.3 Gated DeltaNet: `gated_deltanet()` in forward.c:164

È l'"attention lineare" di Qwen3.5. Invece di ricordare tutti i token passati (come la KV cache), ogni testa tiene **una matrice di stato fissa S [128×128]** che aggiorna a ogni token. Per questo il costo per token non cresce con la lunghezza del contesto.

```
xn [T,1024]
 ├─ in_proj_qkv [6144×1024] ─► qkv ─► conv1d causale, kernel 4, + SiLU (ath_conv_ref, conv.c:139)
 │                                     (lo stato conv tiene gli ultimi 3 input)
 │                                     ─► split: q [T,16,128], k [T,16,128], v [T,16,128]
 ├─ in_proj_z [2048×1024] ─► z  (gate dell'uscita)
 ├─ in_proj_a [16×1024]   ─► a ┐
 └─ in_proj_b [16×1024]   ─► b ┴─► ath_gdn_gates_ref (gdn.c:32):
                                     g = −exp(A_log) · softplus(a + dt_bias)   decadimento
                                     β = sigmoid(b)                             forza di scrittura

 q, k ─► ath_l2norm_ref (norm.c:222), in fp32

 ath_gdn_fast (gdn.c:216), una testa per task; run_head() (gdn.c:95), per ogni token:
     S ← exp(g) · S                  dimentica un po'
     u = Sᵀ k                        cosa predice lo stato per questa chiave
     S ← S + k (β (v − u))ᵀ          corregge verso il valore vero (la "delta rule")
     o = Sᵀ (q / √128)               legge con la query

 ath_rmsnorm_gated_ref (norm.c:204): rmsnorm(o) · w · silu(z), per testa
 out_proj [1024×2048] ─► y
```

### 3.4 MLP: `mlp()` in forward.c:224

```
xn ─► gate_proj [3584×1024] ─► silu ─┐
xn ─► up_proj   [3584×1024] ─────────┴─► × (ath_swiglu_ref, act.c:110) ─► down_proj [1024×3584] ─► y
```

### 3.5 La testa finale

`ath_rmsnorm_ref` con `norm.weight`, poi `ath_matmul_fast` con la **tabella di embedding** (`q->head = q->embed`, weights.c:273, perché `tie_word_embeddings` è true). Ne esce un vettore di 248320 logits in fp32. Se il batch chiede i logits di un solo token, si calcola solo l'ultima riga (forward.c:302).

---

## 4. Lo stato di una sequenza (KV, conv, ricorrente)

Cosa serve per continuare una sequenza lo dichiara la famiglia: `declare_states` in family.c:12. Lo alloca `ath_state_init` (state.c:63) senza sapere che modello è.

| Tipo | Per quale layer | Forma | 0.8B, bf16 |
| --- | --- | --- | --- |
| KV | attention (6) | `[capacità, 2, 256]` di chiavi, poi lo stesso per i valori | 2 KiB per token per layer |
| conv | Gated DeltaNet (18) | `[3, 6144]`: gli ultimi 3 input della convoluzione | 36 KiB per layer |
| ricorrente | Gated DeltaNet (18) | `[16, 128, 128]`, sempre fp32 | 1 MiB per layer |

In totale: **18,6 MiB fissi + 12 KiB per token**. Una sequenza di 8192 token occupa circa 115 MiB.

**Perché la chat tiene una copia dello stato (`snap`).** Lo stato ricorrente non si può "riavvolgere": una volta aggiornato con un token, non si torna indietro. Il chat template riscrive le risposte passate (per esempio toglie il blocco `<think>` dai turni vecchi). Allora `turn()` salva una copia dello stato alla fine dell'ultimo messaggio, la parte "stabile". Al turno dopo, `prefill()` (chat.c:170) riparte da lì invece di ricalcolare tutta la conversazione. La copia la fa `ath_state_copy` (state.c:111).

---

## 5. Le operazioni (`src/ops/`)

Tutte le firme, con forme e dtype, sono in `src/ops/ops.h`. Le convenzioni:

- tensori contigui in memoria host;
- calcolo e accumulo in fp32, un solo arrotondamento alla fine;
- le funzioni `_ref` non allocano nulla;
- l'esponenziale è `ops_expf` (simd.c:109), non quella di libm (step C2, sotto);
- un matmul bf16 × bf16 somma nell'ordine del prodotto scalare bf16 della CPU (step C2, sotto); con un operando f32 somma in ordine di k.

| File | Funzioni | Cosa fa | Usata in |
| --- | --- | --- | --- |
| `embed.c` | `ath_embed_ref` | riga della tabella per ogni token | inizio del forward |
| `matmul.c` | `ath_matmul_ref`, `ath_matmul_fast` | `x · wᵀ` con il peso nel layout del checkpoint `[M, K]` | tutte le proiezioni |
| `norm.c` | `ath_rmsnorm_ref`, `ath_rmsnorm_gated_ref`, `ath_l2norm_ref` e le loro `_fast` | le tre normalizzazioni | layer, attention, GDN |
| `rope.c` | `ath_rope_ref`, `ath_rope_fast` | rotazione "rotate-half" sui primi `rope_dim` canali | attention |
| `attn.c` | `ath_attn_ref`, `ath_attn_fast` | softmax causale con GQA | attention |
| `conv.c` | `ath_conv_ref`, `ath_conv_fast` | convoluzione causale per canale con stato | GDN |
| `gdn.c` | `ath_gdn_gates_ref`, `ath_gdn_ref`, `ath_gdn_fast` | i gate e la ricorrenza della delta rule | GDN |
| `act.c` | `ath_swiglu_ref`, `ath_sigmoid_mul_ref`, `ath_add_ref` e le loro `_fast` | attivazioni e somma residua | MLP, attention, layer |
| `sample.c` | `ath_sample_ref` | greedy, temperature, top-k, top-p, min-p | generazione |
| `check.h` | `ld`, `st`, `ops_fail`... | controlli degli argomenti e accesso agli elementi (f32 o bf16) | tutti |
| `par.h`, `par.c` | `ops_par_rows` (par.c:26) | le righe di un'op divise in intervalli sul pool (step C2) | le `_fast` per righe |
| `simd.h`, `simd.c` | `ops_avx512`, `ops_expf`, `ops_expf16`, `ops_load16`, `ops_store16` | i controlli della CPU, l'esponenziale con i bit di glibc, caricamenti e scritture da 16 lane (step C2) | i percorsi AVX-512 |

**Il matmul veloce** (`ath_matmul_fast`, matmul.c:622) è stata la prima ottimizzazione CPU di questo branch (step 4). Calcola 8 uscite alla volta per thread e distribuisce i blocchi sui thread del pool (`ath_pool_run`, threads.c:146). Fa **le stesse somme nello stesso ordine** del riferimento, quindi dà **gli stessi bit** con qualunque numero di thread. È 3,5 volte più veloce su un thread e 12–16 volte su 8. Lo verifica il test `matmul_fast_same_bits`.

**Lo step C1** porta sul pool anche le due op che restavano su un thread solo:

- `ath_attn_fast` divide le coppie (query, testa) in task: una testa su un blocco di 16 query. I blocchi partono dall'ultimo, il più costoso con la maschera causale.
- `ath_gdn_fast` dà una testa di valore a ogni task. Dentro una testa la ricorrenza resta in ordine di token.
- Il pool non assegna più i task in modo fisso: un contatore condiviso li dà al primo thread libero. Per questo il matmul ora si divide in 4 task per thread, e un core occupato da un altro programma ne prende di meno.

Ogni `_ref` calcola una coppia, o una testa, con la stessa funzione della sua `_fast`, quindi i bit sono gli stessi per costruzione. Lo verificano `attn_fast_same_bits` e `gdn_fast_same_bits`. Su un prompt di 1298 token il prefill a 8 thread passa da circa 40 s a circa 22 s (misure in `docs/STATUS.md`, step C1).

**Lo step C2** porta il prefill alla velocità di llama.cpp: a 8192 token da 40,6 a 1480 token/s, contro i 1257 di llama.cpp nella stessa sessione (report in `docs/results/2026-12-17-c2-cpu-compare/`). Le idee, nell'ordine in cui sono arrivate:

- **Tutte le op sul pool.** Norme, RoPE, attivazioni e somme si dividono per righe, la convoluzione per canali: ogni intervallo esegue la funzione della `_ref` (`ops_par_rows`, par.c:26).
- **Una lane, una catena.** Un registro AVX-512 ha 16 lane. Nei percorsi vettoriali ogni lane è un'uscita diversa (16 uscite del matmul, 16 query dell'attention, 16 colonne dello stato del Gated DeltaNet), mai 16 termini della stessa somma. Così ogni lane fa le operazioni del riferimento nel suo ordine e i bit restano gli stessi. Il matmul lavora a tile di 16 righe di x × 16 uscite in 16 registri (`tile_16x16`, matmul.c:398): per ogni k un caricamento di 16 pesi e, per ogni riga, una moltiplicazione per un valore di x ripetuto su tutte le lane, poi la somma.
- **L'esponenziale vettoriale.** La `expf` di libm è scalare e costava quasi un terzo del tempo. `ops_expf` (simd.c:109) rifà l'algoritmo di glibc con le stesse costanti e le stesse FMA (lette dal disassemblato di libm), e `ops_expf16` (simd.h:97) lo fa su 16 lane: coincidono con libm su tutti i 2³² input.
- **Il prodotto scalare bf16.** `VDPBF16PS` fa 32 moltiplicazioni e somme per istruzione, il doppio del fp32, ma somma in un altro ordine: a coppie di k, prima il termine dispari, un arrotondamento per passo, i valori sotto 2⁻¹²⁶ azzerati. Il riferimento ora somma così quando x e w sono bf16 (`DP_STEP`, matmul.c:80; `dot_pairs`, matmul.c:146): è una modifica dei numeri decisa sotto l'invariante 6, e la KL rispetto al riferimento fp32 è scesa da 3,0·10⁻⁴ a 1,9·10⁻⁴. Il prefill usa `tile_pairs` (matmul.c:476), il decode `pairs_rows` (matmul.c:511).

Su una CPU senza AVX-512 tutto questo resta scalare, con gli stessi bit; `ATH_NO_AVX512=1` lo simula.

**Lo step C5** chiude l'ultimo quarto: la ricorrenza in un passaggio per token e i suoi gate sul pool, le matmul di uno stesso ingresso in una sola esecuzione del pool, un pool che attende attivo ma cede il core, e due fusioni (gate/up con SwiGLU; convoluzione con le norme L2). A fine giornata circa 3200 token/s a 512 token e 3050 a 4096, contro i 3060 e 2610 di vLLM.

**Lo step C4** riprende il prefill per avvicinarsi a vLLM: da 1934 a circa 2630 token/s a 512 token e da 1791 a circa 2270 a 4096, sempre con i bit dei riferimenti, e il decode sale a circa 38 token/s grazie ai pesi impacchettati una volta sola (report in `docs/results/2026-12-18-cpu-suite/`). Il dettaglio è nella sezione dello step C4 più sotto.

**Lo step C3** fa lo stesso per il decode, cioè un token alla volta: da 32,4 a 35,7 token/s dopo un prompt corto e da 17,1 a 32,0 dopo 8192 token, contro i 35,4 e 31,4 di llama.cpp sugli stessi 8 thread (report in `docs/results/2026-12-17-c3-cpu-decode/`).

- **L'attention del decode.** Con una query sola i registri non possono contenere 16 query: contengono 16 chiavi, e ogni lane accumula il punteggio di una chiave in ordine di i, come `attend()`. Il lavoro gira in tre passate sul pool (`run_keys`, attn.c:415): i punteggi per testa KV e gruppi di 256 chiavi, per tutte e 4 le teste di query del gruppo; la softmax per coppia (query, testa); la somma pesata dei valori per testa KV e 16 dimensioni. Così chiavi e valori di una testa KV si leggono una volta sola per il gruppo invece di quattro.
- **Le matmul con lo stesso input in un giro solo.** `ath_matmul_fast_n` (matmul.c:640) mette q, k e v, oppure qkv, z, a e b, oppure gate e up, in un unico giro del pool: meno partenze e arrivi del pool per token.
- **Cosa non ha funzionato** (misurato e scartato): far aspettare i thread del pool girando a vuoto invece di dormire, che rallenta il decode, e fissare i thread ai core, che non cambia nulla.

---

## 6. Il testo: tokenizer, chat template, parser

Il testo è diviso fra codice comune (`src/text/`) e codice della famiglia (`src/models/qwen35/text.c`), collegati dal contratto (`src/model/text.c`).

| Cosa | Dove | Come |
| --- | --- | --- |
| Caricare `tokenizer.json` | `ath_tokenizer_load`, bpe.c:387 | tiene i byte di ogni token, i token aggiunti, una tabella hash dei merge; rifiuta le opzioni che non implementa |
| UTF-8, classi di caratteri, NFC | `src/text/unicode.c` | tabelle generate da `tools/dev/gen_unicode.py` in `unicode_tables.h` |
| Pre-tokenizzazione (la regex di Qwen) | `ath_qwen35_pretokenize`, qwen35/text.c:177 | la regex scritta a mano in C, senza un motore di regex |
| BPE | `bpe_piece`, bpe.c:421 | unisce la coppia adiacente con il rango più basso finché ce n'è una |
| Chat template | `ath_qwen35_chat`, qwen35/text.c:363 | il `chat_template.jinja` riscritto in C, byte per byte: ruoli, tool, thinking |
| Parser dell'output | `ath_qwen35_parse`, qwen35/text.c:825 | macchina a stati incrementale (`step_prose`, `step_call`, `step_func`, `step_value`, `step_close`): testo, `<think>`, `<tool_call>` |
| JSON in stile Python | `ath_json_write`, src/core/json.c:711 | il template serializza i tool come `json.dumps` di Python, quindi athanor scrive il JSON con la stessa formattazione |

athanor **non esegue mai i tool**: li mostra al modello e riconosce le chiamate. In `athanor chat` la risposta del tool la scrivi tu con `/tool <testo>`.

---

## 7. Il fondo: `src/core/`

| File | Cosa implementa | Funzioni da guardare |
| --- | --- | --- |
| `base.h/.c` | `ath_status`, `ATH_CHECK` (propaga gli errori), log (`ATH_LOG=debug`), `ATH_ASSERT` | `ath_status_str`, `ath_log` |
| `arena.h/.c` | arene: memoria lineare a blocchi, liberata tutta insieme; `mark` e `reset` per la memoria temporanea | `ath_arena_alloc` :54, `ath_arena_mark` :110, `ath_arena_reset` :116 |
| `tensor.h/.c` | `ath_tensor` (dtype, forma, puntatore), viste (slice, reshape), conversione bf16 | `ath_tensor_init`, `ath_tensor_slice`, `ath_tensor_reshape` |
| `file.h/.c` | `mmap` in sola lettura, `pread`, join dei path | `ath_file_open` |
| `json.h/.c` | parser JSON in un'arena; writer in stile Python | `ath_json_parse`, `ath_json_get`, `ath_json_path` |
| `safetensors.h/.c` | lettura dei checkpoint (uno o più shard), viste senza copia, validazione | `ath_safetensors_open`, `ath_safetensors_find` |
| `threads.h/.c` | pool fisso di pthread, fork e join | `ath_pool_init`, `ath_pool_run` |
| `buf.h/.c` | buffer di byte che cresce in un'arena | `ath_buf_append`, `ath_buf_printf` |
| `rng.h/.c` | xoshiro256** con seed: stessa sequenza su ogni macchina | `ath_rng_init`, `ath_rng_uniform` |

**Come si usa l'arena nel forward pass.** Ogni tensore di lavoro si crea con `tmp()` (forward.c:59), che alloca nell'arena di scratch. Prima di ogni layer si prende un `mark`, dopo il layer si fa `reset` (forward.c:290-292). Così la memoria temporanea non supera mai quella di un layer e i blocchi vengono riusati, senza `malloc`.

---

## 8. Percorso di studio, uno step alla volta

Per ogni step: cosa aggiunge, i file da leggere nell'ordine consigliato, gli esperimenti da lanciare. Per vedere esattamente cosa ha aggiunto uno step:

```
git log --oneline step2-contract..step3-ops-golden        # i commit dello step 3
git diff --stat step2-contract step3-ops-golden           # i file toccati
```

I branch `step1-core-inspect` … `step5-tokenizer-chat` finiscono dove è finito ciascuno step.

### Step 1: il core e `athanor inspect`

Obiettivo: leggere un checkpoint senza copiarlo.

1. `src/core/base.h`: errori e log. Si usano ovunque.
2. `src/core/arena.h`, `arena.c`: la gestione della memoria.
3. `src/core/tensor.h`: come è descritto un tensore.
4. `src/core/file.c`, poi `src/core/safetensors.c`: header JSON, offset, validazione, `mmap`.
5. `tools/athanor.c` (il `main`), poi `tools/inspect.c` (`ath_cmd_inspect`, :644).

```
./build/athanor inspect models/Qwen3.5-0.8B | less
./build/athanor inspect models/Qwen3.5-0.8B --filter layers.3.
./build/test_core
```

### Step 2: il contratto del modello

Obiettivo: dare a ogni tensore un significato (ruolo, layer, flag) senza che il resto del programma conosca Qwen.

1. `src/model/model.h`: leggi `ath_role`, `ath_param`, `ath_family`. È il cuore dell'architettura.
2. `src/model/registry.c`: `ath_model_open` e `check_coverage`.
3. `src/models/qwen35/config.c`: da `config.json` alle dimensioni.
4. `src/models/qwen35/weights.c`: `bind_attention`, `bind_gated_deltanet`, `bind_mlp`, i gruppi ignorati (visione, MTP).
5. `src/models/qwen35/family.c`: come la famiglia si registra.

```
./build/athanor inspect models/Qwen3.5-0.8B --roles | less
./build/test_model
```

### Step 3: le operazioni e i test golden

Obiettivo: ogni operazione corretta, verificata contro l'implementazione di riferimento (transformers) sui pesi veri.

1. `src/ops/ops.h`: le firme e le convenzioni.
2. In ordine di difficoltà: `embed.c`, `act.c`, `norm.c`, `matmul.c` (solo `ath_matmul_ref`), `rope.c`, `attn.c`, `conv.c`, `gdn.c`.
3. `tests/test_ops.c`: i casi calcolati a mano.
4. `tests/golden/dump.py`: come si registrano i tensori del riferimento.
5. `tests/test_golden.c`: il confronto "native" (bf16) ed "exact" (fp32), e le tolleranze (`tests/README.md`).

```
./build/test_ops
ATH_GOLDEN_WORST=1 ./build/test_golden      # mostra il record peggiore di ogni op
```

### Step 4: il forward pass completo su CPU

Obiettivo: il modello intero, con lo stato per sequenza, uguale al riferimento.

1. `src/model/model.h`, sezione stato: `ath_state_spec`, `ath_state`, `ath_batch`.
2. `src/models/qwen35/family.c`: `declare_states`.
3. `src/model/state.c`: `ath_state_init`, `ath_model_forward`.
4. `src/models/qwen35/forward.c`: tutto, con le sezioni 3.1–3.5 di questa guida accanto.
5. `src/core/threads.c` e `ath_matmul_fast` in `src/ops/matmul.c`.
6. `tests/test_forward.c`: prompt intero, a pezzi o token per token danno gli stessi bit; KL contro il riferimento.

```
./build/test_forward
```

### Step 5: tokenizer, sampling, chat

Obiettivo: parlare con il modello.

1. `src/text/unicode.c`, poi `src/text/bpe.c` (`ath_tokenizer_load`, `ath_tokenizer_encode`).
2. `src/models/qwen35/text.c`: `ath_qwen35_pretokenize`, `ath_qwen35_chat`, `ath_qwen35_parse`.
3. `src/model/text.c`: il passaggio dal contratto alla famiglia.
4. `src/core/rng.c`, `src/ops/sample.c`.
5. `tools/chat.c`: tutto, con la sezione 2 di questa guida accanto.

```
./build/test_text
./build/athanor chat models/Qwen3.5-0.8B --stats
./build/athanor chat models/Qwen3.5-0.8B -p "Quanto fa 17 * 23?" --think --stats
```

### Step C1: il prefill su tutti i core

Obiettivo: un prompt lungo usa tutti i core, con gli stessi bit di prima.

1. `src/core/threads.c`: `run_tasks` e il contatore `next` (il commento in testa spiega l'ordinamento).
2. `src/ops/attn.c`: `attend`, `ath_attn_ref`, poi il commento e il codice di `ath_attn_fast`.
3. `src/ops/gdn.c`: `run_head`, `ath_gdn_ref`, `ath_gdn_fast`.
4. `src/ops/matmul.c`: `TASKS_PER_THREAD`.
5. `tests/test_ops.c`: `attn_fast_same_bits`, `gdn_fast_same_bits`.

```
./build/test_ops
# il tempo del prefill al variare dei thread: la parte che non scende è quella seriale
for t in 1 2 4 8; do ./build/athanor chat models/Qwen3.5-0.8B -p "$(cat prompt_lungo.txt)" \
    --temp 0 --max-tokens 1 --threads $t --stats; done
```

### Step C2: il prefill alla velocità di llama.cpp

Obiettivo: misurare athanor contro llama.cpp, ollama e vLLM, poi portare il prefill alla velocità di llama.cpp senza cambiare i bit (tranne una decisione esplicita sull'ordine del matmul bf16).

1. `tools/bench.c`: `run_pp` e `run_tg`, i test `ppN` e `tgN@dD`.
2. `src/ops/par.c` e una `_fast` per righe, per esempio `ath_swiglu_fast` in `act.c`.
3. `src/ops/matmul.c`: il commento sopra `ath_matmul_fast`, poi `tile_16x16`, `transpose16` e `run_vector` (matmul.c:592).
4. `src/ops/simd.h` e `simd.c`: il commento in testa, `ops_expf`, `ops_expf16`.
5. `src/ops/matmul.c`: `DP_STEP`, `dot_pairs`, `tile_pairs`, `pairs_rows`.
6. `src/ops/attn.c`: `score_tile` (attn.c:183) e `attend_tiles` (attn.c:225); `src/ops/gdn.c`: `run_cols` (gdn.c:167).
7. `tests/test_ops.c`: `rows_fast_same_bits`, `expf_same_bits` e le varianti con e senza scratch negli altri `*_fast_same_bits`.
8. `docs/results/2026-12-17-c2-cpu-compare/README.md`: il confronto.

```
./build/test_ops
./build/athanor bench models/Qwen3.5-0.8B -p 512,8192 -n 128 -d 0
# gli stessi test senza AVX-512: stessi bit, molto più lenti
ATH_NO_AVX512=1 ./build/test_ops
ATH_NO_AVX512=1 ./build/athanor bench models/Qwen3.5-0.8B -p 512 -n 0 -r 1
```

### Step C3: il decode alla velocità di llama.cpp

Obiettivo: lo stesso dello step C2, per il decode.

1. `src/ops/attn.c`: il commento sopra `keys_scores_task`, poi le tre funzioni e `run_keys`.
2. `src/ops/matmul.c`: `pairs_rows`, `pairs_rows_multi_task`, `ath_matmul_fast_n`; dove la chiama `src/models/qwen35/forward.c`.
3. `tests/test_ops.c`: le forme da decode in `attn_fast_same_bits` e `matmul_fast_n_same_bits`.
4. `docs/results/2026-12-17-c3-cpu-decode/README.md`: il confronto e i tentativi scartati.

```
./build/athanor bench models/Qwen3.5-0.8B -p 0 -n 128 -d 0,2048,8192
# il decode non cambia con 6, 7 o 8 thread: lo limita la memoria, non i core
for t in 6 7 8; do ./build/athanor bench models/Qwen3.5-0.8B -p 0 -n 128 -d 0 --threads $t -r 3; done
```

### Step C4: il prefill sopra vLLM

Obiettivo: il prefill più veloce di vLLM, il più rapido dei tre motori su questa macchina, con gli stessi bit dei riferimenti. Ogni intervento nasce da un profilo per operazione (`athanor bench --profile`) e si misura con un A/B contro il commit precedente.

1. `tools/dev/cpu_suite.sh`: la suite che confronta athanor, llama.cpp e vLLM, un minuto ciascuno.
2. `src/model/model.h`: `ath_profile` e `ath_hooks.profile`; in `src/models/qwen35/forward.c` la macro `OP()`.
3. `src/ops/gdn.c`: `run_cols` con 4 blocchi di colonne e la copia privata dello stato. Il commento spiega perché 4 blocchi sul posto andavano più piano di 1.
4. `src/ops/matmul.c`: `ath_mm_weight`, `ath_matmul_pack`, `pairs_rows_packed`; in `src/models/qwen35/family.c` la `prepare` che impacchetta i pesi una volta sola.
5. `src/ops/conv.c` (`conv_rows16`, per token), `src/ops/attn.c` (`pv_block4`, 4 query alla volta), `src/ops/norm.c` (`inv_rms16`, 16 righe alla volta).
6. `src/models/qwen35/forward.c`: q, k e v del Gated DeltaNet calcolati separati, senza copie.
7. `docs/results/2026-12-18-cpu-suite/README.md`: i numeri, il profilo prima e dopo, cosa non ha funzionato.

```
./build/athanor bench models/Qwen3.5-0.8B -p 512,4096 -n 0 --profile   # dove va il tempo, per tipo di op
tools/dev/cpu_suite.sh /tmp/suite                                       # il confronto con llama.cpp e vLLM
```

### Step C5: l'ultimo quarto del prefill

1. `src/ops/gdn.c`: `run_cols` (un passaggio per token: l'aggiornamento del token t e la previsione del token t+1 insieme) e `ath_gdn_gates_fast`.
2. `src/ops/matmul.c`: `run_blocks_n`, `run_tiles_n` (le matmul di un ingresso in un'esecuzione), `ath_matmul_swiglu_fast`.
3. `src/core/threads.c`: lo spin con `sched_yield` ogni 64 pause, e perché.
4. `src/ops/conv.c`: `ath_conv_l2norm_fast`.
5. `docs/results/2026-12-18-cpu-suite/README.md`: la tabella A/B dello step e cosa è stato scartato.

```
make gemm-bench && ./build/gemm_bench -n 512 --cold   # la matmul da sola, pesi freddi
```

### Step C6: la decodifica speculativa con la testa MTP

Obiettivo: superare il limite della decodifica a un token per lettura dei pesi. Un passo legge 1505 MB (26 ms a circa 58 GB/s); una passata di 2 token legge gli stessi pesi una volta sola. Qwen3.5-0.8B ha una piccola testa MTP (multi-token prediction, 41 MB): dall'uscita del modello in posizione p e dal token successivo indovina il token dopo ancora. La passata seguente verifica l'ipotesi insieme al token già scelto: se il modello sceglie proprio quel token, la passata ne produce due. I token restano quelli della decodifica normale, bit per bit.

1. `src/model/model.h`: `ath_batch.hidden` (l'uscita di ogni token dopo la norma finale), `ath_draft`, `ath_model_draft`, `ATH_P_DRAFT`, `ATH_STATE_HIDDEN`.
2. `src/models/qwen35/weights.c` (`bind_draft`) e `forward.c` (`ath_qwen35_draft`): fc di [norma(embedding); norma(h)], uno strato di attenzione con MLP, norma e la testa del modello principale.
3. `src/infer/spec.c`: il cuore. `ath_spec_step` fa una passata, sceglie il token dalla prima riga come farebbe la decodifica normale e, se coincide con l'ipotesi, prende il successivo dalla seconda riga. Se l'ipotesi è sbagliata, ripristina lo stato ricorrente e della convoluzione da una copia (la cache KV non serve ripristinarla: le righe oltre `n_past` non vengono lette).
4. Il numero casuale del secondo token si estrae solo quando la decodifica normale lo estrarrebbe (`next` in `ath_spec_step`): dopo una fine del testo non si estrae, e il turno successivo di una conversazione resta identico.
5. La testa MTP legge per ogni ipotesi tutta la proiezione d'uscita (509 MB su 550): 8,9 ms su 36 per passata. `ath_spec_head` la limita ai primi 32768 id (le fusioni BPE più frequenti) più gli id già comparsi nella conversazione. Così un'ipotesi legge 108 MB, cioè 1,7 ms. `ath_matmul_rows_fast` calcola gli id extra con gli stessi bit della matmul.
6. `docs/results/2026-12-18-cpu-mtp/README.md`: i numeri contro llama.cpp con il suo `--spec-type draft-mtp`.

```
./build/athanor chat models/Qwen3.5-0.8B -p "Scrivi una funzione Python che ..." --temp 0 --mtp --stats
./build/athanor bench models/Qwen3.5-0.8B -p 0 -n 128 -d 0 --mtp        # passate, ipotesi tenute, ms per passata
./build/test_spec                                                           # gli stessi token con e senza MTP
```

### Step C7: più token per passata

Due idee, entrambe con gli stessi token della decodifica normale.

1. **Niente riesecuzioni.** `ath_gdn_steps_fast` in `src/ops/gdn.c` scrive lo stato ricorrente anche dopo ogni token della passata: il registro con la riga S + k δ è già lì, basta una store in più. La famiglia fa lo stesso per la convoluzione, copiando gli ultimi ingressi (`forward.c`, `gated_deltanet`). Se un'ipotesi è sbagliata, la spec ricopia lo stato dopo l'ultimo token tenuto: non serve più rifare una passata solo con i token già scelti.
2. **Catene di ipotesi.** La testa MTP, rilanciata sulla propria uscita dopo la sua norma finale (`ath_draft.hidden_out`, come fa vLLM), indovina un token più avanti, poi un altro ancora, fino a 6. Il modello principale le verifica tutte in una passata, e la passata produce 1 + le ipotesi giuste fino alla prima sbagliata. La catena si ferma quando la testa dà alla catena intera meno di 0,3 di probabilità (il prodotto delle sue probabilità): sulla prosa resta corta, sul codice arriva a 4–6.
3. `src/infer/spec.c`, `chain()` e `ath_spec_step`: il caso con un solo token in attesa, che ora è l'unico.
4. `docs/results/2026-12-18-cpu-mtp-chain/README.md`: 73 tok/s in media sui prompt di chat (86 sul codice, 98 sul JSON), contro i 42 di llama.cpp con il suo MTP, e la tabella delle lunghezze e soglie provate.

```
./build/athanor chat models/Qwen3.5-0.8B -p "..." --temp 0 --mtp --stats                  # catene (predefinito)
./build/athanor chat models/Qwen3.5-0.8B -p "..." --temp 0 --mtp --mtp-guesses 1 --stats  # un'ipotesi per passata
./build/test_ops gdn_steps                                                                 # gli stati intermedi, bit per bit
```

### Step C9 e C10: Qwen4-35B-A3B, un MoE da 35B con la sua testa MTP

Obiettivo: il modello grande, Qwen4-35B-A3B, dal checkpoint FP8 ufficiale (60 GB). Su 59 GB di RAM ci sta perché gli esperti e la tabella degli n-gram restano dove sono, nella mappatura del file.

1. `docs/contract/qwen4-35b-a3b.md`: il riferimento (transformers a un commit preciso) e la matematica di ogni blocco nuovo: il residuo a quattro rami, l'attenzione sparsa con l'indicizzatore, gli embedding degli n-gram, la testa MTP, l'encoding della chat.
2. `src/models/qwen4/`: la famiglia. `weights.c` lega ogni tensore (gli esperti FP8 seguiti dalle loro scale); `forward.c` è il forward pass; `text.c` è il testo (lo stesso tokenizer di Qwen3.5, con `ignore_merges` e senza NFC).
3. `src/ops/hc.c` e `src/ops/moe.c`: le op nuove, ognuna con il suo riferimento. Il kernel FP8 del decode converte i pesi nei registri, senza copia dequantizzata.
4. `tests/golden/dump_qwen4.py`: il riferimento strato per strato (in bf16 il modello non sta in memoria); athanor è dove è il riferimento in bf16 (KL media 0,060 contro 0,060).
5. `docs/results/2026-12-19-cpu-qwen4/README.md`: 9,1 token/s in decode (la stima era 11), 309 token/s di prefill su 512 token, 14,6 token/s in chat con `--mtp` (23,5 sul JSON).

```
./build/athanor chat models/Qwen4-35B-A3B-FP8 -p "..." --temp 0 --stats          # normale
./build/athanor chat models/Qwen4-35B-A3B-FP8 -p "..." --temp 0 --mtp --stats    # speculativa
./build/test_qwen4                                                              # binding, pezzi, golden
```

### Step C11: Q8_0, e Qwen4 a 15 token/s

Obiettivo: il decode di Qwen4 legge meno byte per token. In C9 leggeva 5,6 GB per token: i pesi densi in bf16, la testa e gli esperti FP8, questi ultimi a 40 GB/s invece dei 62 della RAM.

1. `src/core/tensor.h`: i due formati Q8_0. `ATH_DTYPE_Q8_0` è quello dei file GGUF: blocchi di 32 valori int8 con una scala f16. `ATH_DTYPE_Q8_0_P16` ha gli stessi byte, riordinati a pannelli di 16 righe: con un solo load si prendono le coppie di 16 righe, l'operando di una VDPBF16PS.
2. `src/ops/matmul_q8.c`: il prodotto scalare contro un peso Q8_0. Per ogni blocco si sommano i 32 termini in bf16 (gli int8 sono esatti in bf16), poi la somma entra nell'accumulatore con `fma(scala, somma, acc)`. La quantizzazione è quella di GGML, valore per valore.
3. `src/model/quantize.c`: `ath_model_quantize`, chiamata da `--weights q8_0`. Sceglie i pesi densi per ruolo e flag, senza nominare la famiglia; i pesi marcati sensibili restano in bf16.
4. `src/ops/moe.c`: gli esperti FP8. Per ogni blocco di scala si costruisce una tabella dei 128 valori bf16 possibili; i pesi si leggono con due permute invece di una moltiplicazione ciascuno, con gli stessi bit. Gli esperti stanno a pannelli come il Q8_0.
5. `src/models/qwen4/family.c`: i pannelli degli esperti (33 GB) stanno in un file accanto al checkpoint, scritto la prima volta e poi mappato. La prima versione li copiava in RAM e la macchina è finita senza memoria. Le pagine di un file mappato invece il kernel le può buttare e rileggere.
6. `src/models/qwen4/forward.c`: le tabelle n-gram (20 GB) restano su disco. Le 16 righe di un token si chiedono tutte insieme (`MADV_WILLNEED`) prima di leggerle: a freddo si passa da 5 a 0,4 ms per token.
7. `docs/results/2026-12-19-cpu-q8/README.md`: decode da 9,1 a 15,4 token/s, chat da 8,6 a 14,7 (22,1 con `--mtp`). La KL è nella stessa fascia del riferimento in bf16.

```
./build/athanor chat models/Qwen4-35B-A3B-FP8 -p "..." --temp 0 --weights q8_0 --stats         # Q8_0
./build/athanor bench models/Qwen4-35B-A3B-FP8 -p 0 -n 128 -d 0 --weights q8_0 --profile       # decode
./build/test_ops q8_0                                                                         # stessi bit
```

---

## 9. Esperimenti utili

| Per vedere | Comando |
| --- | --- |
| velocità di prompt e risposta | aggiungi `--stats` |
| risposta deterministica | `--temp 0` (greedy) oppure `--seed 42` |
| l'effetto dei thread (stessi token, tempi diversi) | `--threads 1 --temp 0 --stats` contro `--temp 0 --stats` |
| il forward esatto in fp32 (più lento) | `--f32` |
| prefill e decode misurati come fa llama-bench | `./build/athanor bench models/Qwen3.5-0.8B -p 512,2048 -n 128 -d 0,2048` |
| dove va il tempo, per tipo di op | lo stesso comando con `--profile` |
| quanto contano i percorsi AVX-512 | lo stesso comando con `ATH_NO_AVX512=1` davanti |
| il ragionamento del modello | `--think` (appare in grigio) |
| cosa succede dentro | `ATH_LOG=debug ./build/athanor chat ...` |
| i tool | `--tools tools.json`, poi rispondi con `/tool <risultato>` |

Un file `tools.json` minimo (formato OpenAI):

```json
[{"type": "function", "function": {"name": "get_weather", "description": "Meteo di una città",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
```

---

## 10. I test: cosa controlla ciascuno

| File | Controlla | Test |
| --- | --- | --- |
| `tests/test_core.c` | arene, file, JSON, tensori, safetensors, pool di thread | 24 |
| `tests/test_model.c` | config, binding dei tensori (anche su checkpoint finti, `tests/tiny.h`), errori, il modello vero | 11 |
| `tests/test_ops.c` | ogni op su valori calcolati a mano; ogni `_fast` uguale a `_ref` bit per bit, con e senza pool e scratch; `ops_expf`; i pesi impacchettati | 23 |
| `tests/test_golden.c` | ogni op di ogni layer contro i tensori del riferimento (906 record) | 1 |
| `tests/test_forward.c` | stato, forward a pezzi uguale al forward intero, hook, modello preparato uguale a quello non preparato, KL del modello intero | 8 |
| `tests/test_text.c` | UTF-8, NFC, tokenizer su 28 milioni di token, chat template byte per byte, parser, sampling | 12 |

I dati golden (`tests/golden/data/`, ignorati da git) li genera `make golden` con l'ambiente Python di `tests/golden/README.md`. Python serve solo per questo, mai a runtime.

---

## 11. Dove approfondire

| Documento | Per |
| --- | --- |
| `docs/contract/qwen35-0.8b.md` | la matematica esatta di ogni op, i tensori, il tokenizer e il chat template di Qwen3.5 |
| `docs/ARCHITECTURE.md` | i livelli e il contratto, con le motivazioni |
| `docs/status_extended.md` | per ogni task degli step 1–5 e C1–C11: i file creati o modificati e cosa contengono |
| `docs/STATUS.md` | i task e i criteri di accettazione di ogni step |
| il `README.md` di ogni cartella | la tabella dei file del modulo |

`ARCHITECTURE.md` e `PLAN.md` descrivono anche gli step successivi (GPU, server, quantizzazione), che in questo branch non ci sono.
