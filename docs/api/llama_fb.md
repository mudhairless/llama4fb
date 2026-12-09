# FreeBASIC documentation

**Project:** llama_fb  
**Generated:** 12-09-2026 15:22:39 by fbdoc 1.1.0  
**Parts:** 14 | **Members:** 175

## Contents

- [Namespace llama_fb](#namespace-llama_fb)
- [Enumeration SeedPolicy](#enum-seedpolicy)
- [Enumeration ChatStatus](#enum-chatstatus)
- [Enumeration FinishReason](#enum-finishreason)
- [Enumeration EmbedProfileKind](#enum-embedprofilekind)
- [Type SamplerSettings](#type-samplersettings)
- [Type LlamaModel](#type-llamamodel)
- [Type LlamaContextObj](#type-llamacontextobj)
- [Type LlamaChat](#type-llamachat)
- [Type Embedding](#type-embedding)
- [Type LlamaEmbedder](#type-llamaembedder)
- [Type LlamaToolDef](#type-llamatooldef)
- [Type LlamaToolCall](#type-llamatoolcall)
- [Type LlamaTools](#type-llamatools)

---

## Namespace llama_fb

`inc/llama_fb.bi:43`

Public API for the llama_fb wrapper.

  
Lifetime: the owning types (LlamaModel, LlamaContext, LlamaChat, LlamaEmbedder, LlamaTools) release their llama.cpp resources from their destructors. An owning instance kept in a module-level (shared/global) variable must not still hold resources at program end, because a global's destructor runs during runtime shutdown after the backend may already be torn down; freeing a model then can crash (observed with the CUDA backend in animal_tank). The recommended pattern for a global is a pointer: new during initialization, delete during the program's own cleanup, and delete contexts before the model they were created from.  


### cosine

```freebasic
function cosine()
```

Computes the cosine similarity of two L2-normalized vectors.

  
For normalized vectors this is the dot product. The result is meaningful only when both vectors were produced by the same embedding model/profile convention.  
@param a First normalized vector.  
@param b Second normalized vector.  
@param n Number of elements in each vector.

<sub>inc/llama_fb.bi:963</sub>

### cosine

```freebasic
function cosine()
```

Computes the cosine similarity of two embeddings.

  
Both embeddings must be L2-normalized and produced by the same model/profile convention. On success writes the similarity to outSim and returns true. Returns false when either embedding is empty or the counts differ.  
@param a First embedding.  
@param b Second embedding.  
@param outSim Receives the cosine similarity on success.

<sub>inc/llama_fb.bi:974</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `LlamaContext` | `LlamaContextObj` | typealias | ---- forward declarations ---- Forward declaration that binds the public LlamaContext name to LlamaContextObj. |
| `TokenCallback` | `function` | typealias | ---- token streaming callback ---- Receives one generated text piece during streaming generation. |
| `LlamaToolHandler` | `function` | typealias | Handler function signature for a registered tool. |

---

## Enumeration SeedPolicy

`inc/llama_fb.bi:48` &middot; package `llama_fb`

Controls how the sampler seed is chosen when a sampler chain is built.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `SEED_VARYING` | `` | enum | Use LLAMA_DEFAULT_SEED so the sampler draws fresh tokens on each run. |
| `SEED_FIXED` | `` | enum | Use the explicit seed value stored in SamplerSettings.seed. |

---

## Enumeration ChatStatus

`inc/llama_fb.bi:58` &middot; package `llama_fb`

Outcome of a continuing chat turn.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `CHAT_OK` | `` | enum | The last turn completed and the reply is ready. |
| `CHAT_FULL` | `` | enum | The context budget is exhausted; the turn was refused cleanly and no context overflow occurred. |
| `CHAT_FAILED` | `` | enum | The turn failed because of an initialization, tokenization, decode, or generation error. |

---

## Enumeration FinishReason

`inc/llama_fb.bi:70` &middot; package `llama_fb`

Reason the most recent LlamaContext ask() or askStream() call ended.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `FINISH_NONE` | `` | enum | No successful generation yet, or the last call failed. |
| `FINISH_EOS` | `` | enum | The model emitted its end-of-generation token. |
| `FINISH_MAX_TOKENS` | `` | enum | The token cap ended generation. |
| `FINISH_STOPPED` | `` | enum | The streaming callback returned false to stop generation. |
| `FINISH_STOP_SEQUENCE` | `` | enum | A configured stop sequence was found in the accumulated output. |

---

## Enumeration EmbedProfileKind

`inc/llama_fb.bi:84` &middot; package `llama_fb`

Selects the embedding model profile and its prompt/pooling conventions.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `EMBED_QWEN3` | `` | enum | Qwen3 embedding profile (default). |
| `EMBED_NOMIC` | `` | enum | Nomic embedding profile. |

---

## Type SamplerSettings

`inc/llama_fb.bi:114` &middot; package `llama_fb`

Sampling and grammar parameters used to build a llama.cpp sampler chain.

  
The wrapper supplies the model vocabulary size when constructing penalties, so callers never pass n_vocab. Obtain a ready-to-use record from SamplerSettings.general(), SamplerSettings.agentic(), or SamplerSettings.custom() and then adjust fields as needed.  
  
Factory values (from source): - general() (Raon card, general row): temp 0.1, topK 40, topP 0.9, topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 1.5, seedMode SEED_VARYING. - agentic() (Raon card, tool-use row): temp 1.0, topK 40, topP 0.9, topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING. - custom() is the neutral baseline the other two build on: temp 0.7, topK 40, topP 0.9, topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.  


### loadGrammarFile

```freebasic
function loadGrammarFile(byref path as const string, byref rootName as const string = "") returns(boolean)
```

Loads GBNF grammar text from a file into this settings record.

  
On success reads the whole file into grammarStr and sets grammarRoot to rootName (an empty rootName keeps the default-root behavior, meaning "root"). On any failure (missing, unreadable, or empty file) returns false and leaves grammarStr and grammarRoot exactly as they were, so a failed load never clobbers a working configuration.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `path` | `const string` | byref |  | Path to a .gbnf grammar file. |
| `rootName` | `const string` | byref | "" | Grammar root rule name; empty means "root". |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:164</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `topK` | `long` | variable | Maximum number of top tokens considered (top-k). |
| `topP` | `single` | variable | Cumulative probability cutoff for nucleus sampling (top-p). |
| `topPMinKeep` | `long` | variable | Minimum tokens to keep during top-p sampling. |
| `temp` | `single` | variable | Sampling temperature. |
| `penaltyLastN` | `long` | variable | Number of recent tokens considered by the repetition penalty. |
| `penaltyRepeat` | `single` | variable | Multiplicative repetition penalty. |
| `penaltyFreq` | `single` | variable | Frequency penalty applied to repeated tokens. |
| `penaltyPresent` | `single` | variable | Presence penalty applied to tokens that already appeared. |
| `seedMode` | `SeedPolicy` | variable | Seed selection policy. |
| `seed` | `ulong` | variable | Seed value used only when seedMode is SEED_FIXED. |
| `grammarStr` | `string` | variable | GBNF grammar text, empty to disable grammar constraints. |
| `grammarRoot` | `string` | variable | Grammar root rule name, empty meaning "root". |
| `stopOn` | `string` | variable | Stop sequence. |
| `static` | `SamplerSettings` | variable | Returns the Raon card general-purpose preset. |
| `static` | `SamplerSettings` | variable | Returns the Raon card tool-use (agentic) preset. |
| `static` | `SamplerSettings` | variable | Returns a neutral baseline preset for custom tuning. |

---

## Type LlamaModel

`inc/llama_fb.bi:203` &middot; package `llama_fb`

Loads and owns a GGUF model and its vocabulary.

  
A model can be shared by contexts and embedders created from it. Load a model before creating contexts. On failure, load and loadDefault return false and record the reason in lastError(). For module-level (shared/global) lifetime, see the Lifetime note in the header overview.  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned model handle, if any.

<sub>inc/llama_fb.bi:209</sub>

### load

```freebasic
function load(byref path as const string, byval nGpuLayers as long = - 1) returns(boolean)
```

Loads a GGUF model from a file path.

  
Any previously loaded model owned by this object is freed first. On success the model and vocabulary handles become available through handle() and vocab(). On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `path` | `const string` | byref |  | Path to the GGUF model file. |
| `nGpuLayers` | `long` | byval | - 1 | Number of layers to offload to the GPU, or -1 to offload all layers. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:219</sub>

### loadDefault

```freebasic
function loadDefault(byref modelPath as const string = "models/raon-1-nano-Q4_K_M.gguf", byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Raon model.

The model will be downloaded if not present at the specified path.  
  
The download uses curl and requires network access. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `modelPath` | `const string` | byref | "models/raon-1-nano-Q4_K_M.gguf" | Path to the GGUF model file. |
| `nGpuLayers` | `long` | byval | - 1 | Number of layers to offload to the GPU, or -1 to offload all layers. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:228</sub>

### createContext

```freebasic
function createContext(byval nCtx as long = 2048, byval nBatch as long = 512) returns(LlamaContext ptr)
```

Creates a new one-shot context backed by this model.

  
The returned context is heap-allocated and initialized; the caller must delete it when finished. On failure returns null and sets lastError() on this model to the context error.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `nCtx` | `long` | byval | 2048 | Context size in tokens. |
| `nBatch` | `long` | byval | 512 | Batch size used for prompt decoding. |

**Returns** `LlamaContext ptr` &mdash; A new LlamaContext pointer, or null on failure.

<sub>inc/llama_fb.bi:238</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this model.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:242</sub>

### handle

```freebasic
function handle() returns(llama_model ptr)
```

Returns the underlying llama_model handle.

  
The handle is borrowed and non-owning. It remains valid only while this LlamaModel owns the loaded model, and the caller must not free it.  


**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if no model is loaded.

<sub>inc/llama_fb.bi:251</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary associated with the loaded model.

  
The handle is borrowed and non-owning. It remains valid only while this LlamaModel owns the loaded model, and the caller must not free it.  


**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if no model is loaded.

<sub>inc/llama_fb.bi:258</sub>

### embeddingSize

```freebasic
function embeddingSize() returns(long)
```

Returns the embedding dimension of the loaded model.

**Returns** `long` &mdash; The embedding size, or 0 if no model is loaded.

<sub>inc/llama_fb.bi:262</sub>

### tokenCount

```freebasic
function tokenCount(byref text as const string, byval addSpecial as boolean = true) returns(long)
```

Returns the number of tokens a text produces with this model's vocabulary.

  
Uses the same tokenization flags as ask()/askStream() (special tokens added and parsed). No token array is exposed. On failure, including an unloaded model, returns -1 and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Text to tokenize. |
| `addSpecial` | `boolean` | byval | true | When true, add special tokens during tokenization. |

**Returns** `long` &mdash; The token count, or -1 on failure.

<sub>inc/llama_fb.bi:272</sub>

### constructor

```freebasic
function constructor(byref  as const LlamaModel)
```

Non-copyable: owns a llama_model handle.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaModel` | byref |  |  |

<sub>inc/llama_fb.bi:283</sub>

### let

```freebasic
function let(byref  as const LlamaModel)
```

Non-copyable assignment operator.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaModel` | byref |  |  |

<sub>inc/llama_fb.bi:285</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `_vocab` | `const llama_vocab ptr` | variable | Vocabulary pointer for the loaded model. |
| `_err` | `string` | variable | Last error message. |

---

## Type LlamaContextObj

`inc/llama_fb.bi:307` &middot; package `llama_fb`

Runs one-shot prompt/response generation against a loaded model.

  
Each ask() or askStream() call clears the KV/memory before decoding the prompt, so calls are independent. Thinking mode is off by default and that is deliberate: the wrapper pre-fills an empty think block so the model answers directly.  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned llama_context, if any.

<sub>inc/llama_fb.bi:313</sub>

### init

```freebasic
function init(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) returns(boolean)
```

Initializes this context from a loaded model.

  
Any previously owned context is freed first. On failure returns false, sets lastError(), and leaves handle(), model(), and vocab() null. Also resets tokensUsed() and finishReason().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `model` | `LlamaModel` | byref |  | A loaded model to create the context from. |
| `nCtx` | `long` | byval | 2048 | Context size in tokens. |
| `nBatch` | `long` | byval | 512 | Batch size used for prompt decoding. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:324</sub>

### ask

```freebasic
function ask(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) returns(boolean)
```

Generates a one-shot assistant reply for a system and user prompt.

  
Clears KV/memory before each call. The prompt is formatted with ChatML markers and an empty think block. The prompt token count plus maxTokens must fit the context size; if not, the call fails, sets lastError() with the prompt token count, maxTokens, and context size, and leaves outText empty. On success returns true and writes the reply to outText. On failure returns false, sets lastError(), and writes any partial text produced before the failure to outText. The finish reason for the call can be read with finishReason().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `systemPrompt` | `const string` | byref |  | System instruction for the turn. |
| `userPrompt` | `const string` | byref |  | User message for the turn. |
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |
| `outText` | `string` | byref |  | Receives the assistant reply text (partial on failure). |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:343</sub>

### askStream

```freebasic
function askStream(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) returns(boolean)
```

Generates a one-shot assistant reply and streams pieces to a callback.

  
Behaves like ask() but invokes onToken for each generated text piece. Passing a null callback is equivalent to ask(). The prompt token count plus maxTokens must fit the context size; if not, the call fails, sets lastError() with the prompt token count, maxTokens, and context size, and leaves outText empty. The callback returns true to continue or false to stop generation; stopping is not an error and returns true with the text accumulated so far in outText. On failure returns false, sets lastError(), and writes any partial text produced before the failure to outText. The finish reason for the call can be read with finishReason().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `systemPrompt` | `const string` | byref |  | System instruction for the turn. |
| `userPrompt` | `const string` | byref |  | User message for the turn. |
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |
| `onToken` | `TokenCallback` | byval | 0 | Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop. |
| `userData` | `any ptr` | byval | 0 | Caller pointer forwarded to onToken. |
| `outText` | `string` | byref |  | Receives the assistant reply text (partial on failure or stop). |

**Returns** `boolean` &mdash; True on success (including a callback stop), false on failure.

<sub>inc/llama_fb.bi:365</sub>

### promptTokenCount

```freebasic
function promptTokenCount(byref systemPrompt as const string, byref userPrompt as const string) returns(long)
```

Returns the exact token count of the prompt ask() would build.

  
Composes the same prompt as ask()/askStream() (system/user framing and the empty think prefill) and tokenizes it with the same flags. Use this to check promptTokenCount(sys, usr) + maxTokens <= context size before calling ask(). On failure, including an uninitialized context, returns -1 and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `systemPrompt` | `const string` | byref |  | System instruction for the turn. |
| `userPrompt` | `const string` | byref |  | User message for the turn. |

**Returns** `long` &mdash; The prompt token count, or -1 on failure.

<sub>inc/llama_fb.bi:377</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this context.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:381</sub>

### tokensUsed

```freebasic
function tokensUsed() returns(long)
```

Returns the total tokens the most recent ask() or askStream() call consumed.

  
The total is prompt tokens plus generated tokens. It resets when a call starts: a call that fails before decoding its prompt reports 0, and a call that fails after decoding reports the prompt count. It never reports a previous call's total.  


**Returns** `long` &mdash; Total token count from the most recent generation.

<sub>inc/llama_fb.bi:390</sub>

### finishReason

```freebasic
function finishReason() returns(llama_fb.FinishReason)
```

Returns the reason the most recent ask() or askStream() call ended.

  
Resets to FINISH_NONE at the start of every ask()/askStream() call and in init(), so a failed call leaves it at FINISH_NONE. After a successful call it reports FINISH_EOS, FINISH_MAX_TOKENS, FINISH_STOPPED, or FINISH_STOP_SEQUENCE.  


**Returns** `llama_fb.FinishReason` &mdash; The finish reason for the most recent call.

<sub>inc/llama_fb.bi:399</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

  
The handle is borrowed and non-owning. It remains valid only while this context owns it, and the caller must not free it.  


**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:406</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the model handle used by this context.

  
The handle is borrowed and non-owning. It remains valid only while the owning LlamaModel is alive, and the caller must not free it.  


**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not initialized.

<sub>inc/llama_fb.bi:413</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary used by this context.

  
The handle is borrowed and non-owning. It remains valid only while the owning LlamaModel is alive, and the caller must not free it.  


**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not initialized.

<sub>inc/llama_fb.bi:420</sub>

### buildAskPrompt

```freebasic
function buildAskPrompt(byref systemPrompt as const string, byref userPrompt as const string) returns(string)
```

Builds the one-shot ChatML prompt used by ask()/askStream().

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `systemPrompt` | `const string` | byref |  | System instruction for the turn. |
| `userPrompt` | `const string` | byref |  | User message for the turn. |

**Returns** `string` &mdash; The composed prompt string.

<sub>inc/llama_fb.bi:444</sub>

### countPromptTokens

```freebasic
function countPromptTokens(byref prompt as const string) returns(long)
```

Tokenizes a prompt with the ask() flags and returns the token count.

  
Uses the negative-return count contract: a first call measures, a second call fills only when needed. On failure returns -1 and sets lastError(). No token array escapes to callers.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `prompt` | `const string` | byref |  | Prompt text to tokenize. |

**Returns** `long` &mdash; The token count, or -1 on failure.

<sub>inc/llama_fb.bi:453</sub>

### decodePrompt

```freebasic
function decodePrompt(byval toks as llama_token ptr, byval nTok as long) returns(boolean)
```

Decodes a prompt token array into the context KV cache.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `toks` | `llama_token ptr` | byval |  | Token array to decode. |
| `nTok` | `long` | byval |  | Number of tokens in the array. |

**Returns** `boolean` &mdash; True on success, false on decode failure.

<sub>inc/llama_fb.bi:459</sub>

### constructor

```freebasic
function constructor(byref  as const LlamaContextObj)
```

Non-copyable: owns a llama_context handle.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaContextObj` | byref |  |  |

<sub>inc/llama_fb.bi:462</sub>

### let

```freebasic
function let(byref  as const LlamaContextObj)
```

Non-copyable assignment operator.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaContextObj` | byref |  |  |

<sub>inc/llama_fb.bi:464</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `_model` | `llama_model ptr` | variable | Model handle used by this context. |
| `_vocab` | `const llama_vocab ptr` | variable | Vocabulary pointer for the model. |
| `_err` | `string` | variable | Last error message. |
| `_tokensUsed` | `long` | variable | Prompt token count from the last ask() call. |
| `_finish` | `llama_fb.FinishReason` | variable | Finish reason for the most recent ask()/askStream() call. |
| `_nCtx` | `long` | variable | Configured context size. |
| `_nBatch` | `long` | variable | Configured batch size. |

---

## Type LlamaChat

`inc/llama_fb.bi:497` &middot; package `llama_fb`

Maintains a continuing multi-turn chat over one llama_context.

  
One LlamaContext is kept for the whole conversation. The full transcript is held internally and re-decoded as needed. The context fills honestly: when there is not enough budget for the next turn, say() rolls back the undecoded user message (keeping the seeded system message), sets status() to CHAT_FULL, and returns CHAT_FULL instead of overflowing the context. The chat remains usable after a CHAT_FULL refusal.  
  
CHAT_FAILED is terminal. After a mid-generation or mid-decode failure the KV cache, token history, and transcript may no longer agree, so further say() calls return CHAT_FAILED without touching the context. Call init() again to recover.  
  
The budget model holds back generation headroom. For each call the effective space held back is the larger of reserveTokens and that call's maxTokens, so generation cannot run past the context when maxTokens exceeds the reserve. tokensUsed() reports tokens currently in the KV cache, and tokensFree() reports remaining capacity. A turn is refused with CHAT_FULL when the prompt delta plus the held-back space would exceed the remaining context.  
  
saveSession() and loadSession() persist the KV state and token history to a llama.cpp session file. The in-memory transcript is not saved or restored. Loading a session restores the saved KV state, which includes the system prompt the session was saved with; a changed system prompt in code does not apply to a loaded session. Reconstruct the chat with the same system prompt and model before calling loadSession(). The token counts reported by saveSession() and lastSessionTokenCount() match when the same history is restored.  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned chat context, if any.

<sub>inc/llama_fb.bi:503</sub>

### init

```freebasic
function init(byref model as LlamaModel, byref systemPrompt as const string, byval ctxSize as long = 8192, byval nBatch as long = 512, byval reserveTokens as long = 256) returns(boolean)
```

Initializes a continuing chat on a loaded model.

  
Creates the llama_context, stores the system prompt, and seeds the transcript with a system message. The system message is not decoded until the first generation. On failure returns false, sets lastError(), and leaves handle(), model(), and vocab() null.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `model` | `LlamaModel` | byref |  | A loaded model to create the chat context from. |
| `systemPrompt` | `const string` | byref |  | System instruction that anchors the conversation. |
| `ctxSize` | `long` | byval | 8192 | Context size in tokens. |
| `nBatch` | `long` | byval | 512 | Batch size used for prompt decoding. |
| `reserveTokens` | `long` | byval | 256 | Minimum generation headroom held back in the budget check; a call's maxTokens raises the effective hold-back when it is larger. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:517</sub>

### say

```freebasic
function say(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) returns(ChatStatus)
```

Sends a user turn and generates an assistant reply.

  
Appends the user message to the transcript, decodes the new delta, and generates a reply. On success appends the assistant reply, writes it to outText, and returns CHAT_OK. If the context budget is exhausted, rolls back the undecoded user message (keeping the seeded system message) so the transcript contains only turns the context has seen, sets outText to an empty string, and returns CHAT_FULL; the chat remains usable for a later in-budget turn. On error writes any partial text to outText and returns CHAT_FAILED; inspect lastError().  
  
CHAT_FAILED is terminal: after a mid-generation or mid-decode failure the KV cache, token history, and transcript may no longer agree, so further say() calls return CHAT_FAILED without touching the context. Call init() again to recover.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `userText` | `const string` | byref |  | User message to append to the conversation. |
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |
| `outText` | `string` | byref |  | Receives the assistant reply text (partial on failure). |

**Returns** `ChatStatus` &mdash; A ChatStatus value describing the turn outcome.

<sub>inc/llama_fb.bi:540</sub>

### sayStream

```freebasic
function sayStream(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) returns(ChatStatus)
```

Sends a user turn and streams the assistant reply pieces to a callback.

  
Behaves like say() but invokes onToken for each generated text piece. Passing a null callback is equivalent to say(). The callback returns true to continue or false to stop generation; stopping is not an error. On a callback stop the partial reply is finalized like a completed reply (transcript and KV state stay consistent) and the call returns CHAT_OK with the partial text in outText. On CHAT_FULL the undecoded user message is rolled back and the chat remains usable. CHAT_FAILED is terminal; call init() again to recover.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `userText` | `const string` | byref |  | User message to append to the conversation. |
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |
| `onToken` | `TokenCallback` | byval | 0 | Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop. |
| `userData` | `any ptr` | byval | 0 | Caller pointer forwarded to onToken. |
| `outText` | `string` | byref |  | Receives the assistant reply text (partial on failure or stop). |

**Returns** `ChatStatus` &mdash; A ChatStatus value describing the turn outcome.

<sub>inc/llama_fb.bi:559</sub>

### status

```freebasic
function status() returns(ChatStatus)
```

Returns the status of the last say() or generation operation.

**Returns** `ChatStatus` &mdash; A ChatStatus value describing the last turn outcome.

<sub>inc/llama_fb.bi:563</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this chat.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:567</sub>

### tokensUsed

```freebasic
function tokensUsed() returns(long)
```

Returns the number of tokens currently held in the KV cache.

**Returns** `long` &mdash; The current KV token position.

<sub>inc/llama_fb.bi:571</sub>

### tokensFree

```freebasic
function tokensFree() returns(long)
```

Returns the number of free tokens remaining in the context window.

**Returns** `long` &mdash; Remaining context capacity in tokens (never negative), or 0 when the chat has not been initialized.

<sub>inc/llama_fb.bi:576</sub>

### reserve

```freebasic
function reserve() returns(long)
```

Returns the generation reserve configured for this chat.

**Returns** `long` &mdash; The reserve token count used as the minimum hold-back by the budget check.

<sub>inc/llama_fb.bi:580</sub>

### saveSession

```freebasic
function saveSession(byref path as const string) returns(boolean)
```

Saves the KV state and token history to a llama.cpp session file.

  
On success records the saved token count for lastSessionTokenCount(). On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `path` | `const string` | byref |  | Destination file path for the session. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:588</sub>

### loadSession

```freebasic
function loadSession(byref path as const string) returns(boolean)
```

Loads KV state and token history from a llama.cpp session file.

  
Session save/load restores KV state and token history only. The in-memory transcript is not saved or restored; it holds whatever the caller rebuilt, and messageCount(), messageRole(), and messageContent() describe that rebuilt transcript. Persisting the transcript is out of scope.  
  
Restores the saved KV state, which includes the system prompt the session was saved with. A changed system prompt in code does not apply to a loaded session. Reconstruct the chat with the same system prompt and model before calling loadSession(). The restored token count is validated against the chat's context size; if the session does not fit, the load fails with a specific lastError() naming both counts.  
  
A failed load is terminal: the chat is left CHAT_FAILED and must be re-initialized or successfully loaded before use. A successful load sets CHAT_OK (clearing a prior failed state) and treats the current transcript as fully decoded, so the caller is responsible for having rebuilt it to match the session. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `path` | `const string` | byref |  | Session file path to load. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:611</sub>

### lastSessionTokenCount

```freebasic
function lastSessionTokenCount() returns(long)
```

Returns the token count recorded by the last save or load operation.

**Returns** `long` &mdash; The saved or loaded session token count.

<sub>inc/llama_fb.bi:615</sub>

### messageCount

```freebasic
function messageCount() returns(long)
```

Returns the number of messages in the transcript.

**Returns** `long` &mdash; The transcript message count.

<sub>inc/llama_fb.bi:621</sub>

### messageRole

```freebasic
function messageRole(byval index as long) returns(string)
```

Returns the role of a transcript message.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `index` | `long` | byval |  | Zero-based message index. |

**Returns** `string` &mdash; The role string, or an empty string if the index is out of range.

<sub>inc/llama_fb.bi:626</sub>

### messageContent

```freebasic
function messageContent(byval index as long) returns(string)
```

Returns the content of a transcript message.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `index` | `long` | byval |  | Zero-based message index. |

**Returns** `string` &mdash; The message content, or an empty string if the index is out of range.

<sub>inc/llama_fb.bi:631</sub>

### appendMessage

```freebasic
function appendMessage(byref role as const string, byref content as const string) returns(boolean)
```

Appends a message to the transcript without generating a reply.

  
Used by tool runners to record tool responses. The message is stored in the transcript and will be included in the next prompt delta.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `role` | `const string` | byref |  | Message role (for example user, assistant, or tool). |
| `content` | `const string` | byref |  | Message text content. |

**Returns** `boolean` &mdash; True on success, false when transcript capacity could not be grown.

<sub>inc/llama_fb.bi:640</sub>

### generateAssistantReply

```freebasic
function generateAssistantReply(byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) returns(ChatStatus)
```

Generates an assistant reply from the current transcript without adding a user message.

  
Used by tool runners after appending a tool response message. On success appends the assistant reply to the transcript, writes it to outText, and returns CHAT_OK. The callback returns true to continue or false to stop generation; stopping is not an error. On a callback stop the partial reply is finalized like a completed reply (transcript and KV state stay consistent) and the call returns CHAT_OK with the partial text in outText. If the context budget is exhausted, rolls back undecoded transcript messages (keeping the seeded system message) so the transcript contains only turns the context has seen, sets outText to an empty string, and returns CHAT_FULL. On error writes any partial text to outText, sets lastError(), and returns CHAT_FAILED.  
  
CHAT_FAILED is terminal: after a mid-generation or mid-decode failure the KV cache, token history, and transcript may no longer agree, so further calls return CHAT_FAILED without touching the context. Call init() again to recover.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |
| `onToken` | `TokenCallback` | byval | 0 | Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop. |
| `userData` | `any ptr` | byval | 0 | Caller pointer forwarded to onToken. |
| `outText` | `string` | byref |  | Receives the assistant reply text (partial on failure or stop). |

**Returns** `ChatStatus` &mdash; A ChatStatus value describing the turn outcome.

<sub>inc/llama_fb.bi:667</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

  
The handle is borrowed and non-owning. It remains valid only while this chat owns it, and the caller must not free it.  


**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:674</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the model handle used by this chat.

  
The handle is borrowed and non-owning. It remains valid only while the owning LlamaModel is alive, and the caller must not free it.  


**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not initialized.

<sub>inc/llama_fb.bi:681</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary used by this chat.

  
The handle is borrowed and non-owning. It remains valid only while the owning LlamaModel is alive, and the caller must not free it.  


**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not initialized.

<sub>inc/llama_fb.bi:688</sub>

### ensureMsgCap

```freebasic
function ensureMsgCap(byval need as long) returns(boolean)
```

Ensures the transcript arrays can hold the requested number of messages.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `need` | `long` | byval |  | Required message capacity. |

**Returns** `boolean` &mdash; True on success, false when capacity could not be ensured.

<sub>inc/llama_fb.bi:737</sub>

### ensureTokCap

```freebasic
function ensureTokCap(byval need as long) returns(boolean)
```

Ensures the token history array can hold the requested number of tokens.

  
Returns false when the allocation fails. Callers must check the result and must not write past the existing buffer on failure.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `need` | `long` | byval |  | Required token capacity. |

**Returns** `boolean` &mdash; True on success, false when capacity could not be ensured.

<sub>inc/llama_fb.bi:744</sub>

### tokenizeText

```freebasic
function tokenizeText(byref text as const string, byval addSpecial as boolean, byref outCount as long) returns(llama_token ptr)
```

Tokenizes text into a newly allocated token array.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Text to tokenize. |
| `addSpecial` | `boolean` | byval |  | Whether to add special tokens during tokenization. |
| `outCount` | `long` | byref |  | Receives the number of tokens produced. |

**Returns** `llama_token ptr` &mdash; A newly allocated token array, or null on failure.

<sub>inc/llama_fb.bi:750</sub>

### decodeTokens

```freebasic
function decodeTokens(byval toks as llama_token ptr, byval nTok as long, byval startPos as long) returns(boolean)
```

Decodes tokens into the chat context starting at a KV position.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `toks` | `llama_token ptr` | byval |  | Token array to decode. |
| `nTok` | `long` | byval |  | Number of tokens to decode. |
| `startPos` | `long` | byval |  | KV position of the first token. |

**Returns** `boolean` &mdash; True on success, false on decode failure.

<sub>inc/llama_fb.bi:756</sub>

### generate

```freebasic
function generate(byref settings as const SamplerSettings, byval maxTokens as long, byval asciiOnly as boolean, byval onToken as TokenCallback, byval userData as any ptr, byref outText as string) returns(boolean)
```

Runs the token generation loop and accumulates the reply text.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval |  | Maximum number of tokens to generate. |
| `asciiOnly` | `boolean` | byval |  | When true, non-ASCII characters are filtered from output. |
| `onToken` | `TokenCallback` | byval |  | Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop. |
| `userData` | `any ptr` | byval |  | Caller pointer forwarded to onToken. |
| `outText` | `string` | byref |  | Receives the generated reply text. |

**Returns** `boolean` &mdash; True on success (including a callback stop), false on decode/generation failure.

<sub>inc/llama_fb.bi:765</sub>

### constructor

```freebasic
function constructor(byref  as const LlamaChat)
```

Non-copyable: owns a llama_context and heap storage.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaChat` | byref |  |  |

<sub>inc/llama_fb.bi:768</sub>

### let

```freebasic
function let(byref  as const LlamaChat)
```

Non-copyable assignment operator.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaChat` | byref |  |  |

<sub>inc/llama_fb.bi:770</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `_model` | `llama_model ptr` | variable | Model handle used by this chat. |
| `_vocab` | `const llama_vocab ptr` | variable | Vocabulary pointer for the model. |
| `_err` | `string` | variable | Last error message. |
| `_system` | `string` | variable | System prompt stored for this chat session. |
| `_status` | `ChatStatus` | variable | Status of the last generation operation. |
| `_nCtx` | `long` | variable | Configured context size. |
| `_nBatch` | `long` | variable | Configured batch size. |
| `_reserve` | `long` | variable | Reserved generation headroom in tokens. |
| `_nPast` | `long` | variable | Number of tokens currently decoded in the KV cache. |
| `_decodedMsgCount` | `long` | variable | Number of transcript messages already decoded into the KV cache. |
| `_sessionTokens` | `long` | variable | Token count recorded by the last save or load operation. |
| `_roles` | `string ptr` | variable | transcript Array of transcript role strings. |
| `_contents` | `string ptr` | variable | Array of transcript content strings. |
| `_msgCount` | `long` | variable | Number of messages in the transcript. |
| `_msgCap` | `long` | variable | Allocated capacity of the transcript arrays. |
| `_allToks` | `llama_token ptr` | variable | token history (for session save) Flat array of all tokens decoded during this chat. |
| `_nAllTok` | `long` | variable | Number of tokens stored in _allToks. |
| `_allTokCap` | `long` | variable | Allocated capacity of _allToks. |

---

## Type Embedding

`inc/llama_fb.bi:780` &middot; package `llama_fb`

Owns a contiguous embedding vector returned by the embedder.

  
An Embedding owns its buffer and releases it at scope exit. Assignment and initialization copy the values, never the pointer. The empty value (data = 0, count = 0) is the failure result and is safe to hold.  


### constructor

```freebasic
function constructor()
```

Constructs an empty embedding (data = 0, count = 0).

<sub>inc/llama_fb.bi:787</sub>

### constructor

```freebasic
function constructor(byref other as const Embedding)
```

Constructs a deep copy of another embedding.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `other` | `const Embedding` | byref |  | Embedding to copy. |

<sub>inc/llama_fb.bi:790</sub>

### destructor

```freebasic
function destructor()
```

Releases the owned buffer when it is not null.

<sub>inc/llama_fb.bi:792</sub>

### let

```freebasic
function let(byref other as const Embedding)
```

Copies values from another embedding, replacing the current buffer.

  
Frees the current buffer before copying. Safe under self-assignment.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `other` | `const Embedding` | byref |  | Embedding to copy. |

<sub>inc/llama_fb.bi:797</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `data` | `single ptr` | variable | Pointer to the owned buffer of single values. |
| `count` | `long` | variable | Number of single values in the buffer. |

---

## Type LlamaEmbedder

`inc/llama_fb.bi:808` &middot; package `llama_fb`

Computes text embeddings with a loaded GGUF embedding model.

  
The embedder supports two model profiles. The qwen3 profile is the default and uses last-token pooling with a query instruction prefix. The nomic profile uses mean pooling with search_document/search_query prefixes. Queries and documents are embedded differently and must not be mixed: use embedQuery()/embedQueryTo() for queries and embedDocument()/embedDocumentTo() for documents, and compare vectors produced with the same profile and model.  


### destructor

```freebasic
function destructor()
```

Destroys the embedder and frees the owned context and model.

<sub>inc/llama_fb.bi:814</sub>

### load

```freebasic
function load(byref path as const string, byval profileKind as EmbedProfileKind, byval nGpuLayers as long = - 1) returns(boolean)
```

Loads an embedding model file and creates its embedding context.

  
Applies the selected profile (pooling, context size, tokenization, and prefixes) before creating the context. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `path` | `const string` | byref |  | Path to the GGUF embedding model file. |
| `profileKind` | `EmbedProfileKind` | byval |  | Embedding profile to apply. |
| `nGpuLayers` | `long` | byval | - 1 | Number of layers to offload to the GPU, or -1 to offload all layers. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:825</sub>

### loadQwen3Default

```freebasic
function loadQwen3Default(byref modelPath as const string = "models/Qwen3-Embedding-0.6B-Q8_0.gguf", byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Qwen3 embedding model.

The model will be downloaded if not present at the specified path.  
  
Uses the qwen3 profile (EMBED_QWEN3). The download uses curl and requires network access. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `modelPath` | `const string` | byref | "models/Qwen3-Embedding-0.6B-Q8_0.gguf" | Path to the GGUF model file. |
| `nGpuLayers` | `long` | byval | - 1 | Number of layers to offload to the GPU, or -1 to offload all layers. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:834</sub>

### loadNomicDefault

```freebasic
function loadNomicDefault(byref modelPath as const string = "models/nomic-embed-text-v1.5.Q8_0.gguf", byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Nomic embedding model.

The model will be downloaded if not present at the specified path.  
  
Uses the nomic profile (EMBED_NOMIC). The download uses curl and requires network access. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `modelPath` | `const string` | byref | "models/nomic-embed-text-v1.5.Q8_0.gguf" | Path to the GGUF model file. |
| `nGpuLayers` | `long` | byval | - 1 | Number of layers to offload to the GPU, or -1 to offload all layers. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:843</sub>

### embedDocument

```freebasic
function embedDocument(byref text as const string) returns(Embedding)
```

Embeds a document text and returns an owning embedding.

  
Applies the profile's document prefix, computes the embedding, and L2 normalizes it. The returned Embedding owns its buffer and releases it at scope exit. On failure returns an empty Embedding (data = 0, count = 0) and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Document text to embed. |

**Returns** `Embedding` &mdash; An owning embedding, or an empty embedding on failure.

<sub>inc/llama_fb.bi:853</sub>

### embedQuery

```freebasic
function embedQuery(byref text as const string) returns(Embedding)
```

Embeds a query text and returns an owning embedding.

  
Applies the profile's query prefix, computes the embedding, and L2 normalizes it. The returned Embedding owns its buffer and releases it at scope exit. On failure returns an empty Embedding (data = 0, count = 0) and sets lastError(). Do not compare query vectors with document vectors produced by a different profile or embedding convention.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Query text to embed. |

**Returns** `Embedding` &mdash; An owning embedding, or an empty embedding on failure.

<sub>inc/llama_fb.bi:864</sub>

### embedDocumentTo

```freebasic
function embedDocumentTo(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Embeds a document text into a caller-provided buffer.

  
Applies the profile's document prefix and writes an L2-normalized vector. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Document text to embed. |
| `outVec` | `single ptr` | byval |  | Caller-allocated buffer that holds at least embeddingSize() singles. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:873</sub>

### embedQueryTo

```freebasic
function embedQueryTo(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Embeds a query text into a caller-provided buffer.

  
Applies the profile's query prefix and writes an L2-normalized vector. On failure returns false and sets lastError().  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Query text to embed. |
| `outVec` | `single ptr` | byval |  | Caller-allocated buffer that holds at least embeddingSize() singles. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:882</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this embedder.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:886</sub>

### embeddingSize

```freebasic
function embeddingSize() returns(long)
```

Returns the embedding vector dimension.

**Returns** `long` &mdash; The number of single values in each embedding vector.

<sub>inc/llama_fb.bi:890</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

  
The handle is borrowed and non-owning. It remains valid only while this embedder owns it, and the caller must not free it.  


**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:897</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the underlying llama_model handle.

  
The handle is borrowed and non-owning. It remains valid only while this embedder owns the loaded model, and the caller must not free it.  


**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not loaded.

<sub>inc/llama_fb.bi:904</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary associated with the embedding model.

  
The handle is borrowed and non-owning. It remains valid only while this embedder owns the loaded model, and the caller must not free it.  


**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not loaded.

<sub>inc/llama_fb.bi:911</sub>

### profile

```freebasic
function profile() returns(EmbedProfileKind)
```

Returns the active embedding profile.

**Returns** `EmbedProfileKind` &mdash; The selected EmbedProfileKind value.

<sub>inc/llama_fb.bi:915</sub>

### embedOne

```freebasic
function embedOne(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Computes an embedding for prepared text into a caller buffer.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `text` | `const string` | byref |  | Prefixed text to embed. |
| `outVec` | `single ptr` | byval |  | Caller-allocated buffer that holds at least embeddingSize() singles. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:947</sub>

### constructor

```freebasic
function constructor(byref  as const LlamaEmbedder)
```

Non-copyable: owns llama_model and llama_context handles.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaEmbedder` | byref |  |  |

<sub>inc/llama_fb.bi:950</sub>

### let

```freebasic
function let(byref  as const LlamaEmbedder)
```

Non-copyable assignment operator.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaEmbedder` | byref |  |  |

<sub>inc/llama_fb.bi:952</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `_ctx` | `llama_context ptr` | variable | Owned llama_context handle. |
| `_vocab` | `const llama_vocab ptr` | variable | Vocabulary pointer for the embedding model. |
| `_err` | `string` | variable | Last error message. |
| `_nEmbd` | `long` | variable | Embedding vector dimension. |
| `_profile` | `EmbedProfileKind` | variable | Active embedding profile. |
| `_poolingType` | `long` | variable | Pooling type selected by the profile. |
| `_nCtx` | `long` | variable | Context size selected by the profile. |
| `_addSpecial` | `boolean` | variable | Whether to add special tokens during tokenization. |
| `_appendEos` | `boolean` | variable | Whether to append an EOS token before embedding. |
| `_docPrefix` | `string` | variable | Prefix prepended to document text. |
| `_queryPrefix` | `string` | variable | Prefix prepended to query text. |

---

## Type LlamaToolDef

`inc/llama_fb.bi:994` &middot; package `llama_fb`

Describes one registered tool and its handler.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `name` | `string` | variable | Tool name used for dispatch. |
| `description` | `string` | variable | Human-readable tool description. |
| `paramsJson` | `string` | variable | JSON schema object string describing tool parameters. |
| `handler` | `LlamaToolHandler` | variable | Handler invoked when this tool is dispatched. |
| `userData` | `any ptr` | variable | Caller-supplied pointer passed to the handler. |

---

## Type LlamaToolCall

`inc/llama_fb.bi:1008` &middot; package `llama_fb`

Parsed tool call extracted from model output.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `ok` | `boolean` | variable | True when a tool call was parsed successfully. |
| `name` | `string` | variable | Parsed tool name. |
| `argsJson` | `string` | variable | Normalized JSON object string of tool arguments. |
| `raw` | `string` | variable | Original model output that was parsed. |

---

## Type LlamaTools

`inc/llama_fb.bi:1025` &middot; package `llama_fb`

Registers tool handlers and runs a parse/dispatch tool loop.

  
The tag call format is primary (<tool_call> with <function=name> and <parameter=name> blocks). JSON-shaped calls are also accepted as a fallback. dispatch() runs a registered handler by name and returns an error string for unknown tools or invalid calls without ending the program.  


### destructor

```freebasic
function destructor()
```

Destroys the tool registry and frees its storage.

<sub>inc/llama_fb.bi:1031</sub>

### add

```freebasic
function add(byref toolName as const string, byref description as const string, byref paramsJson as const string, byval handler as LlamaToolHandler, byval userData as any ptr = 0) returns(boolean)
```

Registers a tool definition and handler.

  
On failure returns false and sets lastError() (for example when handler is null or storage cannot be grown).  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `toolName` | `const string` | byref |  | Tool name the model will call. |
| `description` | `const string` | byref |  | Human-readable description of the tool. |
| `paramsJson` | `const string` | byref |  | JSON schema object string for the tool parameters. |
| `handler` | `LlamaToolHandler` | byval |  | Function to invoke when the tool is dispatched. |
| `userData` | `any ptr` | byval | 0 | Caller pointer forwarded to the handler. |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:1043</sub>

### count

```freebasic
function count() returns(long)
```

Returns the number of registered tools.

**Returns** `long` &mdash; The registered tool count.

<sub>inc/llama_fb.bi:1047</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this tool registry.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:1051</sub>

### definitionsJson

```freebasic
function definitionsJson() returns(string)
```

Builds a JSON array describing the registered tools.

  
The array is suitable for prompt injection. Each entry contains the tool name, description, and parameters schema object.  


**Returns** `string` &mdash; A JSON array string, "[]" when no tools are registered, or an empty string with lastError() set when the JSON cannot be built.

<sub>inc/llama_fb.bi:1059</sub>

### systemPromptSection

```freebasic
function systemPromptSection() returns(string)
```

Builds the prompt section that describes the registered tools to the model.

  
The returned text is ready to append to a system prompt. It contains a "# Tools" header, the tool definitions in a <tools> block, the required <tool_call> format with an example call, and a reminder block. The format matches what parseToolCall() accepts and what runTools() produces.  
  
When no tools are registered, returns an empty string.  


**Returns** `string` &mdash; The complete tool prompt section, or "" when no tools are registered.

<sub>inc/llama_fb.bi:1070</sub>

### dispatch

```freebasic
function dispatch(byref tc as const LlamaToolCall) returns(string)
```

Dispatches a parsed tool call to the matching registered handler.

  
Runs the handler by name and returns its result string. For an invalid call, unknown tool, or missing handler, returns an error string and sets lastError() without ending the program.  
  
Result contract: a result beginning with "Error:" means a dispatch failure occurred and lastError() holds the dispatch error; anything else is the handler's own output returned verbatim. Handler results should not begin with "Error:" unless the handler intends to report its own failure in that form.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `tc` | `const LlamaToolCall` | byref |  | Parsed tool call to dispatch. |

**Returns** `string` &mdash; The handler result, or an error string beginning with "Error:" on dispatch failure.

<sub>inc/llama_fb.bi:1095</sub>

### runTools

```freebasic
function runTools(byref chat as LlamaChat, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval maxRounds as long = 4, byval asciiOnly as boolean = false) returns(string)
```

Runs a tool-call loop on a chat until a non-tool reply is produced.

  
Parses the latest assistant reply in the chat. When it is a tool call, the call is dispatched, the tool result is appended to the chat as a user message containing a <tool_response> block, and a new assistant reply is generated. The loop stops when the reply is not a tool call, when maxRounds is reached, or when chat status becomes CHAT_FULL or CHAT_FAILED. Returns the final assistant text.  


| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `chat` | `LlamaChat` | byref |  | Chat session to drive. The last assistant message is inspected first. |
| `settings` | `const SamplerSettings` | byref |  | Sampling and grammar settings for generation. |
| `maxTokens` | `long` | byval | 256 | Maximum number of tokens to generate per reply. |
| `maxRounds` | `long` | byval | 4 | Maximum number of tool dispatch rounds. |
| `asciiOnly` | `boolean` | byval | false | When true, non-ASCII characters are filtered from output. |

**Returns** `string` &mdash; The final assistant reply text.

<sub>inc/llama_fb.bi:1111</sub>

### lastToolCallCount

```freebasic
function lastToolCallCount() returns(long)
```

Returns the number of tool invocations performed by the last runTools() call.

**Returns** `long` &mdash; The tool call count from the most recent runTools() execution.

<sub>inc/llama_fb.bi:1115</sub>

### ensureCap

```freebasic
function ensureCap(byval need as long) returns(boolean)
```

Ensures the tool definition array can hold the requested number of tools.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `need` | `long` | byval |  | Required tool capacity. |

**Returns** `boolean` &mdash; True on success, false when capacity could not be ensured.

<sub>inc/llama_fb.bi:1132</sub>

### constructor

```freebasic
function constructor(byref  as const LlamaTools)
```

Non-copyable: owns the tool definitions array.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaTools` | byref |  |  |

<sub>inc/llama_fb.bi:1135</sub>

### let

```freebasic
function let(byref  as const LlamaTools)
```

Non-copyable assignment operator.

| Parameter | Type | Direction | Default | Description |
|---|---|---|---|---|
| `` | `const LlamaTools` | byref |  |  |

<sub>inc/llama_fb.bi:1137</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `static` | `const string) as LlamaToolCall` | variable | Parses a tool call from model output. |
| `_count` | `long` | variable | Number of registered tools. |
| `_cap` | `long` | variable | Allocated capacity of the tool definition array. |
| `_err` | `string` | variable | Last error message. |
| `_lastCallCount` | `long` | variable | Tool invocation count from the last runTools() call. |

