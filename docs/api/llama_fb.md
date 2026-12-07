# FreeBASIC documentation

**Project:** llama_fb  
**Generated:** 12-07-2026 15:16:28 by fbdoc 1.1.0  
**Parts:** 12 | **Members:** 148

## Contents

- [Namespace llama_fb](#namespace-llama_fb)
- [Enumeration SeedPolicy](#enum-seedpolicy)
- [Enumeration ChatStatus](#enum-chatstatus)
- [Enumeration EmbedProfileKind](#enum-embedprofilekind)
- [Type SamplerSettings](#type-samplersettings)
- [Type LlamaModel](#type-llamamodel)
- [Type LlamaContextObj](#type-llamacontextobj)
- [Type LlamaChat](#type-llamachat)
- [Type LlamaEmbedder](#type-llamaembedder)
- [Type LlamaToolDef](#type-llamatooldef)
- [Type LlamaToolCall](#type-llamatoolcall)
- [Type LlamaTools](#type-llamatools)

---

## Namespace llama_fb

`inc/llama_fb.bi:21`

Public API for the llama_fb wrapper.

### cardGeneral

```freebasic
function cardGeneral() returns(SamplerSettings)
```

Returns the default general-purpose sampling preset.

  
Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.7, penaltyLastN 64, penaltyRepeat 1.1, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.  


**Returns** `SamplerSettings` &mdash; A SamplerSettings record configured for general chat and prose.

<sub>inc/llama_fb.bi:99</sub>

### cardAgentic

```freebasic
function cardAgentic() returns(SamplerSettings)
```

Returns a low-temperature sampling preset for agentic, structured output.

  
Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.2, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.  


**Returns** `SamplerSettings` &mdash; A SamplerSettings record configured for deterministic tool-style replies.

<sub>inc/llama_fb.bi:106</sub>

### villageProse

```freebasic
function villageProse() returns(SamplerSettings)
```

Returns a sampling preset tuned for descriptive village-style prose.

  
Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.8, penaltyLastN 64, penaltyRepeat 1.15, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.  


**Returns** `SamplerSettings` &mdash; A SamplerSettings record configured for varied descriptive text.

<sub>inc/llama_fb.bi:113</sub>

### customSettings

```freebasic
function customSettings() returns(SamplerSettings)
```

Returns a neutral baseline sampling preset for custom tuning.

  
Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.7, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.  


**Returns** `SamplerSettings` &mdash; A SamplerSettings record with no grammar and default seed policy.

<sub>inc/llama_fb.bi:120</sub>

### createContext

```freebasic
function createContext(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) returns(LlamaContext ptr)
```

Allocates and initializes a heap-owned one-shot context for a model.

  
The caller must delete the returned context. On failure returns null; the model's lastError() contains the reason.  
@param model A loaded model to create the context from.  
@param nCtx Context size in tokens.  
@param nBatch Batch size used for prompt decoding.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `model as LlamaModel` |  | byref |
| `byval` | `nCtx as long = 2048` |  | byval |
| `byval` | `nBatch as long = 512` |  | byval |

**Returns** `LlamaContext ptr` &mdash; A new LlamaContext pointer, or null on failure.

<sub>inc/llama_fb.bi:312</sub>

### cosine

```freebasic
function cosine(byval a as const single ptr, byval b as const single ptr, byval n as long) returns(single)
```

Computes the cosine similarity of two L2-normalized vectors.

  
For normalized vectors this is the dot product. The result is meaningful only when both vectors were produced by the same embedding model/profile convention.  
@param a First normalized vector.  
@param b Second normalized vector.  
@param n Number of elements in each vector.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `a as const single ptr` |  | byval |
| `byval` | `b as const single ptr` |  | byval |
| `byval` | `n as long` |  | byval |

**Returns** `single` &mdash; The cosine similarity value.

<sub>inc/llama_fb.bi:703</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `LlamaContext` | `LlamaContextObj` | typealias | ---- forward declarations ---- Forward declaration that binds the public LlamaContext name to LlamaContextObj. |
| `TokenCallback` | `sub` | typealias | ---- token streaming callback ---- Receives one generated text piece during streaming generation. |
| `LlamaToolHandler` | `function` | typealias | Handler function signature for a registered tool. |

---

## Enumeration SeedPolicy

`inc/llama_fb.bi:26` &middot; package `llama_fb`

Controls how the sampler seed is chosen when a sampler chain is built.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `SEED_VARYING` | `` | enum | Use LLAMA_DEFAULT_SEED so the sampler draws fresh tokens on each run. |
| `SEED_FIXED` | `` | enum | Use the explicit seed value stored in SamplerSettings.seed. |

---

## Enumeration ChatStatus

`inc/llama_fb.bi:36` &middot; package `llama_fb`

Outcome of a continuing chat turn.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `CHAT_OK` | `` | enum | The last turn completed and the reply is ready. |
| `CHAT_FULL` | `` | enum | The context budget is exhausted; the turn was refused cleanly and no context overflow occurred. |
| `CHAT_FAILED` | `` | enum | The turn failed because of an initialization, tokenization, decode, or generation error. |

---

## Enumeration EmbedProfileKind

`inc/llama_fb.bi:48` &middot; package `llama_fb`

Selects the embedding model profile and its prompt/pooling conventions.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `EMBED_QWEN3` | `` | enum | Qwen3 embedding profile (default). |
| `EMBED_NOMIC` | `` | enum | Nomic embedding profile. |

---

## Type SamplerSettings

`inc/llama_fb.bi:67` &middot; package `llama_fb`

Sampling and grammar parameters used to build a llama.cpp sampler chain.

  
The wrapper supplies the model vocabulary size when constructing penalties, so callers never pass n_vocab. Obtain a ready-to-use record from cardGeneral(), cardAgentic(), villageProse(), or customSettings() and then adjust fields as needed.  


### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `long topK` | variable | Maximum number of top tokens considered (top-k). |
| `as` | `single topP` | variable | Cumulative probability cutoff for nucleus sampling (top-p). |
| `as` | `long topPMinKeep` | variable | Minimum tokens to keep during top-p sampling. |
| `as` | `single temp` | variable | Sampling temperature. |
| `as` | `long penaltyLastN` | variable | Number of recent tokens considered by the repetition penalty. |
| `as` | `single penaltyRepeat` | variable | Multiplicative repetition penalty. |
| `as` | `single penaltyFreq` | variable | Frequency penalty applied to repeated tokens. |
| `as` | `single penaltyPresent` | variable | Presence penalty applied to tokens that already appeared. |
| `as` | `SeedPolicy seedMode` | variable | Seed selection policy. |
| `as` | `ulong seed` | variable | Seed value used only when seedMode is SEED_FIXED. |
| `as` | `zstring ptr grammarStr` | variable | GBNF grammar string, or null/empty to disable grammar constraints. |
| `as` | `zstring ptr grammarRoot` | variable | Grammar root rule name. |

---

## Type LlamaModel

`inc/llama_fb.bi:133` &middot; package `llama_fb`

Loads and owns a GGUF model and its vocabulary.

  
A model can be shared by contexts and embedders created from it. Load a model before creating contexts. On failure, load and loadDefault return false and record the reason in lastError().  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned model handle, if any.

<sub>inc/llama_fb.bi:139</sub>

### load

```freebasic
function load(byref path as const string, byval nGpuLayers as long = - 1) returns(boolean)
```

Loads a GGUF model from a file path.

  
Any previously loaded model owned by this object is freed first. On success the model and vocabulary handles become available through handle() and vocab(). On failure returns false and sets lastError().  
@param path Path to the GGUF model file.  
@param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `path as const string` |  | byref |
| `byval` | `nGpuLayers as long = - 1` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:149</sub>

### loadDefault

```freebasic
function loadDefault(byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Raon model, downloading it first if it is missing.

  
The model is stored at models/raon-1-nano-Q4_K_M.gguf. The download uses curl and requires network access. On failure returns false and sets lastError().  
@param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `nGpuLayers as long = - 1` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:158</sub>

### createContext

```freebasic
function createContext(byval nCtx as long = 2048, byval nBatch as long = 512) returns(LlamaContext ptr)
```

Creates a new one-shot context backed by this model.

  
The returned context is heap-allocated and initialized; the caller must delete it when finished. On failure returns null and sets lastError() on this model to the context error.  
@param nCtx Context size in tokens.  
@param nBatch Batch size used for prompt decoding.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `nCtx as long = 2048` |  | byval |
| `byval` | `nBatch as long = 512` |  | byval |

**Returns** `LlamaContext ptr` &mdash; A new LlamaContext pointer, or null on failure.

<sub>inc/llama_fb.bi:168</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this model.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:172</sub>

### handle

```freebasic
function handle() returns(llama_model ptr)
```

Returns the underlying llama_model handle.

**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if no model is loaded.

<sub>inc/llama_fb.bi:178</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary associated with the loaded model.

**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if no model is loaded.

<sub>inc/llama_fb.bi:182</sub>

### embeddingSize

```freebasic
function embeddingSize() returns(long)
```

Returns the embedding dimension of the loaded model.

**Returns** `long` &mdash; The embedding size, or 0 if no model is loaded.

<sub>inc/llama_fb.bi:186</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `const llama_vocab ptr _vocab` | variable | Vocabulary pointer for the loaded model. |
| `as` | `string _err` | variable | Last error message. |
| `as` | `boolean _owns` | variable | True when this wrapper owns the model handle. |

---

## Type LlamaContextObj

`inc/llama_fb.bi:215` &middot; package `llama_fb`

Runs one-shot prompt/response generation against a loaded model.

  
Each ask() or askStream() call clears the KV/memory before decoding the prompt, so calls are independent. Thinking mode is off by default and that is deliberate: the wrapper pre-fills an empty think block so the model answers directly.  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned llama_context, if any.

<sub>inc/llama_fb.bi:221</sub>

### init

```freebasic
function init(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) returns(boolean)
```

Initializes this context from a loaded model.

  
Any previously owned context is freed first. On failure returns false and sets lastError().  
@param model A loaded model to create the context from.  
@param nCtx Context size in tokens.  
@param nBatch Batch size used for prompt decoding.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `model as LlamaModel` |  | byref |
| `byval` | `nCtx as long = 2048` |  | byval |
| `byval` | `nBatch as long = 512` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:231</sub>

### ask

```freebasic
function ask(byref systemPrompt as const string, byref userPrompt as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false) returns(string)
```

Generates a one-shot assistant reply for a system and user prompt.

  
Clears KV/memory before each call. The prompt is formatted with ChatML markers and an empty think block. Returns an empty string on failure; inspect lastError() to distinguish failure from an empty model reply.  
@param systemPrompt System instruction for the turn.  
@param userPrompt User message for the turn.  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `systemPrompt as const string` |  | byref |
| `byref` | `userPrompt as const string` |  | byref |
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |

**Returns** `string` &mdash; The assistant reply text, or an empty string on failure.

<sub>inc/llama_fb.bi:244</sub>

### askStream

```freebasic
function askStream(byref systemPrompt as const string, byref userPrompt as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) returns(string)
```

Generates a one-shot assistant reply and streams pieces to a callback.

  
Behaves like ask() but invokes onToken for each generated text piece. Passing a null callback is equivalent to ask(). Returns an empty string on failure; inspect lastError() to distinguish failure from an empty model reply.  
@param systemPrompt System instruction for the turn.  
@param userPrompt User message for the turn.  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.  
@param onToken Callback invoked for each generated text piece, or 0 for none.  
@param userData Caller pointer forwarded to onToken.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `systemPrompt as const string` |  | byref |
| `byref` | `userPrompt as const string` |  | byref |
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |
| `byval` | `onToken as TokenCallback = 0` |  | byval |
| `byval` | `userData as any ptr = 0` |  | byval |

**Returns** `string` &mdash; The assistant reply text, or an empty string on failure.

<sub>inc/llama_fb.bi:259</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this context.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:263</sub>

### tokensUsed

```freebasic
function tokensUsed() returns(long)
```

Returns the number of prompt tokens decoded for the last ask() call.

**Returns** `long` &mdash; Prompt token count from the most recent generation.

<sub>inc/llama_fb.bi:267</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:271</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the model handle used by this context.

**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not initialized.

<sub>inc/llama_fb.bi:275</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary used by this context.

**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not initialized.

<sub>inc/llama_fb.bi:279</sub>

### decodePrompt

```freebasic
function decodePrompt(byval toks as llama_token ptr, byval nTok as long) returns(boolean)
```

Decodes a prompt token array into the context KV cache.

@param toks Token array to decode.  
@param nTok Number of tokens in the array.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `toks as llama_token ptr` |  | byval |
| `byval` | `nTok as long` |  | byval |

**Returns** `boolean` &mdash; True on success, false on decode failure.

<sub>inc/llama_fb.bi:301</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `llama_model ptr _model` | variable | Model handle used by this context. |
| `as` | `const llama_vocab ptr _vocab` | variable | Vocabulary pointer for the model. |
| `as` | `string _err` | variable | Last error message. |
| `as` | `long _tokensUsed` | variable | Prompt token count from the last ask() call. |
| `as` | `long _nCtx` | variable | Configured context size. |
| `as` | `long _nBatch` | variable | Configured batch size. |

---

## Type LlamaChat

`inc/llama_fb.bi:335` &middot; package `llama_fb`

Maintains a continuing multi-turn chat over one llama_context.

  
One LlamaContext is kept for the whole conversation. The full transcript is held internally and re-decoded as needed. The context fills honestly: when there is not enough budget for the next turn, say() returns an empty string and status() reports CHAT_FULL instead of overflowing the context.  
  
The budget model reserves reserveTokens of free context for generation headroom. tokensUsed() reports tokens currently in the KV cache, and tokensFree() reports remaining capacity. A turn is refused with CHAT_FULL when the prompt delta plus the reserve would exceed the remaining context.  
  
saveSession() and loadSession() persist the KV state and token history to a llama.cpp session file. Loading a session restores the saved KV state, which includes the system prompt the session was saved with; a changed system prompt in code does not apply to a loaded session. Reconstruct the chat with the same system prompt and model before calling loadSession(). The token counts reported by saveSession() and lastSessionTokenCount() match when the same history is restored.  


### destructor

```freebasic
function destructor()
```

Destroys the wrapper and frees the owned chat context, if any.

<sub>inc/llama_fb.bi:341</sub>

### init

```freebasic
function init(byref model as LlamaModel, byref systemPrompt as const string, byval ctxSize as long = 8192, byval nBatch as long = 512, byval reserveTokens as long = 256) returns(boolean)
```

Initializes a continuing chat on a loaded model.

  
Creates the llama_context, stores the system prompt, and seeds the transcript with a system message. The system message is not decoded until the first generation. On failure returns false and sets lastError().  
@param model A loaded model to create the chat context from.  
@param systemPrompt System instruction that anchors the conversation.  
@param ctxSize Context size in tokens.  
@param nBatch Batch size used for prompt decoding.  
@param reserveTokens Tokens reserved as generation headroom in the budget check.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `model as LlamaModel` |  | byref |
| `byref` | `systemPrompt as const string` |  | byref |
| `byval` | `ctxSize as long = 8192` |  | byval |
| `byval` | `nBatch as long = 512` |  | byval |
| `byval` | `reserveTokens as long = 256` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:354</sub>

### say

```freebasic
function say(byref userText as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false) returns(string)
```

Sends a user turn and generates an assistant reply.

  
Appends the user message to the transcript, decodes the new delta, and generates a reply. On success appends the assistant reply and returns it with status() set to CHAT_OK. If the budget is exhausted, returns an empty string with status() CHAT_FULL. On error returns an empty or partial string with status() CHAT_FAILED; inspect lastError().  
@param userText User message to append to the conversation.  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `userText as const string` |  | byref |
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |

**Returns** `string` &mdash; The assistant reply text, or an empty string on refusal/failure.

<sub>inc/llama_fb.bi:368</sub>

### sayStream

```freebasic
function sayStream(byref userText as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) returns(string)
```

Sends a user turn and streams the assistant reply pieces to a callback.

  
Behaves like say() but invokes onToken for each generated text piece. Passing a null callback is equivalent to say().  
@param userText User message to append to the conversation.  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.  
@param onToken Callback invoked for each generated text piece, or 0 for none.  
@param userData Caller pointer forwarded to onToken.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `userText as const string` |  | byref |
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |
| `byval` | `onToken as TokenCallback = 0` |  | byval |
| `byval` | `userData as any ptr = 0` |  | byval |

**Returns** `string` &mdash; The assistant reply text, or an empty string on refusal/failure.

<sub>inc/llama_fb.bi:381</sub>

### status

```freebasic
function status() returns(ChatStatus)
```

Returns the status of the last say() or generation operation.

**Returns** `ChatStatus` &mdash; A ChatStatus value describing the last turn outcome.

<sub>inc/llama_fb.bi:385</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this chat.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:389</sub>

### tokensUsed

```freebasic
function tokensUsed() returns(long)
```

Returns the number of tokens currently held in the KV cache.

**Returns** `long` &mdash; The current KV token position.

<sub>inc/llama_fb.bi:393</sub>

### tokensFree

```freebasic
function tokensFree() returns(long)
```

Returns the number of free tokens remaining in the context window.

**Returns** `long` &mdash; Remaining context capacity in tokens (never negative).

<sub>inc/llama_fb.bi:397</sub>

### reserve

```freebasic
function reserve() returns(long)
```

Returns the generation reserve configured for this chat.

**Returns** `long` &mdash; The reserve token count used by the budget check.

<sub>inc/llama_fb.bi:401</sub>

### saveSession

```freebasic
function saveSession(byref path as const string) returns(boolean)
```

Saves the KV state and token history to a llama.cpp session file.

  
On success records the saved token count for lastSessionTokenCount(). On failure returns false and sets lastError().  
@param path Destination file path for the session.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `path as const string` |  | byref |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:409</sub>

### loadSession

```freebasic
function loadSession(byref path as const string) returns(boolean)
```

Loads KV state and token history from a llama.cpp session file.

  
Restores the saved KV state, which includes the system prompt the session was saved with. A changed system prompt in code does not apply to a loaded session. Reconstruct the chat with the same system prompt and model before calling loadSession(). On failure returns false and sets lastError().  
@param path Session file path to load.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `path as const string` |  | byref |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:419</sub>

### lastSessionTokenCount

```freebasic
function lastSessionTokenCount() returns(long)
```

Returns the token count recorded by the last save or load operation.

**Returns** `long` &mdash; The saved or loaded session token count.

<sub>inc/llama_fb.bi:423</sub>

### messageCount

```freebasic
function messageCount() returns(long)
```

Returns the number of messages in the transcript.

**Returns** `long` &mdash; The transcript message count.

<sub>inc/llama_fb.bi:429</sub>

### messageRole

```freebasic
function messageRole(byval index as long) returns(string)
```

Returns the role of a transcript message.

@param index Zero-based message index.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `index as long` |  | byval |

**Returns** `string` &mdash; The role string, or an empty string if the index is out of range.

<sub>inc/llama_fb.bi:434</sub>

### messageContent

```freebasic
function messageContent(byval index as long) returns(string)
```

Returns the content of a transcript message.

@param index Zero-based message index.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `index as long` |  | byval |

**Returns** `string` &mdash; The message content, or an empty string if the index is out of range.

<sub>inc/llama_fb.bi:439</sub>

### appendMessage

```freebasic
function appendMessage(byref role as const string, byref content as const string) returns(boolean)
```

Appends a message to the transcript without generating a reply.

  
Used by tool runners to record tool responses. The message is stored in the transcript and will be included in the next prompt delta.  
@param role Message role (for example user, assistant, or tool).  
@param content Message text content.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `role as const string` |  | byref |
| `byref` | `content as const string` |  | byref |

**Returns** `boolean` &mdash; True on success.

<sub>inc/llama_fb.bi:448</sub>

### generateAssistantReply

```freebasic
function generateAssistantReply(byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) returns(string)
```

Generates an assistant reply from the current transcript without adding a user message.

  
Used by tool runners after appending a tool response message. On success appends the assistant reply to the transcript and sets status() to CHAT_OK. On budget exhaustion sets status() to CHAT_FULL. On error sets status() to CHAT_FAILED and sets lastError().  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.  
@param onToken Callback invoked for each generated text piece, or 0 for none.  
@param userData Caller pointer forwarded to onToken.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |
| `byval` | `onToken as TokenCallback = 0` |  | byval |
| `byval` | `userData as any ptr = 0` |  | byval |

**Returns** `string` &mdash; The assistant reply text, or an empty string on refusal/failure.

<sub>inc/llama_fb.bi:462</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:466</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the model handle used by this chat.

**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not initialized.

<sub>inc/llama_fb.bi:470</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary used by this chat.

**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not initialized.

<sub>inc/llama_fb.bi:474</sub>

### ensureMsgCap

```freebasic
function ensureMsgCap(byval need as long)
```

Ensures the transcript arrays can hold the requested number of messages.

@param need Required message capacity.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `need as long` |  | byval |

<sub>inc/llama_fb.bi:522</sub>

### ensureTokCap

```freebasic
function ensureTokCap(byval need as long)
```

Ensures the token history array can hold the requested number of tokens.

@param need Required token capacity.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `need as long` |  | byval |

<sub>inc/llama_fb.bi:525</sub>

### buildPrompt

```freebasic
function buildPrompt() returns(string)
```

Builds a prompt string from the current transcript.

**Returns** `string` &mdash; The formatted prompt text.

<sub>inc/llama_fb.bi:528</sub>

### tokenizeText

```freebasic
function tokenizeText(byref text as const string, byval addSpecial as boolean, byref outCount as long) returns(llama_token ptr)
```

Tokenizes text into a newly allocated token array.

@param text Text to tokenize.  
@param addSpecial Whether to add special tokens during tokenization.  
@param outCount Receives the number of tokens produced.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |
| `byval` | `addSpecial as boolean` |  | byval |
| `byref` | `outCount as long` |  | byref |

**Returns** `llama_token ptr` &mdash; A newly allocated token array, or null on failure.

<sub>inc/llama_fb.bi:534</sub>

### decodeTokens

```freebasic
function decodeTokens(byval toks as llama_token ptr, byval nTok as long, byval startPos as long) returns(boolean)
```

Decodes tokens into the chat context starting at a KV position.

@param toks Token array to decode.  
@param nTok Number of tokens to decode.  
@param startPos KV position of the first token.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `toks as llama_token ptr` |  | byval |
| `byval` | `nTok as long` |  | byval |
| `byval` | `startPos as long` |  | byval |

**Returns** `boolean` &mdash; True on success, false on decode failure.

<sub>inc/llama_fb.bi:540</sub>

### generate

```freebasic
function generate(byref settings as SamplerSettings, byval maxTokens as long, byval asciiOnly as boolean, byval onToken as TokenCallback, byval userData as any ptr, byref outText as string) returns(boolean)
```

Runs the token generation loop and accumulates the reply text.

@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate.  
@param asciiOnly When true, non-ASCII characters are filtered from output.  
@param onToken Callback invoked for each generated text piece, or 0 for none.  
@param userData Caller pointer forwarded to onToken.  
@param outText Receives the generated reply text.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long` |  | byval |
| `byval` | `asciiOnly as boolean` |  | byval |
| `byval` | `onToken as TokenCallback` |  | byval |
| `byval` | `userData as any ptr` |  | byval |
| `byref` | `outText as string` |  | byref |

**Returns** `boolean` &mdash; True on success, false on decode/generation failure.

<sub>inc/llama_fb.bi:549</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `llama_model ptr _model` | variable | Model handle used by this chat. |
| `as` | `const llama_vocab ptr _vocab` | variable | Vocabulary pointer for the model. |
| `as` | `string _err` | variable | Last error message. |
| `as` | `string _system` | variable | System prompt stored for this chat session. |
| `as` | `ChatStatus _status` | variable | Status of the last generation operation. |
| `as` | `long _nCtx` | variable | Configured context size. |
| `as` | `long _nBatch` | variable | Configured batch size. |
| `as` | `long _reserve` | variable | Reserved generation headroom in tokens. |
| `as` | `long _nPast` | variable | Number of tokens currently decoded in the KV cache. |
| `as` | `long _decodedMsgCount` | variable | Number of transcript messages already decoded into the KV cache. |
| `as` | `long _sessionTokens` | variable | Token count recorded by the last save or load operation. |
| `as` | `string ptr _roles` | variable | transcript Array of transcript role strings. |
| `as` | `string ptr _contents` | variable | Array of transcript content strings. |
| `as` | `long _msgCount` | variable | Number of messages in the transcript. |
| `as` | `long _msgCap` | variable | Allocated capacity of the transcript arrays. |
| `as` | `llama_token ptr _allToks` | variable | token history (for session save) Flat array of all tokens decoded during this chat. |
| `as` | `long _nAllTok` | variable | Number of tokens stored in _allToks. |
| `as` | `long _allTokCap` | variable | Allocated capacity of _allToks. |

---

## Type LlamaEmbedder

`inc/llama_fb.bi:562` &middot; package `llama_fb`

Computes text embeddings with a loaded GGUF embedding model.

  
The embedder supports two model profiles. The qwen3 profile is the default and uses last-token pooling with a query instruction prefix. The nomic profile uses mean pooling with search_document/search_query prefixes. Queries and documents are embedded differently and must not be mixed: use embedQuery()/embedQueryTo() for queries and embedDocument()/embedDocumentTo() for documents, and compare vectors produced with the same profile and model.  


### destructor

```freebasic
function destructor()
```

Destroys the embedder and frees the owned context and model.

<sub>inc/llama_fb.bi:568</sub>

### load

```freebasic
function load(byref path as const string, byval profileKind as EmbedProfileKind, byval nGpuLayers as long = - 1) returns(boolean)
```

Loads an embedding model file and creates its embedding context.

  
Applies the selected profile (pooling, context size, tokenization, and prefixes) before creating the context. On failure returns false and sets lastError().  
@param path Path to the GGUF embedding model file.  
@param profileKind Embedding profile to apply.  
@param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `path as const string` |  | byref |
| `byval` | `profileKind as EmbedProfileKind` |  | byval |
| `byval` | `nGpuLayers as long = - 1` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:579</sub>

### loadQwen3Default

```freebasic
function loadQwen3Default(byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Qwen3 embedding model, downloading it if missing.

  
Uses the qwen3 profile (EMBED_QWEN3). The model is stored under models/ and downloaded with curl when absent. On failure returns false and sets lastError().  
@param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `nGpuLayers as long = - 1` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:588</sub>

### loadNomicDefault

```freebasic
function loadNomicDefault(byval nGpuLayers as long = - 1) returns(boolean)
```

Loads the default Nomic embedding model, downloading it if missing.

  
Uses the nomic profile (EMBED_NOMIC). The model is stored under models/ and downloaded with curl when absent. On failure returns false and sets lastError().  
@param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `nGpuLayers as long = - 1` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:597</sub>

### embedDocument

```freebasic
function embedDocument(byref text as const string) returns(single ptr)
```

Embeds a document text and returns a newly allocated vector.

  
Applies the profile's document prefix, computes the embedding, and L2 normalizes it. The returned vector has embeddingSize() elements and must be freed by the caller with deallocate(). On failure returns null and sets lastError().  
@param text Document text to embed.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |

**Returns** `single ptr` &mdash; A newly allocated normalized vector, or null on failure.

<sub>inc/llama_fb.bi:607</sub>

### embedQuery

```freebasic
function embedQuery(byref text as const string) returns(single ptr)
```

Embeds a query text and returns a newly allocated vector.

  
Applies the profile's query prefix, computes the embedding, and L2 normalizes it. The returned vector has embeddingSize() elements and must be freed by the caller with deallocate(). On failure returns null and sets lastError(). Do not compare query vectors with document vectors produced by a different profile or embedding convention.  
@param text Query text to embed.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |

**Returns** `single ptr` &mdash; A newly allocated normalized vector, or null on failure.

<sub>inc/llama_fb.bi:618</sub>

### embedDocumentTo

```freebasic
function embedDocumentTo(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Embeds a document text into a caller-provided buffer.

  
Applies the profile's document prefix and writes an L2-normalized vector. On failure returns false and sets lastError().  
@param text Document text to embed.  
@param outVec Caller-allocated buffer that holds at least embeddingSize() singles.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |
| `byval` | `outVec as single ptr` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:627</sub>

### embedQueryTo

```freebasic
function embedQueryTo(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Embeds a query text into a caller-provided buffer.

  
Applies the profile's query prefix and writes an L2-normalized vector. On failure returns false and sets lastError().  
@param text Query text to embed.  
@param outVec Caller-allocated buffer that holds at least embeddingSize() singles.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |
| `byval` | `outVec as single ptr` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:636</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this embedder.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:640</sub>

### embeddingSize

```freebasic
function embeddingSize() returns(long)
```

Returns the embedding vector dimension.

**Returns** `long` &mdash; The number of single values in each embedding vector.

<sub>inc/llama_fb.bi:644</sub>

### handle

```freebasic
function handle() returns(llama_context ptr)
```

Returns the underlying llama_context handle.

**Returns** `llama_context ptr` &mdash; The raw context pointer, or null if not initialized.

<sub>inc/llama_fb.bi:648</sub>

### model

```freebasic
function model() returns(llama_model ptr)
```

Returns the underlying llama_model handle.

**Returns** `llama_model ptr` &mdash; The raw model pointer, or null if not loaded.

<sub>inc/llama_fb.bi:652</sub>

### vocab

```freebasic
function vocab() returns(const llama_vocab ptr)
```

Returns the vocabulary associated with the embedding model.

**Returns** `const llama_vocab ptr` &mdash; The raw vocabulary pointer, or null if not loaded.

<sub>inc/llama_fb.bi:656</sub>

### profile

```freebasic
function profile() returns(EmbedProfileKind)
```

Returns the active embedding profile.

**Returns** `EmbedProfileKind` &mdash; The selected EmbedProfileKind value.

<sub>inc/llama_fb.bi:660</sub>

### embedOne

```freebasic
function embedOne(byref text as const string, byval outVec as single ptr) returns(boolean)
```

Computes an embedding for prepared text into a caller buffer.

@param text Prefixed text to embed.  
@param outVec Caller-allocated buffer that holds at least embeddingSize() singles.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `text as const string` |  | byref |
| `byval` | `outVec as single ptr` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:692</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `llama_context ptr _ctx` | variable | Owned llama_context handle. |
| `as` | `const llama_vocab ptr _vocab` | variable | Vocabulary pointer for the embedding model. |
| `as` | `string _err` | variable | Last error message. |
| `as` | `long _nEmbd` | variable | Embedding vector dimension. |
| `as` | `EmbedProfileKind _profile` | variable | Active embedding profile. |
| `as` | `long _poolingType` | variable | Pooling type selected by the profile. |
| `as` | `long _nCtx` | variable | Context size selected by the profile. |
| `as` | `boolean _addSpecial` | variable | Whether to add special tokens during tokenization. |
| `as` | `boolean _appendEos` | variable | Whether to append an EOS token before embedding. |
| `as` | `string _docPrefix` | variable | Prefix prepended to document text. |
| `as` | `string _queryPrefix` | variable | Prefix prepended to query text. |

---

## Type LlamaToolDef

`inc/llama_fb.bi:723` &middot; package `llama_fb`

Describes one registered tool and its handler.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `string name` | variable | Tool name used for dispatch. |
| `as` | `string description` | variable | Human-readable tool description. |
| `as` | `string paramsJson` | variable | JSON schema object string describing tool parameters. |
| `as` | `LlamaToolHandler handler` | variable | Handler invoked when this tool is dispatched. |
| `as` | `any ptr userData` | variable | Caller-supplied pointer passed to the handler. |

---

## Type LlamaToolCall

`inc/llama_fb.bi:737` &middot; package `llama_fb`

Parsed tool call extracted from model output.

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `boolean ok` | variable | True when a tool call was parsed successfully. |
| `as` | `string name` | variable | Parsed tool name. |
| `as` | `string argsJson` | variable | Normalized JSON object string of tool arguments. |
| `as` | `string raw` | variable | Original model output that was parsed. |

---

## Type LlamaTools

`inc/llama_fb.bi:754` &middot; package `llama_fb`

Registers tool handlers and runs a parse/dispatch tool loop.

  
The tag call format is primary (<tool_call> with <function=name> and <parameter=name> blocks). JSON-shaped calls are also accepted as a fallback. dispatch() runs a registered handler by name and returns an error string for unknown tools or invalid calls without ending the program.  


### destructor

```freebasic
function destructor()
```

Destroys the tool registry and frees its storage.

<sub>inc/llama_fb.bi:760</sub>

### add

```freebasic
function add(byref toolName as const string, byref description as const string, byref paramsJson as const string, byval handler as LlamaToolHandler, byval userData as any ptr = 0) returns(boolean)
```

Registers a tool definition and handler.

  
On failure returns false and sets lastError() (for example when handler is null).  
@param toolName Tool name the model will call.  
@param description Human-readable description of the tool.  
@param paramsJson JSON schema object string for the tool parameters.  
@param handler Function to invoke when the tool is dispatched.  
@param userData Caller pointer forwarded to the handler.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `toolName as const string` |  | byref |
| `byref` | `description as const string` |  | byref |
| `byref` | `paramsJson as const string` |  | byref |
| `byval` | `handler as LlamaToolHandler` |  | byval |
| `byval` | `userData as any ptr = 0` |  | byval |

**Returns** `boolean` &mdash; True on success, false on failure.

<sub>inc/llama_fb.bi:772</sub>

### count

```freebasic
function count() returns(long)
```

Returns the number of registered tools.

**Returns** `long` &mdash; The registered tool count.

<sub>inc/llama_fb.bi:776</sub>

### lastError

```freebasic
function lastError() returns(string)
```

Returns the last error message recorded by this tool registry.

**Returns** `string` &mdash; The error string, or an empty string when no error is recorded.

<sub>inc/llama_fb.bi:780</sub>

### definitionsJson

```freebasic
function definitionsJson() returns(string)
```

Builds a JSON array describing the registered tools.

  
The array is suitable for prompt injection. Each entry contains the tool name, description, and parameters schema object.  


**Returns** `string` &mdash; A JSON array string, or "[]" when no tools are registered.

<sub>inc/llama_fb.bi:787</sub>

### parseToolCall

```freebasic
function parseToolCall(byref modelOutput as const string) returns(LlamaToolCall)
```

Parses a tool call from model output.

  
Tries the tag format first (<tool_call> / <function=name> / parameter blocks) and falls back to a JSON object with name and arguments fields. Returns a LlamaToolCall with ok set to false when no call can be parsed.  
@param modelOutput Raw model output text to inspect.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `modelOutput as const string` |  | byref |

**Returns** `LlamaToolCall` &mdash; The parsed tool call result.

<sub>inc/llama_fb.bi:796</sub>

### dispatch

```freebasic
function dispatch(byref tc as const LlamaToolCall) returns(string)
```

Dispatches a parsed tool call to the matching registered handler.

  
Runs the handler by name and returns its result string. For an invalid call, unknown tool, or missing handler, returns an error string and sets lastError() without ending the program.  
@param tc Parsed tool call to dispatch.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `tc as const LlamaToolCall` |  | byref |

**Returns** `string` &mdash; The handler result, or an error string.

<sub>inc/llama_fb.bi:805</sub>

### runTools

```freebasic
function runTools(byref chat as LlamaChat, byref settings as SamplerSettings, byval maxTokens as long = 256, byval maxRounds as long = 4, byval asciiOnly as boolean = false) returns(string)
```

Runs a tool-call loop on a chat until a non-tool reply is produced.

  
Parses the latest assistant reply in the chat. When it is a tool call, the call is dispatched, the tool result is appended to the chat as a user message containing a <tool_response> block, and a new assistant reply is generated. The loop stops when the reply is not a tool call, when maxRounds is reached, or when chat status becomes CHAT_FULL or CHAT_FAILED. Returns the final assistant text.  
@param chat Chat session to drive. The last assistant message is inspected first.  
@param settings Sampling and grammar settings for generation.  
@param maxTokens Maximum number of tokens to generate per reply.  
@param maxRounds Maximum number of tool dispatch rounds.  
@param asciiOnly When true, non-ASCII characters are filtered from output.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byref` | `chat as LlamaChat` |  | byref |
| `byref` | `settings as SamplerSettings` |  | byref |
| `byval` | `maxTokens as long = 256` |  | byval |
| `byval` | `maxRounds as long = 4` |  | byval |
| `byval` | `asciiOnly as boolean = false` |  | byval |

**Returns** `string` &mdash; The final assistant reply text.

<sub>inc/llama_fb.bi:821</sub>

### lastToolCallCount

```freebasic
function lastToolCallCount() returns(long)
```

Returns the number of tool invocations performed by the last runTools() call.

**Returns** `long` &mdash; The tool call count from the most recent runTools() execution.

<sub>inc/llama_fb.bi:825</sub>

### ensureCap

```freebasic
function ensureCap(byval need as long)
```

Ensures the tool definition array can hold the requested number of tools.

@param need Required tool capacity.

| Parameter | Type | Direction | Description |
|---|---|---|---|
| `byval` | `need as long` |  | byval |

<sub>inc/llama_fb.bi:841</sub>

### Fields and constants

| Name | Type | Kind | Description |
|---|---|---|---|
| `as` | `long _count` | variable | Number of registered tools. |
| `as` | `long _cap` | variable | Allocated capacity of the tool definition array. |
| `as` | `string _err` | variable | Last error message. |
| `as` | `long _lastCallCount` | variable | Tool invocation count from the last runTools() call. |

