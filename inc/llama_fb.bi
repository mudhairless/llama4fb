#pragma once

#include once "llama.bi"

'' llama_fb.bi - high-level FreeBASIC wrapper around llama.cpp (KRAFTON raon fork).
''
'' Error handling: methods return boolean success (or a status enum where noted).
'' On failure, inspect lastError() on the object. The wrapper never prints and
'' never calls end. Raw C handles are exposed as read-only properties.
''
'' Linking: this header declares #inclib for llama_fb, fbejson, and fbebase64.
'' Build lib/libllama_fb.a with `make` (or build_lib.bat on Windows) and add
'' -p lib/ and -p vendor/fbejson/lib (or build-windows) on the fbc line.
'' Do not add -l flags for these libraries yourself.

#inclib "llama_fb"
#inclib "fbejson"
#inclib "fbebase64"

namespace llama_fb

    '' ---- status / policy enums ----

    enum SeedPolicy
        SEED_VARYING = 0    '' default: use LLAMA_DEFAULT_SEED (sampler draws fresh)
        SEED_FIXED = 1      '' use the seed value supplied in SamplerSettings.seed
    end enum

    enum ChatStatus
        CHAT_OK = 0
        CHAT_FULL = 1
        CHAT_FAILED = 2
    end enum

    enum EmbedProfileKind
        EMBED_QWEN3 = 0
        EMBED_NOMIC = 1
    end enum

    '' ---- sampler settings ----
    '' Penalties are constructed inside the wrapper using the fork's signature
    '' (n_vocab is supplied by the wrapper, never by the caller).

    type SamplerSettings
        as long   topK
        as single topP
        as long   topPMinKeep
        as single temp
        as long   penaltyLastN
        as single penaltyRepeat
        as single penaltyFreq
        as single penaltyPresent
        as SeedPolicy seedMode
        as ulong  seed
        as zstring ptr grammarStr   '' GBNF grammar; null/empty = no grammar
        as zstring ptr grammarRoot  '' grammar root rule; defaults to "root" when grammar is set
    end type

    declare function cardGeneral() as SamplerSettings
    declare function cardAgentic() as SamplerSettings
    declare function villageProse() as SamplerSettings
    declare function customSettings() as SamplerSettings  '' neutral starting point

    '' ---- forward declarations ----
    type LlamaContext as LlamaContextObj

    '' ---- model ----

    type LlamaModel
        public:
            declare constructor()
            declare destructor()

            '' Load a GGUF model. nGpuLayers defaults to -1 (all layers on GPU).
            declare function load(byref path as const string, byval nGpuLayers as long = -1) as boolean

            '' Load the default Raon model (models/raon-1-nano-Q4_K_M.gguf).
            '' Downloads it if missing (same source as hello_llama). Requires curl.
            declare function loadDefault(byval nGpuLayers as long = -1) as boolean

            '' Create a context on this model (defaults 2048 / 512). Caller must delete.
            declare function createContext(byval nCtx as long = 2048, byval nBatch as long = 512) as LlamaContext ptr

            declare function lastError() as string

            '' Read-only properties.
            declare property handle() as llama_model ptr
            declare property vocab() as const llama_vocab ptr
            declare property embeddingSize() as long

        private:
            as llama_model ptr      _model
            as const llama_vocab ptr _vocab
            as string               _err
            as boolean              _owns
    end type

    '' ---- token streaming callback ----
    '' Called for each generated text piece during streaming.
    type TokenCallback as sub(byval tokenText as const zstring ptr, byval userData as any ptr)

    '' ---- context (one-shot ask) ----

    type LlamaContextObj
        public:
            declare constructor()
            declare destructor()

            '' Initialize from a loaded model. Defaults: nCtx=2048, nBatch=512.
            declare function init(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) as boolean

            '' One-shot generation. Clears KV/memory before each call.
            '' Returns the assistant reply (empty string on failure; check lastError()).
            declare function ask(byref systemPrompt as const string, byref userPrompt as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false) as string

            '' Streaming variant. onToken is called for each generated text piece.
            '' onToken may be null (equivalent to ask()).
            declare function askStream(byref systemPrompt as const string, byref userPrompt as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) as string

            declare function lastError() as string
            declare function tokensUsed() as long

            declare property handle() as llama_context ptr
            declare property model() as llama_model ptr
            declare property vocab() as const llama_vocab ptr

        private:
            as llama_context ptr     _ctx
            as llama_model ptr       _model
            as const llama_vocab ptr _vocab
            as string                _err
            as long                  _tokensUsed
            as long                  _nCtx
            as long                  _nBatch

            declare function decodePrompt(byval toks as llama_token ptr, byval nTok as long) as boolean
    end type

    '' Convenience: allocate and init a context on the heap. Caller must delete.
    declare function createContext(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) as LlamaContext ptr

    '' ---- chat (continuing context) ----
    ''
    '' One LlamaContext is kept for the whole conversation. The full transcript
    '' is held internally and re-decoded as needed. The context fills honestly:
    '' say() returns CHAT_FULL when there is not enough budget for the next turn.
    ''
    '' saveSession / loadSession persist the KV state and token history to a
    '' llama.cpp session file. CAVEAT: the original system prompt is NOT stored
    '' in the session file by the wrapper; on load you must reconstruct the chat
    '' with the same system prompt (and model) before calling loadSession().
    '' The token counts reported by save and load will match when the same token
    '' history is restored.

    type LlamaChat
        public:
            declare constructor()
            declare destructor()

            '' Initialize a continuing chat. ctxSize defaults to 8192, reserve to 256.
            declare function init(byref model as LlamaModel, byref systemPrompt as const string, byval ctxSize as long = 8192, byval nBatch as long = 512, byval reserveTokens as long = 256) as boolean

            '' Send a user turn and generate a reply. Appends to the transcript on success.
            declare function say(byref userText as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false) as string

            '' Streaming variant of say().
            declare function sayStream(byref userText as const string, byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) as string

            '' Last say() status.
            declare function status() as ChatStatus
            declare function lastError() as string

            declare function tokensUsed() as long
            declare function tokensFree() as long
            declare function reserve() as long

            '' Session persistence. See caveat above.
            declare function saveSession(byref path as const string) as boolean
            declare function loadSession(byref path as const string) as boolean
            declare function lastSessionTokenCount() as long

            '' Transcript access (for tool runner / inspection).
            declare function messageCount() as long
            declare function messageRole(byval index as long) as string
            declare function messageContent(byval index as long) as string

            '' Append a message without generating (used by tool runner).
            declare function appendMessage(byref role as const string, byref content as const string) as boolean

            '' Generate an assistant reply from the current transcript without adding a user message.
            '' Used by tool runners after appending a tool/tool_response message.
            declare function generateAssistantReply(byref settings as SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0) as string

            declare property handle() as llama_context ptr
            declare property model() as llama_model ptr
            declare property vocab() as const llama_vocab ptr

        private:
            as llama_context ptr     _ctx
            as llama_model ptr       _model
            as const llama_vocab ptr _vocab
            as string                _err
            as string                _system
            as ChatStatus            _status
            as long                  _nCtx
            as long                  _nBatch
            as long                  _reserve
            as long                  _nPast          '' tokens currently in KV (prompt prefix decoded)
            as long                  _decodedMsgCount
            as long                  _sessionTokens

            '' transcript
            as string ptr _roles
            as string ptr _contents
            as long       _msgCount
            as long       _msgCap

            '' token history (for session save)
            as llama_token ptr _allToks
            as long            _nAllTok
            as long            _allTokCap

            declare sub ensureMsgCap(byval need as long)
            declare sub ensureTokCap(byval need as long)
            declare function buildPrompt() as string
            declare function tokenizeText(byref text as const string, byval addSpecial as boolean, byref outCount as long) as llama_token ptr
            declare function decodeTokens(byval toks as llama_token ptr, byval nTok as long, byval startPos as long) as boolean
            declare function generate(byref settings as SamplerSettings, byval maxTokens as long, byval asciiOnly as boolean, byval onToken as TokenCallback, byval userData as any ptr, byref outText as string) as boolean
    end type

    '' ---- embedder ----

    type LlamaEmbedder
        public:
            declare constructor()
            declare destructor()

            '' Load an embedding model with a named profile.
            declare function load(byref path as const string, byval profileKind as EmbedProfileKind, byval nGpuLayers as long = -1) as boolean

            '' Convenience loaders for the built-in profiles (download if missing).
            declare function loadQwen3Default(byval nGpuLayers as long = -1) as boolean
            declare function loadNomicDefault(byval nGpuLayers as long = -1) as boolean

            '' Embed a document/query text. Returns a newly allocated float vector of embeddingSize().
            '' Caller must deallocate(). The vector is L2-normalized.
            declare function embedDocument(byref text as const string) as single ptr
            declare function embedQuery(byref text as const string) as single ptr

            '' Embed into a caller-provided buffer (must hold embeddingSize() singles).
            declare function embedDocumentTo(byref text as const string, byval outVec as single ptr) as boolean
            declare function embedQueryTo(byref text as const string, byval outVec as single ptr) as boolean

            declare function lastError() as string
            declare function embeddingSize() as long

            declare property handle() as llama_context ptr
            declare property model() as llama_model ptr
            declare property vocab() as const llama_vocab ptr
            declare property profile() as EmbedProfileKind

        private:
            as llama_model ptr       _model
            as llama_context ptr     _ctx
            as const llama_vocab ptr _vocab
            as string                _err
            as long                  _nEmbd
            as EmbedProfileKind      _profile
            as long                  _poolingType
            as long                  _nCtx
            as boolean               _addSpecial
            as boolean               _appendEos
            as string                _docPrefix
            as string                _queryPrefix

            declare function embedOne(byref text as const string, byval outVec as single ptr) as boolean
    end type

    '' Cosine similarity of two L2-normalized vectors of length n. (Dot product.)
    declare function cosine(byval a as const single ptr, byval b as const single ptr, byval n as long) as single

    '' ---- minimal tool runner ----
    ''
    '' Handlers validate their own arguments. The wrapper only parses the tool
    '' call and dispatches. runTools() parses the model's tag format first
    '' (<tool_call> / <function=name> / <parameter=name>...</parameter> blocks),
    '' then falls back to a JSON {"name":...,"arguments":...} shape.

    type LlamaToolHandler as function(byval argsJson as const zstring ptr, byval userData as any ptr) as string

    type LlamaToolDef
        as string name
        as string description
        as string paramsJson   '' JSON schema object for parameters
        as LlamaToolHandler handler
        as any ptr userData
    end type

    type LlamaToolCall
        as boolean ok
        as string  name
        as string  argsJson   '' normalized JSON object
        as string  raw
    end type

    type LlamaTools
        public:
            declare constructor()
            declare destructor()

            '' Register a tool. paramsJson is a JSON schema string (object).
            declare function add(byref toolName as const string, byref description as const string, byref paramsJson as const string, byval handler as LlamaToolHandler, byval userData as any ptr = 0) as boolean

            declare function count() as long
            declare function lastError() as string

            '' Build the tool-definition JSON array (fbejson) for prompt injection.
            declare function definitionsJson() as string

            '' Parse a tool call from model output. Tag format first, JSON fallback.
            declare function parseToolCall(byref modelOutput as const string) as LlamaToolCall

            '' Dispatch a parsed call to the matching handler. Returns handler result.
            '' On unknown tool / no handler, returns an error string (does not call end).
            declare function dispatch(byref tc as const LlamaToolCall) as string

            '' Run a tool loop on a chat: generate, parse, dispatch, append tool
            '' response, repeat up to maxRounds. Returns the final assistant text
            '' (the first reply that is not a tool call, or the last reply).
            declare function runTools(byref chat as LlamaChat, byref settings as SamplerSettings, byval maxTokens as long = 256, byval maxRounds as long = 4, byval asciiOnly as boolean = false) as string

            '' Number of tool invocations performed during the last runTools().
            declare function lastToolCallCount() as long

        private:
            as LlamaToolDef ptr _defs
            as long             _count
            as long             _cap
            as string           _err
            as long             _lastCallCount

            declare sub ensureCap(byval need as long)
    end type

end namespace
