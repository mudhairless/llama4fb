#pragma once

#include once "llama.bi"

'' High-level FreeBASIC wrapper around llama.cpp (KRAFTON raon fork).
''
'' The wrapper loads GGUF models, runs one-shot prompts, keeps continuing chats,
'' computes embeddings, and dispatches model-requested tool calls. Error handling
'' is uniform: fallible calls return false or a failure status and record a message
'' that can be read with lastError() on the object. The wrapper never prints and
'' never ends the program. Raw C handles are exposed as read-only properties for
'' advanced use. Handles are borrowed, non-owning views: they are valid only while the
'' wrapper object that returned them still owns the resource, and the caller must not
'' free or close them.
''
'' Lifetime: the owning types (LlamaModel, LlamaContext, LlamaChat,
'' LlamaEmbedder, LlamaTools) release their llama.cpp resources from their
'' destructors. An owning instance kept in a module-level (shared/global)
'' variable must not still hold resources at program end, because a global's
'' destructor runs during runtime shutdown after the backend may already be torn
'' down; freeing a model then can crash (observed with the CUDA backend in
'' animal_tank). The recommended pattern for a global is a pointer: new during
'' initialization, delete during the program's own cleanup, and delete contexts
'' before the model they were created from.
''
'' Build lib/libllama_fb.a with make (or build_lib.bat on Windows) and add -p lib/
'' and -p vendor/fbejson/lib (or build-windows) on the fbc command line. Do not add
'' -l llama_fb yourself; this header declares #inclib for llama_fb.

#inclib "llama_fb"

'' Public API for the llama_fb wrapper.
''
'' Lifetime: the owning types (LlamaModel, LlamaContext, LlamaChat,
'' LlamaEmbedder, LlamaTools) release their llama.cpp resources from their
'' destructors. An owning instance kept in a module-level (shared/global)
'' variable must not still hold resources at program end, because a global's
'' destructor runs during runtime shutdown after the backend may already be torn
'' down; freeing a model then can crash (observed with the CUDA backend in
'' animal_tank). The recommended pattern for a global is a pointer: new during
'' initialization, delete during the program's own cleanup, and delete contexts
'' before the model they were created from.
namespace llama_fb

    '' ---- status / policy enums ----

    '' Controls how the sampler seed is chosen when a sampler chain is built.
    enum SeedPolicy
        '' Use LLAMA_DEFAULT_SEED so the sampler draws fresh tokens on each run.
        '' This is the default because a fixed seed would make a sampler replay
        '' identical output after a reset.
        SEED_VARYING = 0
        '' Use the explicit seed value stored in SamplerSettings.seed.
        SEED_FIXED = 1
    end enum

    '' Outcome of a continuing chat turn.
    enum ChatStatus
        '' The last turn completed and the reply is ready.
        CHAT_OK = 0
        '' The context budget is exhausted; the turn was refused cleanly and no
        '' context overflow occurred.
        CHAT_FULL = 1
        '' The turn failed because of an initialization, tokenization, decode, or
        '' generation error. Inspect lastError() for details.
        CHAT_FAILED = 2
    end enum

    '' Reason the most recent LlamaContext ask() or askStream() call ended.
    enum FinishReason
        '' No successful generation yet, or the last call failed.
        FINISH_NONE = 0
        '' The model emitted its end-of-generation token.
        FINISH_EOS = 1
        '' The token cap ended generation.
        FINISH_MAX_TOKENS = 2
        '' The streaming callback returned false to stop generation.
        FINISH_STOPPED = 3
        '' A configured stop sequence was found in the accumulated output.
        FINISH_STOP_SEQUENCE = 4
    end enum

    '' Selects the embedding model profile and its prompt/pooling conventions.
    enum EmbedProfileKind
        '' Qwen3 embedding profile (default). Uses last-token pooling, no special
        '' tokens, appends EOS, and prefixes queries with an instruction line.
        EMBED_QWEN3 = 0
        '' Nomic embedding profile. Uses mean pooling, adds special tokens, does
        '' not append EOS, and prefixes text with search_document/search_query.
        EMBED_NOMIC = 1
    end enum

    '' ---- sampler settings ----
    '' Penalties are constructed inside the wrapper using the fork's signature
    '' (n_vocab is supplied by the wrapper, never by the caller).

    '' Sampling and grammar parameters used to build a llama.cpp sampler chain.
    ''
    '' The wrapper supplies the model vocabulary size when constructing penalties,
    '' so callers never pass n_vocab. Obtain a ready-to-use record from
    '' SamplerSettings.general(), SamplerSettings.agentic(), or SamplerSettings.custom()
    '' and then adjust fields as needed.
    ''
    '' Factory values (from source):
    '' - general() (Raon card, general row): temp 0.1, topK 40, topP 0.9,
    ''   topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0,
    ''   penaltyPresent 1.5, seedMode SEED_VARYING.
    '' - agentic() (Raon card, tool-use row): temp 1.0, topK 40, topP 0.9,
    ''   topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0, penaltyFreq 0.0,
    ''   penaltyPresent 0.0, seedMode SEED_VARYING.
    '' - custom() is the neutral baseline the other two build on: temp 0.7,
    ''   topK 40, topP 0.9, topPMinKeep 1, penaltyLastN 64, penaltyRepeat 1.0,
    ''   penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.
    type SamplerSettings
        '' Maximum number of top tokens considered (top-k). Default 40.
        topK as long
        '' Cumulative probability cutoff for nucleus sampling (top-p). Default 0.9.
        topP as single
        '' Minimum tokens to keep during top-p sampling. Default 1.
        topPMinKeep as long
        '' Sampling temperature. Higher values produce more varied output.
        temp as single
        '' Number of recent tokens considered by the repetition penalty. Default 64.
        penaltyLastN as long
        '' Multiplicative repetition penalty. 1.0 disables it.
        penaltyRepeat as single
        '' Frequency penalty applied to repeated tokens. 0.0 disables it.
        penaltyFreq as single
        '' Presence penalty applied to tokens that already appeared. 0.0 disables it.
        penaltyPresent as single
        '' Seed selection policy. Defaults to SEED_VARYING.
        seedMode as SeedPolicy
        '' Seed value used only when seedMode is SEED_FIXED.
        seed as ulong
        '' GBNF grammar text, empty to disable grammar constraints.
        grammarStr as string
        '' Grammar root rule name, empty meaning "root".
        grammarRoot as string
        '' Stop sequence. Empty means disabled. When non-empty, generation ends as a
        '' successful completion as soon as this exact text appears in the accumulated
        '' result: the returned text is truncated at the start of the match so the stop
        '' text never appears in the returned text and never enters a chat transcript.
        '' The token that completed the match is counted like the callback-stop path.
        '' For LlamaContext.ask()/askStream() this sets finishReason() to
        '' FINISH_STOP_SEQUENCE; chat calls still report CHAT_OK and finalize the
        '' truncated reply as the assistant turn.
        '' Streaming caveat: the piece that completes the match is not delivered to the
        '' token callback. A stop sequence split across pieces can leak its first
        '' fragment to the callback in an earlier piece; the returned text is always
        '' truncated cleanly regardless.
        '' Example (stop at the first newline): settings.stopOn = !"\n"
        stopOn as string

        '' Loads GBNF grammar text from a file into this settings record.
        ''
        '' On success reads the whole file into grammarStr and sets grammarRoot to
        '' rootName (an empty rootName keeps the default-root behavior, meaning "root").
        '' On any failure (missing, unreadable, or empty file) returns false and leaves
        '' grammarStr and grammarRoot exactly as they were, so a failed load never
        '' clobbers a working configuration.
        '' @param path Path to a .gbnf grammar file.
        '' @param rootName Grammar root rule name; empty means "root".
        '' @return True on success, false on failure.
        declare function loadGrammarFile(byref path as const string, byref rootName as const string = "") as boolean

        '' Returns the Raon card general-purpose preset.
        ''
        '' Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.1, penaltyLastN 64,
        '' penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 1.5, seedMode SEED_VARYING.
        '' Source: Raon model card, general row.
        '' @return A SamplerSettings record configured for general chat and prose.
        declare static function general() as SamplerSettings

        '' Returns the Raon card tool-use (agentic) preset.
        ''
        '' Values: topK 40, topP 0.9, topPMinKeep 1, temp 1.0, penaltyLastN 64,
        '' penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.
        '' Source: Raon model card, tool-use row.
        '' @return A SamplerSettings record configured for structured tool-style replies.
        declare static function agentic() as SamplerSettings

        '' Returns a neutral baseline preset for custom tuning.
        ''
        '' Values: topK 40, topP 0.9, topPMinKeep 1, temp 0.7, penaltyLastN 64,
        '' penaltyRepeat 1.0, penaltyFreq 0.0, penaltyPresent 0.0, seedMode SEED_VARYING.
        '' Source: neutral wrapper baseline (no grammar, varying seed).
        '' @return A SamplerSettings record with no grammar and default seed policy.
        declare static function custom() as SamplerSettings
    end type

    '' ---- forward declarations ----
    '' Forward declaration that binds the public LlamaContext name to LlamaContextObj.
    type LlamaContext as LlamaContextObj

    '' ---- model ----

    '' Loads and owns a GGUF model and its vocabulary.
    ''
    '' A model can be shared by contexts and embedders created from it. Load a model
    '' before creating contexts. On failure, load and loadDefault return false and
    '' record the reason in lastError(). For module-level (shared/global) lifetime,
    '' see the Lifetime note in the header overview.
    type LlamaModel
        public:
            '' Constructs an empty model wrapper with no loaded model.
            declare constructor()

            '' Destroys the wrapper and frees the owned model handle, if any.
            declare destructor()

            '' Loads a GGUF model from a file path.
            ''
            '' Any previously loaded model owned by this object is freed first. On
            '' success the model and vocabulary handles become available through
            '' handle() and vocab(). On failure returns false and sets lastError().
            '' @param path Path to the GGUF model file.
            '' @param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.
            '' @return True on success, false on failure.
            declare function load(byref path as const string, byval nGpuLayers as long = -1) as boolean

            '' Loads the default Raon model. The model will be downloaded if not present at the specified path.
            ''
            '' The download uses curl and requires network access. On failure returns false and sets
            '' lastError().
            '' @param modelPath Path to the GGUF model file.
            '' @param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.
            '' @return True on success, false on failure.
            declare function loadDefault(byref modelPath as const string = "models/raon-1-nano-Q4_K_M.gguf", byval nGpuLayers as long = -1) as boolean

            '' Creates a new one-shot context backed by this model.
            ''
            '' The returned context is heap-allocated and initialized; the caller must
            '' delete it when finished. On failure returns null and sets lastError() on
            '' this model to the context error.
            '' @param nCtx Context size in tokens.
            '' @param nBatch Batch size used for prompt decoding.
            '' @return A new LlamaContext pointer, or null on failure.
            declare function createContext(byval nCtx as long = 2048, byval nBatch as long = 512) as LlamaContext ptr

            '' Returns the last error message recorded by this model.
            '' @return The error string, or an empty string when no error is recorded.
            declare function lastError() as string

            '' Read-only properties.

            '' Returns the underlying llama_model handle.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' LlamaModel owns the loaded model, and the caller must not free it.
            '' @return The raw model pointer, or null if no model is loaded.
            declare property handle() as llama_model ptr

            '' Returns the vocabulary associated with the loaded model.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' LlamaModel owns the loaded model, and the caller must not free it.
            '' @return The raw vocabulary pointer, or null if no model is loaded.
            declare property vocab() as const llama_vocab ptr

            '' Returns the embedding dimension of the loaded model.
            '' @return The embedding size, or 0 if no model is loaded.
            declare property embeddingSize() as long

            '' Returns the number of tokens a text produces with this model's vocabulary.
            ''
            '' Uses the same tokenization flags as ask()/askStream() (special tokens added
            '' and parsed). No token array is exposed. On failure, including an unloaded
            '' model, returns -1 and sets lastError().
            '' @param text Text to tokenize.
            '' @param addSpecial When true, add special tokens during tokenization.
            '' @return The token count, or -1 on failure.
            declare function tokenCount(byref text as const string, byval addSpecial as boolean = true) as long

        private:
            '' Owned llama_model handle.
            _model as llama_model ptr
            '' Vocabulary pointer for the loaded model.
            _vocab as const llama_vocab ptr
            '' Last error message.
            _err as string

            '' Non-copyable: owns a llama_model handle.
            declare constructor(byref as const LlamaModel)
            '' Non-copyable assignment operator.
            declare operator let(byref as const LlamaModel)
    end type

    '' ---- token streaming callback ----
    '' Receives one generated text piece during streaming generation.
    ''
    '' The callback is invoked for each decoded text fragment in order. The tokenText
    '' pointer is valid only for the duration of the call. Return true to continue
    '' generation, or false to stop it. Stopping is not an error: the streaming call
    '' returns its normal success result with the text accumulated so far.
    '' @param tokenText Null-terminated text fragment for the generated token piece.
    '' @param userData Caller-supplied pointer passed through from the ask/say call.
    '' @return True to continue generation, false to stop it.
    type TokenCallback as function(byval tokenText as const zstring ptr, byval userData as any ptr) as boolean

    '' ---- context (one-shot ask) ----

    '' Runs one-shot prompt/response generation against a loaded model.
    ''
    '' Each ask() or askStream() call clears the KV/memory before decoding the prompt,
    '' so calls are independent. Thinking mode is off by default and that is deliberate:
    '' the wrapper pre-fills an empty think block so the model answers directly.
    type LlamaContextObj
        public:
            '' Constructs an empty context wrapper with no llama_context.
            declare constructor()

            '' Destroys the wrapper and frees the owned llama_context, if any.
            declare destructor()

            '' Initializes this context from a loaded model.
            ''
            '' Any previously owned context is freed first. On failure returns false,
            '' sets lastError(), and leaves handle(), model(), and vocab() null. Also
            '' resets tokensUsed() and finishReason().
            '' @param model A loaded model to create the context from.
            '' @param nCtx Context size in tokens.
            '' @param nBatch Batch size used for prompt decoding.
            '' @return True on success, false on failure.
            declare function init(byref model as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) as boolean

            '' Generates a one-shot assistant reply for a system and user prompt.
            ''
            '' Clears KV/memory before each call. The prompt is formatted with ChatML
            '' markers and an empty think block. The prompt token count plus maxTokens
            '' must fit the context size; if not, the call fails, sets lastError() with
            '' the prompt token count, maxTokens, and context size, and leaves outText
            '' empty. On success returns true and writes the reply to outText. On
            '' failure returns false, sets lastError(), and writes any partial text
            '' produced before the failure to outText. The finish reason for the call
            '' can be read with finishReason().
            '' @param systemPrompt System instruction for the turn.
            '' @param userPrompt User message for the turn.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param outText Receives the assistant reply text (partial on failure).
            '' @return True on success, false on failure.
            declare function ask(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) as boolean

            '' Generates a one-shot assistant reply and streams pieces to a callback.
            ''
            '' Behaves like ask() but invokes onToken for each generated text piece.
            '' Passing a null callback is equivalent to ask(). The prompt token count
            '' plus maxTokens must fit the context size; if not, the call fails, sets
            '' lastError() with the prompt token count, maxTokens, and context size,
            '' and leaves outText empty. The callback returns true to continue or false
            '' to stop generation; stopping is not an error and returns true with the
            '' text accumulated so far in outText. On failure returns false, sets
            '' lastError(), and writes any partial text produced before the failure to
            '' outText. The finish reason for the call can be read with finishReason().
            '' @param systemPrompt System instruction for the turn.
            '' @param userPrompt User message for the turn.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param onToken Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop.
            '' @param userData Caller pointer forwarded to onToken.
            '' @param outText Receives the assistant reply text (partial on failure or stop).
            '' @return True on success (including a callback stop), false on failure.
            declare function askStream(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as boolean

            '' Returns the exact token count of the prompt ask() would build.
            ''
            '' Composes the same prompt as ask()/askStream() (system/user framing and the
            '' empty think prefill) and tokenizes it with the same flags. Use this to
            '' check promptTokenCount(sys, usr) + maxTokens <= context size before calling
            '' ask(). On failure, including an uninitialized context, returns -1 and sets
            '' lastError().
            '' @param systemPrompt System instruction for the turn.
            '' @param userPrompt User message for the turn.
            '' @return The prompt token count, or -1 on failure.
            declare function promptTokenCount(byref systemPrompt as const string, byref userPrompt as const string) as long

            '' Returns the last error message recorded by this context.
            '' @return The error string, or an empty string when no error is recorded.
            declare function lastError() as string

            '' Returns the total tokens the most recent ask() or askStream() call consumed.
            ''
            '' The total is prompt tokens plus generated tokens. It resets when a call
            '' starts: a call that fails before decoding its prompt reports 0, and a call
            '' that fails after decoding reports the prompt count. It never reports a
            '' previous call's total.
            '' @return Total token count from the most recent generation.
            declare function tokensUsed() as long

            '' Returns the reason the most recent ask() or askStream() call ended.
            ''
            '' Resets to FINISH_NONE at the start of every ask()/askStream() call and in
            '' init(), so a failed call leaves it at FINISH_NONE. After a successful call
            '' it reports FINISH_EOS, FINISH_MAX_TOKENS, FINISH_STOPPED, or
            '' FINISH_STOP_SEQUENCE.
            '' @return The finish reason for the most recent call.
            declare function finishReason() as llama_fb.FinishReason

            '' Returns the underlying llama_context handle.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' context owns it, and the caller must not free it.
            '' @return The raw context pointer, or null if not initialized.
            declare property handle() as llama_context ptr

            '' Returns the model handle used by this context.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while the
            '' owning LlamaModel is alive, and the caller must not free it.
            '' @return The raw model pointer, or null if not initialized.
            declare property model() as llama_model ptr

            '' Returns the vocabulary used by this context.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while the
            '' owning LlamaModel is alive, and the caller must not free it.
            '' @return The raw vocabulary pointer, or null if not initialized.
            declare property vocab() as const llama_vocab ptr

        private:
            '' Owned llama_context handle.
            _ctx as llama_context ptr
            '' Model handle used by this context.
            _model as llama_model ptr
            '' Vocabulary pointer for the model.
            _vocab as const llama_vocab ptr
            '' Last error message.
            _err as string
            '' Prompt token count from the last ask() call.
            _tokensUsed as long
            '' Finish reason for the most recent ask()/askStream() call.
            _finish as llama_fb.FinishReason
            '' Configured context size.
            _nCtx as long
            '' Configured batch size.
            _nBatch as long

            '' Builds the one-shot ChatML prompt used by ask()/askStream().
            '' @param systemPrompt System instruction for the turn.
            '' @param userPrompt User message for the turn.
            '' @return The composed prompt string.
            declare function buildAskPrompt(byref systemPrompt as const string, byref userPrompt as const string) as string

            '' Tokenizes a prompt with the ask() flags and returns the token count.
            ''
            '' Uses the negative-return count contract: a first call measures, a second
            '' call fills only when needed. On failure returns -1 and sets lastError().
            '' No token array escapes to callers.
            '' @param prompt Prompt text to tokenize.
            '' @return The token count, or -1 on failure.
            declare function countPromptTokens(byref prompt as const string) as long

            '' Decodes a prompt token array into the context KV cache.
            '' @param toks Token array to decode.
            '' @param nTok Number of tokens in the array.
            '' @return True on success, false on decode failure.
            declare function decodePrompt(byval toks as llama_token ptr, byval nTok as long) as boolean

            '' Non-copyable: owns a llama_context handle.
            declare constructor(byref as const LlamaContextObj)
            '' Non-copyable assignment operator.
            declare operator let(byref as const LlamaContextObj)
    end type

    '' ---- chat (continuing context) ----

    '' Maintains a continuing multi-turn chat over one llama_context.
    ''
    '' One LlamaContext is kept for the whole conversation. The full transcript is
    '' held internally and re-decoded as needed. The context fills honestly: when
    '' there is not enough budget for the next turn, say() rolls back the undecoded
    '' user message (keeping the seeded system message), sets status() to CHAT_FULL,
    '' and returns CHAT_FULL instead of overflowing the context. The chat remains
    '' usable after a CHAT_FULL refusal.
    ''
    '' CHAT_FAILED is terminal. After a mid-generation or mid-decode failure the KV
    '' cache, token history, and transcript may no longer agree, so further say()
    '' calls return CHAT_FAILED without touching the context. Call init() again to
    '' recover.
    ''
    '' The budget model holds back generation headroom. For each call the effective
    '' space held back is the larger of reserveTokens and that call's maxTokens, so
    '' generation cannot run past the context when maxTokens exceeds the reserve.
    '' tokensUsed() reports tokens currently in the KV cache, and tokensFree() reports
    '' remaining capacity. A turn is refused with CHAT_FULL when the prompt delta plus
    '' the held-back space would exceed the remaining context.
    ''
    '' saveSession() and loadSession() persist the KV state and token history to a
    '' llama.cpp session file. The in-memory transcript is not saved or restored.
    '' Loading a session restores the saved KV state, which includes the system prompt
    '' the session was saved with; a changed system prompt in code does not apply to a
    '' loaded session. Reconstruct the chat with the same system prompt and model before
    '' calling loadSession(). The token counts reported by saveSession() and
    '' lastSessionTokenCount() match when the same history is restored.
    type LlamaChat
        public:
            '' Constructs an empty chat wrapper with no active context.
            declare constructor()

            '' Destroys the wrapper and frees the owned chat context, if any.
            declare destructor()

            '' Initializes a continuing chat on a loaded model.
            ''
            '' Creates the llama_context, stores the system prompt, and seeds the
            '' transcript with a system message. The system message is not decoded until
            '' the first generation. On failure returns false, sets lastError(), and
            '' leaves handle(), model(), and vocab() null.
            '' @param model A loaded model to create the chat context from.
            '' @param systemPrompt System instruction that anchors the conversation.
            '' @param ctxSize Context size in tokens.
            '' @param nBatch Batch size used for prompt decoding.
            '' @param reserveTokens Minimum generation headroom held back in the budget check; a call's maxTokens raises the effective hold-back when it is larger.
            '' @return True on success, false on failure.
            declare function init(byref model as LlamaModel, byref systemPrompt as const string, byval ctxSize as long = 8192, byval nBatch as long = 512, byval reserveTokens as long = 256) as boolean

            '' Sends a user turn and generates an assistant reply.
            ''
            '' Appends the user message to the transcript, decodes the new delta, and
            '' generates a reply. On success appends the assistant reply, writes it to
            '' outText, and returns CHAT_OK. If the context budget is exhausted, rolls back
            '' the undecoded user message (keeping the seeded system message) so the
            '' transcript contains only turns the context has seen, sets outText to an
            '' empty string, and returns CHAT_FULL; the chat remains usable for a later
            '' in-budget turn. On error writes any partial text
            '' to outText and returns CHAT_FAILED; inspect lastError().
            ''
            '' CHAT_FAILED is terminal: after a mid-generation or mid-decode failure the
            '' KV cache, token history, and transcript may no longer agree, so further say()
            '' calls return CHAT_FAILED without touching the context. Call init() again to
            '' recover.
            '' @param userText User message to append to the conversation.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param outText Receives the assistant reply text (partial on failure).
            '' @return A ChatStatus value describing the turn outcome.
            declare function say(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) as ChatStatus

            '' Sends a user turn and streams the assistant reply pieces to a callback.
            ''
            '' Behaves like say() but invokes onToken for each generated text piece.
            '' Passing a null callback is equivalent to say(). The callback returns true to
            '' continue or false to stop generation; stopping is not an error. On a callback
            '' stop the partial reply is finalized like a completed reply (transcript and KV
            '' state stay consistent) and the call returns CHAT_OK with the partial text in
            '' outText. On CHAT_FULL the undecoded user message is rolled back and the chat
            '' remains usable. CHAT_FAILED is terminal; call init() again to recover.
            '' @param userText User message to append to the conversation.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param onToken Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop.
            '' @param userData Caller pointer forwarded to onToken.
            '' @param outText Receives the assistant reply text (partial on failure or stop).
            '' @return A ChatStatus value describing the turn outcome.
            declare function sayStream(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as ChatStatus

            '' Returns the status of the last say() or generation operation.
            '' @return A ChatStatus value describing the last turn outcome.
            declare function status() as ChatStatus

            '' Returns the last error message recorded by this chat.
            '' @return The error string, or an empty string when no error is recorded.
            declare function lastError() as string

            '' Returns the number of tokens currently held in the KV cache.
            '' @return The current KV token position.
            declare function tokensUsed() as long

            '' Returns the number of free tokens remaining in the context window.
            '' @return Remaining context capacity in tokens (never negative), or 0 when
            '' the chat has not been initialized.
            declare function tokensFree() as long

            '' Returns the generation reserve configured for this chat.
            '' @return The reserve token count used as the minimum hold-back by the budget check.
            declare function reserve() as long

            '' Saves the KV state and token history to a llama.cpp session file.
            ''
            '' On success records the saved token count for lastSessionTokenCount().
            '' On failure returns false and sets lastError().
            '' @param path Destination file path for the session.
            '' @return True on success, false on failure.
            declare function saveSession(byref path as const string) as boolean

            '' Loads KV state and token history from a llama.cpp session file.
            ''
            '' Session save/load restores KV state and token history only. The in-memory
            '' transcript is not saved or restored; it holds whatever the caller rebuilt,
            '' and messageCount(), messageRole(), and messageContent() describe that
            '' rebuilt transcript. Persisting the transcript is out of scope.
            ''
            '' Restores the saved KV state, which includes the system prompt the session
            '' was saved with. A changed system prompt in code does not apply to a loaded
            '' session. Reconstruct the chat with the same system prompt and model before
            '' calling loadSession(). The restored token count is validated against the
            '' chat's context size; if the session does not fit, the load fails with a
            '' specific lastError() naming both counts.
            ''
            '' A failed load is terminal: the chat is left CHAT_FAILED and must be
            '' re-initialized or successfully loaded before use. A successful load sets
            '' CHAT_OK (clearing a prior failed state) and treats the current transcript
            '' as fully decoded, so the caller is responsible for having rebuilt it to
            '' match the session. On failure returns false and sets lastError().
            '' @param path Session file path to load.
            '' @return True on success, false on failure.
            declare function loadSession(byref path as const string) as boolean

            '' Returns the token count recorded by the last save or load operation.
            '' @return The saved or loaded session token count.
            declare function lastSessionTokenCount() as long

            '' Transcript access (for tool runner / inspection).

            '' Returns the number of messages in the transcript.
            '' @return The transcript message count.
            declare function messageCount() as long

            '' Returns the role of a transcript message.
            '' @param index Zero-based message index.
            '' @return The role string, or an empty string if the index is out of range.
            declare function messageRole(byval index as long) as string

            '' Returns the content of a transcript message.
            '' @param index Zero-based message index.
            '' @return The message content, or an empty string if the index is out of range.
            declare function messageContent(byval index as long) as string

            '' Appends a message to the transcript without generating a reply.
            ''
            '' Used by tool runners to record tool responses. The message is stored in the
            '' transcript and will be included in the next prompt delta.
            '' @param role Message role (for example user, assistant, or tool).
            '' @param content Message text content.
            '' @return True on success, false when transcript capacity could not be grown.
            declare function appendMessage(byref role as const string, byref content as const string) as boolean

            '' Generates an assistant reply from the current transcript without adding a user message.
            ''
            '' Used by tool runners after appending a tool response message. On success
            '' appends the assistant reply to the transcript, writes it to outText, and
            '' returns CHAT_OK. The callback returns true to continue or false to stop
            '' generation; stopping is not an error. On a callback stop the partial reply
            '' is finalized like a completed reply (transcript and KV state stay consistent)
            '' and the call returns CHAT_OK with the partial text in outText. If the context
            '' budget is exhausted, rolls back undecoded transcript messages (keeping the
            '' seeded system message) so the transcript contains only turns the context has
            '' seen, sets outText to an empty string, and returns CHAT_FULL. On error writes
            '' any partial text to outText,
            '' sets lastError(), and returns CHAT_FAILED.
            ''
            '' CHAT_FAILED is terminal: after a mid-generation or mid-decode failure the
            '' KV cache, token history, and transcript may no longer agree, so further
            '' calls return CHAT_FAILED without touching the context. Call init() again to
            '' recover.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate. The budget check holds back the larger of this value and reserveTokens.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param onToken Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop.
            '' @param userData Caller pointer forwarded to onToken.
            '' @param outText Receives the assistant reply text (partial on failure or stop).
            '' @return A ChatStatus value describing the turn outcome.
            declare function generateAssistantReply(byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as ChatStatus

            '' Returns the underlying llama_context handle.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' chat owns it, and the caller must not free it.
            '' @return The raw context pointer, or null if not initialized.
            declare property handle() as llama_context ptr

            '' Returns the model handle used by this chat.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while the
            '' owning LlamaModel is alive, and the caller must not free it.
            '' @return The raw model pointer, or null if not initialized.
            declare property model() as llama_model ptr

            '' Returns the vocabulary used by this chat.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while the
            '' owning LlamaModel is alive, and the caller must not free it.
            '' @return The raw vocabulary pointer, or null if not initialized.
            declare property vocab() as const llama_vocab ptr

        private:
            '' Owned llama_context handle.
            _ctx as llama_context ptr
            '' Model handle used by this chat.
            _model as llama_model ptr
            '' Vocabulary pointer for the model.
            _vocab as const llama_vocab ptr
            '' Last error message.
            _err as string
            '' System prompt stored for this chat session.
            _system as string
            '' Status of the last generation operation.
            _status as ChatStatus
            '' Configured context size.
            _nCtx as long
            '' Configured batch size.
            _nBatch as long
            '' Reserved generation headroom in tokens.
            _reserve as long
            '' Number of tokens currently decoded in the KV cache.
            _nPast as long
            '' Number of transcript messages already decoded into the KV cache.
            _decodedMsgCount as long
            '' Token count recorded by the last save or load operation.
            _sessionTokens as long

            '' transcript
            '' Array of transcript role strings.
            _roles as string ptr
            '' Array of transcript content strings.
            _contents as string ptr
            '' Number of messages in the transcript.
            _msgCount as long
            '' Allocated capacity of the transcript arrays.
            _msgCap as long

            '' token history (for session save)
            '' Flat array of all tokens decoded during this chat.
            _allToks as llama_token ptr
            '' Number of tokens stored in _allToks.
            _nAllTok as long
            '' Allocated capacity of _allToks.
            _allTokCap as long

            '' Ensures the transcript arrays can hold the requested number of messages.
            '' @param need Required message capacity.
            '' @return True on success, false when capacity could not be ensured.
            declare function ensureMsgCap(byval need as long) as boolean
            '' Ensures the token history array can hold the requested number of tokens.
            ''
            '' Returns false when the allocation fails. Callers must check the result
            '' and must not write past the existing buffer on failure.
            '' @param need Required token capacity.
            '' @return True on success, false when capacity could not be ensured.
            declare function ensureTokCap(byval need as long) as boolean
            '' Tokenizes text into a newly allocated token array.
            '' @param text Text to tokenize.
            '' @param addSpecial Whether to add special tokens during tokenization.
            '' @param outCount Receives the number of tokens produced.
            '' @return A newly allocated token array, or null on failure.
            declare function tokenizeText(byref text as const string, byval addSpecial as boolean, byref outCount as long) as llama_token ptr
            '' Decodes tokens into the chat context starting at a KV position.
            '' @param toks Token array to decode.
            '' @param nTok Number of tokens to decode.
            '' @param startPos KV position of the first token.
            '' @return True on success, false on decode failure.
            declare function decodeTokens(byval toks as llama_token ptr, byval nTok as long, byval startPos as long) as boolean
            '' Runs the token generation loop and accumulates the reply text.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @param onToken Callback invoked for each generated text piece, or 0 for none. Return true to continue, false to stop.
            '' @param userData Caller pointer forwarded to onToken.
            '' @param outText Receives the generated reply text.
            '' @return True on success (including a callback stop), false on decode/generation failure.
            declare function generate(byref settings as const SamplerSettings, byval maxTokens as long, byval asciiOnly as boolean, byval onToken as TokenCallback, byval userData as any ptr, byref outText as string) as boolean

            '' Non-copyable: owns a llama_context and heap storage.
            declare constructor(byref as const LlamaChat)
            '' Non-copyable assignment operator.
            declare operator let(byref as const LlamaChat)
    end type

    '' ---- embedder ----

    '' Owns a contiguous embedding vector returned by the embedder.
    ''
    '' An Embedding owns its buffer and releases it at scope exit. Assignment and
    '' initialization copy the values, never the pointer. The empty value (data = 0,
    '' count = 0) is the failure result and is safe to hold.
    type Embedding
        '' Pointer to the owned buffer of single values.
        data as single ptr
        '' Number of single values in the buffer.
        count as long

        '' Constructs an empty embedding (data = 0, count = 0).
        declare constructor()
        '' Constructs a deep copy of another embedding.
        '' @param other Embedding to copy.
        declare constructor(byref other as const Embedding)
        '' Releases the owned buffer when it is not null.
        declare destructor()
        '' Copies values from another embedding, replacing the current buffer.
        ''
        '' Frees the current buffer before copying. Safe under self-assignment.
        '' @param other Embedding to copy.
        declare operator let(byref other as const Embedding)
    end type

    '' Computes text embeddings with a loaded GGUF embedding model.
    ''
    '' The embedder supports two model profiles. The qwen3 profile is the default and
    '' uses last-token pooling with a query instruction prefix. The nomic profile uses
    '' mean pooling with search_document/search_query prefixes. Queries and documents
    '' are embedded differently and must not be mixed: use embedQuery()/embedQueryTo()
    '' for queries and embedDocument()/embedDocumentTo() for documents, and compare
    '' vectors produced with the same profile and model.
    type LlamaEmbedder
        public:
            '' Constructs an empty embedder with no loaded model or context.
            declare constructor()

            '' Destroys the embedder and frees the owned context and model.
            declare destructor()

            '' Loads an embedding model file and creates its embedding context.
            ''
            '' Applies the selected profile (pooling, context size, tokenization, and
            '' prefixes) before creating the context. On failure returns false and sets
            '' lastError().
            '' @param path Path to the GGUF embedding model file.
            '' @param profileKind Embedding profile to apply.
            '' @param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.
            '' @return True on success, false on failure.
            declare function load(byref path as const string, byval profileKind as EmbedProfileKind, byval nGpuLayers as long = -1) as boolean

            '' Loads the default Qwen3 embedding model. The model will be downloaded if not present at the specified path.
            ''
            '' Uses the qwen3 profile (EMBED_QWEN3). The download uses curl and requires network access.
            '' On failure returns false and sets lastError().
            '' @param modelPath Path to the GGUF model file.
            '' @param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.
            '' @return True on success, false on failure.
            declare function loadQwen3Default(byref modelPath as const string = "models/Qwen3-Embedding-0.6B-Q8_0.gguf", byval nGpuLayers as long = -1) as boolean

            '' Loads the default Nomic embedding model. The model will be downloaded if not present at the specified path.
            ''
            '' Uses the nomic profile (EMBED_NOMIC). The download uses curl and requires network access.
            '' On failure returns false and sets lastError().
            '' @param modelPath Path to the GGUF model file.
            '' @param nGpuLayers Number of layers to offload to the GPU, or -1 to offload all layers.
            '' @return True on success, false on failure.
            declare function loadNomicDefault(byref modelPath as const string = "models/nomic-embed-text-v1.5.Q8_0.gguf", byval nGpuLayers as long = -1) as boolean

            '' Embeds a document text and returns an owning embedding.
            ''
            '' Applies the profile's document prefix, computes the embedding, and L2
            '' normalizes it. The returned Embedding owns its buffer and releases it at
            '' scope exit. On failure returns an empty Embedding (data = 0, count = 0)
            '' and sets lastError().
            '' @param text Document text to embed.
            '' @return An owning embedding, or an empty embedding on failure.
            declare function embedDocument(byref text as const string) as Embedding

            '' Embeds a query text and returns an owning embedding.
            ''
            '' Applies the profile's query prefix, computes the embedding, and L2
            '' normalizes it. The returned Embedding owns its buffer and releases it at
            '' scope exit. On failure returns an empty Embedding (data = 0, count = 0)
            '' and sets lastError(). Do not compare query vectors with document vectors
            '' produced by a different profile or embedding convention.
            '' @param text Query text to embed.
            '' @return An owning embedding, or an empty embedding on failure.
            declare function embedQuery(byref text as const string) as Embedding

            '' Embeds a document text into a caller-provided buffer.
            ''
            '' Applies the profile's document prefix and writes an L2-normalized vector.
            '' On failure returns false and sets lastError().
            '' @param text Document text to embed.
            '' @param outVec Caller-allocated buffer that holds at least embeddingSize() singles.
            '' @return True on success, false on failure.
            declare function embedDocumentTo(byref text as const string, byval outVec as single ptr) as boolean

            '' Embeds a query text into a caller-provided buffer.
            ''
            '' Applies the profile's query prefix and writes an L2-normalized vector.
            '' On failure returns false and sets lastError().
            '' @param text Query text to embed.
            '' @param outVec Caller-allocated buffer that holds at least embeddingSize() singles.
            '' @return True on success, false on failure.
            declare function embedQueryTo(byref text as const string, byval outVec as single ptr) as boolean

            '' Returns the last error message recorded by this embedder.
            '' @return The error string, or an empty string when no error is recorded.
            declare function lastError() as string

            '' Returns the embedding vector dimension.
            '' @return The number of single values in each embedding vector.
            declare function embeddingSize() as long

            '' Returns the underlying llama_context handle.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' embedder owns it, and the caller must not free it.
            '' @return The raw context pointer, or null if not initialized.
            declare property handle() as llama_context ptr

            '' Returns the underlying llama_model handle.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' embedder owns the loaded model, and the caller must not free it.
            '' @return The raw model pointer, or null if not loaded.
            declare property model() as llama_model ptr

            '' Returns the vocabulary associated with the embedding model.
            ''
            '' The handle is borrowed and non-owning. It remains valid only while this
            '' embedder owns the loaded model, and the caller must not free it.
            '' @return The raw vocabulary pointer, or null if not loaded.
            declare property vocab() as const llama_vocab ptr

            '' Returns the active embedding profile.
            '' @return The selected EmbedProfileKind value.
            declare property profile() as EmbedProfileKind

        private:
            '' Owned llama_model handle.
            _model as llama_model ptr
            '' Owned llama_context handle.
            _ctx as llama_context ptr
            '' Vocabulary pointer for the embedding model.
            _vocab as const llama_vocab ptr
            '' Last error message.
            _err as string
            '' Embedding vector dimension.
            _nEmbd as long
            '' Active embedding profile.
            _profile as EmbedProfileKind
            '' Pooling type selected by the profile.
            _poolingType as long
            '' Context size selected by the profile.
            _nCtx as long
            '' Whether to add special tokens during tokenization.
            _addSpecial as boolean
            '' Whether to append an EOS token before embedding.
            _appendEos as boolean
            '' Prefix prepended to document text.
            _docPrefix as string
            '' Prefix prepended to query text.
            _queryPrefix as string

            '' Computes an embedding for prepared text into a caller buffer.
            '' @param text Prefixed text to embed.
            '' @param outVec Caller-allocated buffer that holds at least embeddingSize() singles.
            '' @return True on success, false on failure.
            declare function embedOne(byref text as const string, byval outVec as single ptr) as boolean

            '' Non-copyable: owns llama_model and llama_context handles.
            declare constructor(byref as const LlamaEmbedder)
            '' Non-copyable assignment operator.
            declare operator let(byref as const LlamaEmbedder)
    end type

    '' Computes the cosine similarity of two L2-normalized vectors.
    ''
    '' For normalized vectors this is the dot product. The result is meaningful only
    '' when both vectors were produced by the same embedding model/profile convention.
    '' @param a First normalized vector.
    '' @param b Second normalized vector.
    '' @param n Number of elements in each vector.
    '' @return The cosine similarity value.
    declare function cosine overload(byval a as const single ptr, byval b as const single ptr, byval n as long) as single

    '' Computes the cosine similarity of two embeddings.
    ''
    '' Both embeddings must be L2-normalized and produced by the same model/profile
    '' convention. On success writes the similarity to outSim and returns true.
    '' Returns false when either embedding is empty or the counts differ.
    '' @param a First embedding.
    '' @param b Second embedding.
    '' @param outSim Receives the cosine similarity on success.
    '' @return True on success, false when either embedding is empty or the counts differ.
    declare function cosine overload(byref a as const Embedding, byref b as const Embedding, byref outSim as single) as boolean

    '' ---- minimal tool runner ----
    ''
    '' Handlers validate their own arguments. The wrapper only parses the tool
    '' call and dispatches. runTools() parses the model's tag format first
    '' (<tool_call> / <function=name> / <parameter=name>...</parameter> blocks),
    '' then falls back to a JSON {"name":...,"arguments":...} shape.

    '' Handler function signature for a registered tool.
    ''
    '' The handler receives the normalized tool arguments as a JSON object string and
    '' returns a result string to feed back to the model. Handlers validate their own
    '' arguments; the wrapper only parses and dispatches.
    '' @param argsJson Null-terminated JSON object containing the tool arguments.
    '' @param userData Caller-supplied pointer passed through from add().
    '' @return The tool result text.
    type LlamaToolHandler as function(byval argsJson as const zstring ptr, byval userData as any ptr) as string

    '' Describes one registered tool and its handler.
    type LlamaToolDef
        '' Tool name used for dispatch.
        name as string
        '' Human-readable tool description.
        description as string
        '' JSON schema object string describing tool parameters.
        paramsJson as string
        '' Handler invoked when this tool is dispatched.
        handler as LlamaToolHandler
        '' Caller-supplied pointer passed to the handler.
        userData as any ptr
    end type

    '' Parsed tool call extracted from model output.
    type LlamaToolCall
        '' True when a tool call was parsed successfully.
        ok as boolean
        '' Parsed tool name.
        name as string
        '' Normalized JSON object string of tool arguments.
        argsJson as string
        '' Original model output that was parsed.
        raw as string
    end type

    '' Registers tool handlers and runs a parse/dispatch tool loop.
    ''
    '' The tag call format is primary (<tool_call> with <function=name> and
    '' <parameter=name> blocks). JSON-shaped calls are also accepted as a fallback.
    '' dispatch() runs a registered handler by name and returns an error string for
    '' unknown tools or invalid calls without ending the program.
    type LlamaTools
        public:
            '' Constructs an empty tool registry.
            declare constructor()

            '' Destroys the tool registry and frees its storage.
            declare destructor()

            '' Registers a tool definition and handler.
            ''
            '' On failure returns false and sets lastError() (for example when handler
            '' is null or storage cannot be grown).
            '' @param toolName Tool name the model will call.
            '' @param description Human-readable description of the tool.
            '' @param paramsJson JSON schema object string for the tool parameters.
            '' @param handler Function to invoke when the tool is dispatched.
            '' @param userData Caller pointer forwarded to the handler.
            '' @return True on success, false on failure.
            declare function add(byref toolName as const string, byref description as const string, byref paramsJson as const string, byval handler as LlamaToolHandler, byval userData as any ptr = 0) as boolean

            '' Returns the number of registered tools.
            '' @return The registered tool count.
            declare function count() as long

            '' Returns the last error message recorded by this tool registry.
            '' @return The error string, or an empty string when no error is recorded.
            declare function lastError() as string

            '' Builds a JSON array describing the registered tools.
            ''
            '' The array is suitable for prompt injection. Each entry contains the tool
            '' name, description, and parameters schema object.
            '' @return A JSON array string, "[]" when no tools are registered, or an empty
            '' string with lastError() set when the JSON cannot be built.
            declare function definitionsJson() as string

            '' Builds the prompt section that describes the registered tools to the model.
            ''
            '' The returned text is ready to append to a system prompt. It contains a
            '' "# Tools" header, the tool definitions in a <tools> block, the required
            '' <tool_call> format with an example call, and a reminder block. The format
            '' matches what parseToolCall() accepts and what runTools() produces.
            ''
            '' When no tools are registered, returns an empty string.
            '' @return The complete tool prompt section, or "" when no tools are registered.
            declare function systemPromptSection() as string

            '' Parses a tool call from model output.
            ''
            '' Tries the tag format first (<tool_call> / <function=name> / parameter
            '' blocks) and falls back to a JSON object with name and arguments fields.
            '' In the tag format, a parameter value becomes a JSON number only when the
            '' whole value is a valid JSON number (optional leading '-', integer part that
            '' is 0 or a non-zero digit followed by digits, optional fraction, optional
            '' exponent). Every other value, including empty values and values like
            '' "007", "2024-01-01", "1.2.3", "3.", and ".5", stays a string exactly as
            '' written. "true", "false", and "null" are recognized case-insensitively.
            '' JSON-shaped calls are accepted as a fallback and parsed through the JSON
            '' parser. Parsing does not consult tool registrations, so it can be called
            '' without an instance.
            '' @param modelOutput Raw model output text to inspect.
            '' @return The parsed tool call result.
            declare static function parseToolCall(byref modelOutput as const string) as LlamaToolCall

            '' Dispatches a parsed tool call to the matching registered handler.
            ''
            '' Runs the handler by name and returns its result string. For an invalid call,
            '' unknown tool, or missing handler, returns an error string and sets lastError()
            '' without ending the program.
            ''
            '' Result contract: a result beginning with "Error:" means a dispatch failure
            '' occurred and lastError() holds the dispatch error; anything else is the
            '' handler's own output returned verbatim. Handler results should not begin
            '' with "Error:" unless the handler intends to report its own failure in that
            '' form.
            '' @param tc Parsed tool call to dispatch.
            '' @return The handler result, or an error string beginning with "Error:" on dispatch failure.
            declare function dispatch(byref tc as const LlamaToolCall) as string

            '' Runs a tool-call loop on a chat until a non-tool reply is produced.
            ''
            '' Parses the latest assistant reply in the chat. When it is a tool call, the
            '' call is dispatched, the tool result is appended to the chat as a user message
            '' containing a <tool_response> block, and a new assistant reply is generated.
            '' The loop stops when the reply is not a tool call, when maxRounds is reached,
            '' or when chat status becomes CHAT_FULL or CHAT_FAILED. Returns the final
            '' assistant text.
            '' @param chat Chat session to drive. The last assistant message is inspected first.
            '' @param settings Sampling and grammar settings for generation.
            '' @param maxTokens Maximum number of tokens to generate per reply.
            '' @param maxRounds Maximum number of tool dispatch rounds.
            '' @param asciiOnly When true, non-ASCII characters are filtered from output.
            '' @return The final assistant reply text.
            declare function runTools(byref chat as LlamaChat, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval maxRounds as long = 4, byval asciiOnly as boolean = false) as string

            '' Returns the number of tool invocations performed by the last runTools() call.
            '' @return The tool call count from the most recent runTools() execution.
            declare function lastToolCallCount() as long

        private:
            '' Array of registered tool definitions.
            _defs as LlamaToolDef ptr
            '' Number of registered tools.
            _count as long
            '' Allocated capacity of the tool definition array.
            _cap as long
            '' Last error message.
            _err as string
            '' Tool invocation count from the last runTools() call.
            _lastCallCount as long

            '' Ensures the tool definition array can hold the requested number of tools.
            '' @param need Required tool capacity.
            '' @return True on success, false when capacity could not be ensured.
            declare function ensureCap(byval need as long) as boolean

            '' Non-copyable: owns the tool definitions array.
            declare constructor(byref as const LlamaTools)
            '' Non-copyable assignment operator.
            declare operator let(byref as const LlamaTools)
    end type

end namespace
