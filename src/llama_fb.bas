#include once "llama_fb.bi"
#include once "crt.bi"
#include once "json.bi"
#include once "dir.bi"

'' C-compatible context params (FB enums are 64-bit; C enums are 32-bit, so use Long).
'' Same workaround as ask_the_codex.bas for the raon fork.
type lfb_ctx_params
    n_ctx as ulong
    n_batch as ulong
    n_ubatch as ulong
    n_ubatch_auto_mib as ulong
    n_seq_max as ulong
    n_rs_seq as ulong
    n_outputs_max as ulong
    n_outputs_max_per_seq as ulong
    n_threads as long
    n_threads_batch as long
    ctx_type as long
    rope_scaling_type as long
    pooling_type as long
    attention_type as long
    flash_attn_type as long
    rope_freq_base as single
    rope_freq_scale as single
    yarn_ext_factor as single
    yarn_attn_factor as single
    yarn_beta_fast as single
    yarn_beta_slow as single
    yarn_orig_ctx as ulong
    defrag_thold as single
    cb_eval as any ptr
    cb_eval_user_data as any ptr
    type_k as long
    type_v as long
    moe_cache_size as uinteger
    abort_callback as any ptr
    abort_callback_data as any ptr
    embeddings as boolean
    offload_kqv as boolean
    no_perf as boolean
    op_offload as boolean
    swa_full as boolean
    kv_unified as boolean
    samplers as any ptr
    n_samplers as uinteger
    ctx_other as any ptr
end type


namespace llama_fb

'' ------------------------------------------------------------
'' Internal helpers
'' ------------------------------------------------------------

private function dup_cstr(byref s as const string) as zstring ptr
    dim p as zstring ptr = callocate(len(s) + 1)
    if p = 0 then return 0
    if len(s) > 0 then memcpy(p, strptr(s), len(s))
    p[len(s)] = 0
    return p
end function

private sub set_err(byref dst as string, byref msg as const string)
    dst = msg
end sub

private function is_ascii_allowed(byval c as integer) as boolean
    if c = 10 or c = 13 or c = 9 then return true
    if c >= 32 and c <= 126 then return true
    return false
end function

private function filter_ascii(byref src as const string) as string
    dim out as string = ""
    for i as integer = 1 to len(src)
        dim c as integer = asc(mid(src, i, 1))
        if is_ascii_allowed(c) then
            out += chr(c)
        elseif c = 9 then
            out += " "
        end if
    next
    return out
end function

private function shell_quote_posix(byref s as const string) as string
    dim out as string = "'"
    for i as integer = 1 to len(s)
        dim ch as integer = asc(mid(s, i, 1))
        if ch = 39 then
            out += "'"
            out += chr(92)
            out += "'"
            out += "'"
        else
            out += chr(ch)
        end if
    next
    out += "'"
    return out
end function

private function is_directory(byref p as const string) as boolean
    dim s as string = dir(p, fbDirectory)
    return (len(s) > 0)
end function

private function ensure_parent_dir(byref filePath as const string, byref errMsg as string) as boolean
    dim slashPos as integer = instrrev(filePath, "/")
    dim bslashPos as integer = instrrev(filePath, chr(92))
    if bslashPos > slashPos then slashPos = bslashPos
    if slashPos <= 0 then return true

    dim parentDir as string = left(filePath, slashPos - 1)
    if len(parentDir) = 0 then return true
    if len(parentDir) = 2 then
        if mid(parentDir, 2, 1) = ":" then return true
    end if

    dim start as integer = 1
    if left(parentDir, 1) = "/" or left(parentDir, 1) = chr(92) then start = 2
    if len(parentDir) >= 3 then
        if mid(parentDir, 2, 1) = ":" then start = 4
    end if

    for i as integer = start to len(parentDir)
        dim ch as string = mid(parentDir, i, 1)
        if ch = "/" or ch = chr(92) then
            dim part as string = left(parentDir, i - 1)
            if len(part) > 0 then
                if is_directory(part) = false then
                    if mkdir(part) <> 0 then
                        errMsg = "Failed to create directory: " + part + " (for model path: " + filePath + ")"
                        return false
                    end if
                end if
            end if
        end if
    next

    if is_directory(parentDir) = false then
        if mkdir(parentDir) <> 0 then
            errMsg = "Failed to create directory: " + parentDir + " (for model path: " + filePath + ")"
            return false
        end if
    end if

    return true
end function

'' ensure a model file exists at modelPath (download if missing)
private function ensure_model_file(byref modelPath as const string, byref url as const string, byref errMsg as string) as boolean
    if dir(modelPath) <> "" then return true

    dim dirErr as string = ""
    if ensure_parent_dir(modelPath, dirErr) = false then
        errMsg = dirErr
        return false
    end if

    dim cmd as string = "curl -fL -o " + shell_quote_posix(modelPath) + " " + shell_quote_posix(url)
    dim rc as long = shell(cmd)
    if rc <> 0 then
        if dir(modelPath) <> "" then kill modelPath
        if rc = 127 then
            errMsg = "curl command not found; cannot download model: " + modelPath
        else
            errMsg = "curl download failed (exit code " + str(rc) + ") for " + modelPath + " from " + url
        end if
        return false
    end if

    if dir(modelPath) = "" then
        errMsg = "Download completed but model file is missing: " + modelPath
        return false
    end if

    dim f as integer = freefile()
    if open(modelPath for binary access read as #f) <> 0 then
        if dir(modelPath) <> "" then kill modelPath
        errMsg = "Downloaded model file could not be opened: " + modelPath
        return false
    end if
    dim sz as longint = lof(f)
    dim magic as string = ""
    if sz >= 4 then
        magic = space(4)
        get #f, 1, magic
    end if
    close #f

    if sz <= 0 then
        if dir(modelPath) <> "" then kill modelPath
        errMsg = "Downloaded model file is empty: " + modelPath
        return false
    end if
    if magic <> "GGUF" then
        if dir(modelPath) <> "" then kill modelPath
        errMsg = "Downloaded file is not a valid GGUF model: " + modelPath
        return false
    end if

    return true
end function

'' ------------------------------------------------------------
'' Sampler presets
'' ------------------------------------------------------------

public function SamplerSettings.custom() as SamplerSettings
    dim s as SamplerSettings
    s.topK = 40
    s.topP = 0.9
    s.topPMinKeep = 1
    s.temp = 0.7
    s.penaltyLastN = 64
    s.penaltyRepeat = 1.0
    s.penaltyFreq = 0.0
    s.penaltyPresent = 0.0
    s.seedMode = SEED_VARYING
    s.seed = LLAMA_DEFAULT_SEED
    s.grammarStr = ""
    s.grammarRoot = ""
    return s
end function

public function SamplerSettings.general() as SamplerSettings
    dim s as SamplerSettings = SamplerSettings.custom()
    s.topK = 40
    s.topP = 0.9
    s.topPMinKeep = 1
    s.temp = 0.1
    s.penaltyLastN = 64
    s.penaltyRepeat = 1.0
    s.penaltyFreq = 0.0
    s.penaltyPresent = 1.5
    s.seedMode = SEED_VARYING
    s.seed = LLAMA_DEFAULT_SEED
    return s
end function

public function SamplerSettings.agentic() as SamplerSettings
    dim s as SamplerSettings = SamplerSettings.custom()
    s.topK = 40
    s.topP = 0.9
    s.topPMinKeep = 1
    s.temp = 1.0
    s.penaltyLastN = 64
    s.penaltyRepeat = 1.0
    s.penaltyFreq = 0.0
    s.penaltyPresent = 0.0
    s.seedMode = SEED_VARYING
    s.seed = LLAMA_DEFAULT_SEED
    return s
end function

public function SamplerSettings.loadGrammarFile(byref path as const string, byref rootName as const string = "") as boolean
    dim f as integer = freefile()
    if open(path for binary access read as #f) <> 0 then
        return false
    end if

    dim sz as longint = lof(f)
    if sz <= 0 then
        close #f
        return false
    end if

    dim content as string = space(cint(sz))
    dim got as uinteger = 0
    dim res as integer = get(#f, 1, content, , got)
    close #f

    if res <> 0 then
        return false
    end if
    if got <> cuint(sz) then
        return false
    end if

    grammarStr = content
    grammarRoot = rootName
    return true
end function

private function build_sampler_chain(byval vocab as const llama_vocab ptr, byref settings as const SamplerSettings) as llama_sampler ptr
    dim sparams as llama_sampler_chain_params = llama_sampler_chain_default_params()
    dim smp as llama_sampler ptr = llama_sampler_chain_init(sparams)
    if smp = 0 then return 0

    '' Grammar first (if provided).
    if len(settings.grammarStr) > 0 then
        dim rootName as string = settings.grammarRoot
        if len(rootName) = 0 then rootName = "root"
        dim gs as llama_sampler ptr = llama_sampler_init_grammar(vocab, strptr(settings.grammarStr), strptr(rootName))
        if gs <> 0 then
            llama_sampler_chain_add(smp, gs)
        end if
    end if

    '' Penalties: fork signature takes (n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present).
    dim nVocab as long = llama_vocab_n_tokens(vocab)
    llama_sampler_chain_add(smp, llama_sampler_init_penalties(nVocab, settings.penaltyLastN, settings.penaltyRepeat, settings.penaltyFreq, settings.penaltyPresent))

    llama_sampler_chain_add(smp, llama_sampler_init_top_k(settings.topK))
    llama_sampler_chain_add(smp, llama_sampler_init_top_p(settings.topP, culng(settings.topPMinKeep)))
    llama_sampler_chain_add(smp, llama_sampler_init_temp(settings.temp))

    dim useSeed as ulong = settings.seed
    if settings.seedMode = SEED_VARYING then
        useSeed = LLAMA_DEFAULT_SEED
    end if
    llama_sampler_chain_add(smp, llama_sampler_init_dist(useSeed))

    return smp
end function

'' ------------------------------------------------------------
'' LlamaModel
'' ------------------------------------------------------------

public constructor LlamaModel()
    _model = 0
    _vocab = 0
    _err = ""
end constructor

public destructor LlamaModel()
    if _model <> 0 then
        llama_model_free(_model)
        _model = 0
    end if
    _vocab = 0
end destructor

public function LlamaModel.load(byref path as const string, byval nGpuLayers as long = -1) as boolean
    if _model <> 0 then
        llama_model_free(_model)
        _model = 0
        _vocab = 0
    end if
    dim mparams as llama_model_params = llama_model_default_params()
    mparams.n_gpu_layers = nGpuLayers
    _model = llama_model_load_from_file(strptr(path), mparams)
    if _model = 0 then
        _err = "Failed to load model: " + path
        return false
    end if
    _vocab = llama_model_get_vocab(_model)
    _err = ""
    return true
end function

public function LlamaModel.loadDefault(byref modelPath as const string, byval nGpuLayers as long) as boolean
    dim errMsg as string = ""
    dim url as string = "https://huggingface.co/KRAFTON/Raon-1-nano-gguf/resolve/main/raon-1-nano-Q4_K_M.gguf"
    if ensure_model_file(modelPath, url, errMsg) = false then
        _err = errMsg
        return false
    end if
    return this.load(modelPath, nGpuLayers)
end function

public function LlamaModel.lastError() as string
    return _err
end function

public property LlamaModel.handle() as llama_model ptr
    return _model
end property

public property LlamaModel.vocab() as const llama_vocab ptr
    return _vocab
end property

public property LlamaModel.embeddingSize() as long
    if _model = 0 then return 0
    return llama_model_n_embd(_model)
end property

public function LlamaModel.tokenCount(byref text as const string, byval addSpecial as boolean = true) as long
    if _model = 0 orelse _vocab = 0 then
        _err = "Model is not loaded"
        return -1
    end if
    dim nTok as long = llama_tokenize(_vocab, strptr(text), len(text), 0, 0, addSpecial, true)
    if nTok < 0 then nTok = -nTok
    if nTok < 0 then
        _err = "Tokenization failed"
        return -1
    end if
    _err = ""
    return nTok
end function

public function LlamaModel.createContext(byval nCtx as long = 2048, byval nBatch as long = 512) as LlamaContext ptr
    dim c as LlamaContext ptr = new LlamaContext()
    if c = 0 then
        _err = "Out of memory creating context"
        return 0
    end if
    if c->init(this, nCtx, nBatch) = false then
        _err = c->lastError()
        delete c
        return 0
    end if
    return c
end function

'' ------------------------------------------------------------
'' LlamaContext
'' ------------------------------------------------------------

public constructor LlamaContext()
    _ctx = 0
    _model = 0
    _vocab = 0
    _err = ""
    _tokensUsed = 0
    _finish = FINISH_NONE
    _nCtx = 2048
    _nBatch = 512
end constructor

public destructor LlamaContext()
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    _model = 0
    _vocab = 0
end destructor

public function LlamaContext.init(byref m as LlamaModel, byval nCtx as long = 2048, byval nBatch as long = 512) as boolean
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    '' A failed init must leave handle(), model(), and vocab() all null.
    _model = 0
    _vocab = 0
    _tokensUsed = 0
    _finish = FINISH_NONE
    if m.handle = 0 then
        _err = "Model is not loaded"
        return false
    end if
    if nCtx <= 0 then
        _err = "nCtx must be positive (got " + str(nCtx) + ")"
        return false
    end if
    if nBatch <= 0 then
        _err = "nBatch must be positive (got " + str(nBatch) + ")"
        return false
    end if
    _model = m.handle
    _vocab = m.vocab
    dim cparams as llama_context_params = llama_context_default_params()
    cparams.n_ctx = culng(nCtx)
    cparams.n_batch = culng(nBatch)
    _ctx = llama_init_from_model(_model, cparams)
    if _ctx = 0 then
        _model = 0
        _vocab = 0
        _err = "Failed to create llama_context"
        return false
    end if
    _nCtx = nCtx
    _nBatch = nBatch
    _err = ""
    return true
end function

public function LlamaContext.lastError() as string
    return _err
end function

public function LlamaContext.tokensUsed() as long
    return _tokensUsed
end function

public function LlamaContext.finishReason() as llama_fb.FinishReason
    return _finish
end function

public property LlamaContext.handle() as llama_context ptr
    return _ctx
end property

public property LlamaContext.model() as llama_model ptr
    return _model
end property

public property LlamaContext.vocab() as const llama_vocab ptr
    return _vocab
end property

private function LlamaContext.buildAskPrompt(byref systemPrompt as const string, byref userPrompt as const string) as string
    dim prompt as string
    prompt = "<|im_start|>system" + chr(10) + systemPrompt + chr(10) + "<|im_end|>" + chr(10)
    prompt += "<|im_start|>user" + chr(10) + userPrompt + chr(10) + "<|im_end|>" + chr(10)
    prompt += "<|im_start|>assistant" + chr(10) + "<think></think>" + chr(10) + chr(10)
    return prompt
end function

private function LlamaContext.countPromptTokens(byref prompt as const string) as long
    if _ctx = 0 orelse _model = 0 orelse _vocab = 0 then
        _err = "Context is not initialized"
        return -1
    end if
    dim nTok as long = llama_tokenize(_vocab, strptr(prompt), len(prompt), 0, 0, true, true)
    if nTok < 0 then nTok = -nTok
    if nTok < 0 then
        _err = "Tokenization failed"
        return -1
    end if
    return nTok
end function

private function LlamaContext.decodePrompt(byval toks as llama_token ptr, byval nTok as long) as boolean
    if nTok <= 0 then return true
    '' Decode in chunks of _nBatch.
    dim off as long = 0
    while off < nTok
        dim chunk as long = nTok - off
        if chunk > _nBatch then chunk = _nBatch
        dim batch as llama_batch = llama_batch_init(chunk, 0, 1)
        dim tokArr as llama_token ptr = batch.token
        dim posArr as llama_pos ptr = batch.pos
        dim nseqArr as long ptr = batch.n_seq_id
        dim seqArr as llama_seq_id ptr ptr = batch.seq_id
        dim logArr as byte ptr = batch.logits
        for i as long = 0 to chunk - 1
            tokArr[i] = toks[off + i]
            if posArr <> 0 then posArr[i] = off + i
            nseqArr[i] = 1
            if seqArr <> 0 then
                dim s as llama_seq_id ptr = seqArr[i]
                if s <> 0 then *s = 0
            end if
            logArr[i] = 0
        next
        '' We only need logits on the very last token of the whole prompt.
        if (off + chunk) = nTok then
            logArr[chunk - 1] = 1
        end if
        batch.n_tokens = chunk
        dim rc as long = llama_decode(_ctx, batch)
        llama_batch_free(batch)
        if rc <> 0 then
            _err = "llama_decode failed for prompt (rc=" + str(rc) + ")"
            return false
        end if
        off += chunk
    wend
    return true
end function

public function LlamaContext.ask(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) as boolean
    return this.askStream(systemPrompt, userPrompt, settings, maxTokens, asciiOnly, 0, 0, outText)
end function

public function LlamaContext.promptTokenCount(byref systemPrompt as const string, byref userPrompt as const string) as long
    dim prompt as string = this.buildAskPrompt(systemPrompt, userPrompt)
    dim nTok as long = this.countPromptTokens(prompt)
    if nTok < 0 then return -1
    _err = ""
    return nTok
end function

public function LlamaContext.askStream(byref systemPrompt as const string, byref userPrompt as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as boolean
    outText = ""
    _finish = FINISH_NONE
    _tokensUsed = 0
    if _ctx = 0 orelse _model = 0 orelse _vocab = 0 then
        _err = "Context is not initialized"
        return false
    end if
    if maxTokens <= 0 then
        _err = "maxTokens must be positive (got " + str(maxTokens) + ")"
        return false
    end if

    llama_memory_clear(llama_get_memory(_ctx), true)

    dim prompt as string = this.buildAskPrompt(systemPrompt, userPrompt)
    dim nTok as long = this.countPromptTokens(prompt)
    if nTok < 0 then return false

    dim toks as llama_token ptr = callocate(nTok * sizeof(llama_token))
    if toks = 0 then
        _err = "Out of memory allocating tokens"
        return false
    end if
    dim nFilled as long = llama_tokenize(_vocab, strptr(prompt), len(prompt), toks, nTok, true, true)
    if nFilled < 0 then
        deallocate(toks)
        _err = "Tokenization failed"
        return false
    end if
    nTok = nFilled

    '' Budget check: prompt + reply budget must fit the context.
    if nTok + maxTokens > _nCtx then
        _err = "Prompt budget exceeded: prompt tokens (" + str(nTok) + ") + maxTokens (" + str(maxTokens) + ") > context size (" + str(_nCtx) + ")"
        outText = ""
        deallocate(toks)
        return false
    end if

    if this.decodePrompt(toks, nTok) = false then
        deallocate(toks)
        return false
    end if
    deallocate(toks)

    '' The prompt has been decoded: from here a failure reports the prompt count.
    _tokensUsed = nTok

    dim smp as llama_sampler ptr = build_sampler_chain(_vocab, settings)
    if smp = 0 then
        _err = "Failed to create sampler chain"
        return false
    end if

    dim result as string = ""
    dim nCur as long = nTok
    dim nGen as long = 0
    dim reason as llama_fb.FinishReason = FINISH_NONE

    while nGen < maxTokens
        dim tok as llama_token = llama_sampler_sample(smp, _ctx, -1)
        if llama_token_is_eog(_vocab, tok) then
            reason = FINISH_EOS
            exit while
        end if

        dim pbuf as zstring ptr = callocate(512)
        if pbuf = 0 then exit while
        dim stopNow as boolean = false
        dim stopSeq as boolean = false
        dim plen as long = llama_token_to_piece(_vocab, tok, pbuf, 512, 0, true)
        if plen < 0 then
            '' The piece does not fit the fixed buffer: allocate the required size.
            dim need as long = -plen
            deallocate(pbuf)
            pbuf = callocate(need)
            if pbuf <> 0 then
                plen = llama_token_to_piece(_vocab, tok, pbuf, need, 0, true)
            else
                plen = 0
            end if
        end if
        if plen > 0 then
            dim piece as string = left(*pbuf, plen)
            if asciiOnly then piece = filter_ascii(piece)
            result += piece
            if len(settings.stopOn) > 0 then
                dim stopPos as long = instr(result, settings.stopOn)
                if stopPos > 0 then
                    result = left(result, stopPos - 1)
                    stopSeq = true
                end if
            end if
            if stopSeq = false andalso onToken <> 0 then
                if onToken(strptr(piece), userData) = false then stopNow = true
            end if
        end if
        if pbuf <> 0 then deallocate(pbuf)
        if stopSeq then
            nCur += 1
            nGen += 1
            reason = FINISH_STOP_SEQUENCE
            exit while
        end if
        if stopNow then
            nCur += 1
            nGen += 1
            reason = FINISH_STOPPED
            exit while
        end if

        dim b2 as llama_batch = llama_batch_init(1, 0, 1)
        dim t2 as llama_token ptr = b2.token
        dim p2 as llama_pos ptr = b2.pos
        dim n2 as long ptr = b2.n_seq_id
        dim s2 as llama_seq_id ptr ptr = b2.seq_id
        dim l2 as byte ptr = b2.logits
        t2[0] = tok
        if p2 <> 0 then p2[0] = nCur
        n2[0] = 1
        if s2 <> 0 then
            dim ss as llama_seq_id ptr = s2[0]
            if ss <> 0 then *ss = 0
        end if
        l2[0] = 1
        b2.n_tokens = 1
        dim rc2 as long = llama_decode(_ctx, b2)
        llama_batch_free(b2)
        if rc2 <> 0 then
            _err = "llama_decode failed during generation (rc=" + str(rc2) + ")"
            llama_sampler_free(smp)
            '' The prompt was decoded, so tokensUsed() reports the prompt count.
            outText = result
            return false
        end if

        nCur += 1
        nGen += 1
    wend

    if reason = FINISH_NONE andalso nGen >= maxTokens then
        reason = FINISH_MAX_TOKENS
    end if

    _tokensUsed = nCur
    _finish = reason
    llama_sampler_free(smp)
    _err = ""
    outText = result
    return true
end function

'' ------------------------------------------------------------
'' LlamaChat
'' ------------------------------------------------------------

public constructor LlamaChat()
    _ctx = 0
    _model = 0
    _vocab = 0
    _err = ""
    _system = ""
    _status = CHAT_OK
    _nCtx = 8192
    _nBatch = 512
    _reserve = 256
    _nPast = 0
    _decodedMsgCount = 0
    _sessionTokens = 0
    _roles = 0
    _contents = 0
    _msgCount = 0
    _msgCap = 0
    _allToks = 0
    _nAllTok = 0
    _allTokCap = 0
end constructor

public destructor LlamaChat()
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    if _roles <> 0 then
        delete[] _roles
        _roles = 0
    end if
    if _contents <> 0 then
        delete[] _contents
        _contents = 0
    end if
    if _allToks <> 0 then
        deallocate(_allToks)
        _allToks = 0
    end if
    _msgCount = 0
    _msgCap = 0
    _nAllTok = 0
    _allTokCap = 0
end destructor

private function LlamaChat.ensureMsgCap(byval need as long) as boolean
    if need <= _msgCap then return true
    dim newCap as long = _msgCap
    if newCap < 16 then newCap = 16
    while newCap < need
        newCap *= 2
    wend
    dim nr as string ptr = new string[newCap]
    dim nc as string ptr = new string[newCap]
    if nr = 0 orelse nc = 0 then
        if nr <> 0 then delete[] nr
        if nc <> 0 then delete[] nc
        return false
    end if
    for i as long = 0 to _msgCount - 1
        nr[i] = _roles[i]
        nc[i] = _contents[i]
    next
    if _roles <> 0 then delete[] _roles
    if _contents <> 0 then delete[] _contents
    _roles = nr
    _contents = nc
    _msgCap = newCap
    return true
end function

private function LlamaChat.ensureTokCap(byval need as long) as boolean
    if need <= _allTokCap then return true
    dim newCap as long = _allTokCap
    if newCap < 1024 then newCap = 1024
    while newCap < need
        newCap *= 2
    wend
    dim nt as llama_token ptr = reallocate(_allToks, newCap * sizeof(llama_token))
    if nt = 0 then return false
    _allToks = nt
    _allTokCap = newCap
    return true
end function

public function LlamaChat.init(byref m as LlamaModel, byref systemPrompt as const string, byval ctxSize as long = 8192, byval nBatch as long = 512, byval reserveTokens as long = 256) as boolean
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    '' A failed init must leave handle(), model(), and vocab() all null.
    _model = 0
    _vocab = 0
    if m.handle = 0 then
        _err = "Model is not loaded"
        _status = CHAT_FAILED
        return false
    end if
    if ctxSize <= 0 then
        _err = "ctxSize must be positive (got " + str(ctxSize) + ")"
        _status = CHAT_FAILED
        return false
    end if
    if nBatch <= 0 then
        _err = "nBatch must be positive (got " + str(nBatch) + ")"
        _status = CHAT_FAILED
        return false
    end if
    if reserveTokens < 0 then
        _err = "reserveTokens must be zero or positive (got " + str(reserveTokens) + ")"
        _status = CHAT_FAILED
        return false
    end if
    _model = m.handle
    _vocab = m.vocab
    dim cparams as llama_context_params = llama_context_default_params()
    cparams.n_ctx = culng(ctxSize)
    cparams.n_batch = culng(nBatch)
    _ctx = llama_init_from_model(_model, cparams)
    if _ctx = 0 then
        _model = 0
        _vocab = 0
        _err = "Failed to create chat context"
        _status = CHAT_FAILED
        return false
    end if
    _system = systemPrompt
    _nCtx = ctxSize
    _nBatch = nBatch
    _reserve = reserveTokens
    _nPast = 0
    _nAllTok = 0
    _sessionTokens = 0
    _msgCount = 0
    _decodedMsgCount = 0
    _status = CHAT_OK
    _err = ""

    '' Seed transcript with system message (not decoded until first say).
    if this.ensureMsgCap(1) = false then
        llama_free(_ctx)
        _ctx = 0
        _model = 0
        _vocab = 0
        _err = "Out of memory growing chat transcript"
        _status = CHAT_FAILED
        return false
    end if
    _roles[0] = "system"
    _contents[0] = _system
    _msgCount = 1
    _decodedMsgCount = 0
    return true
end function

public function LlamaChat.status() as ChatStatus
    return _status
end function

public function LlamaChat.lastError() as string
    return _err
end function

public function LlamaChat.tokensUsed() as long
    return _nPast
end function

public function LlamaChat.tokensFree() as long
    if _ctx = 0 then return 0
    dim freeTok as long = _nCtx - _nPast
    if freeTok < 0 then freeTok = 0
    return freeTok
end function

public function LlamaChat.reserve() as long
    return _reserve
end function

public property LlamaChat.handle() as llama_context ptr
    return _ctx
end property

public property LlamaChat.model() as llama_model ptr
    return _model
end property

public property LlamaChat.vocab() as const llama_vocab ptr
    return _vocab
end property

public function LlamaChat.messageCount() as long
    return _msgCount
end function

public function LlamaChat.messageRole(byval index as long) as string
    if index < 0 orelse index >= _msgCount then return ""
    return _roles[index]
end function

public function LlamaChat.messageContent(byval index as long) as string
    if index < 0 orelse index >= _msgCount then return ""
    return _contents[index]
end function

public function LlamaChat.appendMessage(byref role as const string, byref content as const string) as boolean
    if this.ensureMsgCap(_msgCount + 1) = false then
        _err = "Out of memory growing chat transcript"
        return false
    end if
    _roles[_msgCount] = role
    _contents[_msgCount] = content
    _msgCount += 1
    return true
end function

private function LlamaChat.tokenizeText(byref text as const string, byval addSpecial as boolean, byref outCount as long) as llama_token ptr
    outCount = 0
    dim maxT as long = len(text) + 64
    if maxT < 256 then maxT = 256
    dim toks as llama_token ptr = callocate(maxT * sizeof(llama_token))
    if toks = 0 then return 0
    dim nTok as long = llama_tokenize(_vocab, strptr(text), len(text), toks, maxT, addSpecial, true)
    if nTok < 0 then
        dim need as long = -nTok
        deallocate(toks)
        toks = callocate(need * sizeof(llama_token))
        if toks = 0 then return 0
        nTok = llama_tokenize(_vocab, strptr(text), len(text), toks, need, addSpecial, true)
        if nTok < 0 then
            deallocate(toks)
            return 0
        end if
    end if
    outCount = nTok
    return toks
end function

private function LlamaChat.decodeTokens(byval toks as llama_token ptr, byval nTok as long, byval startPos as long) as boolean
    if nTok <= 0 then return true
    '' Decode in chunks of _nBatch.
    dim off as long = 0
    while off < nTok
        dim chunk as long = nTok - off
        if chunk > _nBatch then chunk = _nBatch
        dim batch as llama_batch = llama_batch_init(chunk, 0, 1)
        dim tokArr as llama_token ptr = batch.token
        dim posArr as llama_pos ptr = batch.pos
        dim nseqArr as long ptr = batch.n_seq_id
        dim seqArr as llama_seq_id ptr ptr = batch.seq_id
        dim logArr as byte ptr = batch.logits
        for i as long = 0 to chunk - 1
            tokArr[i] = toks[off + i]
            if posArr <> 0 then posArr[i] = startPos + off + i
            nseqArr[i] = 1
            if seqArr <> 0 then
                dim s as llama_seq_id ptr = seqArr[i]
                if s <> 0 then *s = 0
            end if
            logArr[i] = 0
        next
        '' We only need logits on the very last token of the whole prompt.
        if (off + chunk) = nTok then
            logArr[chunk - 1] = 1
        end if
        batch.n_tokens = chunk
        dim rc as long = llama_decode(_ctx, batch)
        llama_batch_free(batch)
        if rc <> 0 then
            _err = "llama_decode failed in chat (rc=" + str(rc) + ")"
            return false
        end if
        off += chunk
    wend
    return true
end function

private function LlamaChat.generate(byref settings as const SamplerSettings, byval maxTokens as long, byval asciiOnly as boolean, byval onToken as TokenCallback, byval userData as any ptr, byref outText as string) as boolean
    outText = ""
    dim smp as llama_sampler ptr = build_sampler_chain(_vocab, settings)
    if smp = 0 then
        _err = "Failed to create sampler chain"
        return false
    end if

    dim nCur as long = _nPast
    dim nGen as long = 0
    while nGen < maxTokens
        dim tok as llama_token = llama_sampler_sample(smp, _ctx, -1)
        if llama_token_is_eog(_vocab, tok) then
            '' Store EOG in token history? not necessary; session save stores tokens we pass.
            exit while
        end if

        '' append token to history
        if this.ensureTokCap(_nAllTok + 1) = false then
            _err = "Out of memory growing token history"
            llama_sampler_free(smp)
            _nPast = nCur
            return false
        end if
        _allToks[_nAllTok] = tok
        _nAllTok += 1

        dim pbuf as zstring ptr = callocate(512)
        if pbuf = 0 then exit while
        dim stopNow as boolean = false
        dim stopSeq as boolean = false
        dim plen as long = llama_token_to_piece(_vocab, tok, pbuf, 512, 0, true)
        if plen < 0 then
            '' The piece does not fit the fixed buffer: allocate the required size.
            dim need as long = -plen
            deallocate(pbuf)
            pbuf = callocate(need)
            if pbuf <> 0 then
                plen = llama_token_to_piece(_vocab, tok, pbuf, need, 0, true)
            else
                plen = 0
            end if
        end if
        if plen > 0 then
            dim piece as string = left(*pbuf, plen)
            if asciiOnly then piece = filter_ascii(piece)
            outText += piece
            if len(settings.stopOn) > 0 then
                dim stopPos as long = instr(outText, settings.stopOn)
                if stopPos > 0 then
                    outText = left(outText, stopPos - 1)
                    stopSeq = true
                end if
            end if
            if stopSeq = false andalso onToken <> 0 then
                if onToken(strptr(piece), userData) = false then stopNow = true
            end if
        end if
        if pbuf <> 0 then deallocate(pbuf)

        dim b2 as llama_batch = llama_batch_init(1, 0, 1)
        dim t2 as llama_token ptr = b2.token
        dim p2 as llama_pos ptr = b2.pos
        dim n2 as long ptr = b2.n_seq_id
        dim s2 as llama_seq_id ptr ptr = b2.seq_id
        dim l2 as byte ptr = b2.logits
        t2[0] = tok
        if p2 <> 0 then p2[0] = nCur
        n2[0] = 1
        if s2 <> 0 then
            dim ss as llama_seq_id ptr = s2[0]
            if ss <> 0 then *ss = 0
        end if
        l2[0] = 1
        b2.n_tokens = 1
        dim rc2 as long = llama_decode(_ctx, b2)
        llama_batch_free(b2)
        if rc2 <> 0 then
            _err = "llama_decode failed during chat generation (rc=" + str(rc2) + ")"
            llama_sampler_free(smp)
            _nPast = nCur
            return false
        end if
        nCur += 1
        nGen += 1
        if stopSeq then exit while
        if stopNow then exit while
    wend

    _nPast = nCur
    llama_sampler_free(smp)
    return true
end function

private function format_chat_msg(byref role as const string, byref content as const string) as string
    return "<|im_start|>" + role + chr(10) + content + chr(10) + "<|im_end|>" + chr(10)
end function

private function format_assistant_prefill() as string
    return "<|im_start|>assistant" + chr(10) + "<think></think>" + chr(10) + chr(10)
end function

public function LlamaChat.say(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byref outText as string) as ChatStatus
    return this.sayStream(userText, settings, maxTokens, asciiOnly, 0, 0, outText)
end function

public function LlamaChat.sayStream(byref userText as const string, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as ChatStatus
    outText = ""
    if _ctx = 0 orelse _model = 0 orelse _vocab = 0 then
        _err = "Chat is not initialized"
        _status = CHAT_FAILED
        return _status
    end if
    if _status = CHAT_FAILED then
        if _err = "" then _err = "Chat is in failed state; call init() to recover"
        return CHAT_FAILED
    end if
    if maxTokens <= 0 then
        _err = "maxTokens must be positive (got " + str(maxTokens) + ")"
        _status = CHAT_FAILED
        return _status
    end if

    '' Append the user message to transcript.
    if this.appendMessage("user", userText) = false then
        _status = CHAT_FAILED
        return _status
    end if

    return this.generateAssistantReply(settings, maxTokens, asciiOnly, onToken, userData, outText)
end function

public function LlamaChat.generateAssistantReply(byref settings as const SamplerSettings, byval maxTokens as long = 256, byval asciiOnly as boolean = false, byval onToken as TokenCallback = 0, byval userData as any ptr = 0, byref outText as string) as ChatStatus
    outText = ""
    if _ctx = 0 orelse _model = 0 orelse _vocab = 0 then
        _err = "Chat is not initialized"
        _status = CHAT_FAILED
        return _status
    end if
    if _status = CHAT_FAILED then
        if _err = "" then _err = "Chat is in failed state; call init() to recover"
        return CHAT_FAILED
    end if
    if maxTokens <= 0 then
        _err = "maxTokens must be positive (got " + str(maxTokens) + ")"
        _status = CHAT_FAILED
        return _status
    end if

    '' Build delta text from undecoded messages.
    dim delta as string = ""
    if _nPast = 0 then
        '' Include system message (index 0) if present and undecoded.
        dim startIdx as long = _decodedMsgCount
        if startIdx = 0 and _msgCount > 0 then
            '' emit system first
            delta += format_chat_msg(_roles[0], _contents[0])
            startIdx = 1
        end if
        for i as long = startIdx to _msgCount - 1
            delta += format_chat_msg(_roles[i], _contents[i])
        next
        delta += format_assistant_prefill()
    else
        '' Close previous assistant turn, then emit undecoded messages.
        delta += "<|im_end|>" + chr(10)
        for i as long = _decodedMsgCount to _msgCount - 1
            delta += format_chat_msg(_roles[i], _contents[i])
        next
        delta += format_assistant_prefill()
    end if

    dim nDelta as long = 0
    dim deltaToks as llama_token ptr = this.tokenizeText(delta, (_nPast = 0), nDelta)
    if deltaToks = 0 then
        _err = "Tokenization failed for chat delta"
        _status = CHAT_FAILED
        return _status
    end if

    '' Budget check: prompt delta + held-back space must fit. Generation can use
    '' up to maxTokens, so the effective hold-back is the larger of the reserve
    '' and this call's maxTokens.
    dim holdBack as long = _reserve
    if maxTokens > holdBack then holdBack = maxTokens
    dim need as long = nDelta + holdBack
    if need > (_nCtx - _nPast) then
        deallocate(deltaToks)
        '' Roll back undecoded transcript messages so the transcript only contains
        '' turns the context has seen. The chat remains usable. Never drop the
        '' seeded system message: before the first decode it is the only row.
        dim rollbackTo as long = _decodedMsgCount
        if rollbackTo < 1 andalso _msgCount > 0 then rollbackTo = 1
        _msgCount = rollbackTo
        _err = "Chat context budget exhausted"
        _status = CHAT_FULL
        outText = ""
        return _status
    end if

    '' Decode delta.
    if this.decodeTokens(deltaToks, nDelta, _nPast) = false then
        deallocate(deltaToks)
        _status = CHAT_FAILED
        return _status
    end if

    '' Append delta tokens to history.
    if this.ensureTokCap(_nAllTok + nDelta) = false then
        deallocate(deltaToks)
        _err = "Out of memory growing token history"
        _status = CHAT_FAILED
        return _status
    end if
    for i as long = 0 to nDelta - 1
        _allToks[_nAllTok + i] = deltaToks[i]
    next
    _nAllTok += nDelta
    _nPast += nDelta
    _decodedMsgCount = _msgCount

    deallocate(deltaToks)

    '' Generate.
    dim reply as string = ""
    if this.generate(settings, maxTokens, asciiOnly, onToken, userData, reply) = false then
        if _err = "" then _err = "Generation failed"
        outText = reply
        _status = CHAT_FAILED
        return _status
    end if

    '' Append assistant reply to transcript.
    if this.appendMessage("assistant", reply) = false then
        outText = reply
        _status = CHAT_FAILED
        return _status
    end if
    _decodedMsgCount = _msgCount
    _status = CHAT_OK
    _err = ""
    outText = reply
    return _status
end function

public function LlamaChat.saveSession(byref path as const string) as boolean
    if _ctx = 0 then
        _err = "Chat is not initialized"
        return false
    end if
    dim ok as bool = llama_state_save_file(_ctx, strptr(path), _allToks, culng(_nAllTok))
    if ok = 0 then
        _err = "Failed to save session: " + path
        return false
    end if
    _sessionTokens = _nAllTok
    _err = ""
    return true
end function

public function LlamaChat.loadSession(byref path as const string) as boolean
    if _ctx = 0 then
        _err = "Chat is not initialized"
        return false
    end if

    '' Pre-read the session header so an oversized session is reported with the
    '' specific fit error at any context size (the C loader rejects over-capacity
    '' files before it reports the count).
    dim f as integer = freefile()
    if open(path, for binary, access read, as #f) = 0 then
        dim magic as ulong
        dim ver as ulong
        dim fileCount as ulong
        if lof(f) >= 12 then
            get #f, , magic
            get #f, , ver
            get #f, , fileCount
            close #f
            if clng(fileCount) > _nCtx then
                _err = "Session does not fit this chat context: session tokens=" + str(clng(fileCount)) + " ctx=" + str(_nCtx)
                _status = CHAT_FAILED
                return false
            end if
        else
            close #f
        end if
    end if

    '' Size the token buffer above the context size so an oversized session reaches
    '' the explicit fit check below instead of failing inside llama_state_load_file.
    dim cap as long = _nCtx + 1024
    if cap < 1024 then cap = 1024
    dim toks as llama_token ptr = callocate(culng(cap) * sizeof(llama_token))
    if toks = 0 then
        _err = "Out of memory loading session"
        _status = CHAT_FAILED
        return false
    end if
    dim nCount as uinteger = 0
    dim ok as bool = llama_state_load_file(_ctx, strptr(path), toks, culng(cap), @nCount)
    if ok = 0 then
        dim savedCount as long = clng(nCount)
        deallocate(toks)
        if savedCount > _nCtx then
            _err = "Session does not fit this chat context: session tokens=" + str(savedCount) + " ctx=" + str(_nCtx)
        else
            _err = "Failed to load session: " + path
        end if
        _status = CHAT_FAILED
        return false
    end if

    if clng(nCount) > _nCtx then
        deallocate(toks)
        _err = "Session does not fit this chat context: session tokens=" + str(clng(nCount)) + " ctx=" + str(_nCtx)
        _status = CHAT_FAILED
        return false
    end if

    '' Restore token history.
    if this.ensureTokCap(clng(nCount)) = false then
        deallocate(toks)
        _err = "Out of memory growing token history for session load"
        _status = CHAT_FAILED
        return false
    end if
    for i as uinteger = 0 to nCount - 1
        _allToks[i] = toks[i]
    next
    _nAllTok = clng(nCount)
    _nPast = clng(nCount)
    _sessionTokens = clng(nCount)
    '' The transcript is treated as fully decoded after a successful load; the
    '' caller is responsible for having rebuilt it to match the session.
    _decodedMsgCount = _msgCount
    _status = CHAT_OK
    _err = ""
    deallocate(toks)
    return true
end function

public function LlamaChat.lastSessionTokenCount() as long
    return _sessionTokens
end function

'' ------------------------------------------------------------
'' Embedding
'' ------------------------------------------------------------

public constructor Embedding()
    this.data = 0
    this.count = 0
end constructor

public constructor Embedding(byref other as const Embedding)
    this.data = 0
    this.count = 0
    if other.data <> 0 andalso other.count > 0 then
        this.data = callocate(other.count * sizeof(single))
        if this.data <> 0 then
            memcpy(this.data, other.data, other.count * sizeof(single))
            this.count = other.count
        end if
    end if
end constructor

public destructor Embedding()
    if this.data <> 0 then
        deallocate(this.data)
        this.data = 0
    end if
    this.count = 0
end destructor

public operator Embedding.let(byref other as const Embedding)
    if @this = @other then exit operator
    if this.data <> 0 then
        deallocate(this.data)
        this.data = 0
    end if
    this.count = 0
    if other.data <> 0 andalso other.count > 0 then
        this.data = callocate(other.count * sizeof(single))
        if this.data <> 0 then
            memcpy(this.data, other.data, other.count * sizeof(single))
            this.count = other.count
        end if
    end if
end operator

'' ------------------------------------------------------------
'' LlamaEmbedder
'' ------------------------------------------------------------

public constructor LlamaEmbedder()
    _model = 0
    _ctx = 0
    _vocab = 0
    _err = ""
    _nEmbd = 0
    _profile = EMBED_QWEN3
    _poolingType = LLAMA_POOLING_TYPE_LAST
    _nCtx = 1024
    _addSpecial = false
    _appendEos = true
    _docPrefix = ""
    _queryPrefix = ""
end constructor

public destructor LlamaEmbedder()
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    if _model <> 0 then
        llama_model_free(_model)
        _model = 0
    end if
    _vocab = 0
end destructor

private sub apply_embed_profile(byref profile as EmbedProfileKind, byref pooling as long, byref nCtx as long, byref addSpecial as boolean, byref appendEos as boolean, byref docPrefix as string, byref queryPrefix as string)
    if profile = EMBED_QWEN3 then
        pooling = LLAMA_POOLING_TYPE_LAST
        nCtx = 1024
        addSpecial = false
        appendEos = true
        docPrefix = ""
        queryPrefix = "Instruct: Given a game lore question, retrieve relevant codex entries that answer the question" + chr(10) + "Query: "
    else
        pooling = LLAMA_POOLING_TYPE_MEAN
        nCtx = 1024
        addSpecial = true
        appendEos = false
        docPrefix = "search_document: "
        queryPrefix = "search_query: "
    end if
end sub

public function LlamaEmbedder.load(byref path as const string, byval profileKind as EmbedProfileKind, byval nGpuLayers as long = -1) as boolean
    if _ctx <> 0 then
        llama_free(_ctx)
        _ctx = 0
    end if
    if _model <> 0 then
        llama_model_free(_model)
        _model = 0
    end if
    _vocab = 0
    _nEmbd = 0

    _profile = profileKind
    apply_embed_profile(profileKind, _poolingType, _nCtx, _addSpecial, _appendEos, _docPrefix, _queryPrefix)

    dim mparams as llama_model_params = llama_model_default_params()
    mparams.n_gpu_layers = nGpuLayers
    _model = llama_model_load_from_file(strptr(path), mparams)
    if _model = 0 then
        _err = "Failed to load embedding model: " + path
        return false
    end if
    _vocab = llama_model_get_vocab(_model)
    _nEmbd = llama_model_n_embd(_model)

    dim cparams as llama_context_params = llama_context_default_params()
    dim cp as lfb_ctx_params ptr = cast(lfb_ctx_params ptr, @cparams)
    cp->n_ctx = culng(_nCtx)
    cp->n_batch = 1024
    cp->n_ubatch = 1024
    cp->n_seq_max = 1
    cp->pooling_type = _poolingType
    cp->embeddings = true
    _ctx = llama_init_from_model(_model, cparams)
    if _ctx = 0 then
        _err = "Failed to create embedding context"
        llama_model_free(_model)
        _model = 0
        _vocab = 0
        _nEmbd = 0
        return false
    end if

    _err = ""
    return true
end function

public function LlamaEmbedder.loadQwen3Default(byref modelPath as const string, byval nGpuLayers as long) as boolean
    dim url as string = "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf"
    dim errMsg as string = ""
    if ensure_model_file(modelPath, url, errMsg) = false then
        _err = errMsg
        return false
    end if
    return this.load(modelPath, EMBED_QWEN3, nGpuLayers)
end function

public function LlamaEmbedder.loadNomicDefault(byref modelPath as const string, byval nGpuLayers as long) as boolean
    dim url as string = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf"
    dim errMsg as string = ""
    if ensure_model_file(modelPath, url, errMsg) = false then
        _err = errMsg
        return false
    end if
    return this.load(modelPath, EMBED_NOMIC, nGpuLayers)
end function

public function LlamaEmbedder.lastError() as string
    return _err
end function

public function LlamaEmbedder.embeddingSize() as long
    return _nEmbd
end function

public property LlamaEmbedder.handle() as llama_context ptr
    return _ctx
end property

public property LlamaEmbedder.model() as llama_model ptr
    return _model
end property

public property LlamaEmbedder.vocab() as const llama_vocab ptr
    return _vocab
end property

public property LlamaEmbedder.profile() as EmbedProfileKind
    return _profile
end property

private function LlamaEmbedder.embedOne(byref text as const string, byval outVec as single ptr) as boolean
    if _ctx = 0 orelse _model = 0 orelse _vocab = 0 then
        _err = "Embedder is not initialized"
        return false
    end if
    if outVec = 0 then
        _err = "Output vector is null"
        return false
    end if

    dim maxT as long = len(text) + 64
    if maxT < 4096 then maxT = 4096
    dim toks as llama_token ptr = callocate(maxT * sizeof(llama_token))
    if toks = 0 then
        _err = "Out of memory allocating tokens"
        return false
    end if
    dim addSpec as boolean = _addSpecial
    dim nTok as long = llama_tokenize(_vocab, strptr(text), len(text), toks, maxT, addSpec, false)
    if nTok < 0 then
        dim need as long = -nTok
        deallocate(toks)
        toks = callocate(need * sizeof(llama_token))
        if toks = 0 then
            _err = "Out of memory allocating tokens"
            return false
        end if
        nTok = llama_tokenize(_vocab, strptr(text), len(text), toks, need, addSpec, false)
        if nTok < 0 then
            deallocate(toks)
            _err = "Tokenization failed"
            return false
        end if
    end if

    if _appendEos then
        dim eos as llama_token = llama_vocab_eos(_vocab)
        '' ensure capacity
        dim tmp as llama_token ptr = callocate((nTok + 1) * sizeof(llama_token))
        if tmp = 0 then
            deallocate(toks)
            _err = "Out of memory"
            return false
        end if
        for i as long = 0 to nTok - 1
            tmp[i] = toks[i]
        next
        tmp[nTok] = eos
        deallocate(toks)
        toks = tmp
        nTok += 1
    end if

    if nTok <= 0 then
        deallocate(toks)
        _err = "No tokens produced for embedding"
        return false
    end if

    llama_memory_clear(llama_get_memory(_ctx), true)

    dim batch as llama_batch = llama_batch_init(nTok, 0, 1)
    dim tokArr as llama_token ptr = batch.token
    dim posArr as llama_pos ptr = batch.pos
    dim nseqArr as long ptr = batch.n_seq_id
    dim seqArr as llama_seq_id ptr ptr = batch.seq_id
    dim logArr as byte ptr = batch.logits
    for i as long = 0 to nTok - 1
        tokArr[i] = toks[i]
        if posArr <> 0 then posArr[i] = i
        nseqArr[i] = 1
        if seqArr <> 0 then
            dim s as llama_seq_id ptr = seqArr[i]
            if s <> 0 then *s = 0
        end if
        if _poolingType = LLAMA_POOLING_TYPE_MEAN then
            logArr[i] = 1
        else
            if i = nTok - 1 then
                logArr[i] = 1
            else
                logArr[i] = 0
            end if
        end if
    next
    batch.n_tokens = nTok

    dim rc as long
    if (llama_model_has_encoder(_model) <> 0) orelse (llama_get_memory(_ctx) = 0) then
        rc = llama_encode(_ctx, batch)
    else
        rc = llama_decode(_ctx, batch)
    end if
    llama_batch_free(batch)
    if rc <> 0 then
        deallocate(toks)
        _err = "Embedding decode/encode failed (rc=" + str(rc) + ")"
        return false
    end if

    dim src as single ptr = llama_get_embeddings_seq(_ctx, 0)
    if src = 0 then
        '' fallback
        src = llama_get_embeddings(_ctx)
    end if
    if src = 0 then
        deallocate(toks)
        _err = "No embeddings returned"
        return false
    end if

    for i as long = 0 to _nEmbd - 1
        outVec[i] = src[i]
    next
    deallocate(toks)

    '' L2 normalize
    dim norm as double = 0.0
    for i as long = 0 to _nEmbd - 1
        norm += cdbl(outVec[i]) * cdbl(outVec[i])
    next
    norm = sqr(norm)
    if norm > 0.0 then
        for i as long = 0 to _nEmbd - 1
            outVec[i] = csng(cdbl(outVec[i]) / norm)
        next
    end if

    _err = ""
    return true
end function

public function LlamaEmbedder.embedDocumentTo(byref text as const string, byval outVec as single ptr) as boolean
    dim s as string = _docPrefix + text
    return this.embedOne(s, outVec)
end function

public function LlamaEmbedder.embedQueryTo(byref text as const string, byval outVec as single ptr) as boolean
    dim s as string = _queryPrefix + text
    return this.embedOne(s, outVec)
end function

public function LlamaEmbedder.embedDocument(byref text as const string) as Embedding
    dim out as Embedding
    if _nEmbd <= 0 then
        _err = "Embedder is not initialized"
        function = out
        exit function
    end if
    dim v as single ptr = callocate(_nEmbd * sizeof(single))
    if v = 0 then
        _err = "Out of memory allocating embedding vector"
        function = out
        exit function
    end if
    if this.embedDocumentTo(text, v) = false then
        deallocate(v)
        function = out
        exit function
    end if
    out.data = v
    out.count = _nEmbd
    function = out
    out.data = 0
    out.count = 0
end function

public function LlamaEmbedder.embedQuery(byref text as const string) as Embedding
    dim out as Embedding
    if _nEmbd <= 0 then
        _err = "Embedder is not initialized"
        function = out
        exit function
    end if
    dim v as single ptr = callocate(_nEmbd * sizeof(single))
    if v = 0 then
        _err = "Out of memory allocating embedding vector"
        function = out
        exit function
    end if
    if this.embedQueryTo(text, v) = false then
        deallocate(v)
        function = out
        exit function
    end if
    out.data = v
    out.count = _nEmbd
    function = out
    out.data = 0
    out.count = 0
end function

public function cosine(byval a as const single ptr, byval b as const single ptr, byval n as long) as single
    dim s as double = 0.0
    for i as long = 0 to n - 1
        s += cdbl(a[i]) * cdbl(b[i])
    next
    return csng(s)
end function

public function cosine(byref a as const Embedding, byref b as const Embedding, byref outSim as single) as boolean
    outSim = 0.0f
    if a.data = 0 orelse b.data = 0 then return false
    if a.count <> b.count then return false
    outSim = cosine(a.data, b.data, a.count)
    return true
end function

'' ------------------------------------------------------------
'' LlamaTools
'' ------------------------------------------------------------

public constructor LlamaTools()
    _defs = 0
    _count = 0
    _cap = 0
    _err = ""
    _lastCallCount = 0
end constructor

public destructor LlamaTools()
    if _defs <> 0 then
        delete[] _defs
        _defs = 0
    end if
    _count = 0
    _cap = 0
end destructor

private function LlamaTools.ensureCap(byval need as long) as boolean
    if need <= _cap then return true
    dim newCap as long = _cap
    if newCap < 8 then newCap = 8
    while newCap < need
        newCap *= 2
    wend
    dim nd as LlamaToolDef ptr = new LlamaToolDef[newCap]
    if nd = 0 then
        _err = "Out of memory growing tool definitions"
        return false
    end if
    for i as long = 0 to _count - 1
        nd[i] = _defs[i]
    next
    if _defs <> 0 then delete[] _defs
    _defs = nd
    _cap = newCap
    return true
end function

public function LlamaTools.add(byref toolName as const string, byref description as const string, byref paramsJson as const string, byval handler as LlamaToolHandler, byval userData as any ptr = 0) as boolean
    if handler = 0 then
        _err = "Tool handler is null: " + toolName
        return false
    end if
    if this.ensureCap(_count + 1) = false then return false
    _defs[_count].name = toolName
    _defs[_count].description = description
    _defs[_count].paramsJson = paramsJson
    _defs[_count].handler = handler
    _defs[_count].userData = userData
    _count += 1
    _err = ""
    return true
end function

public function LlamaTools.count() as long
    return _count
end function

public function LlamaTools.lastError() as string
    return _err
end function

public function LlamaTools.lastToolCallCount() as long
    return _lastCallCount
end function

private function trim_ws(byref s as const string) as string
    dim t as string = s
    '' trim spaces, tabs, newlines, CR
    while len(t) > 0
        dim c as integer = asc(left(t, 1))
        if c = 32 orelse c = 9 orelse c = 10 orelse c = 13 then
            t = mid(t, 2)
        else
            exit while
        end if
    wend
    while len(t) > 0
        dim c as integer = asc(right(t, 1))
        if c = 32 orelse c = 9 orelse c = 10 orelse c = 13 then
            t = left(t, len(t) - 1)
        else
            exit while
        end if
    wend
    return t
end function

public function LlamaTools.definitionsJson() as string
    if _count <= 0 then return "[]"
    '' Ownership (fbejson): addChild() stores the JSONvalue pointer in a JSONpair
    '' owned by the JSONobject; JSONpair destructor deletes that value. A JSONvalue
    '' constructed from a JSONobject/JSONarray takes ownership and its destructor
    '' deletes the child. JSONarray(items, count) takes ownership of the items
    '' buffer and of each element; its destructor deletes every element then
    '' delete[]s the buffer. So items must be allocated with new[] (not callocate),
    '' and the array must own it (no manual deallocate).
    dim items as json.JSONvalue ptr ptr = new json.JSONvalue ptr[_count]
    if items = 0 then
        _err = "Out of memory building tool definitions JSON"
        return ""
    end if
    dim made as long = 0
    dim obj as json.JSONobject ptr = 0
    dim v as json.JSONvalue ptr = 0
    dim ok as boolean = true
    for i as long = 0 to _count - 1
        obj = new json.JSONobject
        if obj = 0 then
            ok = false
            exit for
        end if
        v = new json.JSONvalue(_defs[i].name)
        if v = 0 then
            ok = false
            exit for
        end if
        obj->addChild("name", v)
        v = new json.JSONvalue(_defs[i].description)
        if v = 0 then
            ok = false
            exit for
        end if
        obj->addChild("description", v)
        dim pobj as json.JSONobject ptr = new json.JSONobject
        if pobj = 0 then
            ok = false
            exit for
        end if
        if len(_defs[i].paramsJson) > 0 then
            pobj->loadString(_defs[i].paramsJson)
        end if
        v = new json.JSONvalue(pobj)
        if v = 0 then
            delete pobj
            ok = false
            exit for
        end if
        obj->addChild("parameters", v)
        v = new json.JSONvalue(obj)
        if v = 0 then
            ok = false
            exit for
        end if
        items[i] = v
        made += 1
        obj = 0
        v = 0
    next
    if ok = false then
        if obj <> 0 then delete obj
        for j as long = 0 to made - 1
            delete items[j]
        next
        delete[] items
        _err = "Out of memory building tool definitions JSON"
        return ""
    end if
    dim arr as json.JSONarray ptr = new json.JSONarray(items, culng(_count))
    if arr = 0 then
        for j as long = 0 to _count - 1
            delete items[j]
        next
        delete[] items
        _err = "Out of memory building tool definitions JSON"
        return ""
    end if
    dim out as string = cast(string, *arr)
    delete arr
    _err = ""
    return out
end function

public function LlamaTools.systemPromptSection() as string
    if _count <= 0 then return ""
    dim s as string = ""
    s += chr(10) & "# Tools" & chr(10) & chr(10) & "You have access to the following functions:" & chr(10) & chr(10) & "<tools>" & chr(10)
    s += this.definitionsJson()
    s += chr(10) & "</tools>" & chr(10) & chr(10)
    s += "If you choose to call a function ONLY reply in the following format with NO suffix:" & chr(10) & chr(10)
    s += "<tool_call>" & chr(10) & "<function=example_function_name>" & chr(10) & "<parameter=example_parameter_1>" & chr(10) & "value_1" & chr(10) & "</parameter>" & chr(10) & "<parameter=example_parameter_2>" & chr(10) & "This is the value for the second parameter" & chr(10) & "that can span" & chr(10) & "multiple lines" & chr(10) & "</parameter>" & chr(10) & "</function>" & chr(10) & "</tool_call>" & chr(10) & chr(10)
    s += "<IMPORTANT>" & chr(10) & "Reminder:" & chr(10)
    s += "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags" & chr(10)
    s += "- Required parameters MUST be specified" & chr(10)
    s += "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after" & chr(10)
    s += "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls" & chr(10)
    s += "</IMPORTANT>"
    return s
end function

private function is_json_number(byref s as const string) as boolean
    var ctoken = trim(s)
    var tokLen = len(ctoken)

    if (tokLen > 0) then
        var curTokN = 1
        var curToken = ctoken[curTokN - 1]
        if (curToken = 45 /' - '/) then
            curTokN += 1
            if (curTokN > tokLen) then
                return false
            end if
            curToken = ctoken[curTokN - 1]
        end if

        if (curToken = 48 /' 0 '/) then
            curTokN += 1
        elseif (curToken >= 49 /' 1 '/ and curToken <= 57 /' 9 '/) then
            curTokN += 1
            while (curTokN <= tokLen)
                curToken = ctoken[curTokN - 1]
                if (curToken < 48 /' 0 '/ orelse curToken > 57 /' 9 '/) then
                    exit while
                end if
                curTokN += 1
            wend
        else
            return false
        end if

        if (curTokN <= tokLen) then
            curToken = ctoken[curTokN - 1]
            if (curToken = 46 /' . '/) then
                curTokN += 1
                if (curTokN > tokLen) then
                    return false
                end if
                curToken = ctoken[curTokN - 1]
                if (curToken < 48 /' 0 '/ orelse curToken > 57 /' 9 '/) then
                    return false
                end if
                while (curTokN <= tokLen)
                    curToken = ctoken[curTokN - 1]
                    if (curToken < 48 /' 0 '/ orelse curToken > 57 /' 9 '/) then
                        exit while
                    end if
                    curTokN += 1
                wend
            end if
        end if

        if (curTokN <= tokLen) then
            curToken = ctoken[curTokN - 1]
            if (curToken = 101 /' e '/ orelse curToken = 69 /' E '/) then
                curTokN += 1
                if (curTokN > tokLen) then
                    return false
                end if
                curToken = ctoken[curTokN - 1]
                if (curToken = 43 /' + '/ orelse curToken = 45 /' - '/) then
                    curTokN += 1
                    if (curTokN > tokLen) then
                        return false
                    end if
                    curToken = ctoken[curTokN - 1]
                end if
                if (curToken < 48 /' 0 '/ orelse curToken > 57 /' 9 '/) then
                    return false
                end if
                while (curTokN <= tokLen)
                    curToken = ctoken[curTokN - 1]
                    if (curToken < 48 /' 0 '/ orelse curToken > 57 /' 9 '/) then
                        exit while
                    end if
                    curTokN += 1
                wend
            end if
        end if
        if (curTokN > tokLen) then
            return true
        end if
    end if
    return false
end function

public function LlamaTools.parseToolCall(byref modelOutput as const string) as LlamaToolCall
    dim r as LlamaToolCall
    r.ok = false
    r.name = ""
    r.argsJson = "{}"
    r.raw = modelOutput

    dim text as string = modelOutput

    '' --- Tag format first ---
    dim tcPos as integer = instr(text, "<tool_call>")
    if tcPos > 0 then
        dim tcEnd as integer = instr(tcPos, text, "</tool_call>")
        dim inner as string
        if tcEnd > 0 then
            inner = mid(text, tcPos + len("<tool_call>"), tcEnd - (tcPos + len("<tool_call>")))
        else
            inner = mid(text, tcPos + len("<tool_call>"))
        end if

        '' function name
        dim fnPos as integer = instr(inner, "<function=")
        if fnPos > 0 then
            dim fnStart as integer = fnPos + len("<function=")
            dim fnEnd as integer = instr(fnStart, inner, ">")
            if fnEnd > 0 then
                r.name = trim_ws(mid(inner, fnStart, fnEnd - fnStart))
                r.ok = (len(r.name) > 0)

                '' parameters
                dim argsObj as json.JSONobject ptr = new json.JSONobject
                dim searchPos as integer = 1
                do
                    dim pPos as integer = instr(searchPos, inner, "<parameter=")
                    if pPos <= 0 then exit do
                    dim pNameStart as integer = pPos + len("<parameter=")
                    dim pNameEnd as integer = instr(pNameStart, inner, ">")
                    if pNameEnd <= 0 then exit do
                    dim pName as string = trim_ws(mid(inner, pNameStart, pNameEnd - pNameStart))
                    dim valStart as integer = pNameEnd + 1
                    dim pClose as integer = instr(valStart, inner, "</parameter>")
                    dim pVal as string
                    if pClose > 0 then
                        pVal = mid(inner, valStart, pClose - valStart)
                        searchPos = pClose + len("</parameter>")
                    else
                        pVal = mid(inner, valStart)
                        searchPos = len(inner) + 1
                    end if
                    '' trim one leading/trailing newline
                    if len(pVal) > 0 then
                        if left(pVal, 1) = chr(10) then pVal = mid(pVal, 2)
                        if left(pVal, 1) = chr(13) then pVal = mid(pVal, 2)
                    end if
                    if len(pVal) > 0 then
                        if right(pVal, 1) = chr(10) then pVal = left(pVal, len(pVal) - 1)
                        if right(pVal, 1) = chr(13) then pVal = left(pVal, len(pVal) - 1)
                    end if
                    pVal = trim_ws(pVal)

                    '' Try to detect JSON number/bool/null; otherwise string.
                    dim isBoolNull as boolean = false
                    dim lowVal as string = lcase(pVal)
                    if lowVal = "true" then
                        argsObj->addChild(pName, new json.JSONvalue(true))
                        isBoolNull = true
                    elseif lowVal = "false" then
                        argsObj->addChild(pName, new json.JSONvalue(false))
                        isBoolNull = true
                    elseif lowVal = "null" then
                        argsObj->addChild(pName, new json.JSONvalue())
                        isBoolNull = true
                    end if
                    if isBoolNull = false then
                        if is_json_number(pVal) then
                            argsObj->addChild(pName, new json.JSONvalue(val(pVal)))
                        else
                            argsObj->addChild(pName, new json.JSONvalue(pVal))
                        end if
                    end if
                loop
                r.argsJson = cast(string, *argsObj)
                delete argsObj
                return r
            end if
        end if
    end if

    '' --- JSON fallback ---
    '' Find a JSON object containing "name"
    dim bracePos as integer = instr(text, "{")
    while bracePos > 0
        '' try to parse from bracePos to end
        dim candidate as string = mid(text, bracePos)
        dim obj as json.JSONobject ptr = new json.JSONobject
        dim p as json.JSONobject ptr = obj->loadString(candidate, false)
        if p <> 0 then
            dim nameVal as json.JSONvalue ptr = 0
            if obj->hasChild("name") then
                nameVal = obj->child("name")
            elseif obj->hasChild("tool") then
                nameVal = obj->child("tool")
            elseif obj->hasChild("function") then
                nameVal = obj->child("function")
            end if
            if nameVal <> 0 then
                r.name = nameVal->getString()
                if len(r.name) > 0 then
                    r.ok = true
                    '' arguments
                    dim argsVal as json.JSONvalue ptr = 0
                    if obj->hasChild("arguments") then
                        argsVal = obj->child("arguments")
                    elseif obj->hasChild("args") then
                        argsVal = obj->child("args")
                    elseif obj->hasChild("parameters") then
                        argsVal = obj->child("parameters")
                    end if
                    if argsVal <> 0 then
                        if argsVal->valueType() = json.jvalue_type.jobject then
                            '' cast to string
                            r.argsJson = cast(string, *argsVal)
                        elseif argsVal->valueType() = json.jvalue_type.jstring then
                            r.argsJson = argsVal->getString()
                        else
                            r.argsJson = "{}"
                        end if
                    else
                        r.argsJson = "{}"
                    end if
                    delete obj
                    return r
                end if
            end if
        end if
        delete obj
        bracePos = instr(bracePos + 1, text, "{")
    wend

    return r
end function

public function LlamaTools.dispatch(byref tc as const LlamaToolCall) as string
    if tc.ok = false then
        _err = "Invalid tool call"
        return "Error: invalid tool call"
    end if
    for i as long = 0 to _count - 1
        if _defs[i].name = tc.name then
            if _defs[i].handler = 0 then
                _err = "No handler for tool: " + tc.name
                return "Error: no handler for tool '" + tc.name + "'"
            end if
            dim res as string = _defs[i].handler(strptr(tc.argsJson), _defs[i].userData)
            _err = ""
            return res
        end if
    next
    _err = "Unknown tool: " + tc.name
    return "Error: unknown tool '" + tc.name + "'"
end function

public function LlamaTools.runTools(byref chat as LlamaChat, byref settings as const SamplerSettings, byval maxTokens as long = 256, byval maxRounds as long = 4, byval asciiOnly as boolean = false) as string
    _lastCallCount = 0
    _err = ""
    if maxRounds <= 0 then
        _err = "maxRounds must be positive (got " + str(maxRounds) + ")"
        return ""
    end if

    dim lastReply as string = ""
    dim rounds as long = 0

    '' The last message in chat should be the assistant reply to inspect.
    dim mcount as long = chat.messageCount()
    if mcount > 0 then
        if chat.messageRole(mcount - 1) = "assistant" then
            lastReply = chat.messageContent(mcount - 1)
        end if
    end if

    while rounds < maxRounds
        dim tc as LlamaToolCall = LlamaTools.parseToolCall(lastReply)
        if tc.ok = false then
            '' Not a tool call - final answer.
            return lastReply
        end if

        '' Dispatch tool.
        dim toolResult as string = this.dispatch(tc)
        _lastCallCount += 1

        '' Append tool response as a user message.
        dim toolMsg as string = "<tool_response>" + chr(10) + toolResult + chr(10) + "</tool_response>"
        if chat.appendMessage("user", toolMsg) = false then
            _err = chat.lastError()
            return lastReply
        end if

        '' Generate next assistant reply.
        dim replyStatus as ChatStatus = chat.generateAssistantReply(settings, maxTokens, asciiOnly, 0, 0, lastReply)
        rounds += 1

        if replyStatus = CHAT_FULL orelse replyStatus = CHAT_FAILED then
            return lastReply
        end if
    wend

    return lastReply
end function

end namespace
