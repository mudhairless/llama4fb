' hello_llama.bas - minimal example: send one prompt to raon-1-nano and print the reply.
' Uses the llama_fb wrapper. The raw, no-wrapper version is examples/hello_llama_raw.bas.
' Build: see README, or: ./build_hello_llama.sh

#include once "llama_fb.bi"

dim model as llama_fb.LlamaModel
if model.loadDefault() = false then
    print "Error: " & model.lastError()
    end 1
end if

dim ctx as llama_fb.LlamaContext ptr = model.createContext()
if ctx = 0 then
    print "Error: " & model.lastError()
    end 1
end if

dim settings as llama_fb.SamplerSettings = llama_fb.SamplerSettings.general()
dim reply as string
if ctx->ask("You are a helpful assistant. Use only ASCII characters in your reply.", "Hello! Who are you?", settings, 120, true, reply) = false then
    print "Error: " & ctx->lastError()
    delete ctx
    end 1
end if
print "Assistant: " & reply

delete ctx
