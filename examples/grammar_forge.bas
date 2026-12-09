' grammar_forge.bas - GBNF grammar-constrained weapon generation demo (llama_fb version)
' The model invents fantasy weapons as JSON; a GBNF grammar constrains
' generation token by token so the output always parses. The parse-failure
' counter on screen is the proof and must stay at zero.
'
' Low-level (raw llama.cpp) variant: grammar_forge_raw.bas
'
' Showcases: GBNF grammar constraint via SamplerSettings.grammarStr,
' sampler-chain ordering (grammar first), and the decoupling of correctness
' (grammar) from variety (temperature 0.8). Deliberate limitations: the grammar
' constrains shape, not sense (a damage of 99 on a common stick is possible;
' grammar is not validation); one fixed flat schema. Extraction uses fbejson
' (vendored at vendor/fbejson); a generation fails on invalid JSON, a missing
' field, or a wrong-typed field.
'
' Build: see build_grammar_forge.sh / run_grammar_forge.sh

#include once "fbgfx.bi"
#include once "llama_fb.bi"
#include once "json.bi"

const SC_W = 800
const SC_H = 600

' ---------- item data ----------
type Item
    name as string
    damage as integer
    speed as integer
    element as string
    flavor as string
end type

const DEMO_ITEMS = 20

declare sub draw_screen()

' ---------- globals ----------
dim shared logging as integer = 0
dim shared demoMode as integer = 0
dim shared noGrammar as integer = 0
dim shared demoStarted as integer = 0

dim shared slotIndex as integer = 0
dim shared rarityIndex as integer = 0
dim shared slotNames(0 to 4) as string
dim shared rarityNames(0 to 3) as string
dim shared rarityGuidance(0 to 3) as string

sub init_data()
    slotNames(0) = "Sword": slotNames(1) = "Axe": slotNames(2) = "Bow": slotNames(3) = "Staff": slotNames(4) = "Dagger"
    rarityNames(0) = "Common": rarityNames(1) = "Rare": rarityNames(2) = "Epic": rarityNames(3) = "Legendary"
    rarityGuidance(0) = "It is ordinary, low damage."
    rarityGuidance(1) = "It is fine work, moderate damage."
    rarityGuidance(2) = "It is a mighty weapon, high damage."
    rarityGuidance(3) = "It is a weapon of legend, very high damage."
end sub

dim shared inventory(0 to 999) as Item
dim shared nInventory as integer = 0
dim shared forgedCount as integer = 0
dim shared parseFailures as integer = 0
dim shared latest as Item
dim shared hasLatest as integer = 0
dim shared forging as integer = 0
dim shared lastRaw as string
dim shared demoRaws(0 to 255) as string
dim shared demoRawCount as integer = 0

' ---------- LLM globals (llama_fb wrapper) ----------
dim shared g_model as llama_fb.LlamaModel ptr
dim shared g_ctx as llama_fb.LlamaContext ptr
dim shared g_grammar_str as string
dim shared g_settings as llama_fb.SamplerSettings

' ---------- logging ----------
sub log_msg(msg as string)
    if logging = 0 then return
    dim f as integer = freefile
    open "grammar_forge.log" for append as #f
    print #f, msg
    close #f
end sub

' ---------- model ----------
sub llm_init()
    g_model = new llama_fb.LlamaModel()
    if g_model->loadDefault() = false then
        print "Error: " & g_model->lastError()
        sleep
        end
    end if
    g_ctx = g_model->createContext(2048, 512)
    if g_ctx = 0 then
        print "Error: " & g_model->lastError()
        sleep
        end
    end if

    ' build grammar string
    dim q as string = chr(34)
    dim bs as string = chr(92)
    dim g as string
    g = "root    ::= " & q & "{" & q & " ws " & q & bs & q & "name" & bs & q & q & " ws " & q & ":" & q & " ws string " & q & "," & q & " ws " & q & bs & q & "damage" & bs & q & q & " ws " & q & ":" & q & " ws damage " & q & "," & q & " ws " & q & bs & q & "speed" & bs & q & q & " ws " & q & ":" & q & " ws speed " & q & "," & q & " ws " & q & bs & q & "element" & bs & q & q & " ws " & q & ":" & q & " ws element " & q & "," & q & " ws " & q & bs & q & "flavor" & bs & q & q & " ws " & q & ":" & q & " ws string ws " & q & "}" & q & chr(10)
    g = g & "damage  ::= [1-9] [0-9]?" & chr(10)
    g = g & "speed   ::= " & q & "10" & q & " | [1-9]" & chr(10)
    g = g & "element ::= " & q & bs & q & "fire" & bs & q & q & " | " & q & bs & q & "ice" & bs & q & q & " | " & q & bs & q & "storm" & bs & q & q & " | " & q & bs & q & "earth" & bs & q & q & " | " & q & bs & q & "shadow" & bs & q & q & chr(10)
    g = g & "string  ::= " & q & bs & q & q & " char* " & q & bs & q & q & chr(10)
    g = g & "char    ::= [^" & q & bs & bs & "]" & " | " & q & bs & bs & q & " (" & "[" & q & bs & bs & "/" & "bfnrt]" & " | " & q & "u" & q & " [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])" & chr(10)
    g = g & "ws      ::= [ ]*" & chr(10)
    g_grammar_str = g

    g_settings = llama_fb.SamplerSettings.custom()
    g_settings.temp = 0.8
    g_settings.penaltyPresent = 1.5
    if noGrammar = 0 then
        g_settings.grammarStr = strptr(g_grammar_str)
    end if
end sub

' ---------- generation ----------
function gen_raw(sysPrompt as string, usrPrompt as string) as string
    dim outText as string = ""
    if g_ctx->ask(sysPrompt, usrPrompt, g_settings, 220, false, outText) = false then
        log_msg("LLM error: " & g_ctx->lastError())
    end if

    dim filtered as string = ""
    for i as integer = 1 to len(outText)
        dim c as integer = asc(mid(outText, i, 1))
        if (c >= 32 and c <= 126) or c = 10 or c = 13 then
            filtered += mid(outText, i, 1)
        elseif c = 9 then
            filtered += " "
        end if
    next
    return filtered
end function

 ' ---------- extraction ----------
function try_parse(raw as string, byref it as Item, byref reason as string) as integer
    reason = ""
    dim jobj as json.JSONobject
    dim p as json.JSONobject ptr = jobj.loadString(raw)
    if p = 0 then
        reason = "invalid json"
        return 0
    end if

    ' name (string)
    if jobj.hasChild("name") = 0 then
        reason = "missing name"
        return 0
    end if
    dim nv as json.JSONvalue ptr = jobj.child("name")
    if nv = 0 then
        reason = "missing name"
        return 0
    end if
    if nv->valueType() <> json.jvalue_type.jstring then
        reason = "wrong type name"
        return 0
    end if
    it.name = nv->getString()

    ' damage (number)
    if jobj.hasChild("damage") = 0 then
        reason = "missing damage"
        return 0
    end if
    dim dv as json.JSONvalue ptr = jobj.child("damage")
    if dv = 0 then
        reason = "missing damage"
        return 0
    end if
    if dv->valueType() <> json.jvalue_type.jnumber then
        reason = "wrong type damage"
        return 0
    end if
    it.damage = CInt(dv->getNumber())

    ' speed (number)
    if jobj.hasChild("speed") = 0 then
        reason = "missing speed"
        return 0
    end if
    dim sv as json.JSONvalue ptr = jobj.child("speed")
    if sv = 0 then
        reason = "missing speed"
        return 0
    end if
    if sv->valueType() <> json.jvalue_type.jnumber then
        reason = "wrong type speed"
        return 0
    end if
    it.speed = CInt(sv->getNumber())

    ' element (string)
    if jobj.hasChild("element") = 0 then
        reason = "missing element"
        return 0
    end if
    dim ev as json.JSONvalue ptr = jobj.child("element")
    if ev = 0 then
        reason = "missing element"
        return 0
    end if
    if ev->valueType() <> json.jvalue_type.jstring then
        reason = "wrong type element"
        return 0
    end if
    it.element = ev->getString()

    ' flavor (string)
    if jobj.hasChild("flavor") = 0 then
        reason = "missing flavor"
        return 0
    end if
    dim fv as json.JSONvalue ptr = jobj.child("flavor")
    if fv = 0 then
        reason = "missing flavor"
        return 0
    end if
    if fv->valueType() <> json.jvalue_type.jstring then
        reason = "wrong type flavor"
        return 0
    end if
    it.flavor = fv->getString()

    return 1
end function

' ---------- forge ----------
sub do_forge()
    forging = 1
    draw_screen()
    dim usrPrompt as string
    usrPrompt = "Invent a " & rarityNames(rarityIndex) & " " & slotNames(slotIndex) & " for a fantasy adventurer. Reply with the JSON object only."
    usrPrompt = usrPrompt & " " & rarityGuidance(rarityIndex)
    dim sysPrompt as string
    sysPrompt = "You are the spirit of the Grammar Forge, an ancient smithy that dreams up weapons. You answer with a single JSON object and nothing else."

    dim raw as string = gen_raw(sysPrompt, usrPrompt)
    forging = 0

    dim it as Item
    dim reason as string = ""
    dim ok as integer = try_parse(raw, it, reason)
    if ok then
        inventory(nInventory) = it
        nInventory += 1
        latest = it
        hasLatest = 1
    else
        parseFailures += 1
    end if
    forgedCount += 1
    lastRaw = raw
    if demoMode = 1 then
        if demoRawCount <= ubound(demoRaws) then
            demoRaws(demoRawCount) = raw
            demoRawCount += 1
        end if
    end if

    if logging = 1 then
        log_msg("RAW=" & raw)
        if ok then
            log_msg("PARSED name=" & it.name & " damage=" & str(it.damage) & " speed=" & str(it.speed) & " element=" & it.element & " flavor=" & it.flavor)
        else
            log_msg("PARSE FAILURE " & reason)
        end if
    end if
    draw_screen()
end sub

' ---------- rendering ----------
sub draw_screen()
    screenlock
    cls
    line (0, 0)-(SC_W-1, SC_H-1), rgb(20, 18, 28), bf
    draw string (20, 10), "The Grammar Forge"
    draw string (20, 32), "Slot: " & slotNames(slotIndex) & "   Rarity: " & rarityNames(rarityIndex)

    dim y as integer = 60
    if hasLatest = 1 then
        draw string (20, y), "Latest:"
        y += 16
        line (20, y)-(420, y + 110), rgb(50, 40, 70), bf
        line (20, y)-(420, y + 110), rgb(180, 180, 200), b
        draw string (30, y + 8), latest.name
        draw string (30, y + 26), "DMG " & str(latest.damage) & "  SPD " & str(latest.speed) & "  " & latest.element
        dim fl as string = chr(34) & latest.flavor & chr(34)
        dim remaining as string = fl
        dim fline as integer = 0
        while len(remaining) > 0 and fline < 5
            dim chunk as string
            if len(remaining) <= 46 then
                chunk = remaining
                remaining = ""
            else
                chunk = left(remaining, 46)
                dim sp as integer = instrrev(chunk, " ")
                if sp > 1 then
                    chunk = left(chunk, sp - 1)
                    remaining = trim(mid(remaining, sp + 1))
                else
                    remaining = mid(remaining, 47)
                end if
            end if
            draw string (30, y + 44 + fline * 14), chunk
            fline += 1
        wend
        y += 120
    else
        draw string (20, y), "No item forged yet."
        y += 24
    end if
    if forging = 1 then
        draw string (20, y), "Forging..."
        y += 20
    end if
    draw string (20, y), "Inventory:"
    y += 16
    dim startIdx as integer = 0
    if nInventory > 12 then startIdx = nInventory - 12
    dim shown as integer = 0
    for i as integer = startIdx to nInventory - 1
        if shown >= 12 then exit for
        dim invname as string = inventory(i).name
        if len(invname) > 44 then invname = left(invname, 41) & "..."
        draw string (20, y), invname & "  (DMG " & str(inventory(i).damage) & ")"
        y += 14
        shown += 1
    next
    draw string (20, SC_H - 50), "Forged: " & str(forgedCount) & "  Parse failures: " & str(parseFailures)
    draw string (20, SC_H - 30), "Keys 1-5 slot, R rarity, Space forge, Q quit"
    screenunlock
end sub

' ---------- main ----------
randomize timer

' parse flags
for ai as integer = 1 to 10
    if command(ai) = "--log" or command(ai) = "-log" then logging = 1
    if command(ai) = "--demo" then demoMode = 1
    if command(ai) = "--no-grammar" then noGrammar = 1
next

init_data()

screenres SC_W, SC_H, 32
windowtitle "The Grammar Forge"

screenlock
cls
draw string (40, 40), "The Grammar Forge"
draw string (40, 70), "Loading model..."
screenunlock

llm_init()

if logging = 1 then
    dim f0 as integer = freefile
    open "grammar_forge.log" for output as #f0
    close #f0
end if

if demoMode = 1 then
    dim t0 as double = timer
    for di as integer = 0 to DEMO_ITEMS - 1
        slotIndex = di mod 5
        rarityIndex = di mod 4
        do_forge()
        draw_screen()
        sleep 16
    next
    dim distinctCount as integer = 0
    for i as integer = 0 to demoRawCount - 1
        dim seen as integer = 0
        for j as integer = 0 to i - 1
            if demoRaws(j) = demoRaws(i) then
                seen = 1
                exit for
            end if
        next
        if seen = 0 then distinctCount += 1
    next
    dim elapsed as double = timer - t0
    dim summary as string
    summary = "generated=" & str(nInventory + parseFailures) & " parsed=" & str(nInventory) & " failures=" & str(parseFailures) & " distinct=" & str(distinctCount) & " seconds=" & str(int(elapsed + 0.5))
    print summary
    dim cf as integer = freefile
    open cons for output as #cf
    print #cf, summary
    close #cf
    log_msg(summary)
    if logging = 1 then
        ' summary line at exit already logged
    end if
    delete g_ctx
    delete g_model
    end
end if

dim lastSpace as integer = 0
dim lastR as integer = 0
dim lastNum(1 to 5) as integer
for ni as integer = 1 to 5
    lastNum(ni) = 0
next

do
    for ni as integer = 1 to 5
        dim sc as integer
        select case ni
            case 1: sc = FB.SC_1
            case 2: sc = FB.SC_2
            case 3: sc = FB.SC_3
            case 4: sc = FB.SC_4
            case 5: sc = FB.SC_5
        end select
        dim nowk as integer = multikey(sc)
        if nowk and not lastNum(ni) then
            slotIndex = ni - 1
        end if
        lastNum(ni) = nowk
    next

    dim spaceNow as integer = multikey(FB.SC_SPACE)
    if spaceNow and not lastSpace then
        do_forge()
    end if
    lastSpace = spaceNow

    dim rNow as integer = multikey(FB.SC_R)
    if rNow and not lastR then
        rarityIndex = (rarityIndex + 1) mod 4
    end if
    lastR = rNow

    draw_screen()
    sleep 16
loop until multikey(FB.SC_Q)

if logging = 1 then
    log_msg("forged=" & str(forgedCount) & " failures=" & str(parseFailures))
end if

delete g_ctx
delete g_model
