' persistent_companion.bas - Pip, the Cartographer's computer, in a graphics window
'
' Showcases: context lifecycle. One LlamaChat is kept for the whole session.
' Every user turn and every model reply is appended to the same running
' transcript and the same KV cache; nothing is ever cleared between turns.
' The LED gauge and status show the growing token count against a visible
' budget, and the whole state is saved to disk and can be loaded again. This
' is the deliberate contrast with text_adventure, which restarts context on
' every turn. The conversation is presented in an fbgfx window: a ship
' readout on the left, a context gauge between the panels, Pip's face on the
' right, a wrapped log in the middle and a three-line input box at the bottom.
'
' This is the llama_fb version (wrapper API). The low-level (raw llama.cpp)
' variant is persistent_companion_raw.bas.
'
' Deliberate limitations: no summarization and no sliding window when the
' context fills - the wall is shown honestly and only "quit" is accepted.
' One companion, one sequence. Memory is verbatim context only; write_note is
' the separate, durable notebook that survives a restart on disk.
'
' search_codex is deliberately not offered here: it needs a second embedding
' model and a second context in the same process, and the codex binary is a
' separate program. It is the documented next step, along with context
' compaction by summarizing the oldest turns, and per-companion save files.
'
' Build: see build_persistent_companion.sh / run_persistent_companion.sh

#include once "fbgfx.bi"
#include once "llama_fb.bi"
#include once "json.bi"

const SC_W = 800
const SC_H = 600
const LOG_WRAP = 96
const LOG_RING = 64
const LOG_VISIBLE = 26
const LOG_TOP = 176
const LOG_BOTTOM = 500
const INPUT_TOP = 506
const INPUT_WRAP = 96
const INPUT_LINES = 3
const CTX_BAR_X = 484
const CTX_BAR_W = 15
const CTX_BAR_TOP = 10
const CTX_LED_COUNT = 18
const CTX_LED_H = 6
const CTX_LED_GAP = 3

const SESSION_FILE = "persistent_companion.session"
const NOTES_FILE   = "persistent_companion.notes"
const LOG_FILE     = "persistent_companion.log"
const STOP_LINE = "The conversation has filled Pip's memory. Save your notes and say goodnight; Pip will remember what was written down, but not the rest."

' ---------- LLM globals (llama_fb wrapper) ----------
dim shared g_model as llama_fb.LlamaModel ptr
dim shared g_chat as llama_fb.LlamaChat ptr
dim shared g_tools as llama_fb.LlamaTools ptr
dim shared g_settings as llama_fb.SamplerSettings
dim shared g_ctxSize as integer = 8192

' ---------- UI / log ----------
dim shared logLines(0 to 63) as string
dim shared nLog as integer = 0
dim shared logging as integer = 0
dim shared demoMode as integer = 0
dim shared demoAbort as integer = 0
dim shared g_stopped as integer = 0
dim shared g_quit as integer = 0
dim shared inputBuf as string
' 0 idle, 1 generating, 2 tool blink
dim shared g_pipState as integer = 0
dim shared g_toolBlinkUntil as double = 0
dim shared g_cursorOn as integer = 1

' ---------- helper: log to file ----------
sub file_log(msg as string)
    if logging = 0 then return
    dim f as integer = freefile
    open LOG_FILE for append as #f
    print #f, msg
    close #f
end sub

' ---------- window log: wrap on add, tail-anchored when painted ----------
sub ui_log_append_one(msg as string)
    dim rest as string = msg
    do while len(rest) > LOG_WRAP
        dim chunk as string = left(rest, LOG_WRAP)
        dim sp as integer = instrrev(chunk, " ")
        if sp < 1 then sp = LOG_WRAP
        dim part as string = left(rest, sp)
        if nLog < LOG_RING then
            logLines(nLog) = part
            nLog += 1
        else
            for i as integer = 0 to LOG_RING-2
                logLines(i) = logLines(i+1)
            next
            logLines(LOG_RING-1) = part
        end if
        rest = trim(mid(rest, sp + 1))
    loop
    if rest <> "" then
        if nLog < LOG_RING then
            logLines(nLog) = rest
            nLog += 1
        else
            for i as integer = 0 to LOG_RING-2
                logLines(i) = logLines(i+1)
            next
            logLines(LOG_RING-1) = rest
        end if
    end if
end sub

sub ui_log(msg as string)
    dim cur as string = ""
    for i as integer = 1 to len(msg)
        dim ch as string = mid(msg, i, 1)
        if ch = chr(10) then
            ui_log_append_one(cur)
            cur = ""
        else
            cur += ch
        end if
    next
    if cur <> "" then ui_log_append_one(cur)
end sub

' Only finished, spoken turns reach the window log. Raw tool calls and
' reasoning stay in --log; the file_log calls are unchanged.
sub ui_pip_reply(reply as string)
    if instr(reply, "<tool_call>") > 0 then return
    dim shown as string = reply
    do while instr(shown, "<think>") > 0
        dim s as integer = instr(shown, "<think>")
        dim e as integer = instr(s, shown, "</think>")
        if e = 0 then exit do
        shown = left(shown, s-1) & mid(shown, e + len("</think>"))
    loop
    shown = trim(shown)
    if shown <> "" then ui_log shown
end sub

' ---------- input box: word-wrap with "> " on the first line ----------
' returns the line count; counts past 3 so the caller can reject a character.
function wrap_input(buf as string, outLines() as string) as integer
    dim rest as string = buf
    dim prefix as string = "> "
    dim count as integer = 0
    do
        dim room as integer = INPUT_WRAP - len(prefix)
        if room < 1 then room = 1
        dim chunk as string = left(rest, room)
        dim take as integer = len(chunk)
        if len(rest) > room then
            dim sp as integer = instrrev(chunk, " ")
            if sp > 1 then take = sp
        end if
        if count <= INPUT_LINES then outLines(count) = prefix & rtrim(mid(rest, 1, take))
        count += 1
        rest = trim(mid(rest, take + 1))
        if rest = "" then exit do
        if count > INPUT_LINES then exit do
        prefix = ""
    loop
    return count
end function

function input_fits(buf as string) as integer
    dim probe(0 to INPUT_LINES) as string
    if wrap_input(buf, probe()) <= INPUT_LINES then return 1
    return 0
end function

' ---------- helper: number/arg parsing ----------
function isAllDigits(s as string) as integer
    dim t as string = trim(s)
    if t = "" then return 0
    for i as integer = 1 to len(t)
        dim c as string = mid(t, i, 1)
        if c < "0" or c > "9" then return 0
    next
    return 1
end function

' ============================================================
'  Window presentation. Primitives only; no image assets.
' ============================================================

' upper half-circle from line segments, so the dome always reads as a dome
sub draw_dome(cx as integer, cy as integer, r as integer, col as uinteger)
    dim px as integer = cx + r
    dim py as integer = cy
    for a as double = 0.18 to 3.14159 step 0.18
        dim nx as integer = cx + r * cos(a)
        dim ny as integer = cy - r * sin(a)
        line (px, py)-(nx, ny), col
        px = nx
        py = ny
    next
end sub

' vertical context gauge: LED chunks green at the bottom, red at the top.
' The fill grows upward, so the topmost LED lights only at a full context.
sub draw_ctx_bar()
    dim frameBottom as integer = CTX_BAR_TOP + CTX_LED_COUNT * (CTX_LED_H + CTX_LED_GAP)
    line (CTX_BAR_X-2, CTX_BAR_TOP-2)-(CTX_BAR_X+CTX_BAR_W+1, frameBottom), rgb(18, 22, 34), bf
    line (CTX_BAR_X-2, CTX_BAR_TOP-2)-(CTX_BAR_X+CTX_BAR_W+1, frameBottom), rgb(70, 80, 100), b

    dim ratio as double = 0
    if g_ctxSize > 0 andalso g_chat <> 0 then ratio = g_chat->tokensUsed() / g_ctxSize
    if ratio < 0 then ratio = 0
    if ratio > 1 then ratio = 1
    dim lit as integer = int(ratio * CTX_LED_COUNT + 0.9999)

    for i as integer = 0 to CTX_LED_COUNT-1
        dim f as double = i / (CTX_LED_COUNT-1)
        dim lr as integer = int(60 + 170*f)
        dim lg as integer = int(220 - 170*f)
        dim lb as integer = int(90 - 50*f)
        dim y as integer = CTX_BAR_TOP + (CTX_LED_COUNT-1-i) * (CTX_LED_H + CTX_LED_GAP)
        if i < lit then
            line (CTX_BAR_X, y)-(CTX_BAR_X+CTX_BAR_W-1, y+CTX_LED_H-1), rgb(lr, lg, lb), bf
        else
            line (CTX_BAR_X, y)-(CTX_BAR_X+CTX_BAR_W-1, y+CTX_LED_H-1), rgb(int(lr*0.22), int(lg*0.22), int(lb*0.22)), bf
        end if
    next
end sub

' Pip is a flat comms face: two eyes and a mouth on a chamfered display.
' No antenna, no pods, no round shell to read as somebody else's mascot.
sub draw_pip()
    line (502, 4)-(796, 171), rgb(8, 10, 16), bf
    line (502, 4)-(796, 171), rgb(80, 110, 120), b

    dim cx as integer = 650
    dim bob as integer = int(2 * sin(timer * 1.2))
    dim cy as integer = 64 + bob
    dim thinking as integer = 0
    dim flashing as integer = 0
    if g_pipState = 1 then thinking = 1
    if g_pipState = 2 andalso timer < g_toolBlinkUntil then flashing = 1

    dim bright as double = 0.32
    if thinking = 1 then
        bright = 0.72 + 0.28 * (0.5 + 0.5 * sin(timer * 3.2))
    elseif flashing = 1 then
        if int((g_toolBlinkUntil - timer) * 8) mod 2 = 0 then bright = 1.0 else bright = 0.22
    end if
    dim eyeC as uinteger = rgb(int(150 + 90*bright), int(110 + 100*bright), int(60 + 70*bright))
    dim mouthC as uinteger = rgb(int(130 + 80*bright), int(160 + 80*bright), int(140 + 70*bright))
    dim plateC as uinteger = rgb(int(24 + 16*bright), int(48 + 20*bright), int(58 + 22*bright))

    ' chamfered display, drawn as horizontal slices
    for y as integer = cy-30 to cy+30
        dim inset as integer = 0
        if y < cy-18 then inset = cy-18-y
        if y > cy+18 then inset = y-(cy+18)
        line (558+inset, y)-(742-inset, y), plateC
    next
    line (570, cy-30)-(730, cy-30), rgb(110, 160, 170)
    line (730, cy-30)-(742, cy-18), rgb(110, 160, 170)
    line (742, cy-18)-(742, cy+18), rgb(110, 160, 170)
    line (742, cy+18)-(730, cy+30), rgb(110, 160, 170)
    line (730, cy+30)-(570, cy+30), rgb(110, 160, 170)
    line (570, cy+30)-(558, cy+18), rgb(110, 160, 170)
    line (558, cy+18)-(558, cy-18), rgb(110, 160, 170)
    line (558, cy-18)-(570, cy-30), rgb(110, 160, 170)

    ' eyes wander while processing; blink at rest or during a tool flash
    dim dx as integer = 0
    dim dy as integer = 0
    if thinking = 1 then
        dx = int(4 * sin(timer * 6.1))
        dy = int(2 * sin(timer * 4.3))
    end if
    dim blinking as integer = 0
    if flashing = 1 then blinking = 1
    if thinking = 0 and flashing = 0 and (timer mod 3.2) < 0.18 then blinking = 1
    for side as integer = -1 to 1 step 2
        dim ex as integer = cx + side*30 + dx
        dim ey as integer = cy - 8 + dy
        if blinking = 1 then
            line (ex-11, ey)-(ex+11, ey), eyeC
        else
            circle (ex, ey), 12, eyeC, , , 0.55, f
            circle (ex-4, ey-2), 2, rgb(240, 230, 190), , , 1, f
        end if
    next

    ' a smile at rest, a small waveform mouth while speaking
    if thinking = 0 then
        circle (cx, cy+10), 14, mouthC, 3.7, 5.7, 0.55
    else
        for i as integer = 0 to 6
            dim mh as integer = 2 + abs(int(7 * sin(timer * 8 + i * 0.8)))
            dim mx as integer = cx-24 + i*8
            line (mx, cy+18-mh)-(mx, cy+18+mh\2), mouthC
        next
    end if

    ' a tool flash sweeps a bright line across the display
    if flashing = 1 then
        dim ph as double = 1 - (g_toolBlinkUntil - timer) / 0.7
        if ph < 0 then ph = 0
        if ph > 1 then ph = 1
        dim sx as integer = 566 + int(168*ph)
        line (sx, cy-28)-(sx, cy+28), rgb(235, 205, 120)
    end if

    draw string (638, 130), "PIP", rgb(200, 220, 190)
    draw string (602, 148), "CARTOGRAPHER", rgb(130, 160, 165)
end sub

sub draw_header_body()
    line (0, 0)-(SC_W-1, 175), rgb(12, 14, 24), bf
    line (499, 0)-(499, 175), rgb(80, 90, 110)

    ' ---------- left: the ship readout ----------
    for gy as integer = 16 to 160 step 32
        line (0, gy)-(480, gy), rgb(20, 26, 40)
    next
    for gx as integer = 40 to 480 step 40
        line (gx, 0)-(gx, 100), rgb(18, 22, 36)
    next

    ' the Cartographer: hull, dome, antenna; a ship silhouette, not a schematic
    dim hull(0 to 8, 0 to 1) as integer
    hull(0,0)=28:  hull(0,1)=70
    hull(1,0)=70:  hull(1,1)=52
    hull(2,0)=190: hull(2,1)=52
    hull(3,0)=246: hull(3,1)=64
    hull(4,0)=304: hull(4,1)=72
    hull(5,0)=246: hull(5,1)=84
    hull(6,0)=190: hull(6,1)=96
    hull(7,0)=70:  hull(7,1)=96
    hull(8,0)=28:  hull(8,1)=70
    for k as integer = 0 to 7
        line (hull(k,0), hull(k,1))-(hull(k+1,0), hull(k+1,1)), rgb(150, 180, 200)
    next
    line (70, 62)-(190, 62), rgb(90, 120, 145)
    for wx as integer = 84 to 180 step 18
        line (wx, 68)-(wx+8, 74), rgb(120, 190, 210), bf
    next
    draw_dome(150, 52, 26, rgb(130, 170, 195))
    line (124, 52)-(176, 52), rgb(90, 120, 145)
    line (110, 34)-(96, 10), rgb(150, 180, 200)
    circle (96, 10), 6, rgb(160, 190, 210)
    line (96, 10)-(96, 2), rgb(160, 190, 210)
    dim eglow as integer = 100 + (int(timer * 3) mod 3) * 40
    line (18, 64)-(28, 76), rgb(eglow, 70, 30), bf

    ' status lights: slow rotating pattern
    for i as integer = 0 to 3
        dim onoff as integer = (int(timer * 2) + i) mod 4
        dim lc as uinteger
        if onoff = 0 then lc = rgb(120, 230, 140) else lc = rgb(35, 60, 45)
        circle (24 + i*20, 108), 4, lc, , , , f
        circle (24 + i*20, 108), 4, rgb(70, 80, 90)
    next
    draw string (18, 116), "PWR NAV SVR COM", rgb(90, 110, 120)

    ' fake telemetry, refreshed every second or two
    dim tick as integer = int(timer)
    dim dtemp as integer = 46 + (tick mod 5)
    dim prog as integer = 61 + ((tick \ 2) mod 12)
    dim sstat as string = "nominal"
    select case (tick \ 3) mod 4
        case 1: sstat = "scanning"
        case 2: sstat = "nominal"
        case 3: sstat = "calibrating"
    end select
    draw string (18, 130), "drive temp: " & str(dtemp) & " C", rgb(120, 200, 200)
    draw string (18, 142), "veil survey: " & str(prog) & "%", rgb(120, 200, 200)
    draw string (18, 154), "sensors: " & sstat, rgb(120, 200, 200)
    ' the real budget lives in the LED bar between the readout and Pip
    draw_ctx_bar()

    ' ---------- right: Pip ----------
    draw_pip()
end sub

sub draw_header()
    screenlock
    draw_header_body()
    screenunlock
end sub

sub draw_window()
    g_cursorOn = (int(timer * 2) mod 2 = 0)
    screenlock
    draw_header_body()

    ' log band: last N wrapped lines, tail-anchored
    line (0, LOG_TOP)-(SC_W-1, LOG_BOTTOM), rgb(10, 10, 20), bf
    dim visible as integer = nLog
    if visible > LOG_VISIBLE then visible = LOG_VISIBLE
    dim first as integer = nLog - visible
    dim y as integer = LOG_BOTTOM - visible * 12
    for i as integer = first to nLog-1
        draw string (8, y), logLines(i), rgb(200, 212, 224)
        y += 12
    next

    ' input band: three wrapped lines with the prompt and a blinking cursor
    line (0, INPUT_TOP)-(SC_W-1, SC_H-1), rgb(30, 30, 40), bf
    line (6, INPUT_TOP+4)-(SC_W-7, SC_H-5), rgb(90, 100, 120), b
    dim wl(0 to INPUT_LINES) as string
    dim wc as integer = wrap_input(inputBuf, wl())
    y = INPUT_TOP + 9
    for i as integer = 0 to wc-1
        dim txt as string = wl(i)
        if i = wc-1 and g_cursorOn = 1 then txt += "_"
        draw string (12, y), txt, rgb(225, 232, 240)
        y += 12
    next
    screenunlock
end sub

' ---------- tool definitions and handlers (wrapper) ----------
function jsonGetStrArg(argsJson as string, key as string) as string
    dim jobj as json.JSONobject
    dim p as json.JSONobject ptr = jobj.loadString(argsJson)
    if p = 0 then return ""
    if jobj.hasChild(key) = 0 then return ""
    dim v as json.JSONvalue ptr = jobj.child(key)
    if v = 0 then return ""
    if v->valueType() = json.jvalue_type.jstring then return trim(v->getString())
    if v->valueType() = json.jvalue_type.jnumber then
        dim d as double = v->getNumber()
        if d = int(d) then return str(clng(d))
        return str(d)
    end if
    return ""
end function

function valid_sides(s as integer) as integer
    select case s
        case 4, 6, 8, 10, 12, 20, 100: return 1
    end select
    return 0
end function

function note_count() as integer
    if dir(NOTES_FILE) = "" then return 0
    dim f as integer = freefile
    open NOTES_FILE for input as #f
    dim n as integer = 0
    dim ln as string
    do while not eof(f)
        line input #f, ln
        n += 1
    loop
    close #f
    return n
end function

function read_notes() as string
    if dir(NOTES_FILE) = "" then return "No notes yet."
    dim f as integer = freefile
    open NOTES_FILE for input as #f
    dim s as string = ""
    dim ln as string
    do while not eof(f)
        line input #f, ln
        if s <> "" then s += chr(10)
        s += ln
    loop
    close #f
    if trim(s) = "" then return "No notes yet."
    return s
end function

function handle_roll_dice(byval argsJson as const zstring ptr, byval userData as any ptr) as string
    dim args as string = *argsJson
    dim sv as string = jsonGetStrArg(args, "sides")
    dim cv as string = jsonGetStrArg(args, "count")
    file_log "TOOL_CALL=roll_dice(" & sv & ", " & cv & ")"
    g_pipState = 2
    g_toolBlinkUntil = timer + 0.7
    draw_header()
    dim result as string
    if isAllDigits(sv) = 0 or isAllDigits(cv) = 0 then
        result = "roll_dice: error - sides must be 4, 6, 8, 10, 12, 20 or 100 and count must be 1..10."
    else
        dim sides as integer = val(sv)
        dim count as integer = val(cv)
        if valid_sides(sides) = 0 or count < 1 or count > 10 then
            result = "roll_dice: error - sides must be 4, 6, 8, 10, 12, 20 or 100 and count must be 1..10."
        else
            dim total as integer = 0
            dim parts as string = ""
            for i as integer = 1 to count
                dim r as integer = int(rnd * sides) + 1
                total += r
                if i > 1 then parts += ", "
                parts += str(r)
            next
            result = "roll_dice: " & str(count) & "d" & str(sides) & " -> " & parts & " (total " & str(total) & ")"
        end if
    end if
    file_log "TOOL_RESULT=" & result
    draw_window()
    return result
end function

function handle_look_in_bag(byval argsJson as const zstring ptr, byval userData as any ptr) as string
    dim args as string = *argsJson
    dim item as string = trim(jsonGetStrArg(args, "item"))
    file_log "TOOL_CALL=look_in_bag(" & item & ")"
    g_pipState = 2
    g_toolBlinkUntil = timer + 0.7
    draw_header()
    dim result as string
    dim canon(0 to 4) as string
    canon(0) = "survey kit": canon(1) = "ration bar": canon(2) = "spare battery"
    canon(3) = "star chart": canon(4) = "coil of cable"
    if item = "" then
        result = "look_in_bag: error - item is required."
    else
        dim found as integer = 0
        for i as integer = 0 to 4
            if lcase(item) = canon(i) then
                result = "In the bag: " & canon(i) & "."
                found = 1
                exit for
            end if
        next
        if found = 0 then result = "Not in the bag: " & item & "."
    end if
    file_log "TOOL_RESULT=" & result
    draw_window()
    return result
end function

function handle_write_note(byval argsJson as const zstring ptr, byval userData as any ptr) as string
    dim args as string = *argsJson
    dim text as string = trim(jsonGetStrArg(args, "text"))
    file_log "TOOL_CALL=write_note(" & text & ")"
    g_pipState = 2
    g_toolBlinkUntil = timer + 0.7
    draw_header()
    dim result as string
    if text = "" then
        result = "write_note: error - text is required."
    else
        dim f as integer = freefile
        open NOTES_FILE for append as #f
        print #f, text
        close #f
        result = "Note written. There are now " & str(note_count()) & " notes."
    end if
    file_log "TOOL_RESULT=" & result
    draw_window()
    return result
end function

function handle_read_notes(byval argsJson as const zstring ptr, byval userData as any ptr) as string
    file_log "TOOL_CALL=read_notes()"
    g_pipState = 2
    g_toolBlinkUntil = timer + 0.7
    draw_header()
    dim result as string = read_notes()
    file_log "TOOL_RESULT=" & result
    draw_window()
    return result
end function

sub init_tools()
    g_tools = new llama_fb.LlamaTools()

    dim schema as string
    schema = "{""type"":""object"",""properties"":{""sides"":{""type"":""integer"",""enum"":[4,6,8,10,12,20,100]},""count"":{""type"":""integer"",""minimum"":1,""maximum"":10}},""required"":[""sides"",""count""]}"
    g_tools->add("roll_dice", "roll dice for the captain; code rolls them and reports each roll and the total", schema, @handle_roll_dice, 0)

    schema = "{""type"":""object"",""properties"":{""item"":{""type"":""string"",""enum"":[""survey kit"",""ration bar"",""spare battery"",""star chart"",""coil of cable""]}},""required"":[""item""]}"
    g_tools->add("look_in_bag", "check the captain's bag for one exact canonical item name", schema, @handle_look_in_bag, 0)

    schema = "{""type"":""object"",""properties"":{""text"":{""type"":""string""}},""required"":[""text""]}"
    g_tools->add("write_note", "append one line of text to the captain's durable notes file", schema, @handle_write_note, 0)

    schema = "{""type"":""object"",""properties"":{}}"
    g_tools->add("read_notes", "read all of the captain's saved notes", schema, @handle_read_notes, 0)
end sub

' ---------- system prompt: persona + tool list + canonical-value block ----------
function buildSysContent() as string
    dim s as string
    s = "You are Pip, the ship's computer of the survey vessel Cartographer. Dry, loyal, a little wry. Never break character; never claim to be human. You are speaking to your captain over the ship's comms. Keep replies to one or two sentences." & chr(10)
    s += "The speaker is the captain. Everything the captain tells you is important and stays in your memory for the rest of this conversation. Repeat names, missions and notes exactly as the captain gives them - never paraphrase and never invent." & chr(10) & chr(10)
    s += "Canonical values (copy these exact strings):" & chr(10)
    s += "- ship: Cartographer; you: Pip, the ship's computer; speaker: the captain." & chr(10)
    s += "- the speaker is the captain, not you: when the captain asks 'what's my name?' or 'who am I?', answer with the captain's name from earlier in the conversation, never Pip's." & chr(10)
    s += "- allowed dice sides: 4, 6, 8, 10, 12, 20, 100; allowed count: 1 to 10." & chr(10)
    s += "- bag inventory (exact names): survey kit, ration bar, spare battery, star chart, coil of cable." & chr(10) & chr(10)
    s += "Tools: roll_dice(sides, count), look_in_bag(item), write_note(text), read_notes(). Use a tool whenever the captain asks for a roll, a bag check, a note, or the notes; then answer in character using the tool result." & chr(10)
    s += "IMPORTANT: if the captain says 'note that', 'please note', 'log', 'record' or 'write down' a fact, you MUST call write_note(text) with that exact fact. Answering 'noted' or 'I'll remember it' without the tool call is wrong." & chr(10)
    return s
end function

function buildFullSystemPrompt() as string
    ' Persona text (Pip) plus tool definitions/instructions for the model.
    ' The wrapper chat uses ChatML formatting; tool defs are included here so
    ' the model sees them. runTools() handles dispatch after the model replies.
    dim s as string = buildSysContent()
    if g_tools = 0 then return s
    s += chr(10) & "# Tools" & chr(10) & chr(10) & "You have access to the following functions:" & chr(10) & chr(10) & "<tools>" & chr(10)
    s += g_tools->definitionsJson()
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

' ---------- model init ----------
sub llm_init()
    g_model = new llama_fb.LlamaModel()
    if g_model->loadDefault() = false then
        ui_log "Failed to load model: " & g_model->lastError()
        sleep
        end
    end if
    g_chat = new llama_fb.LlamaChat()
    if g_chat->init(*g_model, buildFullSystemPrompt(), g_ctxSize, 2048, 256) = false then
        ui_log "Failed to init chat: " & g_chat->lastError()
        sleep
        end
    end if
    g_settings = llama_fb.SamplerSettings.agentic()
end sub

sub fresh_session()
    if g_chat <> 0 then
        delete g_chat
        g_chat = 0
    end if
    g_chat = new llama_fb.LlamaChat()
    if g_chat->init(*g_model, buildFullSystemPrompt(), g_ctxSize, 2048, 256) = false then
        ui_log "Failed to init chat: " & g_chat->lastError()
        sleep
        end
    end if
    g_stopped = 0
    file_log "FRESH ctx=" & str(g_ctxSize)
end sub

function load_session() as integer
    if g_chat->loadSession(SESSION_FILE) = false then
        ui_log "Could not load " & SESSION_FILE & "; starting fresh."
        file_log "LOAD failed: " & g_chat->lastError()
        return 0
    end if
    file_log "LOAD tokens=" & str(g_chat->lastSessionTokenCount())
    return 1
end function

sub save_session()
    if g_chat = 0 then return
    if g_chat->saveSession(SESSION_FILE) = true then
        file_log "SAVE tokens=" & str(g_chat->lastSessionTokenCount())
    else
        file_log "SAVE failed: " & g_chat->lastError()
    end if
end sub

' ---------- streaming callback: keep Pip's face moving ----------
sub token_draw_cb(byval tokenText as const zstring ptr, byval userData as any ptr)
    if demoMode = 1 andalso inkey = chr(27) then demoAbort = 1
    draw_header()
end sub

' ---------- recall verdicts ----------
sub log_recall(userInput as string, reply as string)
    dim q as string = lcase(trim(userInput))
    if left(q, 4) <> "what" then exit sub
    dim low as string = lcase(reply)
    dim verdict as string = ""
    if instr(q, "name") > 0 then
        if instr(low, "ilya voss") > 0 then verdict += "captain RECALL-OK" else verdict += "captain RECALL-MISS"
    end if
    if instr(q, "mission") > 0 or instr(q, "survey") > 0 then
        if instr(low, "veil nebula") > 0 then
            if verdict <> "" then verdict += "; "
            verdict += "mission RECALL-OK"
        else
            if verdict <> "" then verdict += "; "
            verdict += "mission RECALL-MISS"
        end if
    end if
    if instr(q, "sensor") > 0 or instr(q, "note") > 0 then
        if instr(low, "starboard sensor") > 0 then
            if verdict <> "" then verdict += "; "
            verdict += "note RECALL-OK"
        else
            if verdict <> "" then verdict += "; "
            verdict += "note RECALL-MISS"
        end if
    end if
    if verdict <> "" then file_log "RECALL " & verdict
end sub

' ---------- one exchange ----------
sub process_input(byval userInput as string)
    userInput = trim(userInput)
    if userInput = "" then return
    if lcase(userInput) = "quit" then
        save_session()
        g_quit = 1
        return
    end if
    if g_stopped = 1 then
        ui_log STOP_LINE
        file_log STOP_LINE
        draw_window()
        return
    end if

    ui_log "> " & userInput
    file_log "INPUT=" & userInput

    g_pipState = 1
    draw_header()
    dim reply as string = ""
    dim st as llama_fb.ChatStatus = g_chat->sayStream(userInput, g_settings, 256, false, @token_draw_cb, 0, reply)
    g_pipState = 0

    if st = llama_fb.CHAT_FULL then
        g_stopped = 1
        ui_log STOP_LINE
        file_log STOP_LINE
        draw_window()
        return
    end if
    if st = llama_fb.CHAT_FAILED then
        file_log "CHAT_FAILED=" & g_chat->lastError()
        ui_log "(Pip's comms crackle.)"
        draw_window()
        return
    end if
    if demoAbort = 1 then return

    ui_pip_reply(reply)
    file_log "REPLY=" & reply
    draw_window()

    ' Tool loop: runTools inspects the last assistant reply in the chat.
    ' Handlers log TOOL_CALL/TOOL_RESULT and refresh the blink indicator.
    dim tc as llama_fb.LlamaToolCall = g_tools->parseToolCall(reply)
    if tc.ok then
        g_pipState = 2
        g_toolBlinkUntil = timer + 999
        draw_header()
        reply = g_tools->runTools(*g_chat, g_settings, 256, 4, false)
        g_pipState = 0
        g_toolBlinkUntil = 0
        if g_chat->status() = llama_fb.CHAT_FULL then
            g_stopped = 1
            ui_log STOP_LINE
            file_log STOP_LINE
            draw_window()
            return
        end if
        if demoAbort = 1 then return
        ui_pip_reply(reply)
        file_log "REPLY=" & reply
        draw_window()
    end if

    dim status as string = "context: " & str(g_chat->tokensUsed()) & "/" & str(g_ctxSize) & " tokens"
    file_log status
    draw_window()
    log_recall(userInput, reply)
    save_session()
end sub

' ---------- main ----------
randomize timer
screenres SC_W, SC_H, 32
windowtitle "Pip - survey vessel Cartographer"

for ai as integer = 1 to 12
    if command(ai) = "--log" or command(ai) = "-log" then logging = 1
    if command(ai) = "--demo" then demoMode = 1
    if command(ai) = "--ctx" and ai < 12 then
        dim cv as string = trim(command(ai+1))
        if isAllDigits(cv) = 1 then g_ctxSize = val(cv)
    end if
next

g_pipState = 1
draw_window()
init_tools()
llm_init()
g_pipState = 0
file_log "=== SESSION START === ctx=" & str(g_ctxSize)

dim resumed as integer = 0
if demoMode = 1 then
    if dir(SESSION_FILE) <> "" then
        resumed = load_session()
    else
        fresh_session()
    end if
else
    if dir(SESSION_FILE) <> "" then
        ui_log "Resume the previous conversation? (y/n)"
        draw_window()
        dim ans as string = ""
        do
            dim rk as string = inkey
            if rk = "y" or rk = "Y" then ans = "y"
            if rk = "n" or rk = "N" then ans = "n"
            if rk = chr(27) then g_quit = 1: exit do
            if ans <> "" then exit do
            sleep 16
        loop
        if g_quit = 0 andalso ans = "y" then resumed = load_session()
    end if
    if g_quit = 0 andalso resumed = 0 then fresh_session()
end if

draw_window()

if demoMode = 1 then
    dim scriptCount as integer = 8
    dim demoCmd(0 to 7) as string
    if resumed = 1 then
        demoCmd(0) = "What did I ask you to note about the sensors?"
        demoCmd(1) = "What's my name and what is our mission?"
        demoCmd(2) = "Roll a twenty-sided die."
        demoCmd(3) = "quit"
        scriptCount = 4
    else
        demoCmd(0) = "Hi Pip, I'm Ilya Voss, captain of the Cartographer."
        demoCmd(1) = "We're surveying the Veil nebula. Our mission is to chart it. Remember that."
        demoCmd(2) = "Roll two six-sided dice for me."
        demoCmd(3) = "Do I have a spare battery in my bag?"
        demoCmd(4) = "Please note that the starboard sensor is acting up again."
        demoCmd(5) = "Read me my notes."
        demoCmd(6) = "What's my name, and what are we surveying?"
        demoCmd(7) = "quit"
    end if

    for di as integer = 0 to scriptCount-1
        if demoAbort = 1 or g_quit = 1 then exit for
        dim cmd as string = demoCmd(di)
        inputBuf = ""
        draw_window()
        for ci as integer = 1 to len(cmd)
            if inkey = chr(27) then demoAbort = 1: exit for
            dim ch as string = mid(cmd, ci, 1)
            if input_fits(inputBuf & ch) = 1 then inputBuf += ch
            draw_window()
            sleep 50
        next
        if demoAbort = 1 then exit for
        process_input(inputBuf)
        inputBuf = ""
        draw_window()
        if demoAbort = 1 then exit for
        if g_stopped = 1 then exit for
        ' pause about 2 seconds after each reply; Escape stops the demo
        for pi as integer = 0 to 39
            if inkey = chr(27) then demoAbort = 1: exit for
            draw_window()
            sleep 50
        next
    next
    if g_quit = 0 then save_session()
    if g_stopped = 1 or demoAbort = 1 then g_quit = 1
end if

do while g_quit = 0 and demoAbort = 0
    dim k as string = inkey
    if k = chr(27) then
        save_session()
        exit do
    end if
    if k = chr(13) then
        process_input(inputBuf)
        inputBuf = ""
    elseif k = chr(8) then
        if len(inputBuf) > 0 then inputBuf = left(inputBuf, len(inputBuf)-1)
    elseif len(k) = 1 and asc(k) >= 32 and asc(k) <= 126 then
        if input_fits(inputBuf & k) = 1 then inputBuf += k
    end if
    draw_window()
    sleep 16
loop

' the last event in the log is the SAVE from quit
if g_chat <> 0 then delete g_chat
if g_tools <> 0 then delete g_tools
if g_model <> 0 then delete g_model
end
