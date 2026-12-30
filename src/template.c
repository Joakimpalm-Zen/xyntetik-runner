// Chat template detection and rendering, plus the model-facing chat
// conventions that ride on top of it: thinking-tag splitting and the
// tool-call syntax (declaration rendering and response parsing).
#include "template.h"
#include "json.h"
#include "schema.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>

// Which of the three Mistral instruction framings a [INST] template writes.
//
// The question is answered from the TEMPLATE TEXT, which is the same artifact
// the <<SYS>> split one line below already reads. A vocabulary size or a model
// name would also separate these checkpoints today, but both are DESCRIPTIONS
// of a checkpoint and can drift from it independently -- a re-quantised GGUF
// keeps its template and loses its name, a merge keeps the name and takes
// somebody else's template. The template cannot drift from itself: it is the
// thing that decides the bytes.
//
// The predicate keys on RENDERED facts rather than on spellings, so it holds
// across quoting styles, whitespace control and the derivatives that copied
// one of these templates and reformatted it:
//
//   a space immediately before [/INST]  -> v0.1 / v0.2   (' [INST] ' ... ' [/INST]')
//   otherwise, no space after [INST]    -> Nemo-2407     ('[INST]'   ... '[/INST]')
//   otherwise                           -> v0.3          ('[INST] '  ... '[/INST]')
//
// Both tests are immune to the quote character because the marker literal
// itself carries the space: ' [/INST]' can only appear inside a string that
// renders a space there, and "[INST] " likewise. A template that writes
// neither marker with a space -- or one this build has never seen -- falls to
// v0.3, which is the population: Mistral-Small-Instruct-2409's template is
// byte-identical to v0.3's, and the derivative shelf copied that one. Nemo is
// the outlier.
//
// One exception reads the vocabulary (suite R4.22.7): Mistral-7B-Instruct-v0.3
// GGUFs converted before the publisher replaced its template embed the v0.1
// form (`' [/INST]'`), so the rule above served them the framing of an older
// model, without the tool protocol their vocabulary carries. v0.1 and v0.2
// have no `[AVAILABLE_TOOLS]` token; v0.3 added it with the rest of the v3
// tokenizer, whose encoder (mistral-common) writes the v0.3 form. A v0.1
// literal over a vocabulary holding that token is therefore a stale v0.3
// template, and gets the publisher's current v0.3 framing.
// OLMo 3's default system turn, the publisher's text (allenai/Olmo-3-7B-Think chat_template.jinja, revision
// d97e442d): written when no message is a system message, and detection's key for the family (TMPL_OLMO3).
#define OLMO3_DEFAULT_SYSTEM \
    "You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is November 2024, and " \
    "your model weights are available at https://huggingface.co/allenai. You do not currently have access to any " \
    "functions. <functions></functions>"

static int mistral_variant(const char *meta_tmpl, tokenizer *tok) {
    // Tekken v15 / NemoChonk embeds [MODEL_SETTINGS] alongside [SYSTEM_PROMPT]
    if (strstr(meta_tmpl, "[MODEL_SETTINGS]")) return TMPL_MISTRAL_V15;
    // the [SYSTEM_PROMPT] form (mistral3's files) before the [INST] spacing
    // rules: its user turns are Nemo's `[INST]`, its frame is its own
    if (strstr(meta_tmpl, "[SYSTEM_PROMPT]")) return TMPL_MISTRAL_SYS;
    if (strstr(meta_tmpl, " [/INST]"))
        return tok && tok_find(tok, "[AVAILABLE_TOOLS]") >= 0 ? TMPL_MISTRAL
                                                              : TMPL_MISTRAL_V1;
    if (!strstr(meta_tmpl, "[INST] "))  return TMPL_MISTRAL_NEMO;
    return TMPL_MISTRAL;
}

// gemma-4's mainline template (12B, 26B-A4B, 31B; sha ae53464b) vs its
// E-series (E2B sha 0a2c8073, E4B sha 241c50d8). The one token-affecting
// difference is that the mainline pre-seeds an empty CLOSED thought block on
// its thinking-OFF generation prompt; the marker is that literal in the jinja
// source, `<|channel>thought\n<channel|>` (a real backslash-n, the way the
// template writes the string). It appears once in the mainline template and in
// NEITHER E-series template -- verified against all three real GGUF templates
// on 2026-08-19.
//
// The obvious-looking alternatives were REJECTED against those same templates:
// the `Published: 2026-07-09` header comment is present in E2B too (it would
// misfire and regress the E-series), and a bare `channel>thought` substring
// matches the OPEN block both E-series templates emit when thinking. Only the
// CLOSED construct is unique to the mainline.
//
// NVIDIA's Bolt form (R6.147.1.1) is told by the construct that IS its one
// change: the turn's text is written after the tool responses only when the
// turn is not a model turn with tool calls,
// `not (role == 'model' and message.get('tool_calls'))`. Both of the
// publisher's templates carry it (35b7d064 before the fix of 2026-11-16 and
// eb6e372b after it, the second also in its has_content), and none of
// Google's (ae53464b, 0a2c8073) does. The name in its header comment was
// rejected for the same reason as `Published:` above: a comment says nothing
// about what the template renders. Any other `<|turn>` template falls to the
// E-series, the family default.
static int gemma4_variant(const char *meta_tmpl) {
    if (strstr(meta_tmpl, "not (role == 'model' and message.get('tool_calls'))"))
        return TMPL_GEMMA4_BOLT;
    return strstr(meta_tmpl, "<|channel>thought\\n<channel|>")
               ? TMPL_GEMMA4_MAINLINE : TMPL_GEMMA4;
}

int template_detect(const char *meta_tmpl, tokenizer *tok) {
    if (meta_tmpl) {
        // Qwen4: its GGUF carries the publisher's compatibility template, whose
        // first line says so; Runner renders the encoder it stands in for
        if (strstr(meta_tmpl, "Qwen4 Jinja chat template for compatibility only"))
            return TMPL_QWEN4;
        if (strstr(meta_tmpl, "<|message_model|>") && strstr(meta_tmpl, "Thinking effort level:"))
            return TMPL_INKLING2;

        // apertus first: its vocabulary inherits Mistral's [INST]/[/INST]
        // tokens, so the [INST] branch below would otherwise claim it
        if (strstr(meta_tmpl, "<|assistant_start|>"))
            return strstr(meta_tmpl, "<|tool_output_start|>") ? TMPL_APERTUS15 : TMPL_APERTUS;
        // Liquid LFM2 / LFM2.5: ChatML whose tools are one `List of tools: [`
        // line and whose calls are a Python list after a marker token; the
        // revision LFM2.5-8B-A1B's GGUF carries writes a string argument raw,
        // and LFM2.5-24B-A2B's opens the thought in the generation prompt
        if (strstr(meta_tmpl, "<|im_start|>") &&
            strstr(meta_tmpl, "List of tools: [") &&
            strstr(meta_tmpl, "<|tool_call_start|>"))
            return strstr(meta_tmpl, "{{- \"'\" + arg_value + \"'\" -}}") ? TMPL_LFM2_8B
                 : strstr(meta_tmpl, "\"<|im_start|>assistant\\n<think>\"") ? TMPL_LFM2_24B
                 : TMPL_LFM2;
        // K2-Horizon: the <|ifm|im_start|> turn token is IFM's own; no other
        // family's template writes it (ChatML's <|im_start|> is not a
        // substring of it)
        if (strstr(meta_tmpl, "<|ifm|im_start|>")) return TMPL_K2H;
        // flint: its own sanitising macro, ahead of zephyr's <|user|> test
        if (strstr(meta_tmpl, "macro flint_text(")) return TMPL_FLINT;
        // DeepSeek-V2 chat: plain-text role prefixes no other family writes
        if (strstr(meta_tmpl, "{{ 'User: ' + message['content'] + '\n\n' }}") &&
            strstr(meta_tmpl, "{{ 'Assistant: ' + message['content'] + eos_token }}"))
            return TMPL_DEEPSEEK2;
        // Spark: DeepSeek-style turn tokens with its own ASCII role tags
        if (strstr(meta_tmpl, "<|Bot|>") && strstr(meta_tmpl, "<|System|>"))
            return strstr(meta_tmpl, "thinking_effort") ? TMPL_SPARK
                                                        : TMPL_SPARK25;
        // Qwen 3.8 and granite 4.2 both share ornith's function-XML
        // declaration text, so each is told apart FIRST by a phrase only
        // its own template writes: Qwen 3.8's reasoning-effort preamble,
        // granite 4.2's closed `<think></think>`.
        if (strstr(meta_tmpl, "<function=example_function_name>") &&
            strstr(meta_tmpl, "Reasoning effort is set to"))
            return TMPL_QWEN38;
        // Nemotron 3.5 carries granite 4.2's template with Qwen3-Coder's
        // nested-XML declarations, so its `<parameters>` block (which granite
        // 4.2's JSON declarations never write) tells the two apart.
        if (strstr(meta_tmpl, "<function=example_function_name>") &&
            strstr(meta_tmpl, "<think></think>"))
            return strstr(meta_tmpl, "<parameters>") ? TMPL_NEMOTRON35
                                                     : TMPL_GRANITE42;
        if (strstr(meta_tmpl, "<function=example_function_name>") &&
            strstr(meta_tmpl, "<think>")) {
            // Qwen 3.5 is ornith's template with a thought block only on the
            // assistant turns after the last user query; the 0.8B also
            // inverts the thinking default, and 3.6 adds preserve_thinking.
            // Told apart by the tests only their templates write (see the
            // enum comments). MiniCPM-V 4.7 first: its template carries 3.5's
            // tests too.
            if (strstr(meta_tmpl, "ns.parts | join('\\n')") &&
                strstr(meta_tmpl, "'\\n<think>\\n\\n</think>\\n\\n' + content"))
                return strstr(meta_tmpl, "thinking hard-disabled for llama.cpp GGUF")
                           ? TMPL_MINICPMV_FIXED : TMPL_MINICPMV;
            if (strstr(meta_tmpl, "loop.index0 > ns.last_query_index"))
                return strstr(meta_tmpl, "enable_thinking is true")
                           ? TMPL_QWEN35_NOTHINK
                           : strstr(meta_tmpl, "preserve_thinking is true")
                           ? TMPL_QWEN36 : TMPL_QWEN35;
            return TMPL_ORNITH;
        }
        // MiMo writes Qwen3-Coder's XML compact, with no newline between
        // the call opener and the function: checked first, or the line
        // below claims it and renders newline-framed, non-thinking turns
        if (strstr(meta_tmpl, "<|im_start|>") &&
            strstr(meta_tmpl, "<tool_call><function="))
            return TMPL_MIMO;
        if (strstr(meta_tmpl, "<|im_start|>") &&
            strstr(meta_tmpl, "<function=") && strstr(meta_tmpl, "<parameter="))
            return TMPL_QWEN3_CODER;
        // Harmony (gpt-oss): <|channel|> plus <|return|> is the pair no other
        // family carries. Checked before muse because both use <|start|>role
        // <|message|> framing; muse additionally requires <|eot|>, which
        // Harmony does not have, so the two cannot claim each other.
        if (strstr(meta_tmpl, "<|channel|>") && strstr(meta_tmpl, "<|return|>"))
            return TMPL_HARMONY;
        // muse-glimmer: the atem tool-call syntax and the <|start|>role
        // <|message|> framing appear in no other family's template. 1.5's
        // rewrite (TMPL_MUSE15) is the one with a reasoning_effort map and a
        // commentary recipient.
        if (strstr(meta_tmpl, "atem:function_calls") ||
            (strstr(meta_tmpl, "<|start|>") && strstr(meta_tmpl, "<|eot|>")))
            return strstr(meta_tmpl, "reasoning_effort_map") && strstr(meta_tmpl, "to=commentary")
                   ? TMPL_MUSE15 : TMPL_MUSE;
        if (strstr(meta_tmpl, "<|start_of_role|>"))
            return strstr(meta_tmpl, "<tool_call>") &&
                   strstr(meta_tmpl, "<tool_response>") ? TMPL_GRANITE4
                                                        : TMPL_GRANITE;
        if (strstr(meta_tmpl, "<SPECIAL_10>System")) return TMPL_NEMOTRON;
        // Qwen3 and relatives: ChatML whose own template carries a
        // <think> branch. Detected from the model's template rather than
        // a name list, so it follows the checkpoint and not a guess.
        if (strstr(meta_tmpl, "<|im_start|>") &&
            strstr(meta_tmpl, "You are Hermes, created by Nous Research."))
            return TMPL_HERMES4;
        // MiniCPM5: ChatML with Qwen3's think shape and an XML tool protocol
        // of its own; the example call in its guideline text is the phrase
        // no other template writes.
        // OLMo 3 (allenai/Olmo-3-7B-Think): keyed on what the template reads (its native function fields and its
        // environment role) AND on the publisher's default system turn, which TMPL_OLMO3 writes as its own text: a
        // derivative that rewrote that turn is not this template
        if (strstr(meta_tmpl, "<|im_start|>") && strstr(meta_tmpl, "<function_calls>") &&
            strstr(meta_tmpl, "'environment'") && strstr(meta_tmpl, OLMO3_DEFAULT_SYSTEM))
            return TMPL_OLMO3;
        if (strstr(meta_tmpl, "<|im_start|>") &&
            strstr(meta_tmpl, "<function name=\"function-name\">"
                              "<param name=\"param-name\">"))
            return TMPL_MINICPM5;
        if (strstr(meta_tmpl, "<|im_start|>") && strstr(meta_tmpl, "<think>") &&
            strstr(meta_tmpl, "macro normalize_content("))
            return TMPL_MELLUM;
        // Trinity Nano: ChatML whose assistant span sits in UNTRIMMED
        // generation tags, which leave blank lines around the turn (see
        // TMPL_TRINITY); a trimmed `{%- generation %}` does not match
        if (strstr(meta_tmpl, "<|im_start|>") && !strstr(meta_tmpl, "<think>") &&
            strstr(meta_tmpl, "{% generation %}"))
            return TMPL_TRINITY;
        if (strstr(meta_tmpl, "<|im_start|>"))
            return strstr(meta_tmpl, "<think>") ? TMPL_CHATML_THINK
                                                : TMPL_CHATML;
        if (strstr(meta_tmpl, "<|start_header_id|>")) return TMPL_LLAMA3;
        // OLMo 2 Instruct (R4.50.10): <|user|> turns that end with a newline where zephyr's end with the eos, and
        // the BOS the template writes itself. The renderer writes OLMo 2's <|endoftext|> for the template's
        // bos_token and eos_token, so with a vocabulary at hand the file's EOS must be that token: a derivative with
        // other specials keeps its former reading. (AllenAI's Tulu 2 and Tulu 3 are not this string: Tulu 3 writes
        // no bos_token, and Tulu 2's user turn ends with the content alone.)
        if (strstr(meta_tmpl, "<|user|>\n' + message['content'] + '\n'") && strstr(meta_tmpl, "{{ bos_token }}") &&
            (!tok || (tok->eos_id >= 0 && tok_find(tok, "<|endoftext|>") == tok->eos_id)))
            return TMPL_OLMO2;
        // Tulu 3's template (R4.50.11): the same turns with no bos_token written, and the eos after an assistant
        // turn. The renderer writes the eos as a literal, one family per vocabulary, so with a vocabulary at hand the
        // file's EOS picks it: Tulu 3's <|end_of_text|> or OLMo 2's <|endoftext|> (OLMo-2-0325-32B-Instruct). A file
        // with another EOS keeps its former reading; with no vocabulary (a sampler preset's lookup), Tulu 3's own.
        if (strstr(meta_tmpl, "<|user|>\n' + message['content'] + '\n'") &&
            strstr(meta_tmpl, "+ message['content'] + eos_token + '\n'") && !strstr(meta_tmpl, "bos_token")) {
            if (!tok) return TMPL_TULU3;
            if (tok->eos_id >= 0 && tok_find(tok, "<|end_of_text|>") == tok->eos_id) return TMPL_TULU3;
            if (tok->eos_id >= 0 && tok_find(tok, "<|endoftext|>") == tok->eos_id) return TMPL_TULU3_OLMO2;
        }
        if (strstr(meta_tmpl, "<|user|>"))
            return strstr(meta_tmpl, "<|end|>") ? TMPL_PHI3 : TMPL_ZEPHYR;
        // Phi-4-mini writes '<|' + role + '|>', so no literal role tag is
        // in its template; without this line the vocabulary probe below
        // answered phi3.
        if (strstr(meta_tmpl, "<|/tool|>") && strstr(meta_tmpl, "<|end|>"))
            return TMPL_PHI4;
        if (strstr(meta_tmpl, "<|turn>"))             return gemma4_variant(meta_tmpl);
        if (strstr(meta_tmpl, "<start_of_turn>"))     return TMPL_GEMMA;
        if (strstr(meta_tmpl, "<|open|>") && strstr(meta_tmpl, "<|end_of_msg|>"))
            return TMPL_KIMI_K3;
        if (strstr(meta_tmpl, "<|im_user|>") && strstr(meta_tmpl, "<|im_middle|>") &&
            strstr(meta_tmpl, "<|im_end|>"))
            return TMPL_KIMI;
        if (strstr(meta_tmpl, "[MODEL_SETTINGS]"))    return TMPL_MISTRAL_V15;
        if (strstr(meta_tmpl, "[INST]"))
            return strstr(meta_tmpl, "<<SYS>>") ? TMPL_LLAMA2
                                                : mistral_variant(meta_tmpl, tok);
    }
    // Every probe below reads the VOCABULARY, and they are the fallback for a
    // model that ships no chat template text. A caller holding only the
    // string -- sample.c, asking which family this is so it can pick sampling
    // defaults -- passes tok=NULL, and tok_find dereferences it, so the whole
    // block is guarded rather than each line.
    if (tok) {
    if (tok_find(tok, "<|assistant_start|>") >= 0)
        return tok_find(tok, "<|tool_output_start|>") >= 0 ? TMPL_APERTUS15 : TMPL_APERTUS;
    if (tok_find(tok, "<|channel|>") >= 0 && tok_find(tok, "<|return|>") >= 0)
        return TMPL_HARMONY;
    if (tok_find(tok, "<|eot|>") >= 0 && tok_find(tok, "<|message|>") >= 0)
        return TMPL_MUSE;
    if (tok_find(tok, "<|start_of_role|>") >= 0)   return TMPL_GRANITE;
    if (tok_find(tok, "<|im_start|>") >= 0)        return TMPL_CHATML;
    if (tok_find(tok, "<|start_header_id|>") >= 0) return TMPL_LLAMA3;
    if (tok_find(tok, "<|user|>") >= 0)
        return tok_find(tok, "<|end|>") >= 0 ? TMPL_PHI3 : TMPL_ZEPHYR;
    // No chat-template text to read, so the mainline/E-series split cannot be
    // told apart here; the E-series id is the safe default (its render is the
    // one that pre-seeds NOTHING, a no-op on both).
    if (tok_find(tok, "<|turn>") >= 0)             return TMPL_GEMMA4;
    if (tok_find(tok, "<start_of_turn>") >= 0)     return TMPL_GEMMA;
    if (tok_find(tok, "<|open|>") >= 0 && tok_find(tok, "<|end_of_msg|>") >= 0)
        return TMPL_KIMI_K3;
    if (tok_find(tok, "<|im_user|>") >= 0 && tok_find(tok, "<|im_middle|>") >= 0)
        return TMPL_KIMI;
    if (tok_find(tok, "[MODEL_SETTINGS]") >= 0)    return TMPL_MISTRAL_V15;
    }

    // Nothing matched. The fallback still renders llama2 — changing what
    // unrecognised models render is a behavioural decision, not a bug fix —
    // but it must not be SILENT. Diagnosed 2026-08-13b on gpt-oss-20b, whose
    // Harmony template (`<|start|>` / `<|channel|>` / `<|message|>` /
    // `<|return|>`) has no branch here: chat mode reported
    // "template: llama2" and fed the model `[INST]` / `<<SYS>>` markup that
    // appears nowhere in its own template. The model then emitted its
    // analysis-channel reasoning as visible output and ran past every stop
    // condition, because llama2's stops are not Harmony's. That is the same
    // class of error this project already refused for granite tool calling:
    // unimplemented, not approximated. Say so.
    if (meta_tmpl && *meta_tmpl) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr,
                "warning: this model ships a chat template this build does "
                "not recognise; falling back to llama2 markup, which the "
                "model was not trained on. Expect wrong turn framing and "
                "missed stops. Use --chat-template to name a supported one, "
                "or `raw` for no framing at all.\n");
        }
    }
    return TMPL_LLAMA2_FALLBACK;
}

// Every family and its name, in one place (R2.4.8). --chat-template reads it one way, and receipts,
// --caps, logs and the conformance scripts the other; two hand-kept lists could drift apart. `flag`:
// --chat-template accepts the name. The fallback is detection's answer, never a choice.
static const struct { int tmpl; const char *name; bool flag; } TEMPLATE_NAMES[] = {
    { TMPL_CHATML, "chatml", true },
    { TMPL_TRINITY, "trinity", true },
    { TMPL_CHATML_THINK, "chatml-think", true },
    { TMPL_OLMO3, "olmo3", true },
    { TMPL_OLMO2, "olmo2", true },
    { TMPL_TULU3, "tulu3", true },
    { TMPL_TULU3_OLMO2, "tulu3-olmo2", true },
    { TMPL_MELLUM, "mellum", true },
    { TMPL_MINICPM5, "minicpm5", true },
    { TMPL_LFM2, "lfm2", true },
    { TMPL_LFM2_8B, "lfm2-8b", true },
    { TMPL_LFM2_24B, "lfm2-24b", true },
    { TMPL_MIMO, "mimo", true },
    { TMPL_SPARK, "spark", true },
    { TMPL_SPARK25, "spark25", true },
    { TMPL_K2H, "k2-horizon", true },
    { TMPL_FLINT, "flint", true },
    { TMPL_HERMES4, "hermes4", true },
    { TMPL_LLAMA2, "llama2", true },
    { TMPL_LLAMA3, "llama3", true },
    { TMPL_ZEPHYR, "zephyr", true },
    { TMPL_GEMMA, "gemma", true },
    { TMPL_GEMMA4, "gemma4", true },
    // The mainline revision, named for what an operator has in hand (a 12B/26B-A4B/31B GGUF). Detection
    // places it automatically from the template text; this is the explicit override and the
    // conformance name.
    { TMPL_GEMMA4_MAINLINE, "gemma4-mainline", true },
    // NVIDIA's form for Nemotron 3.5 Bolt E4B (R6.147.1.1): the E-series with an assistant turn's text before its
    // tool calls. Detection places it from the template text; this is the override and the conformance name.
    { TMPL_GEMMA4_BOLT, "gemma4-bolt", true },
    // `mistral` is the v0.3 form. The two others are named for the checkpoints that carry them rather
    // than for their spacing, because that is what an operator has in front of them when they reach
    // for the flag: a GGUF whose card says Nemo-2407, or a v0.1/v0.2 7B. `mistral-nemo` also matches
    // the sampler preset of the same name in src/sample.c.
    { TMPL_MISTRAL, "mistral", true },
    { TMPL_MISTRAL_V1, "mistral-v1", true },
    { TMPL_MISTRAL_NEMO, "mistral-nemo", true },
    { TMPL_MISTRAL_SYS, "mistral-sys", true },
    { TMPL_MISTRAL_V15, "mistral-v15", true },
    { TMPL_DEEPSEEK2, "deepseek2", true },
    { TMPL_PHI3, "phi3", true },
    { TMPL_PHI4, "phi4", true },
    { TMPL_NEMOTRON, "nemotron", true },
    { TMPL_APERTUS, "apertus", true },
    { TMPL_APERTUS15, "apertus15", true },
    { TMPL_ORNITH, "ornith", true },
    { TMPL_QWEN35, "qwen35", true },
    { TMPL_QWEN35_NOTHINK, "qwen35-nothink", true },
    { TMPL_QWEN36, "qwen36", true },
    { TMPL_MINICPMV, "minicpmv", true },
    { TMPL_MINICPMV_FIXED, "minicpmv-fixed", true },
    { TMPL_GRANITE42, "granite42", true },
    { TMPL_NEMOTRON35, "nemotron35", true },
    { TMPL_QWEN3_CODER, "qwen3-coder", true },
    { TMPL_QWEN38, "qwen38", true },
    { TMPL_QWEN4, "qwen4", true },
    { TMPL_INKLING2, "inkling2", true },
    { TMPL_MUSE, "muse", true },
    { TMPL_MUSE15, "muse15", true },
    { TMPL_KIMI, "kimi", true },
    { TMPL_KIMI_K3, "kimi-k3", true },
    { TMPL_HARMONY, "harmony", true },
    { TMPL_GRANITE, "granite", true },
    { TMPL_GRANITE4, "granite4", true },
    // Detection's answer when nothing matched: Llama-2 markup, named apart from "raw" (no framing) so a
    // receipt or --caps says which framing the prompt had; --chat-template does not accept it.
    { TMPL_LLAMA2_FALLBACK, "llama2-fallback", false },
    { TMPL_RAW, "raw", true },
};

int template_from_name(const char *name) {
    for (size_t i = 0; i < sizeof(TEMPLATE_NAMES) / sizeof(*TEMPLATE_NAMES); i++)
        if (TEMPLATE_NAMES[i].flag && !strcmp(name, TEMPLATE_NAMES[i].name)) return TEMPLATE_NAMES[i].tmpl;
    return -1;
}

const char *template_default_system(int tmpl, const char *meta_tmpl,
                                    bool tools) {
    // `with_tools`: the template still writes its default when tools are
    // declared, ahead of its own declaration block. Each publisher decides
    // this differently, so it is read off each template, not assumed.
    // `match`: what to find in the template, when the text alone is not
    // enough to name it (NULL: the text itself).
    static const struct { int tmpl; bool with_tools; const char *text; const char *match; }
    known[] = {
        // HuggingFaceTB/SmolLM2-*-Instruct tokenizer_config.json: written on
        // every system-less conversation (the template has no tools branch)
        { TMPL_CHATML, true,
          "You are a helpful AI assistant named SmolLM, trained by Hugging Face", NULL },
        // Qwen/Qwen2.5-*-Instruct chat_template: written on both of its
        // branches, before "# Tools" when tools are declared
        { TMPL_CHATML, true,
          "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", NULL },
        // ibm-granite/granite-4.0-h-* chat_template (g4_default_system_message):
        // declared tools REPLACE it (ns.system_message = ns.tools_system_message)
        { TMPL_GRANITE4, false,
          "You are a helpful assistant. Please ensure responses are "
          "professional, accurate, and safe.", NULL },
        // stabilityai/stablelm-2-1_6b-chat chat_template: written on every
        // system-less conversation (no tools branch). The sentence is common,
        // so the entry is keyed on the template's own literal, not on it.
        { TMPL_CHATML, true, "You are a helpful assistant.",
          "set system_message = 'You are a helpful assistant.'" },
    };
    if (!meta_tmpl) return NULL;
    // The [SYSTEM_PROMPT] form names its own model in a long default (written
    // on every system-less conversation, tools or not), so it is read off the
    // file's template rather than listed: the single-quoted literal of its
    // `set default_system_message = '...'`, with jinja's \n and \' escapes.
    // Its {today} and {yesterday} stay as written: the template does not
    // format them either.
    if (tmpl == TMPL_MISTRAL_SYS) {
        // One per thread, kept by the literal's own bytes. It was kept by
        // the template's address, and a model swap can load the next model's
        // template where the last one's was: the second model then answered
        // under the first one's text (R6.68.75).
        static _Thread_local char *cached, *cached_raw;
        static _Thread_local size_t cached_raw_n;
        static const char SET[] = "set default_system_message = '";
        const char *p = strstr(meta_tmpl, SET);
        if (!p) return NULL;
        p += sizeof(SET) - 1;
        const char *q = p;
        while (*q && *q != '\'') q += *q == '\\' && q[1] ? 2 : 1;
        if (*q != '\'') return NULL;
        size_t raw_n = (size_t)(q - p);
        if (cached && cached_raw_n == raw_n && !memcmp(cached_raw, p, raw_n)) return cached;
        sbuf text = {0};
        for (const char *c = p; c < q; c++) {
            if (*c == '\\') {
                c++;
                char e = *c == 'n' ? '\n' : *c == 't' ? '\t' : *c;
                sb_put(&text, &e, 1);
            } else {
                sb_put(&text, c, 1);
            }
        }
        char *raw = malloc(raw_n + 1);
        if (text.failed || !text.s || !raw) { free(text.s); free(raw); return NULL; }
        memcpy(raw, p, raw_n);
        raw[raw_n] = 0;
        free(cached); free(cached_raw);
        cached = text.s; cached_raw = raw; cached_raw_n = raw_n;
        return cached;
    }
    for (size_t i = 0; i < sizeof known / sizeof *known; i++)
        if (known[i].tmpl == tmpl && (!tools || known[i].with_tools) &&
            strstr(meta_tmpl, known[i].match ? known[i].match : known[i].text))
            return known[i].text;
    return NULL;
}

const char *template_name(int t) {
    for (size_t i = 0; i < sizeof(TEMPLATE_NAMES) / sizeof(*TEMPLATE_NAMES); i++)
        if (TEMPLATE_NAMES[i].tmpl == t) return TEMPLATE_NAMES[i].name;
    return "raw";
}

bool template_roles_valid(int tmpl, const char *const *roles, int n,
                          bool allow_mid_system, char *err, size_t err_cap) {
    bool leading_system_only = tmpl == TMPL_LLAMA2 ||
                               tmpl == TMPL_LLAMA2_FALLBACK ||
                               tmpl == TMPL_GEMMA ||
                               tmpl == TMPL_MISTRAL ||
                               tmpl == TMPL_MISTRAL_V1 ||
                               tmpl == TMPL_MISTRAL_NEMO ||
                               tmpl == TMPL_MISTRAL_SYS ||
                               tmpl == TMPL_MISTRAL_V15 ||
                               tmpl_apertus(tmpl) ||
                               tmpl_ornith_like(tmpl) ||
                               tmpl == TMPL_QWEN38;
    if (!leading_system_only) return true;
    for (int i = 1; !allow_mid_system && i < n; i++) {
        if (!strcmp(roles[i], "system")) {
            snprintf(err, err_cap,
                     "messages[%d].role system is not representable by the %s "
                     "template after history has started", i,
                     template_name(tmpl));
            return false;
        }
    }
    bool alternating = tmpl == TMPL_LLAMA2 ||
                       tmpl == TMPL_LLAMA2_FALLBACK ||
                       tmpl == TMPL_GEMMA ||
                       tmpl == TMPL_MISTRAL ||
                       tmpl == TMPL_MISTRAL_V1 ||
                       tmpl == TMPL_MISTRAL_NEMO ||
                       tmpl == TMPL_MISTRAL_SYS ||
                       tmpl == TMPL_MISTRAL_V15;
    if (!alternating) return true;
    int first = n > 0 && !strcmp(roles[0], "system") ? 1 : 0;
    int ordinary = 0;
    for (int i = first; i < n; i++) {
        const char *role = roles[i];
        // A tool result starts a separate protocol sequence. Stop here rather
        // than rejecting the valid extra role, but preserve every check made
        // on the ordinary prefix before it.
        if (!strcmp(role, "tool")) break;
        if (strcmp(role, "user") && strcmp(role, "assistant")) continue;
        const char *want = (ordinary++ & 1) ? "assistant" : "user";
        if (strcmp(role, want)) {
            snprintf(err, err_cap,
                     "messages must alternate user and assistant roles for the "
                     "%s template (messages[%d] must be %s)",
                     template_name(tmpl), i, want);
            return false;
        }
    }
    return true;
}

static const char *mark_fmt(const char *fmt, char *buf, size_t cap);

// Does a message's text begin with `lit`, looking past the prompt marks a
// builder (tool_result_wrap, assistant_calls_render) put around its own
// scaffolding? The renderers decide turn folding on that prefix.
static bool content_starts(const char *s, const char *lit) {
    while (*s == PROMPT_RAW_OPEN || *s == PROMPT_RAW_CLOSE) s++;
    return strncmp(s, lit, strlen(lit)) == 0;
}
static bool tmpl_mistral_tools(int t) { return t == TMPL_MISTRAL || t == TMPL_MISTRAL_NEMO; }

// The generic tool envelope puts its teaching turn in front of the caller's
// own system message, so a conversation can open with two. The renderers that
// fold ONE system text into a user turn (llama2, gemma, mistral) kept only the
// later one, and the tool declarations never reached the prompt whenever a
// caller sent a system prompt (2026-10-09: 31 prompt tokens with and without
// tools on llama2). *n_lead is set to the number of leading system messages;
// with two or more, they are returned joined by a blank line, in order (the
// caller frees it). NULL otherwise, or on allocation failure (*oom set).
static char *leading_system_join(const chat_msg *msgs, int n_msgs, int *n_lead,
                                 bool *oom) {
    int k = 0;
    while (k < n_msgs && !strcmp(msgs[k].role, "system")) k++;
    *n_lead = k;
    *oom = false;
    if (k < 2) return NULL;
    sbuf b = {0};
    for (int i = 0; i < k; i++) {
        if (i) sb_lit(&b, "\n\n");
        sb_put(&b, msgs[i].content, strlen(msgs[i].content));
    }
    if (b.failed || !b.s) { free(b.s); *oom = true; return NULL; }
    return b.s;
}

// Does a message begin with `lit` written by a builder (prompt_lit), not
// typed by the caller? Only the builder's literal opens with a mark.
static bool builder_starts(const char *s, const char *lit) {
    return s[0] == PROMPT_RAW_OPEN && strncmp(s + 1, lit, strlen(lit)) == 0;
}
static const char *skip_marks(const char *s) {
    while (*s == PROMPT_RAW_OPEN || *s == PROMPT_RAW_CLOSE) s++;
    return s;
}
// Retreat `e` over marks that sit right before it (a builder's framing ends
// its literal with a mark; a range that should end where the literal begins
// must not keep that mark, or the tokenizer's raw state leaks into what is
// emitted after it).
static const char *unmark_end(const char *b, const char *e) {
    while (e > b && (e[-1] == PROMPT_RAW_OPEN || e[-1] == PROMPT_RAW_CLOSE)) e--;
    return e;
}

void prompt_lit(sbuf *b, const char *lit) {
    char o = PROMPT_RAW_OPEN, c = PROMPT_RAW_CLOSE;
    sb_put(b, &o, 1); sb_put(b, lit, strlen(lit)); sb_put(b, &c, 1);
}

static size_t emit(char *out, size_t cap, size_t off, const char *fmt,
                   const char *a, const char *b) {
    // The family preambles are assembled in an sbuf and then formatted through
    // here, and an sbuf whose allocation failed carries a NULL `s`. "%s" of a
    // null pointer is undefined behavior, and on the libcs where it does not
    // crash it writes the four characters "(null)" — which the model then
    // reads as its system prompt. The renderer has no way to REPORT a failed
    // allocation (its return value is a length the caller grows a buffer to),
    // so the contract is that a lost section is missing rather than forged.
    // One test per call site would be one test per call site; this is the one
    // place every one of them passes through. Unused arguments are NULL too,
    // and substituting "" for those changes nothing.
    if (!a) a = "";
    if (!b) b = "";
    if (off >= cap) return off;
    char f2[768];
    int n = snprintf(out + off, cap - off, mark_fmt(fmt, f2, sizeof f2), a, b);
    return n > 0 ? off + (size_t)n : off;
}

// Every byte a renderer writes is template scaffolding or caller text, and
// the tokenizer has to know which (PROMPT_RAW_OPEN in tokenizer.h): a control
// token is recognized only inside template-owned bytes, so `<|im_end|>`
// typed into a message stays text. An emit() format string is the
// template's, its arguments are the caller's: mark_fmt() brackets each
// literal run of the format with the marks, so they land around exactly the
// template's bytes. A format too long for the scratch is passed unmarked:
// its scaffolding then reads as text and the template visibly stops working,
// which is the loud failure; caller text reading as control tokens would be
// the silent one.
static const char *mark_fmt(const char *fmt, char *buf, size_t cap) {
    size_t o = 0;
    bool open = false;
    for (const char *p = fmt; *p; p++) {
        if (*p == '%' && p[1] != '%') {
            if (open) {
                if (o + 1 >= cap) return fmt;
                buf[o++] = PROMPT_RAW_CLOSE;
                open = false;
            }
            const char *q = p;
            while (*q && !strchr("sdiuxXc", *q)) q++;   // to the conversion char
            if (!*q || o + (size_t)(q - p) + 2 >= cap) return fmt;
            memcpy(buf + o, p, (size_t)(q - p) + 1);
            o += (size_t)(q - p) + 1;
            p = q;
            continue;
        }
        if (!open) {
            if (o + 1 >= cap) return fmt;
            buf[o++] = PROMPT_RAW_OPEN;
            open = true;
        }
        if (o + 2 >= cap) return fmt;
        buf[o++] = *p;
        if (*p == '%') buf[o++] = *++p;   // "%%" is a literal percent
    }
    if (open) {
        if (o + 1 >= cap) return fmt;
        buf[o++] = PROMPT_RAW_CLOSE;
    }
    buf[o] = 0;
    return buf;
}

// emit() for a call whose ARGUMENTS are the template's own (a role name the
// request validator admitted, a family constant): the whole output is
// template-owned.
static size_t emit_raw(char *out, size_t cap, size_t off, const char *fmt,
                       const char *a, const char *b) {
    if (!a) a = "";
    if (!b) b = "";
    if (off >= cap) return off;
    char f2[768];
    int fl = snprintf(f2, sizeof f2, "%c%s%c", PROMPT_RAW_OPEN, fmt, PROMPT_RAW_CLOSE);
    const char *mf = fl > 0 && fl < (int)sizeof f2 ? f2 : fmt;
    int n = snprintf(out + off, cap - off, mf, a, b);
    return n > 0 ? off + (size_t)n : off;
}

// The same discipline for the preambles assembled in an sbuf: pl_lit puts a
// template literal, pl_fmt a template format with caller arguments.
#define pl_lit(b, lit) do { \
        char pl_o_ = PROMPT_RAW_OPEN, pl_c_ = PROMPT_RAW_CLOSE; \
        sb_put((b), &pl_o_, 1); sb_put((b), (lit), strlen(lit)); sb_put((b), &pl_c_, 1); \
    } while (0)

static void pl_fmt(sbuf *b, const char *fmt, ...) {
    char f2[768];
    const char *mf = mark_fmt(fmt, f2, sizeof f2);
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, mf, ap);
    va_end(ap);
    if (n < 0) { b->failed = true; return; }
    if ((size_t)n < sizeof tmp) { sb_put(b, tmp, (size_t)n); return; }
    char *big = malloc((size_t)n + 1);
    if (!big) { b->failed = true; return; }
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, mf, ap);
    va_end(ap);
    sb_put(b, big, (size_t)n);
    free(big);
}

// The first n bytes of s. Same would-have-written accounting as emit(), so a
// truncated render still reports the size the caller has to grow to.
static bool is_mark(char c);

// Is position `p` inside a template-owned span? Marks are balanced and never
// nest, so the answer is whether the next mark at or after p is a close.
static bool raw_at(const char *p) {
    for (; *p; p++)
        if (is_mark(*p)) return *p == PROMPT_RAW_CLOSE;
    return false;
}

static size_t emit_n(char *out, size_t cap, size_t off, const char *s,
                     size_t n) {
    if (off >= cap) return off;
    // a span cut out of a marked string (trimmed, split at a tag) is emitted
    // with the raw state it starts in and the one it ends in made explicit,
    // so the tokenizer sees exactly the template-owned bytes it should
    bool open_b = raw_at(s), open_e = raw_at(s + n);
    int k = snprintf(out + off, cap - off, "%s%.*s%s",
                     open_b ? (char[]){PROMPT_RAW_OPEN, 0} : "", (int)n, s,
                     open_e ? (char[]){PROMPT_RAW_CLOSE, 0} : "");
    return k > 0 ? off + (size_t)k : off;
}

// pre + s + post, with s optionally stripped of leading and trailing ASCII
// whitespace first. Mistral v0.3's reference renders its assistant turn as
// `" " + content|trim + eos_token`, and jinja's trim is part of the bytes the
// model was trained on, not formatting. Returns the same would-have-written
// offset emit() does, so a truncated render still reports the size the caller
// needs to grow to.
static size_t emit_trimmed(char *out, size_t cap, size_t off, const char *pre,
                           const char *s, bool trim, const char *post) {
    size_t n = strlen(s);
    if (trim) {
        while (n && (strchr(" \t\n\r\f\v", s[n - 1]) || is_mark(s[n - 1]))) n--;
        while (n && (strchr(" \t\n\r\f\v", *s) || is_mark(*s))) { s++; n--; }
    }
    if (off >= cap) return off;
    off = emit_raw(out, cap, off, "%s", pre, NULL);
    off = emit_n(out, cap, off, s, n);
    return emit_raw(out, cap, off, "%s", post, NULL);
}

// Per-request opt-in for the thinking shape. Accepted at the top level and
// inside `chat_template_kwargs`, which is where llama.cpp's server takes
// template variables — a client that already speaks to llama.cpp should not
// have to learn a second spelling to get the same behaviour.
//
// Returns THINK_DEFAULT when the field is absent, so a silent request renders
// what a reference-following engine would render for that model family. It
// does NOT default to false: gemma-4's reference defaults thinking off and
// Qwen3's defaults it on, so collapsing "unspecified" onto either one would
// silently misrender the other family.
bool req_thinking_mode_valid(struct jv *req) {
    if (!req) return true;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    if (kw && kw->type != J_NULL && kw->type != J_OBJ) return false;
    jv *nested = kw && kw->type == J_OBJ
        ? jv_get(kw, "enable_thinking") : NULL;
    jv *top = jv_get((jv *)req, "enable_thinking");
    if (nested && nested->type != J_NULL && nested->type != J_BOOL) return false;
    if (top && top->type != J_NULL && top->type != J_BOOL) return false;
    return true;
}

static bool jinja_name_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

// A scan of the tags, not a parse: every doubtful case reads as "not read",
// because a wrong refusal breaks a client that works today, and the reference
// would have ignored the key.
bool template_reads_variable(const char *t, const char *name) {
    if (!t || !name || !*name) return false;
    size_t nl = strlen(name);
    const char *p = t;
    while ((p = strchr(p, '{')) != NULL) {
        if (p[1] == '#') {
            const char *e = strstr(p + 2, "#}");
            if (!e) return false;
            p = e + 2;
            continue;
        }
        if (p[1] != '{' && p[1] != '%') { p++; continue; }
        char close = p[1] == '{' ? '}' : '%';
        p += 2;
        char before = 0;   // the last character of the tag that was not a space
        while (*p && !(p[0] == close && p[1] == '}')) {
            if (*p == '\'' || *p == '"') {
                char q = *p++;
                while (*p && *p != q) p += p[0] == '\\' && p[1] ? 2 : 1;
                if (*p) p++;
                before = q;
                continue;
            }
            if (jinja_name_char(*p)) {
                const char *s = p;
                while (jinja_name_char(*p)) p++;
                const char *n = p;
                while (*n == ' ' || *n == '\t' || *n == '\n' || *n == '\r') n++;
                bool assigned = n[0] == '=' && n[1] != '=';
                if ((size_t)(p - s) == nl && !memcmp(s, name, nl) && before != '.' && !assigned)
                    return true;
                before = p[-1];
                continue;
            }
            if (*p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') before = *p;
            p++;
        }
        if (*p) p += 2;
    }
    return false;
}

static bool name_in(const char *name, const char *const *list) {
    for (; *list; list++)
        if (!strcmp(name, *list)) return true;
    return false;
}

// Does this family's renderer act on `key` on this surface? Measured, by
// rendering every family with the key set and comparing (R2.14). Only the chat
// surface replays by preserve_thinking; the Messages surface reads no effort.
static bool renderer_honours(int tmpl, int surface, const char *key) {
    static const char *const thinking[] = {
        "apertus", "apertus15", "chatml-think", "gemma4", "gemma4-mainline", "gemma4-bolt", "granite42", "harmony",
        "hermes4", "inkling2", "k2-horizon", "kimi-k3", "mellum", "mimo", "minicpm5", "minicpmv", "muse", "muse15",
        "nemotron", "nemotron35", "ornith", "qwen35", "qwen35-nothink", "qwen36",
        "qwen38", "qwen4", "spark", "spark25", NULL };
    static const char *const preserve[] = { "lfm2", "lfm2-24b", "qwen36", "qwen38", "qwen4", NULL };
    static const char *const effort[] = {
        "granite42", "inkling2", "k2-horizon", "kimi-k3", "mistral-v15", "muse", "muse15", "qwen38", "qwen4", "spark", NULL };
    const char *name = template_name(tmpl);
    if (!strcmp(key, "enable_thinking")) return (tmpl != TMPL_QWEN4 || surface != KWARG_MESSAGES) && name_in(name, thinking);
    if (!strcmp(key, "preserve_thinking")) return surface == KWARG_CHAT && name_in(name, preserve);
    if (!strcmp(key, "reasoning_effort"))  return surface != KWARG_MESSAGES && name_in(name, effort);
    if (!strcmp(key, "thinking_effort"))
        return surface != KWARG_MESSAGES && tmpl == TMPL_KIMI_K3;
    if (!strcmp(key, "reasoning_strength"))
        return surface != KWARG_MESSAGES && !strcmp(name, "muse");
    // Muse-Glimmer-1.5's date and declaration switches reach its renderer from the chat surface only
    // (chat_msg.kwargs); elsewhere they are refused as unrendered
    if (!strcmp(key, "current_date") || !strcmp(key, "cutoff_date") || !strcmp(key, "deferred_render_mode"))
        return surface == KWARG_CHAT && tmpl == TMPL_MUSE15;
    return false;
}

const char *req_template_kwarg_unrendered(int tmpl, int surface, struct jv *req,
                                          const char *tmpl_text) {
    // What any render supplies by itself: nearly every template reads these, so
    // they say nothing about a switch. `bare_recipients` is Runner's own.
    static const char *const supplied[] = {
        "messages", "tools", "add_generation_prompt", "bos_token", "eos_token",
        "bare_recipients", NULL };
    jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
    if (!kw || kw->type != J_OBJ || !tmpl_text) return NULL;
    for (int i = 0; i < kw->n; i++) {
        const char *key = kw->keys[i];
        jv *v = kw->items[i];
        if (v->type == J_NULL) continue;
        // the chat surfaces always open the assistant's turn; a client that
        // asks them not to, of a template that would listen, is told so
        bool no_generation = !strcmp(key, "add_generation_prompt") &&
                             v->type == J_BOOL && !v->b;
        if (!no_generation &&
            (name_in(key, supplied) || renderer_honours(tmpl, surface, key)))
            continue;
        if (template_reads_variable(tmpl_text, key)) return key;
    }
    return NULL;
}

// Qwen 3.6's `preserve_thinking` (chat_template_kwargs, or the top level as
// enable_thinking is taken): true keeps the thought of every assistant turn,
// where the template's default keeps those after the last user query only.
// Qwen 3.8's default keeps them all, so false is not absent there.
// 1 for true, 2 for false, 0 for null or absent, -1 for any other type.
int req_preserve_thinking(struct jv *req) {
    if (!req) return 0;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v = kw && kw->type == J_OBJ ? jv_get(kw, "preserve_thinking") : NULL;
    if (!v || v->type == J_NULL) v = jv_get((jv *)req, "preserve_thinking");
    if (!v || v->type == J_NULL) return 0;
    if (v->type != J_BOOL) return -1;
    return v->b ? 1 : 2;
}

int req_reasoning_effort(struct jv *req) {
    if (!req) return THINK_EFFORT_XHIGH;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "reasoning_effort") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "reasoning_effort");
    if (!v || v->type == J_NULL) return THINK_EFFORT_XHIGH;
    const char *s = jv_str(v, NULL);
    if (!s) return -1;
    if (!strcmp(s, "xhigh"))  return THINK_EFFORT_XHIGH;
    if (!strcmp(s, "medium")) return THINK_EFFORT_MEDIUM;
    if (!strcmp(s, "low"))    return THINK_EFFORT_LOW;
    return -1;
}

int req_spark_effort(struct jv *req) {
    if (!req) return THINK_EFFORT_XHIGH;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "reasoning_effort") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "reasoning_effort");
    if (!v || v->type == J_NULL) return THINK_EFFORT_XHIGH;
    const char *s = jv_str(v, NULL);
    if (!s) return -1;
    if (!strcmp(s, "high")) return THINK_EFFORT_XHIGH;
    if (!strcmp(s, "low")) return THINK_EFFORT_LOW;
    return -1;
}

int req_k2h_effort(struct jv *req, const char **why) {
    *why = NULL;
    if (!req) return 0;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "reasoning_effort") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "reasoning_effort");
    if (!v || v->type == J_NULL) return 0;
    const char *s = jv_str(v, NULL);
    if (s && !strcmp(s, "high")) return 0;
    if (s && (!strcmp(s, "medium") || !strcmp(s, "low"))) {
        *why = "reasoning_effort medium and low open <ifm|think_fast> and "
               "<ifm|think_faster> blocks, which this build does not split "
               "from the answer yet; use high (the default) or "
               "enable_thinking false";
        return -1;
    }
    *why = "reasoning_effort must be one of high, medium, low for this "
           "model's template";
    return -1;
}

#include "template_inkling.h"

// Missing fields return -2. Invalid levels return -1. Only the template variables
// use Jinja's default('xhigh', true) for false or empty values.
static int m15_effort_of(const jv *v, bool template_var) {
    if (!v || v->type == J_NULL) return -2;
    if (template_var && ((v->type == J_BOOL && !v->b) || (v->type == J_NUM && v->num == 0) ||
                         (v->type == J_STR && !v->str[0]) ||
                         ((v->type == J_ARR || v->type == J_OBJ) && v->n == 0)))
        return THINK_EFFORT_XHIGH;
    const char *s = v->type == J_STR ? v->str : "";
    return !strcmp(s, "xhigh") ? THINK_EFFORT_XHIGH : !strcmp(s, "high") ? MUSE15_EFFORT_HIGH
         : !strcmp(s, "medium") ? THINK_EFFORT_MEDIUM : !strcmp(s, "low") ? THINK_EFFORT_LOW : -1;
}

// The four API spellings must agree. Validate the date and deferral options
// here as well so the response can identify the unsupported field.
static int req_muse15_effort(struct jv *req, const char **why) {
    jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
    if (kw && kw->type == J_OBJ) {
        static const char *const dates[] = { "current_date", "cutoff_date" };
        for (int i = 0; i < 2; i++) {
            jv *d = jv_get(kw, dates[i]);
            if (d && d->type != J_NULL && d->type != J_STR) {
                *why = i ? "chat_template_kwargs.cutoff_date must be a string for this model's template"
                         : "chat_template_kwargs.current_date must be a string for this model's template";
                return -1;
            }
        }
        jv *mode = jv_get(kw, "deferred_render_mode");
        const char *ms = mode && mode->type != J_NULL ? jv_str(mode, NULL) : "tool_name_and_description";
        if (!ms || (strcmp(ms, "tool_name_and_description") && strcmp(ms, "tool_name_only"))) {
            *why = "chat_template_kwargs.deferred_render_mode must be one of tool_name_and_description, "
                   "tool_name_only for this model's template";
            return -1;
        }
    }
    static const struct { const char *obj, *key, *name; bool var; } SP[] = {
        { "chat_template_kwargs", "reasoning_effort", "chat_template_kwargs.reasoning_effort", true },
        { NULL, "reasoning_effort", "reasoning_effort", true },
        { "reasoning", "effort", "reasoning.effort", false },
        { "output_config", "effort", "output_config.effort", false },
    };
    static _Thread_local char msg[224];
    int got = -2;
    const char *first = NULL;
    for (size_t i = 0; req && i < sizeof SP / sizeof *SP; i++) {
        jv *o = SP[i].obj ? jv_get((jv *)req, SP[i].obj) : (jv *)req;
        if (!o || o->type != J_OBJ) continue;
        int e = m15_effort_of(jv_get(o, SP[i].key), SP[i].var);
        if (e == -2) continue;
        if (e == -1) {
            snprintf(msg, sizeof msg, "Unsupported %s for this model's template. Expected one of: low, medium, "
                     "high, xhigh.", SP[i].name);
            *why = msg;
            return -1;
        }
        if (got != -2 && e != got) {
            snprintf(msg, sizeof msg, "%s and %s ask for different reasoning efforts; send one, or the same level "
                     "in both", first, SP[i].name);
            *why = msg;
            return -1;
        }
        got = e;
        if (!first) first = SP[i].name;
    }
    return got == -2 ? THINK_EFFORT_XHIGH : got;
}

// Two JSON values as the same switch setting: the same type and the same boolean, string or number
static bool switch_same(const jv *a, const jv *b) {
    if (a->type != b->type) return false;
    if (a->type == J_BOOL) return a->b == b->b;
    if (a->type == J_STR) return !strcmp(a->str, b->str);
    if (a->type == J_NUM) return a->num == b->num;
    return false;
}

// Qwen4's three switches, each at the top level or in chat_template_kwargs: the two places set to different values
// are refused, as Muse-Glimmer-1.5's conflicting levels are (each switch's type is checked where the request is
// read, enable_thinking and preserve_thinking a boolean or null). NULL when the request is consistent.
static const char *qwen4_switch_conflict(struct jv *req) {
    static _Thread_local char msg[192];
    static const char *const keys[] = { "enable_thinking", "reasoning_effort", "preserve_thinking" };
    jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
    if (kw && kw->type != J_OBJ) kw = NULL;
    for (size_t i = 0; req && i < sizeof keys / sizeof *keys; i++) {
        jv *a = kw ? jv_get(kw, keys[i]) : NULL, *b = jv_get((jv *)req, keys[i]);
        if (a && a->type == J_NULL) a = NULL;
        if (b && b->type == J_NULL) b = NULL;
        if (a && b && !switch_same(a, b)) {
            snprintf(msg, sizeof msg, "chat_template_kwargs.%s and %s differ; send one, or the same value in both",
                     keys[i], keys[i]);
            return msg;
        }
    }
    return NULL;
}

int req_template_effort(int tmpl, struct jv *req, const char **why) {
    *why = NULL;
    if (tmpl == TMPL_KIMI_K3) {
        jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
        jv *v  = kw && kw->type == J_OBJ ? jv_get(kw, "thinking_effort") : NULL;
        if (!v || v->type == J_NULL) v = kw && kw->type == J_OBJ ? jv_get(kw, "reasoning_effort") : NULL;
        if (!v || v->type == J_NULL) v = req ? jv_get((jv *)req, "reasoning_effort") : NULL;
        // Kimi-K3.1-Pro tokenization_kimi.py: kwargs.setdefault("thinking_effort", "max")
        if (!v || v->type == J_NULL) return MISTRAL_V15_EFFORT_MAX;
        const char *s = jv_str(v, NULL);
        int eff = s ? template_parse_mistral_v15_effort(s) : -1;
        if (eff < 0) {
            *why = "reasoning_effort must be one of low, high, max for Kimi-K3.1-Pro";
            return -1;
        }
        return eff;
    }
    if (tmpl == TMPL_MISTRAL_V15) {
        jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
        jv *v  = kw && kw->type == J_OBJ ? jv_get(kw, "reasoning_effort") : NULL;
        if (!v || v->type == J_NULL) v = req ? jv_get((jv *)req, "reasoning_effort") : NULL;
        if (!v || v->type == J_NULL) return template_default_reasoning_effort();
        const char *s = jv_str(v, NULL);
        int eff = s ? template_parse_mistral_v15_effort(s) : -1;
        if (eff < 0) {
            *why = "reasoning_effort must be one of low, high, max for this model's template";
            return -1;
        }
        return eff;
    }
    if (tmpl == TMPL_INKLING2) {
        double level;
        if (!inkling_effort(req_inkling_effort(req), &level)) {
            *why = "reasoning_effort must be none, minimal, low, medium, high, xhigh, max or a number in [0,0.99]";
            return -1;
        }
        return 0;
    }
    if (tmpl == TMPL_QWEN4) {
        // the encoder's THINKING_MAPPING: (enable_thinking, reasoning_effort)
        // to the effective effort; a pair it maps to nothing is its conflict
        // (thinking off with an effort, or on with "off"), refused as it
        // refuses it
        if ((*why = qwen4_switch_conflict(req))) return -1;
        jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
        jv *v  = kw ? jv_get(kw, "reasoning_effort") : NULL;
        if (!v || v->type == J_NULL) v = req ? jv_get((jv *)req, "reasoning_effort") : NULL;
        const char *e = v && v->type != J_NULL ? jv_str(v, NULL) : NULL;
        if (v && v->type != J_NULL && !e) e = "";
        int mode = req_thinking_mode(req);
        int eff = !e ? -2 : !strcmp(e, "xhigh") ? QWEN4_EFFORT_XHIGH : !strcmp(e, "high") ? QWEN4_EFFORT_HIGH
                : !strcmp(e, "low") ? QWEN4_EFFORT_LOW : !strcmp(e, "off") ? QWEN4_EFFORT_OFF : -1;
        if (eff == -1) {
            *why = "reasoning_effort must be one of xhigh, high, low, off for this model";
            return -1;
        }
        if (mode == THINK_DEFAULT) return eff == -2 ? QWEN4_EFFORT_HIGH : eff;
        if (mode == THINK_OFF) {
            if (eff == -2 || eff == QWEN4_EFFORT_OFF) return QWEN4_EFFORT_OFF;
            *why = "enable_thinking false conflicts with a reasoning_effort other than off for this model";
            return -1;
        }
        if (eff == QWEN4_EFFORT_OFF) {
            *why = "enable_thinking true conflicts with reasoning_effort off for this model";
            return -1;
        }
        return eff == -2 ? QWEN4_EFFORT_HIGH : eff;
    }
    if (tmpl == TMPL_QWEN38) {
        // the template's own contract: xhigh (default), medium or low
        int e = req_reasoning_effort(req);
        if (e < 0) *why = "reasoning_effort must be one of xhigh, medium, low "
                          "for this model's template";
        return e;
    }
    if (tmpl == TMPL_SPARK) {
        // high (default) or low; the template raises on anything else,
        // medium included
        int e = req_spark_effort(req);
        if (e < 0) *why = "reasoning_effort must be one of high, low for "
                          "this model's template";
        return e;
    }
    if (tmpl == TMPL_K2H) return req_k2h_effort(req, why);
    if (tmpl == TMPL_GRANITE42) {
        // `low_effort = reasoning_effort == "low"`: every other value is no
        // switch at all, and the template takes it without complaint
        jv *kw = req ? jv_get((jv *)req, "chat_template_kwargs") : NULL;
        jv *v  = kw ? jv_get(kw, "reasoning_effort") : NULL;
        if (!v || v->type == J_NULL) v = req ? jv_get((jv *)req, "reasoning_effort") : NULL;
        const char *e = v ? jv_str(v, NULL) : NULL;
        return e && !strcmp(e, "low") ? THINK_EFFORT_LOW : 0;
    }
    if (tmpl == TMPL_MUSE15) return req_muse15_effort(req, why);
    if (tmpl == TMPL_MUSE) {
        // the reference's `reasoning_strength` kwarg (low, medium, high;
        // absent renders "high"); `reasoning_effort` is accepted as the
        // cross-family spelling, its xhigh reading as high. A value the
        // reference would print verbatim into the system turn is refused
        // unless it is one of the three words.
        int st = req_reasoning_strength(req), e = req_reasoning_effort(req);
        if (st < 0 || e < 0) {
            *why = "reasoning_strength must be one of low, medium, high for "
                   "this model's template";
            return -1;
        }
        return st ? st : e;
    }
    return 0;
}

int req_reasoning_strength(struct jv *req) {
    if (!req) return THINK_EFFORT_XHIGH;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "reasoning_strength") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "reasoning_strength");
    if (!v || v->type == J_NULL) return THINK_EFFORT_XHIGH;
    const char *s = jv_str(v, NULL);
    if (!s) return -1;
    if (!strcmp(s, "high"))   return THINK_EFFORT_XHIGH;
    if (!strcmp(s, "medium")) return THINK_EFFORT_MEDIUM;
    if (!strcmp(s, "low"))    return THINK_EFFORT_LOW;
    return -1;
}

static bool g_bare_recipients = false;
static int  g_default_reasoning_effort = MISTRAL_V15_EFFORT_HIGH;

void template_set_bare_recipients(bool bare) { g_bare_recipients = bare; }
bool template_bare_recipients(void) { return g_bare_recipients; }

int template_parse_mistral_v15_effort(const char *s) {
    if (!s) return -1;
    if (!strcmp(s, "low"))  return MISTRAL_V15_EFFORT_LOW;
    if (!strcmp(s, "high")) return MISTRAL_V15_EFFORT_HIGH;
    if (!strcmp(s, "max"))  return MISTRAL_V15_EFFORT_MAX;
    return -1;
}

void template_set_default_reasoning_effort(int effort) {
    if (effort == MISTRAL_V15_EFFORT_LOW || effort == MISTRAL_V15_EFFORT_HIGH ||
        effort == MISTRAL_V15_EFFORT_MAX)
        g_default_reasoning_effort = effort;
}

int template_default_reasoning_effort(void) {
    return g_default_reasoning_effort;
}

int req_bare_recipients(struct jv *req) {
    if (!req) return 0;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "bare_recipients") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "bare_recipients");
    if (!v || v->type == J_NULL) return 0;
    if (v->type != J_BOOL) return -1;
    return v->b ? THINK_BARE_RECIPIENTS : THINK_NS_RECIPIENTS;
}

bool template_think_tags(int tmpl, const char **open, const char **close) {
    if (tmpl_chatml_think(tmpl) || tmpl == TMPL_QWEN38 || tmpl == TMPL_QWEN4 ||
        tmpl == TMPL_NEMOTRON || tmpl == TMPL_HERMES4 || tmpl == TMPL_MINICPM5 ||
        tmpl_lfm2(tmpl) ||
        tmpl == TMPL_MIMO ||
        tmpl_argkv(tmpl) ||
        tmpl_granite42_like(tmpl) || tmpl_ornith_like(tmpl)) {
        *open = "<think>";
        *close = "</think>";
        return true;
    }
    if (tmpl == TMPL_K2H) {
        *open = "<ifm|think>";
        *close = "</ifm|think>";
        return true;
    }
    if (tmpl == TMPL_INKLING2) {
        *open = "<|content_thinking|>";
        *close = "<|end_message|>";
        return true;
    }
    if (tmpl == TMPL_MISTRAL_V15) {
        *open = "[THINK]";
        *close = "[/THINK]";
        return true;
    }
    if (tmpl == TMPL_OLMO3) {   // its generation prompt opens the block (render_olmo3)
        *open = "<think>";
        *close = "</think>";
        return true;
    }
    return false;
}

// Apertus deliberates between two CONTROL tokens, which decode to no bytes.
// They are not a text pair (template_think_tags gives the family none, so a
// constrained turn has no prelude to probe for); a chat turn spells them for
// the reasoning split (the engine's spell_think). Both releases name the pair
// <|inner_prefix|> and <|inner_suffix|> (ids 69 and 70 in the 2509 and v1.5
// files, as their templates do); <think> and </think> are other ids there and
// are bound only by a file that has no inner pair. The split and the spelling
// go by name, and only a pair that is control tokens in the file is bound.
void template_bind_tokenizer(int tmpl, tokenizer *tok) {
    if (tok) tok->bos_in_template = tmpl == TMPL_OLMO2;
}

void template_bind_split_tags(int tmpl, tokenizer *tok, const char *think_open,
                              const char **open, const char **close) {
    if (think_open || *open || !tmpl_apertus(tmpl) || !tok) return;
    static const char *const pairs[][2] = {
        { "<|inner_prefix|>", "<|inner_suffix|>" }, { "<think>", "</think>" } };
    for (size_t i = 0; i < sizeof pairs / sizeof *pairs; i++) {
        int a = tok_find(tok, pairs[i][0]), b = tok_find(tok, pairs[i][1]);
        if (a >= 0 && b >= 0 && tok_is_control(tok, a) && tok_is_control(tok, b)) {
            *open = pairs[i][0];
            *close = pairs[i][1];
            return;
        }
    }
}

int req_thinking_mode(struct jv *req) {
    if (!req) return THINK_DEFAULT;
    jv *kw = jv_get((jv *)req, "chat_template_kwargs");
    jv *v  = kw ? jv_get(kw, "enable_thinking") : NULL;
    if (!v || v->type == J_NULL)
        v = jv_get((jv *)req, "enable_thinking");
    // absent means DEFAULT, not false: the reference default differs per
    // family, so a silent request must not be forced onto one of them
    if (!v || v->type == J_NULL) return THINK_DEFAULT;
    return jv_bool(v, false) ? THINK_ON : THINK_OFF;
}

static void muse_json_string(sbuf *b, const char *s) {
    sb_lit(b, "\"");
    sb_esc(b, s ? s : "", strlen(s ? s : ""));
    sb_lit(b, "\"");
}

static jv *muse_tool_fn(const jv *tool) {
    jv *fn = jv_get((jv *)tool, "function");
    return fn ? fn : (jv *)tool;
}

// The reference's system-prompt handling for the reasoning directive:
// "Reasoning effort" in the caller's text is rewritten to "Reasoning
// strength" in exactly the four casings its jinja lists, and the kwarg-driven
// line is skipped when the (lowercased) text already says "reasoning
// strength". Returns a fresh copy when a rewrite happened, else NULL.
static char *muse_normalise_reasoning(const char *s, bool *oom) {
    static const char *from[] = {"Reasoning effort", "Reasoning Effort",
                                 "reasoning effort", "REASONING EFFORT"};
    static const char *to[]   = {"Reasoning strength", "Reasoning Strength",
                                 "reasoning strength", "REASONING STRENGTH"};
    if (!s) return NULL;
    char *cur = NULL;
    for (int k = 0; k < 4; k++) {
        const char *src = cur ? cur : s;
        if (!strstr(src, from[k])) continue;
        size_t fl = strlen(from[k]), tl = strlen(to[k]);
        size_t n = 0;
        for (const char *q = src; (q = strstr(q, from[k])); q += fl) n++;
        char *nx = malloc(strlen(src) + n * (tl - fl) + 1);
        if (!nx) { free(cur); *oom = true; return NULL; }
        char *w = nx;
        const char *q = src;
        for (const char *h; (h = strstr(q, from[k])); q = h + fl) {
            memcpy(w, q, (size_t)(h - q)); w += h - q;
            memcpy(w, to[k], tl); w += tl;
        }
        strcpy(w, q);
        free(cur);
        cur = nx;
    }
    return cur;
}

static bool muse_has_reasoning_strength(const char *s) {
    static const char *needle = "reasoning strength";
    size_t nl = strlen(needle);
    for (const char *q = s; q && *q; q++) {
        size_t i = 0;
        while (i < nl && q[i] && tolower((unsigned char)q[i]) == needle[i]) i++;
        if (i == nl) return true;
    }
    return false;
}

static bool muse_namespace_seen(const jv *tools, int before,
                                const char *name, size_t nsn) {
    for (int i = 0; i < before; i++) {
        const char *prior = jv_str(jv_get(muse_tool_fn(tools->items[i]),
                                         "name"), "");
        const char *dot = strchr(prior, '.');
        size_t n = dot ? (size_t)(dot - prior) : strlen(prior);
        if (n == nsn && !memcmp(prior, name, n)) return true;
    }
    return false;
}

// The patched rendering (discussion #60) keeps one `"ns.*"` per namespace
// among the DOTTED names and writes each bare name once, verbatim; a bare
// `read` beside a dotted `read.file` yields both `"read"` and `"read.*"`.
static bool muse_recipient_seen(const jv *tools, int before,
                                const char *name, bool bare) {
    size_t nsn = bare ? strlen(name) : (size_t)(strchr(name, '.') - name);
    for (int i = 0; i < before; i++) {
        const char *prior = jv_str(jv_get(muse_tool_fn(tools->items[i]),
                                         "name"), "");
        const char *pdot = strchr(prior, '.');
        if (bare) {
            if (!pdot && !strcmp(prior, name)) return true;
        } else if (pdot && (size_t)(pdot - prior) == nsn &&
                   !memcmp(prior, name, nsn)) {
            return true;
        }
    }
    return false;
}

static void muse_render_recipients(const jv *tools, sbuf *b, bool bare_mode) {
    for (int i = 0; i < tools->n; i++) {
        jv *fn = muse_tool_fn(tools->items[i]);
        const char *name = jv_str(jv_get(fn, "name"), "");
        const char *dot = strchr(name, '.');
        if (bare_mode && !dot) {
            if (muse_recipient_seen(tools, i, name, true)) continue;
            pl_lit(b, ", \""); sb_put(b, name, strlen(name)); pl_lit(b, "\"");
            continue;
        }
        size_t nsn = dot ? (size_t)(dot - name) : strlen(name);
        if (bare_mode ? muse_recipient_seen(tools, i, name, false)
                      : muse_namespace_seen(tools, i, name, nsn)) continue;
        pl_lit(b, ", \""); sb_put(b, name, nsn);
        pl_lit(b, ".*\"");
    }
}

static void muse_render_tool_defs(const jv *tools, sbuf *b) {
    if (!tools || tools->type != J_ARR || tools->n == 0) return;
    pl_lit(b,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n// Tool metadata\n");
    for (int i = 0; i < tools->n; i++) {
        jv *fn = muse_tool_fn(tools->items[i]);
        const char *name = jv_str(jv_get(fn, "name"), "");
        const char *dot = strchr(name, '.');
        size_t nsn = dot ? (size_t)(dot - name) : strlen(name);
        if (muse_namespace_seen(tools, i, name, nsn)) continue;
        pl_lit(b, "{\"name\": \""); sb_esc(b, name, nsn);
        pl_lit(b, "\", \"description\": \"\"}\n");
    }
    pl_lit(b, "// Function schemas");
    for (int i = 0; i < tools->n; i++) {
        jv *fn = muse_tool_fn(tools->items[i]);
        pl_lit(b, "\n{\"name\": ");
        muse_json_string(b, jv_str(jv_get(fn, "name"), ""));
        pl_lit(b, ", \"description\": ");
        muse_json_string(b, jv_str(jv_get(fn, "description"), ""));
        pl_lit(b, ", \"parameters\": ");
        jv *params = jv_get(fn, "parameters");
        // spaced, not compact: muse.jinja:73 renders this through jinja's
        // `tojson`, whose default separators are `, ` and `: `. Same JSON,
        // different tokens, therefore a different prompt.
        if (params) jv_dump_tojson(params, b); else pl_lit(b, "{}");
        pl_lit(b, "}");
    }
    pl_lit(b,
        "\n\nHere's an example of how to call a function in the tool set:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
        "to=example_tool_name.example_function_name\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>");
}

// ---- TMPL_MUSE15: Muse-Glimmer-1.5's chat_template.jinja (meta-models/Muse-Glimmer-1.5-30B@4bc2b405), read as
// written. Caller text goes through the template's esc() family; the template's own text is marked raw.

// Python truthiness of a JSON value, as the template's `if x` / `x or y` read it.
static bool m15_truthy(const jv *v) {
    if (!v) return false;
    switch (v->type) {
    case J_NULL: return false;
    case J_BOOL: return v->b;
    case J_NUM:  return v->num != 0;
    case J_STR:  return v->str && v->str[0];
    case J_ARR:
    case J_OBJ:  return v->n > 0;
    }
    return false;
}

// esc() (level 0): "<|" to "< |" (every special token is "<|...|>"), "<image>" and "<video>" split. esc_header()
// (1) also turns \r and \n into spaces; esc_attr() (2) then entity-escapes & " ' < >. One pass is the template's
// chain of replaces: no replacement writes a sequence an earlier or later one matches.
static void m15_esc_n(sbuf *b, const char *s, size_t n, int level) {
    for (size_t i = 0; i < n; i++) {
        const char *rep = NULL;
        size_t skip = 1;
        if (s[i] == '<' && i + 1 < n && s[i + 1] == '|') { rep = "< |"; skip = 2; }
        else if (s[i] == '<' && n - i >= 7 && !memcmp(s + i, "<image>", 7)) { rep = "< image>"; skip = 7; }
        else if (s[i] == '<' && n - i >= 7 && !memcmp(s + i, "<video>", 7)) { rep = "< video>"; skip = 7; }
        else if (level >= 1 && (s[i] == '\r' || s[i] == '\n')) rep = " ";
        if (level >= 2) {
            // esc_attr reads esc_header's output: the "< " a replacement wrote is entity-escaped too
            const char *src = rep ? rep : s + i;
            size_t sn = rep ? strlen(rep) : 1;
            for (size_t k = 0; k < sn; k++) {
                switch (src[k]) {
                case '&':  sb_lit(b, "&amp;"); break;
                case '"':  sb_lit(b, "&quot;"); break;
                case '\'': sb_lit(b, "&#39;"); break;
                case '<':  sb_lit(b, "&lt;"); break;
                case '>':  sb_lit(b, "&gt;"); break;
                default:   sb_put(b, src + k, 1);
                }
            }
        } else if (rep) {
            sb_put(b, rep, strlen(rep));
        } else {
            sb_put(b, s + i, 1);
        }
        i += skip - 1;
    }
}

static void m15_esc(sbuf *b, const char *s, int level) {
    if (s) m15_esc_n(b, s, strlen(s), level);
}

// Caller text that may carry template-owned runs (a flattened history turn): the raw runs pass through, every
// caller run is escaped. esc() is idempotent, so text another builder escaped already is unchanged.
static void m15_esc_runs(sbuf *b, const char *s) {
    if (!s) return;
    while (*s) {
        if (*s == PROMPT_RAW_OPEN) {
            const char *e = strchr(s, PROMPT_RAW_CLOSE);
            size_t n = e ? (size_t)(e - s) + 1 : strlen(s);
            sb_put(b, s, n);
            s += n;
            continue;
        }
        const char *e = strchr(s, PROMPT_RAW_OPEN);
        size_t n = e ? (size_t)(e - s) : strlen(s);
        m15_esc_n(b, s, n, 0);
        s += n;
    }
}

// `value | tojson`, then esc() of it
static void m15_tojson_esc(sbuf *b, const jv *v) {
    sbuf j = {0};
    jv_dump_tojson(v, &j);
    if (j.failed) { b->failed = true; free(j.s); return; }
    m15_esc_n(b, j.s ? j.s : "", j.n, 0);
    free(j.s);
}

// render_content: a string escaped; a part list writes <|patch|> per image part, <|video|> per video part and each
// text part escaped. A text-only file has no media encoder, so a media part is refused rather than written as a
// placeholder nothing fills; so is any shape the template itself cannot iterate.
static void m15_content(sbuf *b, const jv *c, bool vision_ok, bool *bad) {
    if (!c || c->type == J_NULL) return;
    if (c->type == J_STR) { m15_esc(b, c->str, 0); return; }
    if (c->type != J_ARR) { *bad = true; return; }
    for (int i = 0; i < c->n; i++) {
        const jv *p = c->items[i];
        if (p->type != J_OBJ) { *bad = true; return; }
        const char *t = jv_str(jv_get((jv *)p, "type"), "");
        if (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text")) {
            const jv *tx = jv_get((jv *)p, "text");
            if (tx && tx->type != J_STR) { *bad = true; return; }
            m15_esc(b, tx ? tx->str : "", 0);
        } else if (vision_ok && (!strcmp(t, "image") || !strcmp(t, "input_image") || !strcmp(t, "image_url"))) {
            pl_lit(b, "<|patch|>");
        } else if (!strcmp(t, "image") || !strcmp(t, "input_image") || !strcmp(t, "image_url") ||
                   !strcmp(t, "video") || !strcmp(t, "input_video") || !strcmp(t, "video_url")) {
            *bad = true;
            return;
        }
        // any other part type renders nothing, as in the template
    }
}

// The arguments of a call as the template wants them, a mapping: the OpenAI wire carries a JSON string, which is
// parsed (the template's own advice). NULL: not an object. *owned is set when the caller must free it.
static const jv *m15_call_args(const jv *fn, jv **owned) {
    *owned = NULL;
    const jv *a = jv_get((jv *)fn, "arguments");
    if (a && a->type == J_STR) {
        *owned = json_parse(a->str, strlen(a->str));
        a = *owned;
    }
    return a && a->type == J_OBJ ? a : NULL;
}

// The typed APIs already validated the argument object. A failure to parse
// it during replay must never replace a call's arguments with an empty map.
bool muse15_render_call(sbuf *b, const char *name, const jv *args) {
    if (!name || !args || args->type != J_OBJ) return false;
    pl_lit(b, "<atem:function_calls>\n<atem:invoke name=\"");
    m15_esc(b, name, 2);
    pl_lit(b, "\">\n");
    for (int k = 0; k < args->n; k++) {
        const jv *v = args->items[k];
        pl_lit(b, "<atem:parameter name=\"");
        m15_esc(b, args->keys[k], 2);
        pl_lit(b, "\">");
        if (v->type == J_BOOL) pl_lit(b, v->b ? "true" : "false");
        else if (v->type == J_NULL) pl_lit(b, "null");
        else if (v->type == J_OBJ || v->type == J_ARR) m15_tojson_esc(b, v);
        else if (v->type == J_STR) m15_esc(b, v->str, 0);
        else m15_tojson_esc(b, v);   // a number: Python's str() and json.dumps agree
        pl_lit(b, "</atem:parameter>\n");
    }
    pl_lit(b, "</atem:invoke>\n</atem:function_calls>");
    return !b->failed;
}

static bool m15_atem(sbuf *b, const jv *tc) {
    const jv *fn = tc && tc->type == J_OBJ ? jv_get((jv *)tc, "function") : NULL;
    const char *name = fn ? jv_str(jv_get((jv *)fn, "name"), NULL) : NULL;
    jv *owned = NULL;
    const jv *args = fn ? m15_call_args(fn, &owned) : NULL;
    bool ok = muse15_render_call(b, name, args);
    jv_free(owned);
    return ok;
}

// `x is defined and x`: the member's own flag
static bool m15_flag(const jv *o, const char *key) {
    return o && o->type == J_OBJ && m15_truthy(jv_get((jv *)o, key));
}

// `x is sameas false`
static bool m15_is_false(const jv *o, const char *key) {
    const jv *v = o && o->type == J_OBJ ? jv_get((jv *)o, key) : NULL;
    return v && v->type == J_BOOL && !v->b;
}

// fn_line: one function as the training renderer prints it
static bool m15_fn_line(sbuf *b, const char *name, const jv *fn, bool deferred, bool name_only) {
    const jv *d = jv_get((jv *)fn, "description");
    const char *desc = m15_truthy(d) && d->type == J_STR ? d->str : NULL;
    if (m15_truthy(d) && d->type != J_STR) return false;
    jv dname = { .type = J_STR, .str = (char *)name };
    if (deferred) {
        sbuf ds = {0};
        if (!name_only) { sb_lit(&ds, desc ? desc : ""); sb_lit(&ds, " "); }
        sb_lit(&ds, "[deferred: use tool_search to load full schema]");
        if (ds.failed) { free(ds.s); return false; }
        jv dd = { .type = J_STR, .str = ds.s };
        pl_lit(b, "\n{\"name\": ");
        m15_tojson_esc(b, &dname);
        pl_lit(b, ", \"description\": ");
        m15_tojson_esc(b, &dd);
        pl_lit(b, ", \"defer_loading\": true}");
        free(ds.s);
        return true;
    }
    jv dd = { .type = J_STR, .str = (char *)(desc ? desc : "") };
    pl_lit(b, "\n{\"name\": ");
    m15_tojson_esc(b, &dname);
    pl_lit(b, ", \"description\": ");
    m15_tojson_esc(b, &dd);
    pl_lit(b, ", \"parameters\": ");
    const jv *p = jv_get((jv *)fn, "parameters");
    if (!m15_truthy(p) && !(p && p->type == J_OBJ)) p = NULL;   // falsy: the template's {}
    if (!p || (p->type == J_OBJ && p->n == 0)) {
        pl_lit(b, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (p->type == J_OBJ && !jv_get((jv *)p, "additionalProperties")) {
        sbuf j = {0};
        jv_dump_tojson(p, &j);
        if (j.failed || j.n < 2) { free(j.s); return false; }
        m15_esc_n(b, j.s, j.n - 1, 0);   // (p | tojson)[:-1]
        pl_lit(b, ", \"additionalProperties\": false}");
        free(j.s);
    } else {
        m15_tojson_esc(b, p);
    }
    pl_lit(b, "}");
    return true;
}

// render_tool_defs, function tools and namespace tools alike. `name_only`: deferred_render_mode is tool_name_only.
static bool m15_tool_defs(sbuf *b, const jv *tools, bool name_only) {
    pl_lit(b,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
        "parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n");
    sbuf meta = {0}, fns = {0};
    bool loose = false, ok = true;
    for (int i = 0; ok && i < tools->n; i++) {
        const jv *tool = tools->items[i];
        if (tool->type != J_OBJ) { ok = false; break; }
        const char *type = jv_str(jv_get((jv *)tool, "type"), "");
        if (!strcmp(type, "namespace")) {
            const char *ns = jv_str(jv_get((jv *)tool, "name"), NULL);
            if (!ns) { ok = false; break; }
            bool ns_deferred = m15_flag(tool, "defer_loading");
            const jv *dv = jv_get((jv *)tool, "description");
            if (m15_truthy(dv) && dv->type != J_STR) { ok = false; break; }
            const char *ns_desc = m15_truthy(dv) ? dv->str : "";
            const jv *members = jv_get((jv *)tool, "tools");
            if (m15_truthy(members) && members->type != J_ARR) { ok = false; break; }
            int nm = m15_truthy(members) ? members->n : 0;
            bool ft = false, ff = false;
            for (int k = 0; k < nm; k++) {
                const jv *m = members->items[k];
                const jv *mf = m->type == J_OBJ && jv_get((jv *)m, "function") ? jv_get((jv *)m, "function") : m;
                if (m15_is_false(mf, "defer_loading")) ff = true; else ft = true;
            }
            sbuf desc = {0};
            if (ns_deferred && name_only) {
                sb_lit(&desc, "[deferred: use tool_search to load descriptions and schemas]");
            } else if (ns_deferred) {
                if (*ns_desc) { sb_lit(&desc, ns_desc); sb_lit(&desc, " "); }
                sb_lit(&desc, "[deferred: use tool_search to discover functions]");
            } else {
                sb_lit(&desc, ns_desc);
            }
            jv nsv = { .type = J_STR, .str = (char *)ns };
            jv dsv = { .type = J_STR, .str = desc.s ? desc.s : (char *)"" };
            pl_lit(&meta, "\n{\"name\": ");
            m15_tojson_esc(&meta, &nsv);
            pl_lit(&meta, ", \"description\": ");
            m15_tojson_esc(&meta, &dsv);
            pl_lit(&meta, ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            if (desc.failed) ok = false;
            free(desc.s);
            for (int k = 0; ok && k < nm; k++) {
                const jv *m = members->items[k];
                const jv *mf = m->type == J_OBJ && jv_get((jv *)m, "function") ? jv_get((jv *)m, "function") : m;
                const char *mn = mf->type == J_OBJ ? jv_str(jv_get((jv *)mf, "name"), NULL) : NULL;
                if (!mn) { ok = false; break; }
                bool eager = ft && ff && m15_is_false(mf, "defer_loading");
                if (ns_deferred && !eager && !name_only) continue;
                sbuf full = {0};
                sb_lit(&full, ns); sb_lit(&full, "."); sb_lit(&full, mn);
                if (full.failed) { free(full.s); ok = false; break; }
                ok = m15_fn_line(&fns, full.s, mf, ns_deferred ? !eager : m15_flag(mf, "defer_loading"),
                                 name_only);
                free(full.s);
            }
        } else {
            const jv *fn = jv_get((jv *)tool, "function") ? jv_get((jv *)tool, "function") : tool;
            const char *name = fn->type == J_OBJ ? jv_str(jv_get((jv *)fn, "name"), NULL) : NULL;
            if (!name) { ok = false; break; }
            if (!loose) pl_lit(&meta, "\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
            ok = m15_fn_line(&fns, name, fn, m15_flag(fn, "defer_loading"), name_only);
        }
    }
    if (ok && !meta.failed && !fns.failed) {
        pl_lit(b, "// Tool metadata");
        sb_put(b, meta.s ? meta.s : "", meta.n);
        pl_lit(b, "\n// Function schemas");
        sb_put(b, fns.s ? fns.s : "", fns.n);
    }
    if (meta.failed || fns.failed) b->failed = true;
    free(meta.s); free(fns.s);
    if (!ok) return false;
    pl_lit(b,
        "\n\n"
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
        "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
        "rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
        "\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
        "across separate messages in the same assistant turn, one per message.");
    return true;
}

static int m15_cmp(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);   // UTF-8 byte order is code point order
}

// render_valid_recipients: "self", "commentary", then each namespace as "ns.*" and the first plain function as
// "[func_name] (e.g., NAME)", unique and sorted by code point, then "user"
static bool m15_recipients(sbuf *b, const jv *tools) {
    pl_lit(b, "Use the appropriate recipient for each message:\n\n"
              "- \"self\": private reasoning and tool planning.\n"
              "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
              "including messages sent to the user before or between tool calls.\n");
    int n = 0;
    char **names = NULL;
    bool have = tools && tools->type == J_ARR && tools->n > 0;
    if (have) {
        names = calloc((size_t)tools->n, sizeof *names);
        if (!names) return false;
        bool first = false;
        for (int i = 0; i < tools->n; i++) {
            const jv *tool = tools->items[i];
            if (tool->type != J_OBJ) continue;
            sbuf s = {0};
            if (!strcmp(jv_str(jv_get((jv *)tool, "type"), ""), "namespace")) {
                sb_lit(&s, jv_str(jv_get((jv *)tool, "name"), ""));
                sb_lit(&s, ".*");
            } else if (!first) {
                const jv *fn = jv_get((jv *)tool, "function") ? jv_get((jv *)tool, "function") : tool;
                first = true;
                sb_lit(&s, "[func_name] (e.g., ");
                sb_lit(&s, jv_str(jv_get((jv *)fn, "name"), ""));
                sb_lit(&s, ")");
            } else {
                continue;
            }
            if (s.failed || !s.s) { free(s.s); for (int k = 0; k < n; k++) free(names[k]); free(names); return false; }
            names[n++] = s.s;
        }
        qsort(names, (size_t)n, sizeof *names, m15_cmp);
        pl_lit(b, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    pl_lit(b, "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
              "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    pl_lit(b, "\n# Valid recipients: \"self\", \"commentary\"");
    for (int i = 0; i < n; i++) {
        if (i && !strcmp(names[i], names[i - 1])) continue;   // unique
        pl_lit(b, ", \"");
        m15_esc(b, names[i], 1);
        pl_lit(b, "\"");
    }
    pl_lit(b, ", \"user\".");
    for (int i = 0; i < n; i++) free(names[i]);
    free(names);
    return true;
}

// The four casings of "Reasoning effort" the template rewrites, applied to escaped caller text in place
static void m15_reasoning_words(sbuf *s) {
    static const char *from[] = {"Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT"};
    static const char *to[]   = {"Reasoning strength", "Reasoning Strength", "reasoning strength",
                                 "REASONING STRENGTH"};
    for (int k = 0; k < 4 && !s->failed && s->s; k++) {
        if (!strstr(s->s, from[k])) continue;
        sbuf o = {0};
        size_t fl = strlen(from[k]);
        const char *q = s->s;
        for (const char *h; (h = strstr(q, from[k])); q = h + fl) {
            sb_put(&o, q, (size_t)(h - q));
            sb_lit(&o, to[k]);
        }
        sb_lit(&o, q);
        if (o.failed) { free(o.s); s->failed = true; return; }
        free(s->s);
        *s = o;
    }
}

// OpenAI Harmony's native function declaration syntax. The reference
// renderer converts the OpenAI JSON Schema parameter object to a compact
// TypeScript type inside a `functions` namespace; reproducing that shape is
// part of the prompt contract, not presentation sugar.
static bool harmony_required(jv *schema, const char *name) {
    jv *req = jv_get(schema, "required");
    if (!req || req->type != J_ARR) return false;
    for (int i = 0; i < req->n; i++)
        if (req->items[i]->type == J_STR && !strcmp(req->items[i]->str, name))
            return true;
    return false;
}

// THE COMMENTING RULE, in one place so nobody has to rediscover it site by
// site: the TOOL-level description splits into one "// " comment per line
// (harmony_comment_lines, below); EVERY other description or title in the
// namespace takes a single "// " prefix and is not split
// (harmony_comment_once). Those other four sites are the object schema's own
// description, a property's title, a property's description, and the
// description a oneOf property lifts above its own name.
//
// The reference is what makes the rule, not taste: openai-harmony abd677f7
// splits only at encoding.rs:775-777 and uses a single format! at
// encoding.rs:486-488, 508-510, 518 and 565. A multi-line value at any of the
// four therefore drops its continuation into the type body as a bare,
// uncommented, unindented line. That is invalid TypeScript and it is
// deliberately reproduced: the goal is one prompt per tool schema across
// engines rather than a runner-specific spelling, so conformance is measured
// against openai-harmony, the protocol's reference implementation, and not
// against what would read better as TypeScript. Commenting the continuations
// would make runner the odd engine out.
static void harmony_comment_lines(sbuf *out, const char *indent,
                                  const char *text) {
    if (!text || !*text) return;
    const char *p = text;
    for (;;) {
        const char *nl = strchr(p, '\n');
        pl_fmt(out, "%s// ", indent);
        sb_put(out, p, nl ? (size_t)(nl - p) : strlen(p));
        pl_lit(out, "\n");
        if (!nl) break;
        p = nl + 1;
    }
}

// One "// " prefix for the whole text, newlines and all — the non-tool half of
// the commenting rule above. Only the marker line is indented, matching the
// reference's single format!.
static void harmony_comment_once(sbuf *out, const char *indent,
                                 const char *text) {
    if (!text || !*text) return;
    pl_fmt(out, "%s// %s\n", indent, text);
}

static void harmony_schema_ts(jv *schema, const char *indent, sbuf *out);

// indent widened by `extra` spaces; NULL on allocation failure, which the
// callers record in the buffer they write (the render then reports it).
static char *harmony_indent(const char *indent, size_t extra) {
    size_t il = strlen(indent);
    char *w = malloc(il + extra + 1);
    if (!w) return NULL;
    memcpy(w, indent, il);
    memset(w + il, ' ', extra);
    w[il + extra] = 0;
    return w;
}

static bool harmony_has_enum(jv *schema) {
    jv *e = jv_get(schema, "enum");
    return e && e->type == J_ARR && e->n > 0;
}

// `default: <value>`, without the comment marker. The reference prints a
// string default bare when the schema is an enum — the value is already one of
// the quoted alternatives — and JSON-encoded otherwise. Inside a top-level
// oneOf the reference skips that enum case, so `enum_bare` selects which of
// the two spellings this call site uses.
static void harmony_default_text(sbuf *out, jv *dflt, jv *owner, bool enum_bare) {
    pl_lit(out, "default: ");
    if (enum_bare && dflt->type == J_STR && harmony_has_enum(owner))
        pl_fmt(out, "%s", dflt->str);
    else
        jv_dump(dflt, out);
}

// A `nullable: true` schema gains " | null", but only when the rendered type
// does not already offer null: type ["string","null"] with nullable set is one
// union in the reference, not "string | null | null".
static void harmony_type_nullable(jv *schema, const char *indent, sbuf *out) {
    size_t mark = out->n;
    harmony_schema_ts(schema, indent, out);
    if (!jv_bool(jv_get(schema, "nullable"), false)) return;
    if (out->failed || !out->s) return;
    if (strstr(out->s + mark, "null")) return;
    pl_lit(out, " | null");
}

// The trailing `// <description> default: <value>` that follows a oneOf
// alternative. `desc` is passed in because the property-level form suppresses
// it in cases the alternative itself cannot see.
static void harmony_variant_comment(sbuf *out, jv *variant, const char *desc,
                                    bool enum_bare) {
    jv *dflt = jv_get(variant, "default");
    if (!desc && !dflt) return;
    pl_lit(out, " // ");
    if (desc) pl_fmt(out, "%s", desc);
    if (desc && dflt) pl_lit(out, " ");
    if (dflt) harmony_default_text(out, dflt, variant, enum_bare);
}

static void harmony_schema_ts(jv *schema, const char *indent, sbuf *out) {
    if (!schema || schema->type != J_OBJ) { pl_lit(out, "any"); return; }
    jv *one = jv_get(schema, "oneOf");
    if (one && one->type == J_ARR && one->n) {
        // Every alternative, the first one included, is introduced by
        // "\n<indent> | ", so the union opens with a leading pipe on its own
        // line. Verified against the reference renderer, which writes the same
        // prefix on the first iteration as on the rest.
        char *vi = harmony_indent(indent, 3);
        if (!vi) out->failed = true;
        for (int i = 0; i < one->n; i++) {
            jv *v = one->items[i];
            pl_fmt(out, "\n%s | ", indent);
            harmony_type_nullable(v, vi ? vi : indent, out);
            harmony_variant_comment(out, v,
                                    jv_str(jv_get(v, "description"), NULL),
                                    false);
        }
        free(vi);
        return;
    }
    jv *tv = jv_get(schema, "type");
    if (tv && tv->type == J_ARR) {
        bool any = false;
        for (int i = 0; i < tv->n; i++) {
            if (tv->items[i]->type != J_STR) continue;
            if (any) pl_lit(out, " | ");
            const char *t = tv->items[i]->str;
            sb_lit(out, !strcmp(t, "integer") ? "number" : t);
            any = true;
        }
        if (!any) pl_lit(out, "any");
        return;
    }
    const char *type = jv_str(tv, "any");
    if (!strcmp(type, "object")) {
        const char *desc = jv_str(jv_get(schema, "description"), NULL);
        if (desc) harmony_comment_once(out, indent, desc);
        pl_lit(out, "{\n");
        jv *props = jv_get(schema, "properties");
        if (props && props->type == J_OBJ) {
            size_t il = strlen(indent);
            char *child = malloc(il + 5);
            if (!child) { out->failed = true; return; }
            memcpy(child, indent, il);
            memcpy(child + il, "    ", 5);
            for (int i = 0; i < props->n; i++) {
                jv *p = props->items[i];
                jv *pone = jv_get(p, "oneOf");
                const char *opt =
                    harmony_required(schema, props->keys[i]) ? "" : "?";
                const char *title = jv_str(jv_get(p, "title"), NULL);
                if (title) {
                    harmony_comment_once(out, indent, title);
                    pl_fmt(out, "%s//\n", indent);
                }
                const char *pd = jv_str(jv_get(p, "description"), NULL);
                if (pd && !pone)
                    harmony_comment_once(out, indent, pd);
                jv *examples = jv_get(p, "examples");
                if (examples && examples->type == J_ARR && examples->n) {
                    pl_fmt(out, "%s// Examples:\n", indent);
                    for (int k = 0; k < examples->n; k++) {
                        // the reference lists string examples only, but still
                        // opens the block for a non-string-only list
                        if (examples->items[k]->type != J_STR) continue;
                        pl_fmt(out, "%s// - ", indent);
                        jv_dump(examples->items[k], out);
                        pl_lit(out, "\n");
                    }
                }
                jv *dflt = jv_get(p, "default");
                if (pone && pone->type == J_ARR) {
                    // A oneOf property is laid out vertically: comments first,
                    // then the bare `name:` line, one alternative per line, and
                    // a comma alone on the closing line.
                    const char *v0d =
                        pone->n ? jv_str(jv_get(pone->items[0], "description"),
                                         NULL)
                                : NULL;
                    bool desc_above = pd && !(v0d && !strcmp(pd, v0d));
                    if (desc_above) harmony_comment_once(out, indent, pd);
                    if (dflt) {
                        pl_fmt(out, "%s// ", indent);
                        harmony_default_text(out, dflt, p, true);
                        pl_lit(out, "\n");
                    }
                    pl_fmt(out, "%s%s%s:\n", indent, props->keys[i], opt);
                    char *vi = harmony_indent(indent, 3);
                    if (!vi) out->failed = true;
                    for (int k = 0; k < pone->n; k++) {
                        jv *v = pone->items[k];
                        pl_fmt(out, "%s | ", indent);
                        harmony_type_nullable(v, vi ? vi : indent, out);
                        // the first alternative says nothing the property
                        // description above it has not already said
                        const char *vd = jv_str(jv_get(v, "description"), NULL);
                        if ((k == 0 && desc_above) ||
                            (vd && pd && !strcmp(vd, pd)))
                            vd = NULL;
                        harmony_variant_comment(out, v, vd, true);
                        pl_lit(out, "\n");
                    }
                    free(vi);
                    pl_fmt(out, "%s,\n", indent);
                    continue;
                }
                pl_fmt(out, "%s%s%s: ", indent, props->keys[i], opt);
                harmony_type_nullable(p, child, out);
                pl_lit(out, ",");
                if (dflt && !pone) {
                    pl_lit(out, " // ");
                    harmony_default_text(out, dflt, p, true);
                }
                pl_lit(out, "\n");
            }
            free(child);
        }
        pl_fmt(out, "%s}", indent);
    } else if (!strcmp(type, "string")) {
        jv *vals = jv_get(schema, "enum");
        bool any = false;
        if (vals && vals->type == J_ARR) {
            // string alternatives only: the reference drops the rest, and an
            // enum with nothing left to offer falls back to plain string
            for (int i = 0; i < vals->n; i++) {
                if (vals->items[i]->type != J_STR) continue;
                if (any) pl_lit(out, " | ");
                jv_dump(vals->items[i], out);
                any = true;
            }
        }
        if (!any) pl_lit(out, "string");
    } else if (!strcmp(type, "integer") || !strcmp(type, "number")) {
        pl_lit(out, "number");
    } else if (!strcmp(type, "boolean")) {
        pl_lit(out, "boolean");
    } else if (!strcmp(type, "array")) {
        jv *items = jv_get(schema, "items");
        if (items) { harmony_schema_ts(items, indent, out); pl_lit(out, "[]"); }
        else pl_lit(out, "Array<any>");
    } else {
        // every remaining type name, "null" among them, is `any`: the
        // reference has no TypeScript spelling for a null-only parameter
        pl_lit(out, "any");
    }
}

static void harmony_render_tool_defs(const jv *tools, sbuf *out) {
    if (!tools || tools->type != J_ARR || tools->n == 0) return;
    pl_lit(out, "# Tools\n\n## functions\n\nnamespace functions {\n");
    for (int i = 0; i < tools->n; i++) {
        jv *fn = jv_get(tools->items[i], "function");
        const char *name = jv_str(jv_get(fn, "name"), "");
        const char *desc = jv_str(jv_get(fn, "description"), "");
        pl_lit(out, "\n");
        harmony_comment_lines(out, "", desc);
        pl_fmt(out, "type %s = ", name);
        jv *params = jv_get(fn, "parameters");
        if (params) {
            pl_lit(out, "(_: ");
            harmony_schema_ts(params, "", out);
            pl_lit(out, ") => any;\n");
        } else {
            pl_lit(out, "() => any;\n");
        }
    }
    pl_lit(out, "\n} // namespace functions");
}

// ---------------------------------------------------------------- gemma4
//
// The flattened assistant turn for this family is `<|tool_call>call:NAME{...}
// <tool_call|>` blocks followed by any visible text (server.c's message_text
// puts the calls first for TMPL_GEMMA4 precisely because the reference emits
// them before the content). These two read that shape back so the renderer can
// place the tool RESULTS between the calls and the text, which is where the
// reference puts them.
//
// Sniffing the marker rather than carrying a flag is the same call the ORNITH
// case above makes for `<tool_response>`: the syntax is this file's, so
// recognising it here is not a leak across a module boundary.
static const char *g4_calls_end(const char *s) {
    static const char OPEN[] = "<|tool_call>";
    static const char CLOSE[] = "<tool_call|>";
    while (is_mark(*s)) s++;   // the builder's mark around its own syntax
    if (strncmp(s, OPEN, sizeof(OPEN) - 1)) return NULL;
    const char *last = NULL, *p = s;
    for (;;) {
        const char *h = strstr(p, CLOSE);
        if (!h) break;
        last = h + sizeof(CLOSE) - 1;
        p = last;
    }
    return last;
}

// Where the calls begin in a gemma4-bolt assistant turn, whose flattened form is
// the visible text and then the calls (assistant_calls_render): the first
// `<|tool_call>` the builder wrote, which opens with its mark (text the caller
// typed carries none). NULL when the turn has no calls.
static const char *g4_calls_start(const char *s) {
    static const char OPEN[] = "<|tool_call>";
    for (const char *p = s; (p = strchr(p, PROMPT_RAW_OPEN)); p++)
        if (!strncmp(p + 1, OPEN, sizeof(OPEN) - 1)) return p;
    return NULL;
}

// `captured_content | trim | length > 0` on the reference's side.
static bool g4_has_text(const char *s) {
    for (; *s; s++)
        if (!strchr(" \t\n\r\f\v", *s) && !is_mark(*s)) return true;
    return false;
}

// ------------------------------------------- gemma4 tool DECLARATIONS
//
// A transliteration of three macros in the model's own chat template
// (tokenizer.chat_template on gemma-4-E2B; the same text ships as llama.cpp
// models/templates/google-gemma-4-31B-it.jinja): format_argument,
// format_parameters and format_function_declaration. Line references below
// are into that file as fetched into .build/template-oracles/gemma4.jinja.
//
// The declaration is not a stylistic variant of runner's generic JSON
// envelope -- it is the only tool syntax this family was trained on, and it
// lives INSIDE the caller's system turn rather than in a prepended one of its
// own. Until 2026-08-14 runner emitted the generic envelope here instead,
// which the conformance harness could not see at all because gemma4 was never
// declared a tool_family.
//
// Faithfulness notes, each deliberate:
//   * `| dictsort` is jinja's default, which is CASE-INSENSITIVE and stable.
//     jv_dictsort (json.c) implements it, and schema_tools.c compiles the
//     grammar from the SAME function -- a renderer and a validator that
//     disagreed about key order would reject the model's own trained output.
//   * format_parameters takes a `required` argument its body never reads
//     (jinja:7). Not passed here, for the same reason.
//   * format_function_declaration opens `parameters:{` and closes it only
//     inside `{%- if params['type'] -%}` (jinja:104-108), so a parameters
//     object with no `type` renders unbalanced. Reproduced, not repaired: the
//     bytes the model was trained on are the contract, and every OpenAI tool
//     schema carries `"type": "object"` anyway.
//   * numbers go through the same double formatting jv_dump uses, with the
//     same residual: `1.0` comes back as `1`.
static bool g4_truthy(const jv *v) {
    if (!v) return false;
    switch (v->type) {
    case J_NULL: return false;
    case J_BOOL: return v->b;
    case J_NUM:  return v->num != 0;
    case J_STR:  return v->str && v->str[0];
    default:     return v->n > 0;
    }
}

static void g4_upper(sbuf *o, const char *s) {
    for (; s && *s; s++) {
        char c = *s;
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        sb_put(o, &c, 1);
    }
}

static void g4_number(sbuf *o, double d) {
    char num[32];
    json_format_number(d, num);   // the reference's str()/tojson spelling
    pl_fmt(o, "%s", num);
}

// jinja:124-155. `escape_keys` wraps object KEYS in <|"|> as well as values;
// the call blocks pass False, the declaration's `enum:` passes the default.
static void g4_format_argument(const jv *v, bool escape_keys, sbuf *o) {
    if (!v || v->type == J_NULL) { pl_lit(o, "null"); return; }
    switch (v->type) {
    case J_STR:
        pl_lit(o, "<|\"|>"); sb_lit(o, v->str); pl_lit(o, "<|\"|>");
        break;
    case J_BOOL: sb_lit(o, v->b ? "true" : "false"); break;
    case J_NUM:  g4_number(o, v->num); break;
    case J_OBJ: {
        pl_lit(o, "{");
        int *order = malloc(sizeof(int) * (size_t)(v->n > 0 ? v->n : 1));
        if (!order) { o->failed = true; pl_lit(o, "}"); return; }
        jv_dictsort(v, order);
        for (int i = 0; i < v->n; i++) {
            if (i) pl_lit(o, ",");
            const char *k = v->keys[order[i]];
            if (escape_keys) { pl_lit(o, "<|\"|>"); sb_lit(o, k); pl_lit(o, "<|\"|>"); }
            else sb_lit(o, k);
            pl_lit(o, ":");
            g4_format_argument(v->items[order[i]], escape_keys, o);
        }
        pl_lit(o, "}");
        free(order);
        break;
    }
    case J_ARR:
        pl_lit(o, "[");
        for (int i = 0; i < v->n; i++) {
            if (i) pl_lit(o, ",");
            g4_format_argument(v->items[i], escape_keys, o);
        }
        pl_lit(o, "]");
        break;
    default: pl_lit(o, "null"); break;
    }
}

// `<|"|>a<|"|>,<|"|>b<|"|>` -- the required-list spelling, written out three
// times in the reference (jinja:41-45, 79-83, 99-103) and once here.
static void g4_required_list(const jv *req, sbuf *o) {
    if (!req || req->type != J_ARR) return;
    for (int i = 0; i < req->n; i++) {
        if (i) pl_lit(o, ",");
        pl_lit(o, "<|\"|>");
        sb_lit(o, jv_str(req->items[i], ""));
        pl_lit(o, "<|\"|>");
    }
}

static void g4_format_parameters(const jv *props, bool filter_keys, sbuf *o);

// The `type: ARRAY` sub-block, jinja:26-58.
static void g4_array_items(const jv *items, sbuf *o) {
    pl_lit(o, "items:{");
    int *order = malloc(sizeof(int) * (size_t)(items->n > 0 ? items->n : 1));
    if (!order) { o->failed = true; pl_lit(o, "}"); return; }
    jv_dictsort(items, order);
    bool first = true;
    for (int i = 0; i < items->n; i++) {
        const char *k = items->keys[order[i]];
        jv *val = items->items[order[i]];
        if (!val || val->type == J_NULL) continue;   // `is not none`
        if (!first) pl_lit(o, ",");
        first = false;
        if (!strcmp(k, "properties")) {
            pl_lit(o, "properties:{");
            if (val->type == J_OBJ) g4_format_parameters(val, false, o);
            pl_lit(o, "}");
        } else if (!strcmp(k, "required")) {
            pl_lit(o, "required:[");
            g4_required_list(val, o);
            pl_lit(o, "]");
        } else if (!strcmp(k, "type")) {
            pl_lit(o, "type:");
            if (val->type == J_STR) {
                pl_lit(o, "<|\"|>"); g4_upper(o, val->str); pl_lit(o, "<|\"|>");
            } else if (val->type == J_ARR) {
                pl_lit(o, "[");
                for (int j = 0; j < val->n; j++) {
                    if (j) pl_lit(o, ",");
                    pl_lit(o, "<|\"|>");
                    g4_upper(o, jv_str(val->items[j], ""));
                    pl_lit(o, "<|\"|>");
                }
                pl_lit(o, "]");
            } else {
                g4_format_argument(val, true, o);
            }
        } else {
            sb_lit(o, k); pl_lit(o, ":");
            g4_format_argument(val, true, o);
        }
    }
    pl_lit(o, "}");
    free(order);
}

// jinja:7-91. `standard_keys` is the filter used when an object property
// carries its sub-properties inline rather than under `properties`.
static void g4_format_parameters(const jv *props, bool filter_keys, sbuf *o) {
    static const char *STANDARD[] = { "description", "type", "properties",
                                      "required", "nullable" };
    if (!props || props->type != J_OBJ || props->n == 0) return;
    int *order = malloc(sizeof(int) * (size_t)props->n);
    if (!order) { o->failed = true; return; }
    jv_dictsort(props, order);
    bool found_first = false;
    for (int i = 0; i < props->n; i++) {
        const char *key = props->keys[order[i]];
        jv *val = props->items[order[i]];
        if (filter_keys) {
            bool standard = false;
            for (size_t k = 0; k < sizeof(STANDARD) / sizeof(*STANDARD); k++)
                if (!strcmp(key, STANDARD[k])) { standard = true; break; }
            if (standard) continue;
        }
        if (found_first) pl_lit(o, ",");
        found_first = true;
        sb_lit(o, key); pl_lit(o, ":{");
        bool add_comma = false;
        jv *desc = jv_get(val, "description");
        if (g4_truthy(desc)) {
            pl_lit(o, "description:<|\"|>");
            sb_lit(o, jv_str(desc, ""));
            pl_lit(o, "<|\"|>");
            add_comma = true;
        }
        jv *type = jv_get(val, "type");
        const char *ts = jv_str(type, "");
        sbuf up = {0};
        g4_upper(&up, ts);
        if (up.failed) o->failed = true;
        const char *utype = up.s ? up.s : "";
        if (!strcmp(utype, "STRING")) {
            jv *en = jv_get(val, "enum");
            if (g4_truthy(en)) {
                if (add_comma) pl_lit(o, ",");
                add_comma = true;
                pl_lit(o, "enum:");
                g4_format_argument(en, true, o);
            }
        } else if (!strcmp(utype, "ARRAY")) {
            jv *items = jv_get(val, "items");
            if (items && items->type == J_OBJ && items->n > 0) {
                if (add_comma) pl_lit(o, ",");
                add_comma = true;
                g4_array_items(items, o);
            }
        }
        if (g4_truthy(jv_get(val, "nullable"))) {
            if (add_comma) pl_lit(o, ",");
            add_comma = true;
            pl_lit(o, "nullable:true");
        }
        if (!strcmp(utype, "OBJECT")) {
            jv *sub = jv_get(val, "properties");
            if (sub && sub->type == J_OBJ) {
                if (add_comma) pl_lit(o, ",");
                add_comma = true;
                pl_lit(o, "properties:{");
                g4_format_parameters(sub, false, o);
                pl_lit(o, "}");
            } else if (val && val->type == J_OBJ) {
                if (add_comma) pl_lit(o, ",");
                add_comma = true;
                pl_lit(o, "properties:{");
                g4_format_parameters(val, true, o);
                pl_lit(o, "}");
            }
            if (g4_truthy(jv_get(val, "required"))) {
                if (add_comma) pl_lit(o, ",");
                add_comma = true;
                pl_lit(o, "required:[");
                g4_required_list(jv_get(val, "required"), o);
                pl_lit(o, "]");
            }
        }
        if (add_comma) pl_lit(o, ",");
        pl_lit(o, "type:<|\"|>");
        sb_lit(o, utype);
        pl_lit(o, "<|\"|>}");
        free(up.s);
    }
    free(order);
}

// jinja:92-123, one tool.
static void g4_format_declaration(const jv *tool, sbuf *o) {
    jv *fn = jv_get((jv *)tool, "function");
    if (!fn) fn = (jv *)tool;
    pl_lit(o, "declaration:");
    sb_lit(o, jv_str(jv_get(fn, "name"), ""));
    pl_lit(o, "{description:<|\"|>");
    sb_lit(o, jv_str(jv_get(fn, "description"), ""));
    pl_lit(o, "<|\"|>");
    jv *params = jv_get(fn, "parameters");
    if (g4_truthy(params)) {
        pl_lit(o, ",parameters:{");
        jv *props = jv_get(params, "properties");
        if (g4_truthy(props)) {
            pl_lit(o, "properties:{");
            g4_format_parameters(props, false, o);
            pl_lit(o, "},");
        }
        jv *req = jv_get(params, "required");
        if (g4_truthy(req)) {
            pl_lit(o, "required:[");
            g4_required_list(req, o);
            pl_lit(o, "],");
        }
        jv *pt = jv_get(params, "type");
        if (g4_truthy(pt)) {
            pl_lit(o, "type:<|\"|>");
            g4_upper(o, jv_str(pt, ""));
            pl_lit(o, "<|\"|>}");
        }
        // no `type`: `parameters:{` stays open. See the header comment.
    }
    jv *resp = jv_get(fn, "response");
    if (resp) {
        pl_lit(o, ",response:{");
        jv *rd = jv_get(resp, "description");
        if (g4_truthy(rd)) {
            pl_lit(o, "description:<|\"|>");
            sb_lit(o, jv_str(rd, ""));
            pl_lit(o, "<|\"|>,");
        }
        sbuf rup = {0};
        g4_upper(&rup, jv_str(jv_get(resp, "type"), ""));
        if (rup.failed) o->failed = true;
        if (rup.s && !strcmp(rup.s, "OBJECT"))
            pl_lit(o, "type:<|\"|>OBJECT<|\"|>}");
        free(rup.s);
    }
    pl_lit(o, "}");
}

// jinja:206-212: every declaration goes in the FIRST system turn, each in its
// own `<|tool>...<tool|>`, after any system text and before `<turn|>`.
static void g4_render_tool_defs(const jv *tools, sbuf *o) {
    if (!tools || tools->type != J_ARR || tools->n == 0) return;
    for (int i = 0; i < tools->n; i++) {
        pl_lit(o, "<|tool>");
        g4_format_declaration(tools->items[i], o);
        pl_lit(o, "<tool|>");
    }
}

// Apertus reference: swiss-ai/Apertus-8B-Instruct-2509 at
// b946d40447b2b597999b9c86d44bee0b452c919f, chat_template.jinja as fetched
// 2026-08-21 (sha256[:16] 56f72c27fa2e5653). Its developer turn declares
// OpenAI function tools as compact TypeScript. The declaration bytes are part
// of the trained template:
// JSON or another family's call instructions are not interchangeable here.
static bool apertus_required(const jv *schema, const char *name) {
    jv *req = jv_get((jv *)schema, "required");
    if (!req || req->type != J_ARR) return false;
    for (int i = 0; i < req->n; i++)
        if (req->items[i]->type == J_STR &&
            !strcmp(req->items[i]->str, name)) return true;
    return false;
}

static void apertus_ts_type(const jv *schema, sbuf *o) {
    if (!schema || schema->type != J_OBJ) { pl_lit(o, "any"); return; }
    jv *tv = jv_get((jv *)schema, "type");
    const char *type = jv_str(tv, NULL);
    if (type && !strcmp(type, "array")) {
        jv *items = jv_get((jv *)schema, "items");
        if (g4_truthy(items)) {
            const char *it = jv_str(jv_get(items, "type"), NULL);
            if (it && !strcmp(it, "string")) pl_lit(o, "string[]");
            else if (it && (!strcmp(it, "number") || !strcmp(it, "integer")))
                pl_lit(o, "number[]");
            else if (it && !strcmp(it, "boolean")) pl_lit(o, "boolean[]");
            else {
                sbuf inner = {0};
                apertus_ts_type(items, &inner);
                if (inner.failed) o->failed = true;
                if (!inner.s || !strcmp(inner.s, "object | object") ||
                    inner.n > 50)
                    pl_lit(o, "any[]");
                else {
                    sb_put(o, inner.s, inner.n);
                    pl_lit(o, "[]");
                }
                free(inner.s);
            }
        } else {
            pl_lit(o, "any[]");
        }
        if (g4_truthy(jv_get((jv *)schema, "nullable")))
            pl_lit(o, " | null");
        return;
    }
    if (tv && tv->type == J_ARR && tv->n > 0) {
        for (int i = 0; i < tv->n; i++) {
            if (i) pl_lit(o, " | ");
            sb_lit(o, jv_str(tv->items[i], ""));
        }
        return;
    }
    jv *one = jv_get((jv *)schema, "oneOf");
    if (g4_truthy(one) && one->type == J_ARR) {
        bool object_variant = false;
        for (int i = 0; i < one->n; i++)
            if (!strcmp(jv_str(jv_get(one->items[i], "type"), ""), "object"))
                object_variant = true;
        if (object_variant && one->n > 1) { pl_lit(o, "any"); return; }
        for (int i = 0; i < one->n; i++) {
            if (i) pl_lit(o, " | ");
            apertus_ts_type(one->items[i], o);
            const char *desc = jv_str(jv_get(one->items[i], "description"), NULL);
            if (desc) pl_fmt(o, "// %s", desc);
            jv *dflt = jv_get(one->items[i], "default");
            if (dflt) {
                pl_lit(o, "// default: ");
                jv_dump_tojson(dflt, o);
            }
        }
        return;
    }
    if (type && !strcmp(type, "string")) {
        jv *en = jv_get((jv *)schema, "enum");
        if (g4_truthy(en) && en->type == J_ARR) {
            for (int i = 0; i < en->n; i++) {
                sb_lit(o, i ? "\" | \"" : "\"");
                sb_lit(o, jv_str(en->items[i], ""));
            }
            pl_lit(o, "\"");
        } else {
            pl_lit(o, "string");
            if (g4_truthy(jv_get((jv *)schema, "nullable")))
                pl_lit(o, " | null");
        }
        return;
    }
    if (type && (!strcmp(type, "number") || !strcmp(type, "integer"))) {
        pl_lit(o, "number");
        return;
    }
    if (type && !strcmp(type, "boolean")) { pl_lit(o, "boolean"); return; }
    if (type && !strcmp(type, "object")) {
        jv *props = jv_get((jv *)schema, "properties");
        if (!g4_truthy(props) || props->type != J_OBJ) {
            pl_lit(o, "object");
            return;
        }
        pl_lit(o, "{\n");
        for (int i = 0; i < props->n; i++) {
            sb_lit(o, props->keys[i]);
            if (!apertus_required(schema, props->keys[i])) pl_lit(o, "?");
            pl_lit(o, ": ");
            apertus_ts_type(props->items[i], o);
            if (i + 1 < props->n) pl_lit(o, ", ");
        }
        pl_lit(o, "}");
        return;
    }
    pl_lit(o, "any");
}

static void apertus_render_tools(const jv *tools, sbuf *o) {
    if (!tools || tools->type != J_ARR) return;
    for (int i = 0; i < tools->n; i++) {
        jv *fn = jv_get(tools->items[i], "function");
        if (!fn) fn = tools->items[i];
        pl_fmt(o, "// %s\ntype %s = ",
               jv_str(jv_get(fn, "description"), ""),
               jv_str(jv_get(fn, "name"), ""));
        jv *params = jv_get(fn, "parameters");
        jv *props = jv_get(params, "properties");
        if (!g4_truthy(params) || !g4_truthy(props) || props->type != J_OBJ) {
            pl_lit(o, "() => any;");
        } else {
            pl_lit(o, "(_: {\n");
            for (int k = 0; k < props->n; k++) {
                jv *spec = props->items[k];
                const char *desc = jv_str(jv_get(spec, "description"), NULL);
                if (desc) pl_fmt(o, "// %s\n", desc);
                sb_lit(o, props->keys[k]);
                if (!apertus_required(params, props->keys[k])) pl_lit(o, "?");
                pl_lit(o, ": ");
                apertus_ts_type(spec, o);
                jv *dflt = jv_get(spec, "default");
                if (dflt) {
                    if (g4_truthy(jv_get(spec, "enum"))) {
                        pl_lit(o, ", // default: ");
                        sb_lit(o, jv_str(dflt, ""));
                    } else if (g4_truthy(jv_get(spec, "oneOf"))) {
                        pl_lit(o, "// default: ");
                        sb_lit(o, jv_str(dflt, ""));
                    } else {
                        pl_lit(o, ", // default: ");
                        jv_dump_tojson(dflt, o);
                    }
                }
                sb_lit(o, k + 1 < props->n ? ",\n" : "\n");
            }
            pl_lit(o, "}) => any;");
        }
        if (i + 1 < tools->n) pl_lit(o, "\n");
    }
}

// Defined below with the tool parsers; llama-2's `.strip()` needs them here.
static const char *trim_left(const char *p, const char *end);
static const char *trim_right(const char *p, const char *end);

// Nemotron Nano: the reference removes its two control strings from system
// and user text and strips what is left (`.replace('/think', '')
// .replace('/no_think', '').strip()`). Returns a malloc'd copy, NULL on OOM.
// `ctl` false keeps the control strings and only strips, which is what the
// reference does to assistant text.
static char *nemotron_clean(const char *s, bool ctl) {
    size_t n = strlen(s);
    char *o = malloc(n + 1);
    if (!o) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n;) {
        if (ctl && !strncmp(s + i, "/think", 6)) { i += 6; continue; }
        if (ctl && !strncmp(s + i, "/no_think", 9)) { i += 9; continue; }
        o[k++] = s[i++];
    }
    while (k && (strchr(" \t\n\r\f\v", o[k - 1]) || is_mark(o[k - 1]))) k--;
    size_t b = 0;
    while (b < k && (strchr(" \t\n\r\f\v", o[b]) || is_mark(o[b]))) b++;
    memmove(o, o + b, k - b);
    o[k - b] = 0;
    return o;
}

// NVIDIA Nemotron Nano (TMPL_NEMOTRON).
static size_t render_nemotron_nano(int tmpl, const chat_msg *msgs, int n_msgs,
                                   bool add_assistant, int thinking, const jv *tools,
                                   char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // The last `/think` or `/no_think` in a system or user turn decides
    // (`/think` wins inside one turn); thinking is on when neither
    // appears. An explicit request setting outranks the text.
    bool think = true;
    for (int i = 0; i < n_msgs; i++) {
        if (strcmp(msgs[i].role, "user") && strcmp(msgs[i].role, "system"))
            continue;
        if (strstr(msgs[i].content, "/think")) think = true;
        else if (strstr(msgs[i].content, "/no_think")) think = false;
    }
    int mode = thinking & THINK_MODE_MASK;
    if (mode == THINK_ON) think = true;
    if (mode == THINK_OFF) think = false;
    // Every conversation opens with the system header. The reference
    // reads one leading system turn; the generic tool envelope adds a
    // second in front of the caller's, so every leading one is joined.
    off = emit_raw(out, cap, off, "<SPECIAL_10>System\n", NULL, NULL);
    int first = 0;
    bool wrote = false;
    while (first < n_msgs && !strcmp(msgs[first].role, "system")) {
        char *c = nemotron_clean(msgs[first].content, true);
        if (!c) return SIZE_MAX;
        if (c[0]) {
            off = emit(out, cap, off, wrote ? "\n\n%s" : "%s", c, NULL);
            wrote = true;
        }
        free(c);
        first++;
    }
    // native declarations follow the caller's system text, after a blank
    // line when there was any (the reference's non_tool_system_content)
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, wrote ? "\n\n%s" : "%s", decl.s, NULL);
        free(decl.s);
    }
    off = emit(out, cap, off, "\n", NULL, NULL);
    // A trailing assistant turn is held back and written after the
    // generation prompt's thought tag: the reference's prefill.
    int last = n_msgs;
    char *held = NULL;
    if (last > first && !strcmp(msgs[last - 1].role, "assistant")) {
        held = nemotron_clean(msgs[last - 1].content, false);
        if (!held) return SIZE_MAX;
        last--;
    }
    for (int i = first; i < last; i++) {
        const char *role = msgs[i].role;
        if (!strcmp(role, "user")) {
            char *c = nemotron_clean(msgs[i].content, true);
            if (!c) { free(held); return SIZE_MAX; }
            off = emit_raw(out, cap, off, "<SPECIAL_11>User\n", NULL, NULL);
            off = emit(out, cap, off, "%s\n", c, NULL);
            free(c);
        } else if (!strcmp(role, "tool")) {
            bool prev = i > first && !strcmp(msgs[i - 1].role, "tool");
            bool next = i + 1 < last && !strcmp(msgs[i + 1].role, "tool");
            if (!prev)
                off = emit_raw(out, cap, off,
                               "<SPECIAL_11>User\n<TOOL_RESPONSE>[", NULL, NULL);
            off = emit(out, cap, off, next ? "%s, " : "%s",
                       msgs[i].content, NULL);
            if (!next)
                off = emit_raw(out, cap, off, "]</TOOL_RESPONSE>\n", NULL, NULL);
        } else if (!strcmp(role, "assistant")) {
            const char *body = msgs[i].content;
            const char *close = strstr(body, "</think>");
            if (close) body = close + 8;
            char *c = nemotron_clean(body, false);
            if (!c) { free(held); return SIZE_MAX; }
            off = emit_raw(out, cap, off, "<SPECIAL_11>Assistant\n", NULL, NULL);
            off = emit(out, cap, off, "%s", c, NULL);
            off = emit_raw(out, cap, off, "\n<SPECIAL_12>\n", NULL, NULL);
            free(c);
        }
        // a system turn after the first, like any other role, has no
        // branch in the reference and renders as nothing
    }
    if (add_assistant || (held && held[0])) {
        off = emit_raw(out, cap, off, "<SPECIAL_11>Assistant\n", NULL, NULL);
        off = emit_raw(out, cap, off, think ? "<think>\n" : "<think></think>",
                       NULL, NULL);
        st->reasoning_open = think && add_assistant && !(held && held[0]);
        st->opener = st->reasoning_open ? "<think>\n" : NULL;
        if (held && held[0]) off = emit(out, cap, off, "%s", held, NULL);
        if (!add_assistant)
            off = emit_raw(out, cap, off, "\n<SPECIAL_12>\n", NULL, NULL);
    }
    free(held);
    return off;
}

// TMPL_ORNITH, TMPL_QWEN35, TMPL_QWEN35_NOTHINK, TMPL_QWEN36 and MiniCPM-V's
// two (whose assistant turns' blocks message_text writes).
static size_t render_qwen35(int tmpl, const chat_msg *msgs, int n_msgs,
                            bool add_assistant, int thinking, const jv *tools,
                            char *out, size_t cap, render_state *st) {
    size_t off = 0;
    for (int i = 0; i < n_msgs; i++) {
        bool tool_response =
            !strcmp(msgs[i].role, "user") &&
            content_starts(msgs[i].content, "<tool_response>");
        bool prev_tool_response = i > 0 &&
            !strcmp(msgs[i - 1].role, "user") &&
            content_starts(msgs[i - 1].content, "<tool_response>");
        bool next_tool_response = i + 1 < n_msgs &&
            !strcmp(msgs[i + 1].role, "user") &&
            content_starts(msgs[i + 1].content, "<tool_response>");
        if (tool_response) {
            if (!prev_tool_response)
                off = emit(out, cap, off, "<|im_start|>user\n", NULL, NULL);
            else
                off = emit(out, cap, off, "\n", NULL, NULL);
            off = emit(out, cap, off, "%s", msgs[i].content, NULL);
            if (!next_tool_response)
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
        } else {
            off = emit(out, cap, off, "<|im_start|>%s\n%s<|im_end|>\n",
                       msgs[i].role, msgs[i].content);
        }
    }
    if (add_assistant) {
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
        // ornith's reference branches on enable_thinking exactly the way
        // Qwen3's does below: `false` means an ALREADY-CLOSED thought
        // block, everything else (including undefined) means an OPEN one.
        // Emitting the open block for THINK_OFF handed a caller who asked
        // for no reasoning the one construct that starts it.
        // Qwen 3.5-0.8B inverts the default: only an explicit `true`
        // opens the block (chat_template.jinja:149).
        // MiniCPM-V 4.7 keeps the 0.8B's default; its GGUF root files close
        // the block whatever enable_thinking says (their template's comment
        // stands where the test was).
        int mode = thinking & THINK_MODE_MASK;
        bool closed = tmpl == TMPL_MINICPMV_FIXED ? true
                    : tmpl == TMPL_QWEN35_NOTHINK || tmpl == TMPL_MINICPMV
                        ? mode != THINK_ON : mode == THINK_OFF;
        off = emit(out, cap, off,
                   closed ? "<think>\n\n</think>\n\n" : "<think>\n",
                   NULL, NULL);
        st->reasoning_open = !closed;
        st->opener = closed ? NULL : "<think>\n";
    }
    return off;
}

// TMPL_MIMO (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B chat_template.jinja).
// Turns are joined with nothing: `<|im_end|>` is never followed by a newline.
// Declared tools are a system turn of their own, ahead of the caller's
// system message; a `tool` result keeps its role; every assistant turn opens
// with `<think>R</think>`, which the serving layer writes when the turn
// carries reasoning (server.c) and this writes empty when it does not.
static size_t render_mimo(int tmpl, const chat_msg *msgs, int n_msgs,
                          bool add_assistant, int thinking, const jv *tools,
                          char *out, size_t cap, render_state *st) {
    size_t off = 0;
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "<|im_start|>system\n%s<|im_end|>",
                   decl.s ? decl.s : "", NULL);
        free(decl.s);
    }
    for (int i = 0; i < n_msgs; i++) {
        if (!strcmp(msgs[i].role, "assistant")) {
            off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
            if (!content_starts(msgs[i].content, "<think>"))
                off = emit(out, cap, off, "<think></think>", NULL, NULL);
            off = emit(out, cap, off, "%s<|im_end|>", msgs[i].content, NULL);
        } else {
            off = emit(out, cap, off, "<|im_start|>%s\n%s<|im_end|>",
                       msgs[i].role, msgs[i].content);
        }
    }
    if (add_assistant) {
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
        // `enable_thinking is false` only: an absent value and true both
        // leave the header bare and the model opens its own block
        if ((thinking & THINK_MODE_MASK) == THINK_OFF)
            off = emit(out, cap, off, "<think></think>", NULL, NULL);
    }
    return off;
}

// TMPL_SPARK (XHToken/Spark-X2.6-4B chat_template.jinja, identical in X2.5).
#define SPARK_SOS "<｜start▁of▁sentence｜>"
#define SPARK_EOS "<｜end▁of▁sentence｜>"
static size_t render_spark(int tmpl, const chat_msg *msgs, int n_msgs,
                           bool add_assistant, int thinking, const jv *tools,
                           char *out, size_t cap, render_state *st) {
    size_t off = 0;
    int mode = thinking & THINK_MODE_MASK;
    bool think = mode != THINK_OFF;   // `enable_thinking | default(true)`
    const char *instr = !think || tmpl != TMPL_SPARK ? "" :
        (thinking & THINK_EFFORT_MASK) == THINK_EFFORT_LOW
        ? "\n`thinking_effort` guides on how much to think in your thinking "
          "channel (not including the response channel), supported values "
          "include `low` and `high`.\nNow the system is invoked with "
          "`thinking_effort=low`."
        : "\n`thinking_effort` guides on how much to think in your thinking "
          "channel (not including the response channel), supported values "
          "include `low` and `high`.\nNow the system is invoked with "
          "`thinking_effort=high`.";
    // the system block is written whatever the conversation holds
    off = emit(out, cap, off, SPARK_SOS "<|System|>\nyou are a helpful assistant.%s",
               instr, NULL);
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "%s", decl.s ? decl.s : "", NULL);
        free(decl.s);
    }
    int first = n_msgs > 0 && !strcmp(msgs[0].role, "system") ? 1 : 0;
    if (first && msgs[0].content[0])
        off = emit(out, cap, off, "\n\n%s", msgs[0].content, NULL);
    off = emit(out, cap, off, SPARK_EOS, NULL, NULL);
    for (int i = first; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        if (!strcmp(role, "system")) {
            off = emit(out, cap, off, SPARK_SOS "<|System|>\n%s" SPARK_EOS,
                       msgs[i].content, NULL);
        } else if (!strcmp(role, "user")) {
            off = emit(out, cap, off, SPARK_SOS "<|User|>%s" SPARK_EOS,
                       msgs[i].content, NULL);
        } else if (!strcmp(role, "assistant")) {
            off = emit(out, cap, off, SPARK_SOS "<|Bot|>", NULL, NULL);
            // `<think>R</think>` arrives in the content from the serving
            // layer when the turn carries reasoning; a bare `</think>` else
            if (!content_starts(msgs[i].content, "<think>"))
                off = emit(out, cap, off, "</think>", NULL, NULL);
            off = emit(out, cap, off, "%s" SPARK_EOS, msgs[i].content, NULL);
        } else if (!strcmp(role, "tool")) {
            bool prev_tool = i > first && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs && !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool) off = emit(out, cap, off, SPARK_SOS "<|Tool|>", NULL, NULL);
            off = emit(out, cap, off, "<tool_response>%s</tool_response>",
                       msgs[i].content, NULL);
            if (!next_tool) off = emit(out, cap, off, SPARK_EOS, NULL, NULL);
        }
    }
    if (add_assistant) {
        off = emit(out, cap, off, SPARK_SOS "<|Bot|>", NULL, NULL);
        off = emit(out, cap, off, think ? "<think>" : "</think>", NULL, NULL);
        st->reasoning_open = think;
        st->opener = think ? "<think>" : NULL;
    }
    return off;
}

// TMPL_QWEN3_CODER.
static size_t render_qwen3_coder(int tmpl, const chat_msg *msgs, int n_msgs,
                                 bool add_assistant, int thinking, const jv *tools,
                                 char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // Qwen/Qwen3-Coder-30B-A3B-Instruct tokenizer_config.json.
    bool have_tools = tools && tools->type == J_ARR && tools->n;
    int first = n_msgs && !strcmp(msgs[0].role, "system") ? 1 : 0;
    if (first || have_tools) {
        off = emit(out, cap, off, "<|im_start|>system\n%s",
                   first ? msgs[0].content : "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.", NULL);
        if (have_tools) {
            sbuf decl = {0};
            tools_render_for(tmpl, tools, &decl);
            if (decl.failed) { free(decl.s); return SIZE_MAX; }
            off = emit(out, cap, off, "\n\n%s", decl.s, NULL);
            free(decl.s);
        }
        off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    }
    for (int i = first; i < n_msgs; i++) {
        if (!strcmp(msgs[i].role, "tool")) {
            if (i > first && strcmp(msgs[i-1].role, "tool"))
                off = emit(out, cap, off, "<|im_start|>user\n", NULL, NULL);
            off = emit(out, cap, off, "<tool_response>\n%s\n</tool_response>\n", msgs[i].content, NULL);
            if (i+1 == n_msgs || strcmp(msgs[i+1].role, "tool"))
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
        } else {
            off = emit(out, cap, off, "<|im_start|>%s\n%s<|im_end|>\n", msgs[i].role, msgs[i].content);
        }
    }
    if (add_assistant)
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
    return off;
}

// ---- TMPL_QWEN4 (R22.11): the publisher's encoder, encoding_qwen4.py ------
// Each of the encoder's segments is one emit: a protocol delimiter (its _sp,
// control tokens recognized) is a template-owned run, a datum (its _dt: every
// content, reasoning, tool schema and tool-call body) a caller run, and an
// empty owned run opens every datum so two data segments never join. Under the
// "qwen4" tokenizer every run is tokenized on its own (tokenizer.c,
// literal_controls), as the encoder tokenizes each segment, so the ids are the
// encoder's and a control spelling inside data stays text.

// Python's str.isspace() for the code point at s (n bytes); its length in *len.
static bool q4_space_at(const char *s, size_t n, size_t *len) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *len = 1; return c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f); }
    uint32_t cp; size_t k;
    if ((c & 0xe0) == 0xc0) { cp = c & 0x1f; k = 2; }
    else if ((c & 0xf0) == 0xe0) { cp = c & 0x0f; k = 3; }
    else { *len = 1; return false; }
    if (k > n) { *len = 1; return false; }
    for (size_t i = 1; i < k; i++) cp = (cp << 6) | ((unsigned char)s[i] & 0x3f);
    *len = k;
    return cp == 0x85 || cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

// The span of s that Python's s.strip() keeps (lead / trail select the ends).
static void q4_strip(const char *s, bool lead, bool trail, const char **b, size_t *n) {
    size_t len = strlen(s), i = 0, k;
    if (lead) while (i < len && q4_space_at(s + i, len - i, &k)) i += k;
    size_t e = len;
    if (trail) {
        // walk the code points from i, remembering where the last non-space ended
        size_t j = i, keep = i;
        while (j < len) {
            bool sp = q4_space_at(s + j, len - j, &k);
            j += k;
            if (!sp) keep = j;
        }
        e = keep;
    }
    *b = s + i;
    *n = e - i;
}

static size_t q4_sp(char *out, size_t cap, size_t off, const char *text) {
    return text && *text ? emit_raw(out, cap, off, "%s", text, NULL) : off;
}

// a datum: an empty owned run (the segment boundary), then the caller's bytes
static size_t q4_dt_n(char *out, size_t cap, size_t off, const char *text, size_t n) {
    if (!text || !n) return off;
    off = emit_raw(out, cap, off, "", NULL, NULL);
    if (off >= cap) return off + n;
    int k = snprintf(out + off, cap - off, "%.*s", (int)n, text);
    return k > 0 ? off + (size_t)k : off;
}

static size_t q4_dt(char *out, size_t cap, size_t off, const char *text) {
    return q4_dt_n(out, cap, off, text, text ? strlen(text) : 0);
}

// _render_content: a string is one datum; a part list, one datum per text part.
// Media parts have no text-export rendering here and fail the render.
static size_t q4_content(char *out, size_t cap, size_t off, const jv *c, bool vision_ok, bool *bad) {
    if (!c || c->type == J_NULL) return off;
    if (c->type == J_STR) return q4_dt(out, cap, off, c->str);
    if (c->type == J_ARR) {
        for (int i = 0; i < c->n; i++) {
            const jv *part = c->items[i];
            if (part->type == J_STR) { off = q4_dt(out, cap, off, part->str); continue; }
            const char *ty = jv_str(jv_get((jv *)part, "type"), "");
            if (!strcmp(ty, "text") || !strcmp(ty, "input_text") || !strcmp(ty, "output_text"))
                off = q4_dt(out, cap, off, jv_str(jv_get((jv *)part, "text"), ""));
            else if (vision_ok && (!strcmp(ty, "image") || !strcmp(ty, "input_image") || !strcmp(ty, "image_url")))
                off = q4_sp(out, cap, off, "<|vision_start|><|image_pad|><|vision_end|>");
            else if (vision_ok && !strcmp(ty, "tool_result"))
                continue;
            else *bad = true;
        }
        return off;
    }
    sbuf b = {0};
    jv_dump_tojson(c, &b);
    if (b.failed) { free(b.s); *bad = true; return off; }
    off = q4_dt_n(out, cap, off, b.s, b.n);
    free(b.s);
    return off;
}

// _reasoning_to_text: a string as is, a part list's text parts joined
static char *q4_reasoning(const jv *m) {
    const jv *r = jv_get((jv *)m, "reasoning_content");
    if (!r) r = jv_get((jv *)m, "reasoning");
    sbuf b = {0};
    if (r && r->type == J_STR) sb_put(&b, r->str, strlen(r->str));
    else if (r && r->type == J_ARR)
        for (int i = 0; i < r->n; i++) {
            const jv *p = r->items[i];
            if (p->type == J_STR) sb_put(&b, p->str, strlen(p->str));
            else if (p->type == J_OBJ) {
                const char *ty = jv_str(jv_get((jv *)p, "type"), NULL);
                if (!ty || !strcmp(ty, "text")) {
                    const char *t = jv_str(jv_get((jv *)p, "text"), "");
                    sb_put(&b, t, strlen(t));
                } else jv_dump_tojson(p, &b);
            } else jv_dump_tojson(p, &b);
        }
    else if (r && r->type != J_NULL) jv_dump_tojson(r, &b);
    sb_put(&b, "", 0);
    // an allocation that failed is the render's failure, never an empty thought (NULL: the caller fails the render)
    if (b.failed) { free(b.s); return NULL; }
    return b.s ? b.s : strdup("");
}

// One tool call's body (_tool_call_segments): `<function=NAME>\n`, then each
// argument as `<parameter=K>\nV\n</parameter>\n` (V verbatim when a string,
// else JSON), then `</function>\n`. Arguments as a JSON string, an object or
// a list of objects; anything else fails the render (the encoder's strict
// arguments).
static bool q4_call_body(const jv *tc, sbuf *b) {
    const jv *fn = jv_get((jv *)tc, "function");
    const jv *src = fn && fn->type == J_OBJ ? fn : tc;
    const char *name = jv_str(jv_get((jv *)src, "name"), "");
    const jv *args = jv_get((jv *)src, "arguments");
    jv *parsed = NULL;
    if (args && args->type == J_STR) {
        const char *a; size_t an;
        q4_strip(args->str, true, true, &a, &an);
        if (an) {
            parsed = json_parse(a, an);
            if (!parsed) return false;
            args = parsed;
        } else args = NULL;
    }
    sb_put(b, "<function=", 10); sb_put(b, name, strlen(name)); sb_put(b, ">\n", 2);
    bool ok = true;
    const jv *objs[1] = { args };
    int nobj = args && args->type == J_OBJ ? 1 : 0;
    if (args && args->type != J_OBJ && args->type != J_ARR && args->type != J_NULL) ok = false;
    for (int pass = 0; ok && args && pass < (args->type == J_ARR ? args->n : nobj); pass++) {
        const jv *o = args->type == J_ARR ? args->items[pass] : objs[0];
        if (o->type != J_OBJ) { ok = false; break; }
        for (int k = 0; k < o->n; k++) {
            sb_put(b, "<parameter=", 11); sb_put(b, o->keys[k], strlen(o->keys[k])); sb_put(b, ">\n", 2);
            const jv *v = o->items[k];
            if (v->type == J_STR) sb_put(b, v->str, strlen(v->str));
            else jv_dump_tojson(v, b);
            sb_put(b, "\n</parameter>\n", 14);
        }
    }
    sb_put(b, "</function>\n", 12);
    jv_free(parsed);
    return ok && !b->failed;
}

// The message order after _reorder_tool_results: each run of tool messages
// follows the preceding assistant's tool_calls order by tool_call_id (an id
// the calls do not carry, or a missing one, leaves the run as it was).
static bool q4_order(const chat_msg *msgs, int n, int *order) {
    for (int i = 0; i < n; i++) order[i] = i;
    const jv *calls = NULL;
    for (int i = 0; i < n; ) {
        const jv *m = msgs[i].source;
        if (!strcmp(msgs[i].role, "assistant")) { calls = m ? jv_get((jv *)m, "tool_calls") : NULL; i++; continue; }
        if (strcmp(msgs[i].role, "tool")) { i++; continue; }
        int j = i;
        while (j < n && !strcmp(msgs[j].role, "tool")) j++;
        // each result's call position (1-based); 0 for an unresolved one
        int pos[256], len = j - i;
        bool resolved = len <= 256 && calls && calls->type == J_ARR;
        for (int r = 0; resolved && r < len; r++) {
            const jv *tm = msgs[i + r].source;
            const jv *cid = tm ? jv_get((jv *)tm, "tool_call_id") : NULL;
            if (!cid || cid->type == J_NULL) cid = tm ? jv_get((jv *)tm, "id") : NULL;
            pos[r] = 0;
            if (cid && cid->type != J_NULL) {
                sbuf want = {0};
                if (cid->type == J_STR) sb_put(&want, cid->str, strlen(cid->str)); else jv_dump(cid, &want);
                sb_put(&want, "", 0);
                for (int c = 0; c < calls->n && !pos[r]; c++) {
                    const jv *id = calls->items[c]->type == J_OBJ ? jv_get(calls->items[c], "id") : NULL;
                    if (!id || id->type == J_NULL) continue;
                    sbuf got = {0};
                    if (id->type == J_STR) sb_put(&got, id->str, strlen(id->str)); else jv_dump(id, &got);
                    sb_put(&got, "", 0);
                    // duplicate ids keep their first occurrence: the first match wins
                    if (got.failed) { free(got.s); free(want.s); return false; }
                    if (want.s && got.s && !strcmp(want.s, got.s)) pos[r] = c + 1;
                    free(got.s);
                }
                if (want.failed) { free(want.s); return false; }
                free(want.s);
            }
            if (!pos[r]) resolved = false;
        }
        if (resolved) {
            // stable by (call position, original offset)
            for (int a = 1; a < len; a++)
                for (int b = a; b > 0 && pos[b - 1] > pos[b]; b--) {
                    int t = pos[b]; pos[b] = pos[b - 1]; pos[b - 1] = t;
                    t = order[i + b]; order[i + b] = order[i + b - 1]; order[i + b - 1] = t;
                }
        }
        i = j;
    }
    return true;
}

static size_t render_qwen4(const chat_msg *msgs, int n_msgs, bool add_assistant,
                           int thinking, const jv *tools, char *out, size_t cap,
                           render_state *st) {
    size_t off = 0;
    bool bad = false;
    int effort = thinking & THINK_EFFORT_MASK;
    if (!effort && (thinking & THINK_MODE_MASK) == THINK_OFF)
        effort = QWEN4_EFFORT_OFF;
    const char *eword = effort == QWEN4_EFFORT_XHIGH ? "xhigh" : effort == QWEN4_EFFORT_LOW ? "low"
                      : effort == QWEN4_EFFORT_OFF ? "off" : "high";
    char instr[64];
    snprintf(instr, sizeof instr, "Reasoning effort is set to %s.", eword);
    // the effort turn opens the conversation and takes the declarations
    off = q4_sp(out, cap, off, "<|im_start|>system\n");
    off = q4_dt(out, cap, off, instr);
    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    if (have_tools) {
        off = q4_sp(out, cap, off, "\n\n");
        off = q4_sp(out, cap, off, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < tools->n; i++) {
            const jv *t = tools->items[i];
            sbuf b = {0};
            const jv *fn = t->type == J_OBJ ? jv_get((jv *)t, "function") : NULL;
            const char *ty = t->type == J_OBJ ? jv_str(jv_get((jv *)t, "type"), NULL) : NULL;
            if (t->type != J_OBJ) { bad = true; break; }
            if (fn && ty && !strcmp(ty, "function")) jv_dump_tojson(t, &b);   // as given
            else {
                sb_lit(&b, "{\"type\": \"function\", \"function\": ");
                jv_dump_tojson(fn ? fn : t, &b);
                sb_lit(&b, "}");
            }
            if (b.failed) { free(b.s); return SIZE_MAX; }
            off = q4_dt_n(out, cap, off, b.s, b.n);
            free(b.s);
            off = q4_sp(out, cap, off, "\n");
        }
        off = q4_sp(out, cap, off, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        off = q4_sp(out, cap, off, "<tool_call>\n");
        off = q4_dt(out, cap, off, "<function={function-name}>\n<parameter={parameter-name}>\n"
                    "{parameter-value}\n</parameter>\n</function>\n");
        off = q4_sp(out, cap, off, "</tool_call>");
    }
    off = q4_sp(out, cap, off, "<|im_end|>\n");
    int *order = malloc(sizeof(int) * (size_t)(n_msgs > 0 ? n_msgs : 1));
    if (!order) return SIZE_MAX;
    if (!q4_order(msgs, n_msgs, order)) { free(order); return SIZE_MAX; }
    for (int k = 0; k < n_msgs && !bad; k++) {
        const chat_msg *m = &msgs[order[k]];
        const jv *src = m->source;
        const char *role = !strcmp(m->role, "developer") ? "system" : m->role;
        const jv *content = src ? jv_get((jv *)src, "content") : NULL;
        const bool vis_ok = (thinking & THINK_VISION_OK) != 0;
        if (!strcmp(role, "system") || !strcmp(role, "user")) {
            off = q4_sp(out, cap, off, !strcmp(role, "system") ? "<|im_start|>system\n" : "<|im_start|>user\n");
            off = src ? q4_content(out, cap, off, content, vis_ok && !strcmp(role, "user"), &bad) : q4_dt(out, cap, off, m->content);
            off = q4_sp(out, cap, off, "<|im_end|>\n");
        } else if (!strcmp(role, "tool")) {
            off = q4_sp(out, cap, off, "<|im_start|>tool\n");
            off = src ? q4_content(out, cap, off, content, vis_ok, &bad) : q4_dt(out, cap, off, m->content);
            off = q4_sp(out, cap, off, "\n<|im_end|>\n");
        } else if (!strcmp(role, "assistant")) {
            off = q4_sp(out, cap, off, "<|im_start|>assistant\n");
            char *reason = src && !m->no_thought ? q4_reasoning(src) : strdup("");
            if (!reason) { free(order); return SIZE_MAX; }
            const char *rb; size_t rn;
            q4_strip(reason, true, true, &rb, &rn);
            off = q4_sp(out, cap, off, "<think>");
            off = q4_dt_n(out, cap, off, rb, rn);
            off = q4_sp(out, cap, off, "</think>");
            free(reason);
            // the content's outer whitespace trimmed (its first text from the
            // left, its last from the right); a part list's inner parts as given
            if (!src || (content && content->type == J_STR)) {
                const char *cb; size_t cn;
                q4_strip(src ? content->str : m->content, true, true, &cb, &cn);
                off = q4_dt_n(out, cap, off, cb, cn);
            } else if (content && content->type == J_ARR) {
                int first = -1, last = -1;
                for (int i = 0; i < content->n; i++) {
                    const jv *p = content->items[i];
                    const char *t = p->type == J_STR ? p->str
                                  : !strcmp(jv_str(jv_get((jv *)p, "type"), ""), "text")
                                  ? jv_str(jv_get((jv *)p, "text"), "") : NULL;
                    if (!t) { bad = true; break; }
                    if (*t) { if (first < 0) first = i; last = i; }
                }
                for (int i = 0; !bad && i < content->n; i++) {
                    const jv *p = content->items[i];
                    const char *t = p->type == J_STR ? p->str : jv_str(jv_get((jv *)p, "text"), "");
                    const char *cb; size_t cn;
                    q4_strip(t, i == first, i == last, &cb, &cn);
                    off = q4_dt_n(out, cap, off, cb, cn);
                }
            } else if (content && content->type != J_NULL) {
                off = q4_content(out, cap, off, content, false, &bad);
            }
            const jv *calls = src ? jv_get((jv *)src, "tool_calls") : NULL;
            for (int c = 0; calls && calls->type == J_ARR && c < calls->n && !bad; c++) {
                sbuf body = {0};
                if (calls->items[c]->type != J_OBJ || !q4_call_body(calls->items[c], &body)) bad = true;
                else {
                    off = q4_sp(out, cap, off, "<tool_call>\n");
                    off = q4_dt_n(out, cap, off, body.s, body.n);
                    off = q4_sp(out, cap, off, "</tool_call>");
                }
                free(body.s);
            }
            off = q4_sp(out, cap, off, "<|im_end|>");
            off = q4_sp(out, cap, off, "\n");
        } else {
            bad = true;   // the encoder's roles are system, developer, user, assistant, tool
        }
    }
    free(order);
    if (bad) return SIZE_MAX;
    if (add_assistant) {
        off = q4_sp(out, cap, off, "<|im_start|>assistant\n");
        off = q4_sp(out, cap, off, "<think>");
        if (effort == QWEN4_EFFORT_OFF) off = q4_sp(out, cap, off, "</think>");
        if (st) {
            st->reasoning_open = effort != QWEN4_EFFORT_OFF;
            st->opener = st->reasoning_open ? "<think>" : NULL;
        }
    }
    return off;
}

// TMPL_QWEN38.
static size_t render_qwen38(int tmpl, const chat_msg *msgs, int n_msgs,
                            bool add_assistant, int thinking, const jv *tools,
                            char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // Qwen/Qwen3.8-27B chat_template.jinja (2026-09-06), see the enum
    // comment. Every content the reference renders goes through
    // `|trim`; the reasoning preamble depends on the effort bits.
    int mode = thinking & THINK_MODE_MASK;
    int effort = thinking & THINK_EFFORT_MASK;
    const char *instr = NULL;
    if (mode != THINK_OFF) {
        if (effort == THINK_EFFORT_LOW)
            instr = "Reasoning effort is set to low. Keep your thinking "
                    "brief and focused, moving directly to the conclusion "
                    "without unnecessary elaboration.";
        else if (effort != THINK_EFFORT_MEDIUM)
            instr = "Reasoning effort is set to xhigh. Please think "
                    "carefully through the task, validate key "
                    "assumptions, consider plausible alternatives, and "
                    "prioritize correctness, consistency, and clarity in "
                    "the final answer.";
    }
    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    int first = n_msgs > 0 && !strcmp(msgs[0].role, "system") ? 1 : 0;
    const char *sc = first ? msgs[0].content : "";
    const char *sc_e = trim_right(sc, sc + strlen(sc));
    const char *sc_b = trim_left(sc, sc_e);
    if (have_tools) {
        // preamble, declarations, then the caller's system text
        off = emit(out, cap, off, "<|im_start|>system\n", NULL, NULL);
        if (instr) off = emit_raw(out, cap, off, "%s\n\n", instr, NULL);
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "%s", decl.s, NULL);
        free(decl.s);
        if (sc_e > sc_b) {
            off = emit(out, cap, off, "\n\n", NULL, NULL);
            off = emit_n(out, cap, off, sc_b, (size_t)(sc_e - sc_b));
        }
        off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    } else if (sc_e > sc_b) {
        off = emit(out, cap, off, "<|im_start|>system\n", NULL, NULL);
        if (instr) off = emit_raw(out, cap, off, "%s\n\n", instr, NULL);
        off = emit_n(out, cap, off, sc_b, (size_t)(sc_e - sc_b));
        off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    } else if (instr) {
        off = emit_raw(out, cap, off, "<|im_start|>system\n%s<|im_end|>\n",
                       instr, NULL);
    }
    for (int i = first; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        const char *c = msgs[i].content;
        const char *e = trim_right(c, c + strlen(c));
        const char *b = trim_left(c, e);
        if (!strcmp(role, "tool")) {
            bool prev_tool = i > first && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs &&
                             !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool)
                off = emit(out, cap, off, "<|im_start|>user", NULL, NULL);
            off = emit(out, cap, off, "\n<tool_response>\n", NULL, NULL);
            off = emit_n(out, cap, off, b, (size_t)(e - b));
            off = emit(out, cap, off, "\n</tool_response>", NULL, NULL);
            if (!next_tool)
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
            continue;
        }
        if (strcmp(role, "assistant")) {
            off = emit(out, cap, off, "<|im_start|>%s\n", role, NULL);
            off = emit_n(out, cap, off, b, (size_t)(e - b));
            off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
            continue;
        }
        // Every assistant turn carries its thought block
        // (preserve_thinking defaults true): `<think>\n` reasoning
        // `\n</think>\n\n` then the trimmed content and its calls. A
        // caller that composed the block already (the chat surface
        // does, from reasoning_content) is passed through with the
        // reasoning and the content each trimmed; one that did not gets
        // the empty block the reference writes for no reasoning.
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
        // The chat surface composes the block with its framing marked
        // (server.c message_text, prompt_lit), so the parse looks past
        // the marks and re-emits the framing as its own literals.
        const char *rest = c;
        const char *c0 = skip_marks(c);
        if (!strncmp(c0, "<think>\n", 8)) {
            const char *close = strstr(c0 + 8, "\n</think>\n\n");
            if (close) {
                const char *rb0 = skip_marks(c0 + 8);
                const char *re = trim_right(rb0, unmark_end(rb0, close));
                const char *rb = trim_left(rb0, re);
                off = emit(out, cap, off, "<think>\n", NULL, NULL);
                off = emit_n(out, cap, off, rb, (size_t)(re - rb));
                off = emit(out, cap, off, "\n</think>\n\n", NULL, NULL);
                // past the framing's own CLOSE only: an OPEN right after
                // it begins the calls' framing and must stay with them
                rest = close + 11;
                while (*rest == PROMPT_RAW_CLOSE) rest++;
            } else {
                rest = NULL;   // an open block: replay verbatim
            }
        } else if (!msgs[i].no_thought) {
            off = emit(out, cap, off, "<think>\n\n</think>\n\n", NULL, NULL);
        }
        if (!rest) {
            off = emit(out, cap, off, "%s", c, NULL);
        } else {
            // the calls a turn carries end in `</tool_call>` and are
            // not trimmed away with the content's own whitespace
            const char *xe = rest + strlen(rest);
            const char *tc = strstr(rest, "<tool_call>");
            // The calls were framed by tool_history_render_for with the
            // marks around their scaffolding; the first `<tool_call>` sits
            // right after its OPEN mark, and the replay must carry that
            // mark or the tokenizer reads the block as text.
            while (tc && tc > rest && is_mark(tc[-1])) tc--;
            const char *ce = tc ? tc : xe;
            const char *cend = trim_right(rest, ce);
            const char *cb = trim_left(rest, cend);
            off = emit_n(out, cap, off, cb, (size_t)(cend - cb));
            if (tc) {
                // chat_template.jinja:140-147: the first call follows
                // spoken text after a blank line, nothing otherwise
                if (cend > cb) off = emit(out, cap, off, "\n\n", NULL, NULL);
                off = emit(out, cap, off, "%s", tc, NULL);
            }
        }
        off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    }
    // emit_raw, not emit: the thought block is the template's own
    // bytes, and emit() treats a %s argument as caller text (unmarked),
    // which left `<think>` to tokenize as `<th` `ink` `>` on every
    // thinking-enabled turn (found on Qwen 3.8, 2026-09-15; gated in
    // tests/test_prompt_marks.c).
    if (add_assistant) {
        off = emit_raw(out, cap, off, "<|im_start|>assistant\n%s",
                       mode == THINK_OFF ? "<think>\n\n</think>\n\n"
                                         : "<think>\n", NULL);
        st->reasoning_open = mode != THINK_OFF;
        st->opener = mode != THINK_OFF ? "<think>\n" : NULL;
    }
    return off;
}

// TMPL_GRANITE42 and TMPL_NEMOTRON35.
static size_t render_granite42(int tmpl, const chat_msg *msgs, int n_msgs,
                               bool add_assistant, int thinking, const jv *tools,
                               char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // ibm-granite/granite-4.2-3b chat_template.jinja (2026-09-06), see
    // the enum comment. Line references below are into that file.
    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    int first = n_msgs > 0 && !strcmp(msgs[0].role, "system") ? 1 : 0;
    // The reference sets system_message to "" when messages[0] is not a
    // system turn and then branches on `system_message is defined`,
    // which is true either way: a system turn is ALWAYS emitted.
    off = emit(out, cap, off, "<|im_start|>system\n", NULL, NULL);
    if (first) off = emit(out, cap, off, "%s", msgs[0].content, NULL);
    if (have_tools) {
        if (first && msgs[0].content[0])
            off = emit(out, cap, off, "\n\n", NULL, NULL);
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "%s", decl.s, NULL);
        free(decl.s);
    }
    off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    // last_user_idx is computed over loop_messages, i.e. after the
    // leading system turn was split off; `i` below is the same index.
    int last_user = -1;
    for (int i = first; i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "user")) last_user = i;
    // granite 4.2's `content + '\n\n{reasoning effort: low}'`, last user turn
    bool low_effort = tmpl == TMPL_GRANITE42 &&
                      (thinking & THINK_EFFORT_MASK) == THINK_EFFORT_LOW;
    for (int i = first; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        const char *c = msgs[i].content;
        if (!strcmp(role, "tool")) {
            // consecutive results share one user turn; every result
            // block ends in its own newline, unlike ornith's
            bool prev_tool = i > first && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs &&
                             !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool)
                off = emit(out, cap, off, "<|im_start|>user\n", NULL, NULL);
            off = emit(out, cap, off,
                       "<tool_response>\n%s\n</tool_response>\n", c, NULL);
            if (!next_tool)
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
            continue;
        }
        if (strcmp(role, "assistant")) {
            off = emit(out, cap, off, "<|im_start|>%s\n%s", role, c);
            if (low_effort && i == last_user)
                off = emit(out, cap, off, "\n\n{reasoning effort: low}", NULL, NULL);
            off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
            continue;
        }
        // An assistant turn without a thought block is seeded with the
        // closed one. A turn BEFORE the last user turn that carried a
        // complete block keeps only what follows its last </think>,
        // behind that same closed block (truncate_history_thinking,
        // default true); the latest turn is replayed verbatim. Either
        // way the result is `| trim`med as a whole, so a seeded body
        // keeps its leading whitespace behind the seed.
        const char *open = strstr(c, "<think>");
        const char *close = strstr(c, "</think>");
        const char *body = c;
        bool seed = !open && !close;
        if (i < last_user && open && close) {
            const char *p = close, *q;
            while ((q = strstr(p + 8, "</think>"))) p = q;
            body = p + 8;
            seed = true;
        }
        const char *end = body + strlen(body);
        const char *b = seed ? body : trim_left(body, end);
        // granite 4.2 trims the text it kept from a truncated TOOL-CALL
        // turn (`"<think></think>" ~ c | trim`, the filter binding to c);
        // Nemotron 3.5's copy of that line has no trim, and a truncated
        // turn without calls is trimmed as a whole, seed first, by both.
        // Only the caller's text is trimmed: it is unmarked, so the walk
        // stops at the first mark, which leaves the template's own
        // newline before the first call (`c ~ '\n'`) and the call's
        // marks in place.
        if (tmpl == TMPL_GRANITE42 && i < last_user && trim_right(b, end) - b >= 12 &&
            !strncmp(trim_right(b, end) - 12, "</tool_call>", 12))
            while (b < end && strchr(" \t\n\r\f\v", *b) && *b) b++;
        const char *e = trim_right(b, end);
        off = emit_raw(out, cap, off, "<|im_start|>assistant\n%s",
                       seed ? "<think></think>" : "", NULL);   // the seed is the template's
        off = emit_n(out, cap, off, b, (size_t)(e - b));
        // a tool-call turn ends `</tool_call>\n` before <|im_end|>
        // (chat_template.jinja:118); the trim above took that newline
        if (e - b >= 12 && !strncmp(e - 12, "</tool_call>", 12))
            off = emit(out, cap, off, "\n", NULL, NULL);
        off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    }
    if (add_assistant) {   // emit_raw: the block is the template's (see qwen38)
        bool open = (thinking & THINK_MODE_MASK) != THINK_OFF;
        off = emit_raw(out, cap, off, "<|im_start|>assistant\n%s",
                       open ? "<think>\n" : "<think></think>", NULL);
        st->reasoning_open = open;
        st->opener = open ? "<think>\n" : NULL;
    }
    return off;
}

// TMPL_HERMES4.
static size_t render_hermes4(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // NousResearch/Hermes-4-14B chat_template (2026-10-02). The system
    // turn is always written: the caller's first message when it is a
    // system one, else the standard prompt, or the thinking prompt when
    // the request asks for reasoning (the template's `thinking`, false
    // by default). The tools preamble is appended to it.
    static const char standard[] = "You are Hermes, created by Nous Research.";
    static const char deep[] = "You are a deep thinking AI, you may use extremely long chains of thought to deeply consider the problem and deliberate with yourself via systematic reasoning processes to help come to a correct solution prior to answering. You should enclose your thoughts and internal monologue inside <think> </think> tags, and then provide your solution or response to the problem.";
    bool think = (thinking & THINK_MODE_MASK) == THINK_ON;
    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    bool sys0 = n_msgs > 0 && !strcmp(msgs[0].role, "system");
    off = emit(out, cap, off, "<|im_start|>system\n%s",
               sys0 ? msgs[0].content : think ? deep : standard, NULL);
    if (have_tools) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "%s", decl.s, NULL);
        free(decl.s);
    }
    off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
    for (int i = sys0 ? 1 : 0; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        if (!strcmp(role, "tool")) {
            bool prev_tool = i > 0 && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs &&
                             !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool)
                off = emit(out, cap, off, "<|im_start|>user", NULL, NULL);
            off = emit(out, cap, off,
                       "\n<tool_response>\n%s\n</tool_response>",
                       msgs[i].content, NULL);
            if (!next_tool)
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
        } else if (!strcmp(role, "assistant")) {
            // The reference writes the header, then "\n" + content when
            // there is content, then "\n<tool_call>..." per call, and
            // closes the turn only when it wrote one of the two. The
            // flattened turn here is content followed by the calls, each
            // already led by its newline (assistant_calls_render).
            const char *c = skip_marks(msgs[i].content);
            off = emit(out, cap, off, "<|im_start|>assistant", NULL, NULL);
            if (!c[0]) continue;
            // (the builder marks its literals one by one, so the newline
            // and the tag are separated by marks)
            bool calls_first = c[0] == '\n' &&
                !strncmp(skip_marks(c + 1), "<tool_call>", 11);
            if (!calls_first)
                off = emit(out, cap, off, "\n", NULL, NULL);
            off = emit(out, cap, off, "%s<|im_end|>\n", msgs[i].content, NULL);
        } else {
            off = emit(out, cap, off, "<|im_start|>%s\n%s<|im_end|>\n",
                       role, msgs[i].content);
        }
    }
    if (add_assistant)
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
    return off;
}

// TMPL_OLMO3 (R4.50.2): allenai/Olmo-3-7B-Think's chat_template.jinja (revision d97e442d, byte-identical to the
// file's tokenizer.chat_template), every branch transcribed:
//   * no message is a system message: the publisher's default system turn first (OLMO3_DEFAULT_SYSTEM);
//   * a system turn: its content, then ` <functions>F</functions>` when the message carries `functions`, else
//     ` You do not currently have access to any functions. <functions></functions>`;
//   * a user turn: its content, then `\n<functions>F</functions>` when it carries `functions`;
//   * an assistant turn: its content, then `<function_calls>C</function_calls>` when it carries `function_calls`;
//     `<|im_end|>\n` after every message but the LAST one, which ends with the eos token instead (`<|endoftext|>`,
//     the tokenizer this template ships with);
//   * an `environment` turn: a call's result, as written;
//   * after the last message, a generation prompt opens the thought: `<|im_start|>assistant\n<think>`. With no
//     message at all the loop that writes it never runs, so neither does it here.
// `functions` and `function_calls` are STRINGS the caller writes (the template concatenates them), read off the
// message itself (chat_msg.source); a JSON null reads as absent, as the template's `is not none`. A role the template
// does not know renders nothing there: the server refuses those, and the OpenAI tool protocol, before this.
static size_t render_olmo3(const chat_msg *msgs, int n_msgs, bool add_assistant, char *out, size_t cap,
                           render_state *st) {
    size_t off = 0;
    bool has_system = false;
    for (int i = 0; i < n_msgs; i++) has_system |= !strcmp(msgs[i].role, "system");
    if (!has_system)
        off = emit(out, cap, off, "<|im_start|>system\n" OLMO3_DEFAULT_SYSTEM "<|im_end|>\n", NULL, NULL);
    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        const char *fns = m->source ? jv_str(jv_get((jv *)m->source, "functions"), NULL) : NULL;
        if (!strcmp(m->role, "system")) {
            off = emit(out, cap, off, "<|im_start|>system\n%s", m->content, NULL);
            off = fns ? emit(out, cap, off, " <functions>%s</functions><|im_end|>\n", fns, NULL)
                      : emit(out, cap, off, " You do not currently have access to any functions. "
                                            "<functions></functions><|im_end|>\n", NULL, NULL);
        } else if (!strcmp(m->role, "user")) {
            off = fns ? emit(out, cap, off, "<|im_start|>user\n%s\n<functions>%s</functions><|im_end|>\n",
                             m->content, fns)
                      : emit(out, cap, off, "<|im_start|>user\n%s<|im_end|>\n", m->content, NULL);
        } else if (!strcmp(m->role, "assistant")) {
            const char *calls = m->source ? jv_str(jv_get((jv *)m->source, "function_calls"), NULL) : NULL;
            off = emit(out, cap, off, "<|im_start|>assistant\n%s", m->content, NULL);
            if (calls) off = emit(out, cap, off, "<function_calls>%s</function_calls>", calls, NULL);
            off = emit(out, cap, off, i + 1 < n_msgs ? "<|im_end|>\n" : "<|endoftext|>", NULL, NULL);
        } else if (!strcmp(m->role, "environment")) {
            off = emit(out, cap, off, "<|im_start|>environment\n%s<|im_end|>\n", m->content, NULL);
        }
    }
    if (add_assistant && n_msgs > 0) {
        off = emit(out, cap, off, "<|im_start|>assistant\n<think>", NULL, NULL);
        if (st) { st->reasoning_open = true; st->opener = "<think>"; }
    }
    return off;
}

// TMPL_CHATML, TMPL_TRINITY and TMPL_CHATML_THINK.
static size_t render_chatml(int tmpl, const chat_msg *msgs, int n_msgs,
                            bool add_assistant, int thinking, const jv *tools,
                            char *out, size_t cap, render_state *st) {
    size_t off = 0;
    bool qwen_tools = tools && tools->type == J_ARR && tools->n > 0;
    int first = 0;
    int last_user = -1;
    for (int i = 0; i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "user")) last_user = i;
    if (qwen_tools) {
        off = emit(out, cap, off, "<|im_start|>system\n", NULL, NULL);
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        // MiniCPM5 lets a system message place the declarations itself: a
        // `<tool_def_sep>` marker in its text is replaced by them (the
        // template's `messages[0].content.replace('<tool_def_sep>', ...)`);
        // without the marker they follow the text after a blank line, as
        // on Qwen3.
        const char *sep = tmpl == TMPL_MINICPM5 && n_msgs > 0 &&
                          !strcmp(msgs[0].role, "system")
                              ? strstr(msgs[0].content, "<tool_def_sep>") : NULL;
        if (sep) {
            sbuf sys = {0};
            sb_put(&sys, msgs[0].content, (size_t)(sep - msgs[0].content));
            if (decl.s) sb_put(&sys, decl.s, decl.n);
            sb_lit(&sys, sep + strlen("<tool_def_sep>"));
            off = emit(out, cap, off, "%s<|im_end|>\n", sys.s ? sys.s : "", NULL);
            if (sys.failed) off = SIZE_MAX;
            free(sys.s);
            first = 1;
        } else {
            if (n_msgs > 0 && !strcmp(msgs[0].role, "system")) {
                off = emit(out, cap, off, "%s\n\n", msgs[0].content, NULL);
                first = 1;
            }
            off = emit(out, cap, off, "%s<|im_end|>\n",
                       decl.s ? decl.s : "", NULL);
        }
        free(decl.s);
    }
    for (int i = first; i < n_msgs; i++) {
        // A tool result is not a `tool` turn in this family: every ChatML
        // reference -- Qwen2.5, Qwen3 and ornith alike -- renders it as a
        // USER turn carrying a <tool_response> block, and folds
        // consecutive results into one turn. Runner already did exactly
        // this on its ORNITH path; emitting `<|im_start|>tool` here sent
        // the model a role header its own template never produces.
        if (!strcmp(msgs[i].role, "tool")) {
            bool prev_tool = i > 0 && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs &&
                             !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool)
                off = emit(out, cap, off, "<|im_start|>user", NULL, NULL);
            off = emit(out, cap, off,
                       "\n<tool_response>\n%s\n</tool_response>",
                       msgs[i].content, NULL);
            if (!next_tool)
                off = emit(out, cap, off, "<|im_end|>\n", NULL, NULL);
            continue;
        }
        bool qwen3_empty_think =
            tmpl == TMPL_CHATML_THINK && i == n_msgs - 1 &&
            i > last_user && !strcmp(msgs[i].role, "assistant") &&
            !content_starts(msgs[i].content, "<think>");
        // MiniCPM5 writes the block on EVERY assistant turn whose content
        // carries neither <think> nor </think> (chat_template.jinja: the
        // `'<think>' not in content and '</think>' not in content` arm),
        // and strips the content's leading newlines behind it.
        bool mcp_empty_think =
            tmpl == TMPL_MINICPM5 && !strcmp(msgs[i].role, "assistant") &&
            !strstr(msgs[i].content, "<think>") &&
            !strstr(msgs[i].content, "</think>");
        const char *content = msgs[i].content;
        if (mcp_empty_think) while (*content == '\n') content++;
        // Trinity's untrimmed generation tags: a blank line after the
        // assistant header and after the turn
        bool trinity_turn = tmpl == TMPL_TRINITY && !strcmp(msgs[i].role, "assistant");
        off = emit(out, cap, off, trinity_turn ? "<|im_start|>%s\n\n" : "<|im_start|>%s\n",
                   msgs[i].role, NULL);
        if (qwen3_empty_think || mcp_empty_think)
            off = emit(out, cap, off, "<think>\n\n</think>\n\n",
                       NULL, NULL);
        off = emit(out, cap, off, trinity_turn ? "%s<|im_end|>\n\n" : "%s<|im_end|>\n",
                   content, NULL);
    }
    if (add_assistant) {
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
        // Qwen3's enable_thinking=false branch, verbatim from
        // Qwen/Qwen3-* tokenizer_config.json: an already-closed thought
        // block, which is how the family is asked not to reason. Its
        // reference defaults thinking ON, so this is emitted only when a
        // caller explicitly turns it off -- never for THINK_DEFAULT.
        if (tmpl_chatml_think(tmpl) && (thinking & THINK_MODE_MASK) == THINK_OFF)
            off = emit(out, cap, off, "<think>\n\n</think>\n\n",
                       NULL, NULL);
        // MiniCPM5 reads enable_thinking only when the caller defined it:
        // true opens the thought block for the model ('<think>\n'), false
        // closes an empty one, and an absent value leaves the header bare.
        if (tmpl == TMPL_MINICPM5) {
            int mode = thinking & THINK_MODE_MASK;
            if (mode == THINK_ON) {
                off = emit(out, cap, off, "<think>\n", NULL, NULL);
                st->reasoning_open = true;
                st->opener = "<think>\n";
            } else if (mode == THINK_OFF) {
                off = emit(out, cap, off, "<think>\n\n</think>\n\n",
                           NULL, NULL);
            }
        }
    }
    return off;
}

// TMPL_LFM2 (LiquidAI/LFM2.5-1.2B-Instruct chat_template.jinja) and
// TMPL_LFM2_8B (LiquidAI/LFM2.5-8B-A1B-GGUF's) and TMPL_LFM2_24B
// (LiquidAI/LFM2.5-24B-A2B's), the same framing. A leading
// system message is the system turn's text (omitted when empty); declared
// tools follow it on a line of their own, `List of tools: [` and each
// declaration's tojson joined by `, `, then `]`; the turn is written only
// when it has text. Every other message, a tool result included, is
// `<|im_start|>ROLE\nCONTENT<|im_end|>\n` (an empty content writes nothing
// between); the assistant turns arrive already carrying their thought and
// calls (message_text). BOS is the tokenizer's, as on every family.
static size_t render_lfm2(int tmpl, const chat_msg *msgs, int n_msgs,
                          bool add_assistant, int thinking, const jv *tools,
                          char *out, size_t cap, render_state *st) {
    size_t off = 0;
    int first = 0;
    sbuf sys = {0};
    if (n_msgs > 0 && !strcmp(msgs[0].role, "system")) {
        sb_put(&sys, msgs[0].content, strlen(msgs[0].content));
        first = 1;
    }
    if (tools && tools->type == J_ARR && tools->n > 0) {
        if (sys.n) sb_lit(&sys, "\n");
        tools_render_for(tmpl, tools, &sys);
    }
    if (sys.n) {
        sb_put(&sys, "", 0);
        off = emit(out, cap, off, "<|im_start|>system\n%s<|im_end|>\n",
                   sys.failed ? "" : sys.s, NULL);
    }
    if (sys.failed) off = SIZE_MAX;
    free(sys.s);
    for (int i = first; i < n_msgs; i++)
        off = emit(out, cap, off, "<|im_start|>%s\n%s<|im_end|>\n",
                   msgs[i].role, msgs[i].content);
    if (add_assistant) {
        off = emit(out, cap, off, "<|im_start|>assistant\n", NULL, NULL);
        // the 24B's generation prompt opens the thought itself, whatever
        // enable_thinking says (its template has no switch); the reply begins
        // inside it, as on MiniCPM5's pre-seed
        if (tmpl == TMPL_LFM2_24B) {
            off = emit(out, cap, off, "<think>", NULL, NULL);
            st->reasoning_open = true;
            st->opener = "<think>";
        }
    }
    (void)thinking;
    return off;
}

// TMPL_APERTUS, TMPL_APERTUS15.
static size_t render_apertus(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // apertus (reference: swiss-ai/Apertus-8B-Instruct-2509
    // chat_template.jinja; v1.5: swiss-ai/Apertus-v1.5-8B's at 1519de0a):
    // <|role_start|>CONTENT<|role_end|> per turn, with a native system role
    // that must come first.
    //
    // Between the system turn and the first real turn the reference always
    // emits a developer block carrying two switches. The deliberation it
    // enables is split out of a chat turn's answer by its control-token pair
    // (template_bind_split_tags, R2.15), and declared tools use the
    // reference's render_tools TypeScript rather than the generic protocol.
    //
    // Two deliberate omissions, both matching decisions already made for
    // other families: when there is no system message the reference
    // substitutes a default one containing strftime_now('%Y-%m-%d'), and
    // runner does not embed a live date in a prompt (as with Llama-3.2's
    // "Cutting Knowledge Date" header); and BOS is added by the tokenizer,
    // not spelled into the template. v1.5's default carries no date and is
    // omitted on the scope choice alone: runner does not invent a persona the
    // caller did not ask for, and that one ("you understand images and
    // audio") claims senses a text-only file and runner do not have.
    const char *sys = NULL;
    int first = 0;
    if (n_msgs > 0 && !strcmp(msgs[0].role, "system")) {
        sys = msgs[0].content;
        first = 1;
    }
    if (sys)
        off = emit(out, cap, off, "<|system_start|>%s<|system_end|>", sys, NULL);
    // `enable_thinking is defined and enable_thinking`: off unless asked for
    off = emit(out, cap, off, (thinking & THINK_MODE_MASK) == THINK_ON
               ? "<|developer_start|>Deliberation: enabled\nTool Capabilities:"
               : "<|developer_start|>Deliberation: disabled\nTool Capabilities:",
               NULL, NULL);
    if (tools && tools->type == J_ARR && tools->n) {
        sbuf defs = {0};
        apertus_render_tools(tools, &defs);
        if (defs.failed) { free(defs.s); return SIZE_MAX; }
        off = emit(out, cap, off, "\n%s", defs.s ? defs.s : "", NULL);
        free(defs.s);
    } else {
        off = emit(out, cap, off, " disabled", NULL, NULL);
    }
    off = emit(out, cap, off, "<|developer_end|>", NULL, NULL);
    // The reference's ns.in_assistant/ns.in_tool state keeps consecutive
    // assistant messages, their calls, and following tool results in ONE
    // assistant turn. 2509's results are raw values inside one bracketed
    // list; v1.5 writes the same list between <|tool_output_start|> and
    // <|tool_output_end|> (still ", " between results). No role marker or
    // family-generic wrapper exists. An assistant reply after those results
    // therefore continues the same turn -- the marked direct-adjacency
    // limitation is discharged now that the tool turn is conformant.
    // template-owned bytes, so the two markers are control tokens: they go in
    // emit's format, never as an argument (caller text)
    const char *out_open = tmpl == TMPL_APERTUS15 ? "<|tool_output_start|>" : "[";
    const char *out_close = tmpl == TMPL_APERTUS15 ? "<|tool_output_end|>" : "]";
    bool in_assistant = false, in_tool = false, waiting_for_outputs = false;
    for (int i = first; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        if (!strcmp(role, "user")) {
            if (in_tool) {
                off = emit(out, cap, off, out_close, NULL, NULL);
                in_tool = false;
            }
            if (in_assistant) {
                off = emit(out, cap, off, "<|assistant_end|>", NULL, NULL);
                in_assistant = false;
            }
            off = emit(out, cap, off, "<|user_start|>%s<|user_end|>",
                       msgs[i].content, NULL);
        } else if (!strcmp(role, "assistant")) {
            if (!in_assistant) {
                off = emit(out, cap, off, "<|assistant_start|>", NULL, NULL);
                in_assistant = true;
            }
            if (in_tool) {
                off = emit(out, cap, off, out_close, NULL, NULL);
                in_tool = false;
            }
            off = emit(out, cap, off, "%s", msgs[i].content, NULL);
            if (strstr(msgs[i].content, "<|tools_prefix|>"))
                waiting_for_outputs = true;
        } else if (!strcmp(role, "tool")) {
            // The reference rejects an orphan tool message. The renderer
            // has no error channel, so it drops that invalid role rather
            // than inventing a prompt token for it.
            if (!in_assistant) continue;
            off = emit(out, cap, off, in_tool ? ", " : out_open, NULL, NULL);
            in_tool = true;
            waiting_for_outputs = false;
            off = emit(out, cap, off, "%s", msgs[i].content, NULL);
        } else {
            off = emit_raw(out, cap, off, "<|%s_start|>", role, NULL);
            off = emit(out, cap, off, "%s", msgs[i].content, NULL);
            off = emit_raw(out, cap, off, "<|%s_end|>", role, NULL);
        }
    }
    if (in_tool) off = emit(out, cap, off, out_close, NULL, NULL);
    if (in_assistant && !waiting_for_outputs)
        off = emit(out, cap, off, "<|assistant_end|>", NULL, NULL);
    if (add_assistant)
        off = emit(out, cap, off, "<|assistant_start|>", NULL, NULL);
    return off;
}

// TMPL_HARMONY.
static size_t render_harmony(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // gpt-oss / OpenAI Harmony. Reference: the model's OWN
    // tokenizer.chat_template in the official GGUF. Turn framing is
    // <|start|>ROLE<|message|>CONTENT<|end|>; the assistant additionally
    // names a channel, <|channel|>analysis for reasoning and
    // <|channel|>final for the answer, and closes its final message with
    // <|return|> when generating.
    //
    // The system turn is the format's own preamble (identity, reasoning
    // effort, channel declaration) — NOT the caller's system message. A
    // caller system message is a DEVELOPER turn in Harmony, which is the
    // one structural thing that surprises people porting from ChatML.
    //
    // The preamble carries the knowledge cutoff but NOT the current date.
    // The reference emits both, adjacent, which makes them look like one
    // decision; they are two. `Current date:` is strftime_now() — a live
    // wall-clock value, so the prompt prefix would change at midnight and
    // evict the whole prefix cache for no gain (the same call llama3,
    // apertus and muse make). The cutoff is a FROZEN literal: byte-
    // identical on every render, nothing to interpolate, no cache cost, and
    // it is a fact the model is trained to have. Omitting it was a
    // side-effect of omitting the date, not a decision.
    bool have_tools = tools && tools->type == J_ARR && tools->n;
    sbuf system = {0};
    pl_lit(&system, "<|start|>system<|message|>You are ChatGPT, a large "
                    "language model trained by OpenAI.\n"
                    "Knowledge cutoff: 2024-06\n\nReasoning: medium");
    // The channel list is a CONSTANT in the reference, not a function of
    // the declared tools: SystemContent::default() (openai-harmony
    // abd677f7, chat.rs) always requires analysis, commentary, final, and
    // the model's own GGUF jinja template writes the same three as a
    // literal. commentary is where the model puts a user-visible preamble
    // before a tool call, so it is legal even with nothing to call.
    pl_lit(&system, "\n\n# Valid channels: analysis, commentary, final. "
                    "Channel must be included for every message.");
    // Declared function tools add one routing line to the SYSTEM turn.
    // The reference gates it on the CONVERSATION carrying a developer
    // `functions` namespace with at least one tool, not on the system
    // turn's own contents (encoding.rs:175-194 feeds
    // RenderOptions::conversation_has_function_tools, consumed at :996).
    if (have_tools)
        pl_lit(&system, "\nCalls to these tools must go to the commentary "
                        "channel: 'functions'.");
    pl_lit(&system, "<|end|>");
    if (system.failed) {
        free(system.s);
        return SIZE_MAX;
    }
    off = emit(out, cap, off, "%s", system.s, NULL);
    free(system.s);

    // The DEVELOPER turn carries the caller's instructions and the tool
    // namespace, in that order, separated by a blank line, and it sits
    // immediately after the system preamble. Both halves are optional and
    // the turn exists if either does — the reference builds it from
    // DeveloperContent's two fields and joins the present ones with "\n\n"
    // (openai-harmony abd677f7, encoding.rs:1012-1037), and the model's own
    // GGUF jinja gates the whole turn on `developer_message or tools`.
    //
    // The namespace goes HERE, not in the system turn. openai-harmony has a
    // second slot that renders identical bytes into the system turn
    // (SystemContent::with_tools), but that one is for the model's BUILT-IN
    // tools; OpenAI function tools, which is all Runner ever declares, are
    // developer content. Only the position differs, so a golden taken from
    // the wrong slot looks perfect and is wrong.
    sbuf dev = {0};
    for (int i = 0; i < n_msgs; i++) {
        if (strcmp(msgs[i].role, "system")) continue;
        // fold every system message into one instructions block, in order
        sb_lit(&dev, dev.n ? "\n\n" : "# Instructions\n\n");
        pl_fmt(&dev, "%s", msgs[i].content);
    }
    if (have_tools) {
        if (dev.n) pl_lit(&dev, "\n\n");
        harmony_render_tool_defs(tools, &dev);
    }
    if (dev.failed) {
        free(dev.s);
        return SIZE_MAX;
    }
    if (dev.n) {
        off = emit(out, cap, off, "<|start|>developer<|message|>",
                   NULL, NULL);
        off = emit(out, cap, off, "%s<|end|>", dev.s, NULL);
    }
    free(dev.s);

    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *mm = &msgs[i];
        if (!strcmp(mm->role, "system")) continue;  // already in developer
        if (!strcmp(mm->role, "assistant") && mm->name && mm->name[0]) {
            const char *prefix = !strncmp(mm->name, "functions.", 10)
                               ? "" : "functions.";
            off = emit(out, cap, off, "<|start|>assistant to=%s%s",
                       prefix, mm->name);
            off = emit(out, cap, off,
                       "<|channel|>commentary <|constrain|>json<|message|>%s"
                       "<|call|>", mm->content, NULL);
        } else if (!strcmp(mm->role, "tool") && mm->name && mm->name[0]) {
            const char *prefix = !strncmp(mm->name, "functions.", 10)
                               ? "" : "functions.";
            // ` to=assistant` is load-bearing, not decoration. The
            // reference resolves the author token BEFORE it consumes the
            // channel, and a namespaced author ("functions.NAME") matches
            // no known role; it is accepted as Role::Tool only via the
            // recipient fallback branch. Drop the recipient and the whole
            // prompt fails to parse with "Unknown role: functions.NAME".
            off = emit(out, cap, off,
                       "<|start|>%s%s to=assistant<|channel|>commentary",
                       prefix, mm->name);
            off = emit(out, cap, off, "<|message|>%s<|end|>",
                       mm->content, NULL);
        } else if (!strcmp(mm->role, "assistant") && mm->channel &&
                   (!strcmp(mm->channel, "analysis") ||
                    !strcmp(mm->channel, "commentary"))) {
            off = emit(out, cap, off,
                       "<|start|>assistant<|channel|>%s<|message|>",
                       mm->channel, NULL);
            off = emit(out, cap, off, "%s<|end|>", mm->content, NULL);
        } else if (!strcmp(mm->role, "assistant")) {
            // history carries answers only: a past turn's analysis is not
            // replayed, which is what the reference template does too
            off = emit(out, cap, off,
                       "<|start|>assistant<|channel|>final<|message|>",
                       NULL, NULL);
            off = emit(out, cap, off, "%s<|end|>", mm->content, NULL);
        } else {
            off = emit(out, cap, off, "<|start|>%s<|message|>",
                       mm->role, NULL);
            off = emit(out, cap, off, "%s<|end|>", mm->content, NULL);
        }
    }
    // Generation prompt. The bare header lets the model pick its own
    // channel, which is what it is trained to do and what the splitter
    // expects by default; THINK_ON/THINK_OFF prime a channel explicitly,
    // the same lever muse pulls with ` to=self` / ` to=user`.
    if (add_assistant) {
        // Unlike muse, the DEFAULT primes the analysis channel rather
        // than leaving the header bare. Two reasons, both practical: the
        // model opens analysis on its own anyway (it is a reasoning
        // model), and the decoded open marker is the bare word
        // "analysis", which is far too common to hunt for in a free
        // stream. Priming lets the splitter start already inside
        // reasoning and never search for it. THINK_OFF primes final and
        // gets no reasoning at all.
        const char *head = have_tools
                ? "<|start|>assistant"
            : (thinking & THINK_MODE_MASK) == THINK_OFF
                ? "<|start|>assistant<|channel|>final<|message|>"
                : "<|start|>assistant<|channel|>analysis<|message|>";
        off = emit_raw(out, cap, off, "%s", head, NULL);
        st->reasoning_open = !have_tools && (thinking & THINK_MODE_MASK) != THINK_OFF;
        st->opener = st->reasoning_open ? "<|channel|>analysis<|message|>" : NULL;
    }
    return off;
}

// TMPL_MUSE.
static size_t render_muse(int tmpl, const chat_msg *msgs, int n_msgs,
                          bool add_assistant, int thinking, const jv *tools,
                          const jv *response_schema,
                          char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // muse-glimmer (reference: the model's OWN tokenizer.chat_template,
    // read from the official meta-models GGUF, not a summary):
    // <|start|>ROLE<|message|>CONTENT<|eot|> per turn; assistant turns
    // carry a recipient — ` to=user` for answers, ` to=self` for
    // reasoning turns, which is what the think_open/close pair splits.
    // When no system message is present the reference injects a default
    // one whose constant parts are reproduced here. Its current-date line
    // is omitted for one reason only: a live wall-clock date changes the
    // prompt prefix at midnight and evicts the prefix cache, which is the
    // same call llama3, apertus and harmony make. It is NOT omitted
    // because the reference makes it optional — an earlier version of this
    // comment claimed the template gates it on `current_date is defined`,
    // which is false: that branch falls through to `elif strftime_now is
    // defined`, so under transformers the line always renders.
    // Structured tools are rendered below with the model's native atem
    // declaration macro; the legacy wrapper passes NULL and stays plain.
    // `reasoning_strength` is a template kwarg in the reference
    // (`render_reasoning`: the word verbatim, 'high' when absent); it
    // arrives here as the THINK_EFFORT bits, xhigh (the absent value)
    // reading as the reference's default "high". A caller's own system
    // prompt may carry the directive itself: the reference normalises
    // "reasoning effort" to "reasoning strength" (four casings) and
    // then skips its line when the text already has one.
    int effort_bits = thinking & THINK_EFFORT_MASK;
    const char *strength = effort_bits == THINK_EFFORT_LOW ? "low"
                         : effort_bits == THINK_EFFORT_MEDIUM ? "medium"
                         : "high";
    sbuf muse_line = {0};
    pl_lit(&muse_line, "\n\nReasoning strength: ");
    pl_lit(&muse_line, strength);
    pl_lit(&muse_line, ".");
    sbuf muse_tail = {0};
    if (response_schema && response_schema->type == J_OBJ) {
        pl_lit(&muse_tail,
               "\n\nIn your final response to the user's latest message the "
               "output must adhere to the following json schema: ");
        jv_dump_tojson(response_schema, &muse_tail);
    }
    if (tools && tools->type == J_ARR && tools->n) {
        pl_lit(&muse_tail, "\n\n");
        muse_render_tool_defs(tools, &muse_tail);
    }
    pl_lit(&muse_tail, "\n\n# Valid recipients: \"self\"");
    if (tools && tools->type == J_ARR) {
        bool bare_mode = (thinking & THINK_BARE_RECIPIENTS) ? true
                       : (thinking & THINK_NS_RECIPIENTS)   ? false
                       : g_bare_recipients;
        muse_render_recipients(tools, &muse_tail, bare_mode);
    }
    pl_lit(&muse_tail, ", \"user\".<|eot|>");
    if (muse_line.failed || muse_tail.failed) {
        free(muse_line.s); free(muse_tail.s);
        return SIZE_MAX;
    }
    bool has_system = false;
    for (int i = 0; i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "system")) has_system = true;
    if (!has_system) {
        off = emit(out, cap, off,
                   "<|start|>system<|message|>You are a helpful AI "
                   "assistant.\nKnowledge cutoff: 2026-01-04.", NULL, NULL);
        off = emit(out, cap, off, "%s", muse_line.s, NULL);
        off = emit(out, cap, off, "%s", muse_tail.s, NULL);
    }
    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *mm = &msgs[i];
        if (!strcmp(mm->role, "system")) {
            bool sys_oom = false;
            char *sys_text = muse_normalise_reasoning(mm->content, &sys_oom);
            if (sys_oom) { free(muse_line.s); free(muse_tail.s); return SIZE_MAX; }
            const char *sys_body = sys_text ? sys_text : mm->content;
            off = emit(out, cap, off, "<|start|>system<|message|>%s",
                       sys_body, NULL);
            if (!muse_has_reasoning_strength(sys_body))
                off = emit(out, cap, off, "%s", muse_line.s, NULL);
            free(sys_text);
            off = emit(out, cap, off, "%s", muse_tail.s, NULL);
        } else if (!strcmp(mm->role, "assistant") && mm->channel &&
                   !strcmp(mm->channel, "analysis")) {
            // the reference replays an assistant message's reasoning_content
            // as its own turn: `<|start|>assistant to=self<|message|>` the
            // reasoning `<|eom|>`, before the answer or call it led to
            off = emit(out, cap, off, "<|start|>assistant to=self<|message|>%s<|eom|>",
                       mm->content, NULL);
        } else if (!strcmp(mm->role, "assistant")) {
            off = emit(out, cap, off, "<|start|>assistant to=%s<|message|>",
                       mm->name ? mm->name : "user", NULL);
            off = emit(out, cap, off, "%s<|eot|>", mm->content, NULL);
        } else if (!strcmp(mm->role, "tool") && mm->name) {
            off = emit(out, cap, off, "<|start|>tool %s<|message|>",
                       mm->name, NULL);
            off = emit(out, cap, off, "<tool_output name=\"%s\">\n",
                       mm->name, NULL);
            off = emit(out, cap, off, "%s\n</tool_output><|eot|>",
                       mm->content, NULL);
        } else {
            // user and anything else (a tool result arrives as its own
            // named role in the reference) render as a plain named turn
            off = emit(out, cap, off, "<|start|>%s<|message|>",
                       mm->role, NULL);
            off = emit(out, cap, off, "%s<|eot|>", mm->content, NULL);
        }
    }
    // The reference generation prompt is the bare header: the model then
    // chooses its recipient, opening ` to=self` when it wants a reasoning
    // turn. An explicit THINK_ON starts that self-addressed turn in the
    // prompt, which makes reasoning-before-tool deterministic. With tools,
    // THINK_OFF still leaves the recipient to the constrained header (it
    // cannot pin `user`, because a required tool must remain reachable).
    if (add_assistant) {
        bool have_tools = tools && tools->type == J_ARR && tools->n;
        int mode = thinking & THINK_MODE_MASK;   // effort bits ride above
        const char *head = mode == THINK_ON
                     ? "<|start|>assistant to=self<|message|>"
                     : mode == THINK_OFF && !have_tools
                     ? "<|start|>assistant to=user<|message|>"
                     : "<|start|>assistant";
        off = emit_raw(out, cap, off, "%s", head, NULL);
        st->reasoning_open = mode == THINK_ON;
        st->opener = mode == THINK_ON ? " to=self<|message|>" : NULL;
    }
    free(muse_line.s);
    free(muse_tail.s);
    return off;
}

// TMPL_MUSE15 on the chat surface: what render_muse15 refuses to write, named, so the request is answered 400 before
// anything renders (a failed render reads as out of memory). The shapes are the template's own: content a string,
// null or a list of part objects; no image or video part (the files are text trunks); reasoning, reasoning_content
// and recipient strings when set; each call's arguments a JSON object.
bool muse15_messages_check_ex(const jv *msgs, bool vision_ok, char *why, size_t cap) {
    for (int i = 0; msgs && msgs->type == J_ARR && i < msgs->n; i++) {
        const jv *m = msgs->items[i];
        if (m->type != J_OBJ) continue;   // the request validator answers for a message that is not an object
        const char *role = jv_str(jv_get((jv *)m, "role"), "");
        const jv *c = jv_get((jv *)m, "content");
        if (c && c->type != J_NULL && c->type != J_STR && c->type != J_ARR) {
            snprintf(why, cap, "messages[%d].content must be a string, null or a list of parts for this model's "
                     "template", i);
            return false;
        }
        for (int k = 0; c && c->type == J_ARR && k < c->n; k++) {
            const jv *p = c->items[k];
            const char *t = p->type == J_OBJ ? jv_str(jv_get((jv *)p, "type"), "") : NULL;
            if (!t) {
                snprintf(why, cap, "messages[%d].content[%d] must be an object for this model's template", i, k);
                return false;
            }
            const jv *tx = jv_get((jv *)p, "text");
            if ((!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text")) && tx &&
                tx->type != J_STR) {
                snprintf(why, cap, "messages[%d].content[%d].text must be a string", i, k);
                return false;
            }
            if (vision_ok && (!strcmp(role, "user") || !strcmp(role, "tool")) &&
                (!strcmp(t, "image") || !strcmp(t, "input_image") || !strcmp(t, "image_url"))) {
                continue;
            }
            if (!strcmp(t, "image") || !strcmp(t, "input_image") || !strcmp(t, "image_url") ||
                !strcmp(t, "video") || !strcmp(t, "input_video") || !strcmp(t, "video_url")) {
                snprintf(why, cap, "messages[%d].content[%d] is a %.32s part: this model has no image or video "
                         "encoder", i, k, t);
                return false;
            }
        }
        static const char *const strs[] = { "reasoning_content", "reasoning", "recipient" };
        for (int k = 0; k < 3; k++) {
            const jv *v = jv_get((jv *)m, strs[k]);
            if (m15_truthy(v) && v->type != J_STR) {
                snprintf(why, cap, "messages[%d].%s must be a string for this model's template", i, strs[k]);
                return false;
            }
        }
        const jv *calls = jv_get((jv *)m, "tool_calls");
        if (!m15_truthy(calls)) continue;
        if (calls->type != J_ARR) {
            snprintf(why, cap, "messages[%d].tool_calls must be a list", i);
            return false;
        }
        for (int k = 0; k < calls->n; k++) {
            const jv *fn = calls->items[k]->type == J_OBJ ? jv_get(calls->items[k], "function") : NULL;
            const char *name = fn && fn->type == J_OBJ ? jv_str(jv_get((jv *)fn, "name"), NULL) : NULL;
            jv *owned = NULL;
            bool valid_args = name && *name && m15_call_args(fn, &owned) != NULL;
            jv_free(owned);
            if (!name || !*name) {
                snprintf(why, cap, "messages[%d].tool_calls[%d].function.name must be a non-empty string", i, k);
                return false;
            }
            if (!valid_args) {
                snprintf(why, cap, "messages[%d].tool_calls[%d].function.arguments must be a JSON object for this "
                         "model's template", i, k);
                return false;
            }
        }
    }
    return true;
}

bool muse15_messages_check(const jv *msgs, char *why, size_t cap) {
    return muse15_messages_check_ex(msgs, false, why, cap);
}

// TMPL_MUSE15.
//
// Muse-Glimmer-1.5's own chat_template.jinja (meta-models/Muse-Glimmer-1.5-30B@4bc2b405; the three published GGUFs
// carry it byte for byte), read as written. One system turn opens every prompt, its parts joined by a blank line:
// the identity line, "Knowledge cutoff: 2026-02-28." (the cutoff_date kwarg), the current date, the first system or
// developer message as its instructions ("Reasoning effort" rewritten to "Reasoning strength" in four casings), the
// tool declarations, a json_schema line, "Reasoning strength: N." (reasoning_effort: low 8, medium 32, high 256,
// xhigh 512, the default; skipped when the instructions say "reasoning strength:") and the recipient guide. Caller
// text is escaped (m15_esc). An assistant turn's reasoning is a `to=self` turn ending <|eom|>, its text beside calls
// a `to=commentary` turn, and each call its own `to=NAME` turn; the last ends <|eom|> when another assistant message
// follows, else <|eot|>.
//
// The current-date line is written only for a caller's `current_date`: the reference falls back to strftime_now,
// a live wall-clock date that changes the prompt prefix at midnight and evicts the prefix cache, the call llama3,
// apertus, harmony and Muse-Glimmer-30B make (template-conformance-allowlist.json muse15/current-date). BOS is the
// tokenizer's (muse15/bos).
//
// chat_msg.source set (the chat surface): each message is read off the request itself -- content parts, reasoning
// or reasoning_content, tool_calls, tool_call_id, recipient, end_turn and timestamps, as the template reads them.
// Unset (the typed surfaces, the CLI): the flattened turns, a call turn's content already the atem chain
// (assistant_calls_render) and its reasoning a separate analysis message.
static bool m15_says_strength(const char *s) {
    static const char needle[] = "reasoning strength:";
    for (const char *q = s; q && *q; q++) {
        size_t i = 0;
        while (needle[i] && q[i] && tolower((unsigned char)q[i]) == needle[i]) i++;
        if (!needle[i]) return true;
    }
    return false;
}

static const char *m15_tool_name(const chat_msg *msgs, int n_msgs, const chat_msg *m) {
    const jv *src = m->source;
    if (!src) return m->name;
    const jv *nv = jv_get((jv *)src, "name");
    if (m15_truthy(nv)) return nv->type == J_STR ? nv->str : NULL;
    // the template: the function of the LAST call anywhere in the conversation with this tool_call_id; an id no
    // call carries names the turn itself. Runner's own resolution (a sole declared tool) answers before that.
    const char *tcid = jv_str(jv_get((jv *)src, "tool_call_id"), NULL);
    const char *found = NULL;
    for (int k = 0; tcid && k < n_msgs; k++) {
        const jv *calls = msgs[k].source ? jv_get((jv *)msgs[k].source, "tool_calls") : NULL;
        for (int c = 0; calls && calls->type == J_ARR && c < calls->n; c++) {
            const char *id = jv_str(jv_get(calls->items[c], "id"), NULL);
            if (id && !strcmp(id, tcid))
                found = jv_str(jv_get(jv_get(calls->items[c], "function"), "name"), NULL);
        }
    }
    if (found && *found) return found;
    if (m->name && *m->name) return m->name;
    return tcid && *tcid ? tcid : NULL;
}

static size_t render_muse15(const chat_msg *msgs, int n_msgs, bool add_assistant, int thinking,
                            const jv *tools, const jv *response_schema,
                            char *out, size_t cap, render_state *st) {
    const jv *kw = NULL;
    for (int i = 0; i < n_msgs && !kw; i++) kw = msgs[i].kwargs;
    const char *cutoff = "2026-02-28", *today = NULL;
    bool name_only = false;
    if (kw && kw->type == J_OBJ) {
        const jv *c = jv_get((jv *)kw, "cutoff_date");
        if (c && c->type == J_STR) cutoff = c->str;
        const jv *d = jv_get((jv *)kw, "current_date");
        if (m15_truthy(d) && d->type == J_STR) today = d->str;
        name_only = !strcmp(jv_str(jv_get((jv *)kw, "deferred_render_mode"), ""), "tool_name_only");
    }
    int eb = thinking & THINK_EFFORT_MASK;
    const char *strength = eb == THINK_EFFORT_LOW ? "8" : eb == THINK_EFFORT_MEDIUM ? "32"
                         : eb == MUSE15_EFFORT_HIGH ? "256" : "512";
    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    bool vis_ok = (thinking & THINK_VISION_OK) != 0;
    bool bad = false;
    sbuf b = {0}, instr = {0};
    int first = 0;
    if (n_msgs > 0 && (!strcmp(msgs[0].role, "system") || !strcmp(msgs[0].role, "developer"))) {
        if (msgs[0].source) m15_content(&instr, jv_get((jv *)msgs[0].source, "content"), false, &bad);
        else m15_esc_runs(&instr, msgs[0].content);
        m15_reasoning_words(&instr);
        first = 1;
    }
    pl_lit(&b, "<|start|>system<|message|>You are an open source large language model trained by Meta "
               "Superintelligence Labs\n\nKnowledge cutoff: ");
    sb_lit(&b, cutoff);
    pl_lit(&b, ".");
    if (today) {
        pl_lit(&b, "\n\nCurrent date: ");
        sb_lit(&b, today);
        pl_lit(&b, ".");
    }
    if (instr.n) {
        pl_lit(&b, "\n\n");
        sb_put(&b, instr.s, instr.n);
    }
    if (have_tools) {
        pl_lit(&b, "\n\n");
        if (!m15_tool_defs(&b, tools, name_only)) bad = true;
    }
    if (response_schema && response_schema->type == J_OBJ) {
        pl_lit(&b, "\n\nIn your final response to the user's latest message the output must adhere to the "
                   "following json schema: ");
        m15_tojson_esc(&b, response_schema);
    }
    if (!m15_says_strength(instr.s)) {
        pl_lit(&b, "\n\nReasoning strength: ");
        pl_lit(&b, strength);
        pl_lit(&b, ".");
    }
    pl_lit(&b, "\n\n");
    if (!m15_recipients(&b, tools)) bad = true;
    pl_lit(&b, "<|eot|>");
    if (instr.failed) bad = true;
    free(instr.s);
    for (int i = first; i < n_msgs && !bad; i++) {
        const chat_msg *m = &msgs[i];
        const jv *src = m->source;
        const char *role = m->role;
        const char *end_token = i + 1 < n_msgs && !strcmp(msgs[i + 1].role, role) ? "<|eom|>" : "<|eot|>";
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {
            pl_lit(&b, "<|start|>");
            pl_lit(&b, role);
            pl_lit(&b, "<|message|>");
            if (src) m15_content(&b, jv_get((jv *)src, "content"), false, &bad);
            else m15_esc_runs(&b, m->content);
            pl_lit(&b, "<|eot|>");
        } else if (!strcmp(role, "user")) {
            pl_lit(&b, "<|start|>user<|message|>");
            const jv *ts = src ? jv_get((jv *)src, "timestamp") : NULL;
            if (src && m15_truthy(jv_get((jv *)src, "render_timestamp")) && m15_truthy(ts) &&
                ts->type == J_STR) {
                pl_lit(&b, "[");
                m15_esc(&b, ts->str, 1);
                pl_lit(&b, "] ");
            }
            if (src) m15_content(&b, jv_get((jv *)src, "content"), vis_ok, &bad);
            else m15_esc_runs(&b, m->content);
            pl_lit(&b, "<|eot|>");
        } else if (!strcmp(role, "tool")) {
            const char *tname = m15_tool_name(msgs, n_msgs, m);
            if (!tname || !*tname) { bad = true; break; }
            pl_lit(&b, "<|start|>tool ");
            m15_esc(&b, tname, 1);
            pl_lit(&b, "<|message|><tool_output name=\"");
            m15_esc(&b, tname, 2);
            pl_lit(&b, "\">\n");
            if (src) m15_content(&b, jv_get((jv *)src, "content"), vis_ok, &bad);
            else m15_esc_runs(&b, m->content);
            pl_lit(&b, "\n</tool_output><|eot|>");
        } else if (!strcmp(role, "assistant") && !src) {
            if (m->channel && !strcmp(m->channel, "analysis")) {
                pl_lit(&b, "<|start|>assistant to=self<|message|>");
                m15_esc_runs(&b, m->content);
                pl_lit(&b, "<|eom|>");
            } else {
                pl_lit(&b, "<|start|>assistant to=");
                m15_esc(&b, m->name ? m->name : "user", 1);
                pl_lit(&b, "<|message|>");
                m15_esc_runs(&b, m->content);
                pl_lit(&b, m->name ? end_token : "<|eot|>");
            }
        } else if (!strcmp(role, "assistant")) {
            const jv *r = jv_get((jv *)src, "reasoning_content");
            if (!m15_truthy(r)) r = jv_get((jv *)src, "reasoning");
            bool has_r = m15_truthy(r);
            if (has_r && r->type != J_STR) { bad = true; break; }
            if (has_r) {
                pl_lit(&b, "<|start|>assistant to=self<|message|>");
                m15_esc(&b, r->str, 0);
                pl_lit(&b, "<|eom|>");
            }
            sbuf body = {0};
            m15_content(&body, jv_get((jv *)src, "content"), false, &bad);
            const jv *calls = jv_get((jv *)src, "tool_calls");
            if (m15_truthy(calls)) {
                if (calls->type != J_ARR) bad = true;
                if (!bad && body.n) {
                    pl_lit(&b, "<|start|>assistant to=commentary<|message|>");
                    sb_put(&b, body.s, body.n);
                    pl_lit(&b, "<|eom|>");
                }
                for (int c = 0; !bad && c < calls->n; c++) {
                    const char *name = jv_str(jv_get(jv_get(calls->items[c], "function"), "name"), NULL);
                    if (!name) { bad = true; break; }
                    pl_lit(&b, "<|start|>assistant to=");
                    m15_esc(&b, name, 1);
                    pl_lit(&b, "<|message|>");
                    if (!m15_atem(&b, calls->items[c])) { bad = true; break; }
                    pl_lit(&b, c + 1 == calls->n ? end_token : "<|eom|>");
                }
            } else if (body.n || !has_r) {
                const jv *rv = jv_get((jv *)src, "recipient");
                if (m15_truthy(rv) && rv->type != J_STR) bad = true;
                const char *rec = m15_truthy(rv) && rv->type == J_STR ? rv->str : "user";
                bool end_turn = false;
                if (!strcmp(rec, "user")) end_turn = true;
                else if (strcmp(rec, "self") && strcmp(rec, "commentary")) {
                    const jv *et = jv_get((jv *)src, "end_turn");
                    end_turn = et && et->type != J_NULL && m15_truthy(et);
                }
                pl_lit(&b, "<|start|>assistant to=");
                m15_esc(&b, rec, 1);
                pl_lit(&b, "<|message|>");
                sb_put(&b, body.s ? body.s : "", body.n);
                pl_lit(&b, end_turn ? "<|eot|>" : "<|eom|>");
            }
            if (body.failed) bad = true;
            free(body.s);
        }
        // any other role renders nothing, as in the template
    }
    if (bad || b.failed) { free(b.s); return SIZE_MAX; }
    size_t off = emit(out, cap, 0, "%s", b.s, NULL);
    free(b.s);
    // The generation prompt is the bare header, as the reference writes it: the model chooses its recipient. An
    // explicit THINK_ON opens the self-addressed turn, THINK_OFF with no tools the answer, as TMPL_MUSE does.
    if (add_assistant) {
        int mode = thinking & THINK_MODE_MASK;
        const char *head = mode == THINK_ON ? "<|start|>assistant to=self<|message|>"
                         : mode == THINK_OFF && !have_tools ? "<|start|>assistant to=user<|message|>"
                         : "<|start|>assistant";
        off = emit_raw(out, cap, off, "%s", head, NULL);
        st->reasoning_open = mode == THINK_ON;
        st->opener = mode == THINK_ON ? " to=self<|message|>" : NULL;
    }
    return off;
}

// TMPL_GRANITE and TMPL_GRANITE4.
static size_t render_granite(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // granite (reference: the model's OWN tokenizer.chat_template):
    // <|start_of_role|>ROLE<|end_of_role|>CONTENT<|end_of_text|>\n per
    // turn, assistant included. Granite 3.x defines another tool
    // protocol that is not rendered; its tools ride the generic
    // envelope, whose teaching turn arrives here as a system message.
    //
    // The 4.0-H / 4.1 templates (TMPL_GRANITE4) also define tools: the
    // declarations join the system turn (after the caller's text and a
    // blank line, or alone), a call is the Hermes JSON block the caller
    // already folded into the assistant content, and consecutive tool
    // results share one user turn of <tool_response> blocks.
    bool have_tools = tmpl == TMPL_GRANITE4 && tools &&
                      tools->type == J_ARR && tools->n > 0;
    int first = 0;
    if (have_tools) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit(out, cap, off, "<|start_of_role|>system<|end_of_role|>",
                   NULL, NULL);
        if (n_msgs > 0 && !strcmp(msgs[0].role, "system")) {
            off = emit(out, cap, off, "%s\n\n", msgs[0].content, NULL);
            first = 1;
        }
        off = emit(out, cap, off, "%s<|end_of_text|>\n", decl.s, NULL);
        free(decl.s);
    }
    for (int i = first; i < n_msgs; i++) {
        if (tmpl == TMPL_GRANITE4 && !strcmp(msgs[i].role, "tool")) {
            bool prev_tool = i > 0 && !strcmp(msgs[i - 1].role, "tool");
            bool next_tool = i + 1 < n_msgs &&
                             !strcmp(msgs[i + 1].role, "tool");
            if (!prev_tool)
                off = emit(out, cap, off,
                           "<|start_of_role|>user<|end_of_role|>", NULL, NULL);
            off = emit(out, cap, off,
                       "\n<tool_response>\n%s\n</tool_response>",
                       msgs[i].content, NULL);
            if (!next_tool)
                off = emit(out, cap, off, "<|end_of_text|>\n", NULL, NULL);
            continue;
        }
        off = emit(out, cap, off, "<|start_of_role|>%s<|end_of_role|>",
                   msgs[i].role, NULL);
        off = emit(out, cap, off, "%s<|end_of_text|>\n",
                   msgs[i].content, NULL);
    }
    if (add_assistant)
        off = emit(out, cap, off, "<|start_of_role|>assistant<|end_of_role|>",
                   NULL, NULL);
    return off;
}

// TMPL_GEMMA4_MAINLINE and TMPL_GEMMA4.
static size_t render_gemma4(int tmpl, const chat_msg *msgs, int n_msgs,
                            bool add_assistant, int thinking, const jv *tools,
                            char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // gemma4 (reference: llama.cpp models/templates/google-gemma-4-31B-it
    // .jinja): <|turn>role\n CONTENT <turn|>\n per turn, a native system
    // role (unlike gemma1-3), assistant role named "model"
    // Thinking is selected in the FIRST SYSTEM TURN, not at the
    // generation prompt: the model's own template (read from
    // tokenizer.chat_template on gemma-4-E2B, 2026-08-12) opens that turn
    // when `enable_thinking or tools or messages[0] is system/developer`
    // and injects `<|think|>` at the very top of it, above any system
    // text. `<|think|>` is a real token in that vocabulary. With no
    // system message the turn is created anyway, carrying only the
    // marker — which is why this cannot be folded into the loop below.
    // (A `developer` first message is rendered as its own turn here, as
    // it always has been; the template folds it into the system turn.
    // That divergence predates this path and is untouched by it.)
    //
    // TOOLS open that same turn, on the same `or`, and their declarations
    // go inside it: after the system text, before <turn|>. That is why
    // this block also runs with thinking off -- with tools declared and no
    // thinking, the reference still emits one system turn and runner used
    // to emit a SEPARATE prepended turn carrying its generic JSON envelope
    // instead (+88 tokens on every gemma4 tool prompt, and a protocol the
    // model was never trained on). With no tools and no thinking the turn
    // is left to the loop below, which renders it identically.
    bool g4_tools = tools && tools->type == J_ARR && tools->n;
    int g4_first = 0;
    bool g4_think = (thinking & THINK_MODE_MASK) == THINK_ON;
    if (g4_think || g4_tools) {
        off = emit(out, cap, off, "<|turn>system\n", NULL, NULL);
        if (g4_think)
            off = emit(out, cap, off, "<|think|>\n", NULL, NULL);
        if (n_msgs > 0 && !strcmp(msgs[0].role, "system")) {
            off = emit(out, cap, off, "%s", msgs[0].content, NULL);
            g4_first = 1;
        }
        if (g4_tools) {
            sbuf decls = {0};
            g4_render_tool_defs(tools, &decls);
            if (decls.failed) { free(decls.s); return SIZE_MAX; }
            if (decls.s) off = emit(out, cap, off, "%s", decls.s, NULL);
            free(decls.s);
        }
        off = emit(out, cap, off, "<turn|>\n", NULL, NULL);
    }
    // Consecutive assistant messages are ONE model turn, not two. The
    // reference suppresses BOTH ends of the framing:
    //
    //   {%- set continue_same_model_turn =
    //         (role == 'model' and ns.prev_non_tool_role == 'assistant') -%}
    //   {%- if not continue_same_model_turn -%}
    //       {{- '<|turn>' + role + '\n' }}
    //   {%- endif -%}
    //   ... {%- set continues_into_next = (role == 'model'
    //         and next_nt.role == 'assistant' and ...) -%}
    //
    // so the contents are concatenated with NO separator. Emitting
    // <turn|>\n<|turn>model\n between them handed the model a turn
    // boundary its own template never produces, and cost 5 extra tokens
    // on gemma-4-E2B's vocabulary.
    //
    // The continuation is for the MODEL role only -- the reference gates it
    // on `role == 'model'` -- so consecutive USER turns still get one
    // <|turn>user each.
    //
    // Adjacency is the reference's PREVIOUS NON-TOOL role, not msgs[i-1].
    // It was direct adjacency until 2026-08-14, because runner rendered a
    // `tool` message as its own <|turn>tool turn and skipping over one
    // would have left that turn unbalanced. The tool result is now a
    // <|tool_response> block inside the open model turn, which is what the
    // reference does, so the reason for the narrower rule is gone and the
    // merge widens to match:
    //
    //   {%- set continue_same_model_turn =
    //         (role == 'model' and ns.prev_non_tool_role == 'assistant') -%}
    //   ...
    //   {%- set ns.prev_non_tool_role = message['role'] -%}   (non-tool only)
    //
    // Without the widening, the answer that follows a tool result opened a
    // second model turn where the reference continues the first.
    //
    // `tool` messages are not iterated at all. The reference's loop body is
    // wrapped in `{%- if message['role'] != 'tool' -%}`, and it renders the
    // results by forward-scanning from the assistant turn that made the
    // calls (below). A tool message no such turn claims is therefore
    // DROPPED, exactly as the reference drops it.
    //
    // g4_prev is the reference's ns.prev_message_type, which the generation
    // prompt reads: 0 = neither, 1 = 'tool_call', 2 = 'tool_response'.
    int g4_prev = 0;
    const char *prev_non_tool = NULL;
    for (int i = g4_first; i < n_msgs; i++) {
        if (!strcmp(msgs[i].role, "tool")) continue;
        g4_prev = 0;
        bool asst = !strcmp(msgs[i].role, "assistant");
        const char *role = asst ? "model" : msgs[i].role;
        bool merge_prev = asst && prev_non_tool &&
                          !strcmp(prev_non_tool, "assistant");
        if (!merge_prev)
            off = emit(out, cap, off, "<|turn>%s\n", role, NULL);
        // calls first, then the results they collected, then the text.
        // gemma4-bolt writes the text BEFORE the calls instead (its
        // `{%- if role == 'model' and message.get('tool_calls') -%}
        // {{- captured_content -}}`), and nothing after the results: what
        // follows them below is then empty, so the close sees no content,
        // which is the publisher's fix (has_content is false for a model
        // turn with calls) and leaves the turn open after a tool response.
        const char *body = msgs[i].content;
        const char *calls_at = tmpl == TMPL_GEMMA4_BOLT ? g4_calls_start(body)
                                                        : body;
        const char *calls_end = calls_at ? g4_calls_end(calls_at) : NULL;
        const char *text = calls_end ? calls_end : body;
        if (calls_end) {
            if (calls_at > body)
                off = emit_n(out, cap, off, body, (size_t)(calls_at - body));
            off = emit_n(out, cap, off, calls_at,
                         (size_t)(calls_end - calls_at));
            g4_prev = 1;
        }
        bool tr = false;
        for (int k = i + 1; calls_end && k < n_msgs &&
                            !strcmp(msgs[k].role, "tool"); k++) {
            off = emit(out, cap, off,
                       "<|tool_response>response:%s{value:<|\"|>",
                       msgs[k].name ? msgs[k].name : "unknown", NULL);
            off = emit(out, cap, off, "%s<|\"|>}<tool_response|>",
                       msgs[k].content, NULL);
            tr = true;
            g4_prev = 2;
        }
        off = emit(out, cap, off, "%s", text, NULL);
        // the reference's three-way close, in its own order
        const char *next_non_tool = NULL;
        for (int k = i + 1; k < n_msgs; k++)
            if (strcmp(msgs[k].role, "tool")) {
                next_non_tool = msgs[k].role;
                break;
            }
        bool continues = asst && next_non_tool &&
                         !strcmp(next_non_tool, "assistant") &&
                         (!calls_end || tr);
        if (g4_prev == 1 && !tr)
            off = emit(out, cap, off, "<|tool_response>", NULL, NULL);
        else if (continues)
            ;  // the next assistant message continues this turn
        else if (!(tr && !g4_has_text(text) && !next_non_tool))
            off = emit(out, cap, off, "<turn|>\n", NULL, NULL);
        prev_non_tool = msgs[i].role;
    }
    // Generation prompt, read from the MODEL'S OWN chat template
    // (gguf tokenizer.chat_template on gemma-4-E2B), not from a summary
    // of llama.cpp's copy:
    //
    //   {%- if add_generation_prompt -%}
    //     {%- if ns.prev_message_type != 'tool_response'
    //            and ns.prev_message_type != 'tool_call' -%}
    //         {{- '<|turn>model\n' -}}
    //     {%- elif ns.prev_message_type == 'tool_response'
    //              and enable_thinking -%}
    //         {{- '<|channel>thought\n' -}}
    //     {%- endif -%}
    //   {%- endif -%}
    //
    // There is NO empty-thought-block pre-seed here, in either thinking
    // mode. On 2026-08-08 this code grew one — `<|channel>thought\n`
    // immediately closed by `<channel|>` — from a web summary of the
    // llama.cpp template rather than the model's own. That construct
    // exists in the real template only when re-rendering a PRIOR
    // assistant message that actually contained thinking text; handing it
    // to the model as an empty block at generation time is a state it was
    // never trained on. Measured cost: gemma-4-E2B's planning score fell
    // 0.575 -> 0.300 and it emitted raw reasoning prose as its visible
    // answer. The original unconditional `<|turn>model\n` was right.
    //
    // Thinking is not selected HERE for this family — it was selected in
    // the first system turn above, which is where the template puts it.
    if (add_assistant) {
        // g4_prev is ns.prev_message_type, so the three branches are the
        // template's three branches. It used to be approximated by "the
        // last message is a `tool` message", which is a different question:
        // it answered yes for a tool message no assistant turn claims (the
        // reference drops those and emits the ordinary header) and no for
        // an assistant turn whose calls have no results yet (the reference
        // leaves prev_message_type == 'tool_call' and emits nothing).
        if (g4_prev == 0) {
            off = emit(out, cap, off, "<|turn>model\n", NULL, NULL);
            // The ONE mainline/E-series divergence. The mainline template
            // follows the header with `{%- if not enable_thinking -%}
            // {{- '<|channel>thought\n<channel|>' -}}{%- endif -%}`, and
            // enable_thinking defaults false -- so THINK_DEFAULT and
            // THINK_OFF both pre-seed the empty CLOSED thought block,
            // THINK_ON does not. The block is closed, so the model starts
            // OUTSIDE reasoning (completion.c's primed-think probe keys on
            // the OPEN form and correctly does not fire here). The E-series
            // omits this entirely: emitting it there cost E2B planning
            // 0.650 -> 0.250 (reasoning-leak), verified 2026-08-19 against
            // all three real templates.
            if (tmpl == TMPL_GEMMA4_MAINLINE && !g4_think)
                off = emit(out, cap, off, "<|channel>thought\n<channel|>",
                           NULL, NULL);
        }
        else if (g4_prev == 2 && g4_think) {
            off = emit(out, cap, off, "<|channel>thought\n", NULL, NULL);
            st->reasoning_open = true;
            st->opener = "<|channel>thought\n";
        }
        // prev was a tool response and thinking is off, or a call still
        // awaiting its result: emit nothing, which is what the template
        // does and what the unconditional header used to get wrong.
    }
    return off;
}

// TMPL_GEMMA.
static size_t render_gemma(int tmpl, const chat_msg *msgs, int n_msgs,
                           bool add_assistant, int thinking, const jv *tools,
                           char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // gemma has no system role: fold a system message into the first
    // user turn; the assistant role is named "model"
    const char *gsys = NULL;
    int g_lead; bool g_oom;
    char *g_joined = leading_system_join(msgs, n_msgs, &g_lead, &g_oom);
    if (g_oom) return SIZE_MAX;
    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        if (!strcmp(m->role, "system")) {
            gsys = i < g_lead && g_joined ? g_joined : m->content;
            continue;
        }
        const char *role = !strcmp(m->role, "assistant") ? "model" : m->role;
        if (gsys && !strcmp(m->role, "user")) {
            off = emit(out, cap, off, "<start_of_turn>%s\n%s\n\n", role, gsys);
            off = emit(out, cap, off, "%s<end_of_turn>\n", m->content, NULL);
            gsys = NULL;
        } else {
            off = emit(out, cap, off, "<start_of_turn>%s\n", role, NULL);
            off = emit(out, cap, off, "%s<end_of_turn>\n", m->content, NULL);
        }
    }
    if (add_assistant)
        off = emit(out, cap, off, "<start_of_turn>model\n", NULL, NULL);
    free(g_joined);
    return off;
}

// TMPL_LLAMA2 and TMPL_LLAMA2_FALLBACK.
static size_t render_llama2(int tmpl, const chat_msg *msgs, int n_msgs,
                            bool add_assistant, int thinking, const jv *tools,
                            char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // Reference (unsloth/llama-2-7b-chat tokenizer_config.json):
    //   user      bos_token + '[INST] ' + content.strip() + ' [/INST]'
    //   assistant ' ' + content.strip() + ' ' + eos_token
    // with an initial system message folded into the FIRST user turn as
    // '<<SYS>>\n' + system + '\n<</SYS>>\n\n' + content, before the strip.
    //
    // Two things runner got wrong until 2026-08-15, both measured by the
    // conformance gate:
    //
    //   * `.strip()` was not applied. With an empty user turn the folded
    //     content kept its trailing "\n\n", so `<</SYS>>\n\n [/INST]`
    //     went out where the reference writes `<</SYS>> [/INST]` -- two
    //     tokens the model never saw there.
    //   * BOS is on EVERY user turn, not just the first. The leading one
    //     comes from the tokenizer (hence the gate's strip-bos
    //     allowlist), but turns 2+ begin without the sequence-restart
    //     token the model was trained to see at each instruction
    //     boundary. So a multi-turn Llama-2 prompt reads `</s><s>[INST]`
    //     in the reference and `</s>[INST]` here.
    //
    // The literal `<s>` is emitted ONLY for a recognised Llama-2.
    // tok_encode matches specials at any offset, so mid-prompt it becomes
    // the BOS id -- but in a vocabulary that has no `<s>` special it would
    // tokenize as the characters `<`, `s`, `>`, which is worse than the
    // token being absent. TMPL_LLAMA2_FALLBACK is the id every
    // unrecognised model lands on, and it renders the same markup without
    // that literal.
    const bool real_llama2 = tmpl == TMPL_LLAMA2;
    const char *sys = NULL;
    int user_turns = 0;
    int l_lead; bool l_oom;
    char *l_joined = leading_system_join(msgs, n_msgs, &l_lead, &l_oom);
    if (l_oom) return SIZE_MAX;
    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        if (!strcmp(m->role, "system")) {
            sys = i < l_lead && l_joined ? l_joined : m->content;
            continue;
        }
        if (!strcmp(m->role, "user")) {
            sbuf c = {0};
            if (sys) {
                sb_lit(&c, "<<SYS>>\n");    // text in this vocabulary; the turn is trimmed after assembly
                sb_put(&c, sys, strlen(sys));
                sb_lit(&c, "\n<</SYS>>\n\n");
                sys = NULL;
            }
            sb_put(&c, m->content, strlen(m->content));
            if (c.failed) { free(c.s); free(l_joined); return SIZE_MAX; }
            const char *b = c.s ? c.s : "";
            const char *e = b + (c.s ? c.n : 0);
            b = trim_left(b, e);
            e = trim_right(b, e);
            if (real_llama2 && user_turns) off = emit(out, cap, off, "<s>", NULL, NULL);
            user_turns++;
            off = emit(out, cap, off, "[INST] ", NULL, NULL);
            off = emit_n(out, cap, off, b, (size_t)(e - b));
            off = emit(out, cap, off, " [/INST]", NULL, NULL);
            free(c.s);
        } else { // assistant
            const char *b = m->content, *e = b + strlen(b);
            b = trim_left(b, e);
            e = trim_right(b, e);
            off = emit(out, cap, off, " ", NULL, NULL);
            off = emit_n(out, cap, off, b, (size_t)(e - b));
            off = emit(out, cap, off, " </s>", NULL, NULL);
        }
    }
    free(l_joined);
    return off;
}

// TMPL_MISTRAL, TMPL_MISTRAL_V1 and TMPL_MISTRAL_NEMO.
static size_t render_mistral(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    size_t off = 0;
    // Three framings, one loop. Until 2026-08-14 there was no loop at all
    // for Mistral: it fell through llama-2's case with the <<SYS>> block
    // swapped out, which produced a FOURTH framing matching no Mistral
    // checkpoint (see template.h). Each of the three below is the bytes
    // its own checkpoint's chat_template renders, verified by running that
    // template through jinja rather than by reading runner's output back.
    //
    //   v0.1 / v0.2      ' [INST] ' sys '\n\n' user ' [/INST]'  first turn
    //                    ' ' assistant '</s>'
    //   v0.3 / Small     '[INST] '  ... user '[/INST]'          LAST turn
    //                    ' ' trim(assistant) '</s>'
    //   Nemo-2407        '[INST]'   ... user '[/INST]'          LAST turn
    //                    assistant '</s>'
    //
    // The v0.3 assistant turn is `" " + content|trim + eos_token`; the
    // other two do not trim. That is the reference's own filter, not a
    // tidy-up added here.
    const bool v1   = tmpl == TMPL_MISTRAL_V1;
    const bool nemo = tmpl == TMPL_MISTRAL_NEMO;
    const char *open  = v1 ? " [INST] " : nemo ? "[INST]" : "[INST] ";
    const char *close = v1 ? " [/INST]" : "[/INST]";

    // Which user turn carries the system text. v0.1/v0.2 put it on the
    // first user turn after the system message; v0.3 and Nemo on the last.
    //
    // DELIBERATE DEVIATION, and the only one: the v0.3 and Nemo references
    // fold on `loop.last`, so they attach the system text only when the
    // final message is a user turn -- a conversation ending in a tool
    // result or an assistant turn (a prefill or continuation) renders
    // with the caller's system prompt silently dropped. Runner attaches it
    // to the last USER turn instead, as mistral-common's own encoder does.
    // Every conversation that ends with a user turn renders
    // byte-identically to the reference; the tool-result and prefill
    // shapes differ by keeping a system prompt the caller sent rather
    // than discarding it.
    const char *sys = NULL;
    int sys_at = -1, fold_at = -1;
    for (int i = 0; i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "system")) {
            sys = msgs[i].content;
            sys_at = i;
        }
    int m_lead; bool m_oom;
    char *m_joined = leading_system_join(msgs, n_msgs, &m_lead, &m_oom);
    if (m_oom) return SIZE_MAX;
    if (m_joined && sys_at == m_lead - 1) sys = m_joined;
    for (int i = sys_at + 1; sys && i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "user")) {
            fold_at = i;
            if (v1) break;
        }
    // v0.3 and Nemo declare tools in a block right before the LAST user
    // turn (the reference's `message == user_messages[-1]`).
    int last_user = -1;
    for (int i = 0; i < n_msgs; i++)
        if (!strcmp(msgs[i].role, "user")) last_user = i;
    sbuf decl = {0};
    if (!v1 && tools && tools->type == J_ARR && tools->n > 0) {
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); free(m_joined); return SIZE_MAX; }
    }

    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        if (!strcmp(m->role, "system")) continue;
        if (!v1 && (builder_starts(m->content, "[TOOL_CALLS]") ||
                    builder_starts(m->content, "[TOOL_RESULTS]"))) {
            // a native call turn (assistant_calls_render) or result
            // block (tool_result_wrap): no leading space, no trim; a
            // call turn ends with the eos
            off = emit(out, cap, off, "%s", m->content, NULL);
            if (builder_starts(m->content, "[TOOL_CALLS]"))
                off = emit_raw(out, cap, off, "</s>", NULL, NULL);
            continue;
        }
        if (!strcmp(m->role, "user")) {
            if (i == last_user && decl.s)
                off = emit(out, cap, off, "%s", decl.s, NULL);
            if (i == fold_at) {
                // no <<SYS>> block anywhere in this family: its template
                // accepts only user and assistant, so the system text
                // leads the turn's content
                off = emit_raw(out, cap, off, "%s", open, NULL);
                off = emit(out, cap, off, "%s", sys, NULL);
                off = emit(out, cap, off, "\n\n%s", m->content, NULL);
            } else {
                off = emit_raw(out, cap, off, "%s", open, NULL);
                off = emit(out, cap, off, "%s", m->content, NULL);
            }
            off = emit_raw(out, cap, off, "%s", close, NULL);
        } else { // assistant
            off = emit_trimmed(out, cap, off, nemo ? "" : " ", m->content,
                               tmpl == TMPL_MISTRAL, "</s>");
        }
    }
    free(decl.s);
    free(m_joined);
    return off;
}

// TMPL_MISTRAL_SYS, the template mistral3's GGUFs embed (Ministral 3 2512,
// its 7,753 bytes in mistralai/Ministral-3-3B-Instruct-2512-GGUF):
//
//   [SYSTEM_PROMPT]system[/SYSTEM_PROMPT]           the leading system text,
//                                                   or the template's default
//   [AVAILABLE_TOOLS]tools|tojson[/AVAILABLE_TOOLS] when tools are declared
//   [INST]user[/INST]
//   assistant text, [TOOL_CALLS]name[ARGS]args per call, then </s>
//   [TOOL_RESULTS]result[/TOOL_RESULTS]
//
// No space anywhere, no trim, no generation prompt: the assistant writes
// right after `[/INST]` or `[/TOOL_RESULTS]`. BOS is the tokenizer's. The
// default system text arrives as a system message (template_default_system),
// so the renderer only frames what it is given. Calls and results come
// pre-rendered (tool_history_render_for, tool_result_wrap_id).
static size_t render_mistral_sys(int tmpl, const chat_msg *msgs, int n_msgs,
                                 bool add_assistant, int thinking, const jv *tools,
                                 char *out, size_t cap, render_state *st) {
    (void)add_assistant; (void)thinking; (void)st;
    size_t off = 0;
    int lead; bool oom;
    char *joined = leading_system_join(msgs, n_msgs, &lead, &oom);
    if (oom) return SIZE_MAX;
    int i = 0;
    if (lead > 0) {
        off = emit_raw(out, cap, off, "[SYSTEM_PROMPT]", NULL, NULL);
        off = emit(out, cap, off, "%s", joined ? joined : msgs[0].content, NULL);
        off = emit_raw(out, cap, off, "[/SYSTEM_PROMPT]", NULL, NULL);
        i = lead;
    }
    free(joined);
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        if (decl.s) off = emit(out, cap, off, "%s", decl.s, NULL);
        free(decl.s);
    }
    for (; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        if (!strcmp(m->role, "system")) continue;   // template_roles_valid refuses one here
        if (!strcmp(m->role, "user")) {
            off = emit_raw(out, cap, off, "[INST]", NULL, NULL);
            off = emit(out, cap, off, "%s", m->content, NULL);
            off = emit_raw(out, cap, off, "[/INST]", NULL, NULL);
        } else if (!strcmp(m->role, "assistant")) {
            off = emit(out, cap, off, "%s", m->content, NULL);
            off = emit_raw(out, cap, off, "</s>", NULL, NULL);
        } else {
            // a tool result, already [TOOL_RESULTS]...[/TOOL_RESULTS]
            off = emit(out, cap, off, "%s", m->content, NULL);
        }
    }
    return off;
}

static bool msv15_msg_text(const chat_msg *m, sbuf *b) {
    if (m->source) {
        jv *c = jv_get((jv *)m->source, "content");
        if (c && c->type == J_STR) {
            sb_put(b, c->str, strlen(c->str));
        } else if (c && c->type == J_ARR) {
            for (int k = 0; k < c->n; k++) {
                jv *part = c->items[k];
                const char *tp = jv_str(jv_get(part, "type"), "");
                const char *tx = jv_str(jv_get(part, "text"), NULL);
                if (!strcmp(tp, "text") && tx) sb_put(b, tx, strlen(tx));
            }
        }
    } else if (m->content) {
        sb_put(b, m->content, strlen(m->content));
    }
    return !b->failed;
}

// TMPL_MISTRAL_V15 (Mistral Tekken v15 / NemoChonk-Nano-95B-A7B-Preview):
//   [SYSTEM_PROMPT]system[/SYSTEM_PROMPT]                     when leading system exists
//   [AVAILABLE_TOOLS]tools|tojson[/AVAILABLE_TOOLS]           when tools declared
//   [MODEL_SETTINGS]{"reasoning_effort": "<level>"}[/MODEL_SETTINGS]
//   [INST]user[/INST]
//   ([THINK]thought[/THINK]) assistant text ([TOOL_CALLS]name[ARGS]args)* </s>
//   [TOOL_RESULTS]result[/TOOL_RESULTS]
// Default reasoning_effort is "high" (overriding third-party templates that
// defaulted to "low"). No forced [THINK] opener is appended after [/INST] or
// [/TOOL_RESULTS]; BOS is prepended once by the tokenizer.
static size_t kimi_k3_emit_attr(char *out, size_t cap, size_t off, const char *key, const char *val) {
    off = emit(out, cap, off, " %s=\"", key, NULL);
    for (const char *p = val ? val : ""; *p; p++) {
        if (*p == '&')      off = emit(out, cap, off, "&amp;", NULL, NULL);
        else if (*p == '"') off = emit(out, cap, off, "&quot;", NULL, NULL);
        else { char ch[2] = { *p, 0 }; off = emit(out, cap, off, "%s", ch, NULL); }
    }
    off = emit(out, cap, off, "\"", NULL, NULL);
    return off;
}
static const char *kimi_k3_xtml_type(const jv *v) {
    if (!v || v->type == J_NULL) return "null";
    if (v->type == J_BOOL) return "boolean";
    if (v->type == J_NUM)  return "number";
    if (v->type == J_STR)  return "string";
    if (v->type == J_OBJ)  return "object";
    return "array";
}
static jv *kimi_k3_deep_sort(const jv *v) {
    if (!v) return NULL;
    if (v->type == J_ARR) {
        jv *a = calloc(1, sizeof *a);
        if (!a) return NULL;
        a->type = J_ARR;
        if (v->n > 0) {
            a->items = calloc((size_t)v->n, sizeof *a->items);
            if (!a->items) { free(a); return NULL; }
            a->n = v->n;
            for (int i = 0; i < v->n; i++) {
                a->items[i] = kimi_k3_deep_sort(v->items[i]);
                if (!a->items[i]) { jv_free(a); return NULL; }
            }
        }
        return a;
    }
    if (v->type == J_OBJ) {
        jv *o = calloc(1, sizeof *o);
        if (!o) return NULL;
        o->type = J_OBJ;
        if (v->n > 0) {
            int *ord = malloc((size_t)v->n * sizeof *ord);
            o->keys  = calloc((size_t)v->n, sizeof *o->keys);
            o->items = calloc((size_t)v->n, sizeof *o->items);
            if (!ord || !o->keys || !o->items) {
                free(ord); free(o->keys); free(o->items); free(o); return NULL;
            }
            for (int i = 0; i < v->n; i++) ord[i] = i;
            for (int i = 1; i < v->n; i++) {
                int ki = ord[i], j = i - 1;
                while (j >= 0 && strcmp(v->keys[ord[j]], v->keys[ki]) > 0) {
                    ord[j + 1] = ord[j]; j--;
                }
                ord[j + 1] = ki;
            }
            o->n = v->n;
            for (int i = 0; i < v->n; i++) {
                size_t kl = strlen(v->keys[ord[i]]) + 1;
                o->keys[i] = malloc(kl); if (o->keys[i]) memcpy(o->keys[i], v->keys[ord[i]], kl);
                o->items[i] = kimi_k3_deep_sort(v->items[ord[i]]);
                if (!o->keys[i] || !o->items[i]) { free(ord); jv_free(o); return NULL; }
            }
            free(ord);
        }
        return o;
    }
    sbuf tmp = {0};
    jv_dump(v, &tmp);
    jv *cp = tmp.failed || !tmp.s ? NULL : json_parse(tmp.s, tmp.n);
    free(tmp.s); return cp;
}

static bool kimi_k3_emit_text(char *out, size_t cap, size_t *off_io,
                              const char *txt, size_t len, bool vis_ok) {
    if (!txt || len == 0 || len >= ((size_t)1 << 48)) return true;
    const char *ph = "<|kimi_image_placeholder|>";
    const size_t ph_len = 26u;
    if (!vis_ok) {
        if (txt[len] == '\0') {
            *off_io = emit(out, cap, *off_io, "%s", txt, NULL);
            return true;
        }
        sbuf sb = {0};
        sb_put(&sb, txt, len);
        if (sb.failed) { free(sb.s); return false; }
        *off_io = emit(out, cap, *off_io, "%s", sb.s ? sb.s : "", NULL);
        free(sb.s);
        return true;
    }
    size_t pos = 0;
    while (pos < len) {
        size_t rem = len - pos;
        size_t rel = rem;
        if (rem >= ph_len) {
            for (size_t j = 0; j <= rem - ph_len; j++) {
                if (!memcmp(txt + pos + j, ph, ph_len)) { rel = j; break; }
            }
        }
        if (rel > 0) {
            if (pos + rel == len && txt[len] == '\0') {
                *off_io = emit(out, cap, *off_io, "%s", txt + pos, NULL);
            } else {
                sbuf sb = {0};
                sb_put(&sb, txt + pos, rel);
                if (sb.failed) { free(sb.s); return false; }
                *off_io = emit(out, cap, *off_io, "%s", sb.s ? sb.s : "", NULL);
                free(sb.s);
            }
        }
        if (rel < rem) {
            *off_io = emit_raw(out, cap, *off_io, "<|media_pad|>", NULL, NULL);
            pos += rel + ph_len;
        } else {
            break;
        }
    }
    return true;
}

static bool kimi_k3_emit_msg_body(char *out, size_t cap, size_t *off_io,
                                  const chat_msg *m, bool vis_ok) {
    jv *uc = m->source ? jv_get((jv *)m->source, "content") : NULL;
    if (uc && uc->type == J_ARR) {
        sbuf run = {0};
        for (int k = 0; k < uc->n; k++) {
            jv *part = uc->items[k];
            const char *tp = jv_str(jv_get(part, "type"), "");
            if (!strcmp(tp, "text") || !strcmp(tp, "input_text") || !strcmp(tp, "output_text")) {
                const char *tx = jv_str(jv_get(part, "text"), NULL);
                if (tx && *tx) sb_put(&run, tx, strlen(tx));
                if (run.failed) { free(run.s); return false; }
            } else if (vis_ok && (!strcmp(tp, "image") || !strcmp(tp, "input_image") || !strcmp(tp, "image_url"))) {
                if (run.n > 0) {
                    bool ok = kimi_k3_emit_text(out, cap, off_io, run.s, run.n, vis_ok);
                    free(run.s);
                    memset(&run, 0, sizeof run);
                    if (!ok) return false;
                }
                *off_io = emit_raw(out, cap, *off_io, "<|media_pad|>", NULL, NULL);
            }
        }
        if (run.n > 0) {
            bool ok = kimi_k3_emit_text(out, cap, off_io, run.s, run.n, vis_ok);
            free(run.s);
            if (!ok) return false;
        } else {
            free(run.s);
        }
        return true;
    }
    const char *c = m->content ? m->content : "";
    if (uc && uc->type == J_STR) c = uc->str;
    else if (m->source && (!uc || uc->type == J_NULL)) c = "";
    return kimi_k3_emit_text(out, cap, off_io, c, strlen(c), vis_ok);
}

static size_t render_kimi_k3(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking, const jv *tools,
                             char *out, size_t cap, render_state *st) {
    (void)tmpl;
    size_t off = 0;
    bool think_on = (thinking & THINK_MODE_MASK) != THINK_OFF;
    bool vis_ok   = (thinking & THINK_VISION_OK) != 0;

    if (tools && tools->type == J_ARR && tools->n > 0) {
        jv *sorted = kimi_k3_deep_sort(tools);
        if (!sorted) return SIZE_MAX;
        sbuf decl = {0};
        jv_dump(sorted, &decl); jv_free(sorted);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
        off = emit(out, cap, off, "message role=\"system\" type=\"tool-declare\"", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
        off = emit(out, cap, off,
                   "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n%s\n```",
                   decl.s ? decl.s : "[]", NULL);
        off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
        off = emit(out, cap, off, "message", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|><|end_of_msg|>", NULL, NULL);
        free(decl.s);
    }

    int eff = thinking & THINK_EFFORT_MASK;
    if (eff == 0) eff = MISTRAL_V15_EFFORT_MAX;
    if (think_on) {
        const char *lvl = eff == MISTRAL_V15_EFFORT_LOW ? "low"
                        : eff == MISTRAL_V15_EFFORT_HIGH ? "high" : "max";
        off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
        off = emit(out, cap, off, "message role=\"system\" type=\"thinking-effort\"", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
        off = emit(out, cap, off,
                   "`thinking_effort` guides on how much to think in your thinking channel "
                   "(not including the response channel), supported values include `low`, "
                   "`medium`, `high`, and `max`.\nNow the system is invoked with "
                   "`thinking_effort=%s`.", lvl, NULL);
        off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
        off = emit(out, cap, off, "message", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|><|end_of_msg|>", NULL, NULL);
    }

    int tool_seq = 0;
    const jv *last_calls = NULL;
    for (int i = 0; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        const char *role = m->role ? m->role : "user";
        const char *mname = (m->name && m->name[0]) ? m->name
                          : (m->source ? jv_str(jv_get((jv *)m->source, "name"), NULL) : NULL);
        if (!strcmp(role, "user") || !strcmp(role, "system")) {
            off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
            off = emit(out, cap, off, "message", NULL, NULL);
            off = kimi_k3_emit_attr(out, cap, off, "role", role);
            if (mname && mname[0]) off = kimi_k3_emit_attr(out, cap, off, "name", mname);
            off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
            if (!kimi_k3_emit_msg_body(out, cap, &off, m, vis_ok && !strcmp(role, "user")))
                return SIZE_MAX;
            off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
            off = emit(out, cap, off, "message", NULL, NULL);
            off = emit_raw(out, cap, off, "<|sep|><|end_of_msg|>", NULL, NULL);
        } else if (!strcmp(role, "tool")) {
            tool_seq++;
            const char *tname = (m->source ? jv_str(jv_get((jv *)m->source, "tool"), NULL) : NULL);
            if (!tname || !tname[0]) tname = mname;
            if ((!tname || !tname[0]) && last_calls && last_calls->type == J_ARR) {
                const char *cid = m->source ? jv_str(jv_get((jv *)m->source, "tool_call_id"), NULL) : NULL;
                if (cid && cid[0]) {
                    for (int ci = 0; ci < last_calls->n; ci++) {
                        const char *tid = jv_str(jv_get(last_calls->items[ci], "id"), NULL);
                        if (tid && !strcmp(tid, cid)) {
                            tname = jv_str(jv_get(jv_get(last_calls->items[ci], "function"), "name"), NULL);
                            break;
                        }
                    }
                }
                if ((!tname || !tname[0]) && tool_seq - 1 < last_calls->n)
                    tname = jv_str(jv_get(jv_get(last_calls->items[tool_seq - 1], "function"), "name"), NULL);
            }
            if (!tname || !tname[0]) tname = "tool";
            char idx_s[16];
            snprintf(idx_s, sizeof idx_s, "%d", tool_seq);
            off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
            off = emit(out, cap, off, "message role=\"tool\"", NULL, NULL);
            off = kimi_k3_emit_attr(out, cap, off, "tool", tname);
            off = kimi_k3_emit_attr(out, cap, off, "index", idx_s);
            off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
            if (!kimi_k3_emit_msg_body(out, cap, &off, m, vis_ok))
                return SIZE_MAX;
            off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
            off = emit(out, cap, off, "message", NULL, NULL);
            off = emit_raw(out, cap, off, "<|sep|><|end_of_msg|>", NULL, NULL);
        } else if (!strcmp(role, "assistant")) {
            tool_seq = 0;
            last_calls = m->source ? jv_get((jv *)m->source, "tool_calls") : NULL;
            off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
            off = emit(out, cap, off, "message role=\"assistant\"", NULL, NULL);
            if (mname && mname[0]) off = kimi_k3_emit_attr(out, cap, off, "name", mname);
            off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
            if (think_on) {
                const char *rc = m->source ? jv_str(jv_get((jv *)m->source, "reasoning_content"), NULL) : NULL;
                if ((!rc || !rc[0]) && m->source)
                    rc = jv_str(jv_get((jv *)m->source, "reasoning"), NULL);
                off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
                off = emit(out, cap, off, "think", NULL, NULL);
                off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
                if (rc && rc[0]) off = emit(out, cap, off, "%s", rc, NULL);
                off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
                off = emit(out, cap, off, "think", NULL, NULL);
                off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
            }
            const char *vis = m->content ? m->content : "";
            jv *cv = m->source ? jv_get((jv *)m->source, "content") : NULL;
            if (cv && cv->type == J_STR) vis = cv->str;
            else if (m->source && (!cv || cv->type == J_NULL)) vis = "";
            off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
            off = emit(out, cap, off, "response", NULL, NULL);
            off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
            if (cv && cv->type == J_ARR) {
                for (int k = 0; k < cv->n; k++) {
                    jv *part = cv->items[k];
                    const char *tp = jv_str(jv_get(part, "type"), "");
                    if (!strcmp(tp, "text")) {
                        const char *tx = jv_str(jv_get(part, "text"), NULL);
                        if (tx && tx[0]) off = emit(out, cap, off, "%s", tx, NULL);
                    }
                }
            } else if (vis[0]) {
                off = emit(out, cap, off, "%s", vis, NULL);
            }
            off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
            off = emit(out, cap, off, "response", NULL, NULL);
            off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);

            if (last_calls && last_calls->type == J_ARR && last_calls->n > 0) {
                sbuf cb = {0};
                tool_history_render_for(TMPL_KIMI_K3, last_calls, false, &cb);
                if (cb.failed) { free(cb.s); return SIZE_MAX; }
                if (cb.s) off = emit(out, cap, off, "%s", cb.s, NULL);
                free(cb.s);
            } else if (!m->source && strstr(vis, "<|open|>tools")) {
                // pre-rendered fallback
            }
            off = emit_raw(out, cap, off, "<|close|>", NULL, NULL);
            off = emit(out, cap, off, "message", NULL, NULL);
            off = emit_raw(out, cap, off, "<|sep|><|end_of_msg|>", NULL, NULL);
        }
    }

    if (add_assistant) {
        off = emit_raw(out, cap, off, "<|open|>", NULL, NULL);
        off = emit(out, cap, off, "message role=\"assistant\"", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|><|open|>", NULL, NULL);
        off = emit(out, cap, off, think_on ? "think" : "response", NULL, NULL);
        off = emit_raw(out, cap, off, "<|sep|>", NULL, NULL);
        if (st) {
            st->reasoning_open = think_on;
            st->opener = think_on ? "<|open|>think<|sep|>" : "<|open|>response<|sep|>";
        }
    }
    return off;
}

static size_t render_mistral_v15(int tmpl, const chat_msg *msgs, int n_msgs,
                                 bool add_assistant, int thinking, const jv *tools,
                                 char *out, size_t cap, render_state *st) {
    (void)add_assistant; (void)st;
    size_t off = 0;
    int lead = 0;
    while (lead < n_msgs && !strcmp(msgs[lead].role, "system")) lead++;
    int i = 0;
    if (lead > 0) {
        sbuf sys = {0};
        for (int k = 0; k < lead; k++) {
            if (k > 0) sb_lit(&sys, "\n\n");
            if (!msv15_msg_text(&msgs[k], &sys)) { free(sys.s); return SIZE_MAX; }
        }
        off = emit_raw(out, cap, off, "[SYSTEM_PROMPT]", NULL, NULL);
        off = emit(out, cap, off, "%s", sys.s ? sys.s : "", NULL);
        off = emit_raw(out, cap, off, "[/SYSTEM_PROMPT]", NULL, NULL);
        free(sys.s);
        i = lead;
    }
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(tmpl, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        if (decl.s) off = emit(out, cap, off, "%s", decl.s, NULL);
        free(decl.s);
    }
    int eff = thinking & THINK_EFFORT_MASK;
    if (eff == MISTRAL_V15_EFFORT_DEFAULT) eff = template_default_reasoning_effort();
    const char *lvl = eff == MISTRAL_V15_EFFORT_LOW ? "low"
                    : eff == MISTRAL_V15_EFFORT_MAX ? "max" : "high";
    off = emit_raw(out, cap, off, "[MODEL_SETTINGS]", NULL, NULL);
    off = emit(out, cap, off, "{\"reasoning_effort\": \"%s\"}", lvl, NULL);
    off = emit_raw(out, cap, off, "[/MODEL_SETTINGS]", NULL, NULL);

    for (; i < n_msgs; i++) {
        const chat_msg *m = &msgs[i];
        if (!strcmp(m->role, "system")) continue;
        if (!strcmp(m->role, "user")) {
            jv *uc = m->source ? jv_get((jv *)m->source, "content") : NULL;
            if ((thinking & THINK_VISION_OK) && uc && uc->type == J_ARR) {
                off = emit_raw(out, cap, off, "[INST]", NULL, NULL);
                for (int k = 0; k < uc->n; k++) {
                    jv *part = uc->items[k];
                    const char *tp = jv_str(jv_get(part, "type"), "");
                    if (!strcmp(tp, "text") || !strcmp(tp, "input_text") || !strcmp(tp, "output_text")) {
                        const char *tx = jv_str(jv_get(part, "text"), NULL);
                        if (tx && *tx) off = emit(out, cap, off, "%s", tx, NULL);
                    } else if (!strcmp(tp, "image") || !strcmp(tp, "input_image") || !strcmp(tp, "image_url")) {
                        off = emit_raw(out, cap, off, "[IMG]", NULL, NULL);
                    }
                }
                off = emit_raw(out, cap, off, "[/INST]", NULL, NULL);
            } else {
                sbuf ub = {0};
                if (!msv15_msg_text(m, &ub)) { free(ub.s); return SIZE_MAX; }
                off = emit_raw(out, cap, off, "[INST]", NULL, NULL);
                off = emit(out, cap, off, "%s", ub.s ? ub.s : "", NULL);
                off = emit_raw(out, cap, off, "[/INST]", NULL, NULL);
                free(ub.s);
            }
        } else if (!strcmp(m->role, "assistant")) {
            if (m->source) {
                const char *rc = jv_str(jv_get((jv *)m->source, "reasoning_content"), NULL);
                if (rc && rc[0]) {
                    off = emit_raw(out, cap, off, "[THINK]", NULL, NULL);
                    off = emit(out, cap, off, "%s", rc, NULL);
                    off = emit_raw(out, cap, off, "[/THINK]", NULL, NULL);
                }
                jv *c = jv_get((jv *)m->source, "content");
                if (c && c->type == J_STR && c->str[0]) {
                    off = emit(out, cap, off, "%s", c->str, NULL);
                } else if (c && c->type == J_ARR) {
                    for (int k = 0; k < c->n; k++) {
                        jv *part = c->items[k];
                        const char *tp = jv_str(jv_get(part, "type"), "");
                        if (!strcmp(tp, "thinking")) {
                            const char *th = jv_str(jv_get(part, "thinking"), NULL);
                            if (th) {
                                off = emit_raw(out, cap, off, "[THINK]", NULL, NULL);
                                off = emit(out, cap, off, "%s", th, NULL);
                                off = emit_raw(out, cap, off, "[/THINK]", NULL, NULL);
                            }
                        } else if (!strcmp(tp, "text")) {
                            const char *tx = jv_str(jv_get(part, "text"), NULL);
                            if (tx) off = emit(out, cap, off, "%s", tx, NULL);
                        }
                    }
                }
                jv *calls = jv_get((jv *)m->source, "tool_calls");
                if (calls && calls->type == J_ARR && calls->n > 0) {
                    sbuf cb = {0};
                    tool_history_render_for(TMPL_MISTRAL_V15, calls, false, &cb);
                    if (cb.failed) { free(cb.s); return SIZE_MAX; }
                    if (cb.s) off = emit(out, cap, off, "%s", cb.s, NULL);
                    free(cb.s);
                }
            } else if (m->content) {
                off = emit(out, cap, off, "%s", m->content, NULL);
            }
            off = emit_raw(out, cap, off, "</s>", NULL, NULL);
        } else {
            if (m->source) {
                jv *c = jv_get((jv *)m->source, "content");
                off = emit_raw(out, cap, off, "[TOOL_RESULTS]", NULL, NULL);
                if (c && c->type == J_STR) {
                    off = emit(out, cap, off, "%s", c->str, NULL);
                } else if (c && c->type != J_NULL) {
                    sbuf tb = {0};
                    jv_dump_tojson(c, &tb);
                    if (tb.failed) { free(tb.s); return SIZE_MAX; }
                    if (tb.s) off = emit(out, cap, off, "%s", tb.s, NULL);
                    free(tb.s);
                }
                off = emit_raw(out, cap, off, "[/TOOL_RESULTS]", NULL, NULL);
            } else if (m->content) {
                off = emit(out, cap, off, "%s", m->content, NULL);
            }
        }
    }
    return off;
}

// ------------------------------------------------------------- K2-Horizon
//
// IFM's K2-Horizon template, the one embedded in its K2-Horizon-0.9B-GGUF and
// K2-Horizon-7B-GGUF files (43,040 bytes, the same in both; the repositories'
// own chat_template.jinja is a later revision those files do not carry). Its
// macros are ported here one by one under their own names, for its DEFAULT
// path: markdown tool presentation and xml calls. The json and xml
// presentations and the json and xml_typed call formats are kwargs this build
// does not take.
//
// The macros read values with jinja's rules, and so does this port: a key is
// "defined" when present (null included), "truthy" is a non-empty string or
// container, a non-zero number or true.

static bool k2_truthy(const jv *v) {
    if (!v) return false;
    switch (v->type) {
    case J_NULL: return false;
    case J_BOOL: return v->b;
    case J_NUM:  return v->num != 0;
    case J_STR:  return v->str[0] != 0;
    case J_ARR: case J_OBJ: return v->n > 0;
    }
    return false;
}
static const jv *k2_at(const jv *o, const char *k) {
    return o && o->type == J_OBJ ? jv_get((jv *)o, k) : NULL;
}
static void k2_sp(sbuf *o, int n) {
    static const char sp[] = "                                ";
    while (n > 0) { int k = n > 32 ? 32 : n; sb_put(o, sp, (size_t)k); n -= k; }
}
static void k2_s(sbuf *o, const char *s) { sb_put(o, s, strlen(s)); }

// One code point (UTF-8; a stray byte reads as itself) and its length.
static uint32_t k2_cp(const unsigned char *p, int *len) {
    uint32_t c = p[0];
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    for (int i = 1; i < n; i++) if ((p[i] & 0xC0) != 0x80) { n = 1; break; }
    if (n == 1) { *len = 1; return c; }
    c &= 0x7F >> n;
    for (int i = 1; i < n; i++) c = (c << 6) | (p[i] & 0x3F);
    *len = n;
    return c;
}
// python's str.isspace, the set `str.split()` splits on
static bool k2_py_space(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
           c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
           c == 0x3000;
}
// jinja's `|trim`, python's str.strip(): the span of [*s, *s + *n) without the
// code points str.isspace() calls whitespace at either end (UTF-8; a stray
// byte reads as itself and is never whitespace above 0x7f)
void py_strip(const char **s, size_t *n) {
    const unsigned char *p = (const unsigned char *)*s, *e = p + *n;
    while (p < e) {
        int len;
        uint32_t c = k2_cp(p, &len);
        if (p + len > e || !k2_py_space(c)) break;
        p += len;
    }
    while (e > p) {
        const unsigned char *q = e - 1;
        while (q > p && e - q < 4 && (*q & 0xC0) == 0x80) q--;
        int len;
        uint32_t c = k2_cp(q, &len);
        if (q + len != e || !k2_py_space(c)) break;
        e = q;
    }
    *s = (const char *)p;
    *n = (size_t)(e - p);
}

// py_strip on a NUL-terminated string, as a new heap string (NULL: out of memory)
char *py_strip_dup(const char *s) {
    size_t n = strlen(s);
    py_strip(&s, &n);
    char *d = malloc(n + 1);
    if (d) { memcpy(d, s, n); d[n] = 0; }
    return d;
}
// The same in place on a heap buffer of n bytes; returns the new length
size_t py_strip_inplace(char *s, size_t n) {
    const char *p = s;
    py_strip(&p, &n);
    memmove(s, p, n);
    s[n] = 0;
    return n;
}

// `value.split() | join(" ")`: each whitespace run one space, none at the ends
static void k2_collapse(const char *s, sbuf *o) {
    const unsigned char *p = (const unsigned char *)s;
    bool pending = false, any = false;
    while (*p) {
        int n;
        uint32_t c = k2_cp(p, &n);
        if (k2_py_space(c)) { pending = any; p += n; continue; }
        if (pending) { sb_lit(o, " "); pending = false; }
        sb_put(o, (const char *)p, (size_t)n);
        any = true;
        p += n;
    }
}

// A JSON number as python prints what json.loads made of it: an int for a
// literal with no fraction or exponent, otherwise the float's repr (the
// shortest digits that read back, fixed notation for decimal exponents -4
// through 15, d.ddde+XX beyond).
static void k2_py_num(const jv *v, sbuf *o) {
    char b[48];
    if (v->num_int) {
        if (v->num_text) { k2_s(o, v->num_text); return; }
        snprintf(b, sizeof b, "%.0f", v->num == 0 ? 0.0 : v->num);
        k2_s(o, b);
        return;
    }
    double d = v->num;
    char e[48];
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(e, sizeof e, "%.*e", prec - 1, d);
        if (strtod(e, NULL) == d) break;
    }
    const char *q = e;
    if (*q == '-') { sb_lit(o, "-"); q++; }
    char dig[24];
    int nd = 0;
    for (; *q && *q != 'e' && nd < 23; q++) if (*q != '.') dig[nd++] = *q;
    int ex = *q == 'e' ? atoi(q + 1) : 0;
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    if (ex >= -4 && ex < 16) {
        int decpt = ex + 1;
        if (decpt <= 0) {
            sb_lit(o, "0.");
            for (int k = 0; k < -decpt; k++) sb_lit(o, "0");
            sb_put(o, dig, (size_t)nd);
        } else if (decpt >= nd) {
            sb_put(o, dig, (size_t)nd);
            for (int k = 0; k < decpt - nd; k++) sb_lit(o, "0");
            sb_lit(o, ".0");
        } else {
            sb_put(o, dig, (size_t)decpt);
            sb_lit(o, ".");
            sb_put(o, dig + decpt, (size_t)(nd - decpt));
        }
    } else {
        sb_put(o, dig, 1);
        if (nd > 1) { sb_lit(o, "."); sb_put(o, dig + 1, (size_t)(nd - 1)); }
        snprintf(b, sizeof b, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
        k2_s(o, b);
    }
}

// render_python_repr: strings single-quoted with their whitespace collapsed
// and `\` and `'` escaped, True/False/None, dicts and lists with ", " and
// ": ", numbers as python prints them
static void k2_py_repr(const jv *v, sbuf *o) {
    switch (v ? v->type : J_NULL) {
    case J_STR: {
        sbuf c = {0};
        k2_collapse(v->str, &c);
        sb_lit(o, "'");
        for (size_t i = 0; i < c.n; i++) {
            if (c.s[i] == '\\')      sb_lit(o, "\\\\");
            else if (c.s[i] == '\'') sb_lit(o, "\\'");
            else                     sb_put(o, c.s + i, 1);
        }
        sb_lit(o, "'");
        if (c.failed) o->failed = true;
        free(c.s);
        break;
    }
    case J_BOOL: k2_s(o, v->b ? "True" : "False"); break;
    case J_NULL: sb_lit(o, "None"); break;
    case J_NUM:  k2_py_num(v, o); break;
    case J_OBJ:
        sb_lit(o, "{");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_lit(o, ", ");
            jv key = { .type = J_STR, .str = v->keys[i] };
            k2_py_repr(&key, o);
            sb_lit(o, ": ");
            k2_py_repr(v->items[i], o);
        }
        sb_lit(o, "}");
        break;
    case J_ARR:
        sb_lit(o, "[");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_lit(o, ", ");
            k2_py_repr(v->items[i], o);
        }
        sb_lit(o, "]");
        break;
    }
}

// python's own str() of a value, which `{{ x }}` and `x | replace(...)`
// print: a string as is, anything else as python's repr. Its strings quote
// with ' unless the text holds a ' and no ", escaping \, the quote, \n, \r,
// \t and the other C0 bytes; python also escapes non-printable non-ASCII
// code points, which this does not (a residual only a non-string schema
// description containing one would meet).
static void k2_py_str(const jv *v, sbuf *o);
static void k2_py_true_repr(const jv *v, sbuf *o) {
    if (v && v->type == J_STR) {
        char q = strchr(v->str, '\'') && !strchr(v->str, '"') ? '"' : '\'';
        sb_put(o, &q, 1);
        for (const unsigned char *p = (const unsigned char *)v->str; *p; p++) {
            char b[8];
            if (*p == '\\')      sb_lit(o, "\\\\");
            else if (*p == q)    { sb_lit(o, "\\"); sb_put(o, &q, 1); }
            else if (*p == '\n') sb_lit(o, "\\n");
            else if (*p == '\r') sb_lit(o, "\\r");
            else if (*p == '\t') sb_lit(o, "\\t");
            else if (*p < 0x20 || *p == 0x7f) { snprintf(b, sizeof b, "\\x%02x", *p); k2_s(o, b); }
            else sb_put(o, (const char *)p, 1);
        }
        sb_put(o, &q, 1);
        return;
    }
    if (v && v->type == J_OBJ) {
        sb_lit(o, "{");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_lit(o, ", ");
            jv key = { .type = J_STR, .str = v->keys[i] };
            k2_py_true_repr(&key, o);
            sb_lit(o, ": ");
            k2_py_true_repr(v->items[i], o);
        }
        sb_lit(o, "}");
        return;
    }
    if (v && v->type == J_ARR) {
        sb_lit(o, "[");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_lit(o, ", ");
            k2_py_true_repr(v->items[i], o);
        }
        sb_lit(o, "]");
        return;
    }
    k2_py_repr(v, o);   // True/False/None and numbers print the same
}
static void k2_py_str(const jv *v, sbuf *o) {
    if (v && v->type == J_STR) k2_s(o, v->str);
    else k2_py_true_repr(v, o);
}
// `x | replace("\n", "\n" + pad)` over str(x), pad being `pad` spaces
static void k2_replaced(const jv *v, int pad, sbuf *o) {
    sbuf s = {0};
    k2_py_str(v, &s);
    for (size_t i = 0; i < s.n; i++) {
        sb_put(o, s.s + i, 1);
        if (s.s[i] == '\n') k2_sp(o, pad);
    }
    if (s.failed) o->failed = true;
    free(s.s);
}

// render_markdown_literal / render_markdown_value / render_allowed_values
static void k2_md_literal(const jv *v, sbuf *o) {
    if (v && v->type == J_STR && !v->str[0]) { sb_lit(o, "\"\""); return; }
    sb_lit(o, "`");
    if (v && v->type == J_STR) {
        for (const char *p = v->str; *p; p++)
            if (*p == '\n') sb_lit(o, "\\n"); else sb_put(o, p, 1);
    } else {
        k2_py_repr(v, o);
    }
    sb_lit(o, "`");
}
static void k2_md_value(const jv *v, sbuf *o) {
    if (v && v->type == J_STR) { if (v->str[0]) k2_s(o, v->str); else sb_lit(o, "\"\""); }
    else k2_py_repr(v, o);
}
// render_markdown_value of a string assembled here (a replaced description)
static void k2_md_value_text(const sbuf *t, sbuf *o) {
    if (t->n) sb_put(o, t->s, t->n); else sb_lit(o, "\"\"");
}
static void k2_md_allowed(const jv *vals, sbuf *o) {
    for (int i = 0; vals && vals->type == J_ARR && i < vals->n; i++) {
        if (i) sb_lit(o, ", ");
        k2_md_literal(vals->items[i], o);
    }
}

// render_markdown_type / render_markdown_type_name
static void k2_md_type(const jv *spec, sbuf *o);
static void k2_md_type_name(const jv *name, const jv *spec, sbuf *o) {
    if (name && name->type == J_STR && !strcmp(name->str, "array")) {
        sb_lit(o, "array of ");
        const jv *it = k2_at(spec, "items");
        if (it) k2_md_type(it, o); else sb_lit(o, "any");
    } else if (k2_truthy(name)) {
        k2_py_str(name, o);
    } else {
        sb_lit(o, "any");
    }
}
static void k2_md_type(const jv *spec, sbuf *o) {
    if (spec && spec->type == J_BOOL) { k2_s(o, spec->b ? "True" : "False"); return; }
    if (!spec || spec->type != J_OBJ) { sb_lit(o, "any"); return; }
    const jv *t = k2_at(spec, "type"), *ref = k2_at(spec, "$ref");
    const jv *one = k2_at(spec, "oneOf"), *any = k2_at(spec, "anyOf");
    if (t && (t->type == J_ARR || t->type == J_OBJ)) {
        if (!t->n) { sb_lit(o, "any"); return; }
        for (int i = 0; i < t->n; i++) {
            if (i) sb_lit(o, " or ");
            if (t->type == J_ARR) { k2_md_type_name(t->items[i], spec, o); continue; }
            jv key = { .type = J_STR, .str = t->keys[i] };   // a dict iterates its keys
            k2_md_type_name(&key, spec, o);
        }
    } else if (k2_truthy(t)) {
        k2_md_type_name(t, spec, o);
    } else if (ref && ref->type == J_STR) {
        const char *sl = strrchr(ref->str, '/');
        k2_s(o, sl ? sl + 1 : ref->str);
    } else if (k2_truthy(one) || k2_truthy(any)) {
        const jv *vs = k2_truthy(one) ? one : any;
        k2_s(o, vs == one ? "oneOf[" : "anyOf[");
        for (int i = 0; vs->type == J_ARR && i < vs->n; i++) {
            if (i) sb_lit(o, " or ");
            k2_md_type(vs->items[i], o);
        }
        sb_lit(o, "]");
    } else if (k2_truthy(k2_at(spec, "properties"))) {
        sb_lit(o, "object");
    } else if (k2_at(spec, "items")) {
        sb_lit(o, "array of ");
        k2_md_type(k2_at(spec, "items"), o);
    } else {
        sb_lit(o, "any");
    }
}

// the keys render_markdown_schema_extras leaves out
static bool k2_rendered_key(const char *k) {
    static const char *keys[] = { "type", "description", "enum", "default",
        "properties", "required", "items", "oneOf", "anyOf",
        "additionalProperties", "patternProperties", "returns" };
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++)
        if (!strcmp(k, keys[i])) return true;
    return false;
}

// `name in (required or [])`: list or dict membership, a substring of a
// string; a truthy number or boolean raises there, which
// template_tools_check refuses before any render
static bool k2_required_has(const jv *req, const char *name) {
    if (!k2_truthy(req)) return false;
    if (req->type == J_STR) return strstr(req->str, name) != NULL;
    for (int i = 0; i < req->n; i++) {
        if (req->type == J_OBJ) { if (!strcmp(req->keys[i], name)) return true; }
        else if (req->items[i]->type == J_STR && !strcmp(req->items[i]->str, name))
            return true;
    }
    return false;
}

static void k2_md_details(const jv *spec, int ind, bool ivd, sbuf *o);
static void k2_md_param(const char *name, const jv *spec, const jv *req,
                        int ind, sbuf *o);

// render_markdown_detail: "\n" + indent + "  - " + label + ": " + value
static void k2_md_detail(sbuf *o, int ind, const char *label, const jv *v) {
    sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - "); k2_s(o, label); sb_lit(o, ": ");
    k2_md_value(v, o);
}

// render_markdown_schema_annotations
static void k2_md_annotations(const jv *spec, int ind, bool ivd, sbuf *o) {
    const jv *d = k2_at(spec, "description"), *e = k2_at(spec, "enum");
    const jv *df = k2_at(spec, "default"), *ap = k2_at(spec, "additionalProperties");
    if (ivd && d) {
        sbuf t = {0};
        k2_replaced(d, ind + 4, &t);
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Description: ");
        k2_md_value_text(&t, o);
        if (t.failed) o->failed = true;
        free(t.s);
    }
    if (ivd && e) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Allowed values: ");
        k2_md_allowed(e, o);
    }
    if (ivd && df) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Default: ");
        k2_md_literal(df, o);
    }
    if (ap) {
        if (ap->type == J_OBJ) {
            sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Additional properties *(");
            k2_md_type(ap, o);
            sb_lit(o, ")*");
            k2_md_details(ap, ind + 2, true, o);
        } else {
            k2_md_detail(o, ind, "Additional properties", ap);
        }
    }
}

// one "- Variant N *(type)*" list (oneOf / anyOf) at `ind` + 2
static void k2_md_variants(const jv *vs, const char *label, int ind, sbuf *o) {
    sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - "); k2_s(o, label); sb_lit(o, ":");
    for (int i = 0; vs->type == J_ARR && i < vs->n; i++) {
        char b[24];
        snprintf(b, sizeof b, "%d", i + 1);
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "    - Variant "); k2_s(o, b);
        sb_lit(o, " *("); k2_md_type(vs->items[i], o); sb_lit(o, ")*");
        k2_md_details(vs->items[i], ind + 4, true, o);
    }
}

// render_markdown_schema_structure (include_properties is always true here)
static void k2_md_structure(const jv *spec, int ind, sbuf *o) {
    const jv *props = k2_at(spec, "properties");
    if (k2_truthy(props) && props->type == J_OBJ)
        for (int i = 0; i < props->n; i++)
            k2_md_param(props->keys[i], props->items[i], k2_at(spec, "required"),
                        ind + 2, o);
    const jv *it = k2_at(spec, "items");
    if (it && it->type == J_OBJ) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Items *(");
        k2_md_type(it, o);
        sb_lit(o, ")*");
        k2_md_details(it, ind + 2, true, o);
    } else if (it) {
        k2_md_detail(o, ind, "Items", it);
    }
    const jv *one = k2_at(spec, "oneOf"), *any = k2_at(spec, "anyOf");
    if (k2_truthy(one)) k2_md_variants(one, "oneOf", ind, o);
    if (k2_truthy(any)) k2_md_variants(any, "anyOf", ind, o);
    const jv *pp = k2_at(spec, "patternProperties");
    if (pp && pp->type == J_OBJ) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Pattern properties:");
        for (int i = 0; i < pp->n; i++) {
            sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "    - `"); k2_s(o, pp->keys[i]);
            if (pp->items[i]->type == J_OBJ) {
                sb_lit(o, "` *("); k2_md_type(pp->items[i], o); sb_lit(o, ")*");
                k2_md_details(pp->items[i], ind + 4, true, o);
            } else {
                sb_lit(o, "`: ");
                k2_md_value(pp->items[i], o);
            }
        }
    } else if (pp) {
        k2_md_detail(o, ind, "Pattern properties", pp);
    }
    const jv *ret = k2_at(spec, "returns");
    if (ret && ret->type == J_OBJ) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Returns *(");
        k2_md_type(ret, o);
        sb_lit(o, ")*");
        k2_md_details(ret, ind + 2, true, o);
    } else if (ret) {
        k2_md_detail(o, ind, "Returns", ret);
    }
}

// render_markdown_schema_details
static void k2_md_details(const jv *spec, int ind, bool ivd, sbuf *o) {
    if (spec && spec->type == J_OBJ) {
        k2_md_annotations(spec, ind, ivd, o);
        k2_md_structure(spec, ind, o);
        for (int i = 0; i < spec->n; i++) {   // render_markdown_schema_extras
            if (k2_rendered_key(spec->keys[i])) continue;
            sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - "); k2_s(o, spec->keys[i]);
            sb_lit(o, ": ");
            k2_md_value(spec->items[i], o);
        }
    } else if (!spec || spec->type != J_BOOL) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Value: ");
        k2_md_literal(spec, o);
    }
}

// render_markdown_param
static void k2_md_param(const char *name, const jv *spec, const jv *req,
                        int ind, sbuf *o) {
    sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "- `"); k2_s(o, name); sb_lit(o, "` *(");
    k2_md_type(spec, o);
    if (k2_required_has(req, name)) sb_lit(o, ", required");
    sb_lit(o, ")*");
    const jv *d = k2_at(spec, "description");
    if (k2_truthy(d)) { sb_lit(o, " - "); k2_replaced(d, ind + 2, o); }
    const jv *e = k2_at(spec, "enum");
    if (k2_truthy(e)) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Allowed values: ");
        k2_md_allowed(e, o);
    }
    const jv *df = k2_at(spec, "default");
    if (df) {
        sb_lit(o, "\n"); k2_sp(o, ind); sb_lit(o, "  - Default: ");
        k2_md_literal(df, o);
    }
    k2_md_details(spec, ind, false, o);
}

// render_markdown_parameter_schema: a parameters root with no properties
// but a oneOf, an anyOf or items, at the left margin
static void k2_md_param_schema(const jv *spec, sbuf *o) {
    const jv *d = k2_at(spec, "description"), *e = k2_at(spec, "enum");
    const jv *df = k2_at(spec, "default"), *ap = k2_at(spec, "additionalProperties");
    if (d) {
        sbuf t = {0};
        k2_replaced(d, 4, &t);
        sb_lit(o, "\n- Description: ");
        k2_md_value_text(&t, o);
        if (t.failed) o->failed = true;
        free(t.s);
    }
    if (e)  { sb_lit(o, "\n- Allowed values: "); k2_md_allowed(e, o); }
    if (df) { sb_lit(o, "\n- Default: "); k2_md_literal(df, o); }
    if (ap) {
        if (ap->type == J_OBJ) {
            sb_lit(o, "\n- Additional properties *("); k2_md_type(ap, o); sb_lit(o, ")*");
            k2_md_details(ap, 0, true, o);
        } else {
            sb_lit(o, "\n- Additional properties: "); k2_md_value(ap, o);
        }
    }
    const jv *it = k2_at(spec, "items");
    if (it && it->type == J_OBJ) {
        sb_lit(o, "\n- Items *("); k2_md_type(it, o); sb_lit(o, ")*");
        k2_md_details(it, 0, true, o);
    } else if (it) {
        sb_lit(o, "\n- Items: "); k2_md_value(it, o);
    }
    for (int k = 0; k < 2; k++) {
        const jv *vs = k2_at(spec, k ? "anyOf" : "oneOf");
        if (!k2_truthy(vs)) continue;
        sb_lit(o, k ? "\n- anyOf:" : "\n- oneOf:");
        for (int i = 0; vs->type == J_ARR && i < vs->n; i++) {
            char b[24];
            snprintf(b, sizeof b, "%d", i + 1);
            sb_lit(o, "\n  - Variant "); k2_s(o, b);
            sb_lit(o, " *("); k2_md_type(vs->items[i], o); sb_lit(o, ")*");
            k2_md_details(vs->items[i], 2, true, o);
        }
    }
    const jv *pp = k2_at(spec, "patternProperties");
    if (pp && pp->type == J_OBJ) {
        sb_lit(o, "\n- Pattern properties:");
        for (int i = 0; i < pp->n; i++) {
            sb_lit(o, "\n  - `"); k2_s(o, pp->keys[i]);
            if (pp->items[i]->type == J_OBJ) {
                sb_lit(o, "` *("); k2_md_type(pp->items[i], o); sb_lit(o, ")*");
                k2_md_details(pp->items[i], 2, true, o);
            } else {
                sb_lit(o, "`: "); k2_md_value(pp->items[i], o);
            }
        }
    } else if (pp) {
        sb_lit(o, "\n- Pattern properties: "); k2_md_value(pp, o);
    }
    const jv *ret = k2_at(spec, "returns");
    if (ret && ret->type == J_OBJ) {
        sb_lit(o, "\n- Returns *("); k2_md_type(ret, o); sb_lit(o, ")*");
        k2_md_details(ret, 0, true, o);
    } else if (ret) {
        sb_lit(o, "\n- Returns: "); k2_md_value(ret, o);
    }
    for (int i = 0; i < spec->n; i++) {   // render_markdown_metadata_extras
        if (k2_rendered_key(spec->keys[i])) continue;
        sb_lit(o, "\n- "); k2_s(o, spec->keys[i]); sb_lit(o, ": ");
        k2_md_value(spec->items[i], o);
    }
}

// `tool.function if tool.function is defined else tool`
static const jv *k2_fn(const jv *tool) {
    const jv *f = k2_at(tool, "function");
    return f ? f : tool;
}
// `fn.returns if fn.returns is defined else fn.response`
static const jv *k2_fn_ret(const jv *fn) {
    const jv *r = k2_at(fn, "returns");
    return r ? r : k2_at(fn, "response");
}

// render_tools_markdown
static void k2_tools_markdown(const jv *tools, sbuf *o) {
    pl_lit(o, "<ifm|tools>");
    for (int i = 0; i < tools->n; i++) {
        const jv *fn = k2_fn(tools->items[i]);
        const jv *p = k2_at(fn, "parameters"), *d = k2_at(fn, "description");
        sb_lit(o, "\n## ");
        k2_s(o, jv_str((jv *)k2_at(fn, "name"), ""));
        if (k2_truthy(d) && d->type == J_STR) { sb_lit(o, "\n"); k2_s(o, d->str); }
        sb_lit(o, "\n\n**Parameters**");
        const jv *props = k2_at(p, "properties");
        if (k2_truthy(p) && k2_truthy(props) && props->type == J_OBJ) {
            for (int k = 0; k < props->n; k++)
                k2_md_param(props->keys[k], props->items[k], k2_at(p, "required"), 0, o);
        } else if (p && p->type == J_OBJ &&
                   (k2_truthy(k2_at(p, "oneOf")) || k2_truthy(k2_at(p, "anyOf")) ||
                    k2_at(p, "items"))) {
            k2_md_param_schema(p, o);
        } else {
            sb_lit(o, "\n- None");
        }
        const jv *ret = k2_fn_ret(fn);
        if (ret && ret->type == J_OBJ) {
            sb_lit(o, "\n\n**Returns**\n- Return *(");
            k2_md_type(ret, o);
            sb_lit(o, ")*");
            k2_md_details(ret, 0, true, o);
        } else if (ret) {
            sb_lit(o, "\n\n**Returns**\n- ");
            k2_md_value(ret, o);
        }
        if (i + 1 < tools->n) sb_lit(o, "\n");
    }
    pl_lit(o, "\n</ifm|tools>");
}

// ---- validate_tools / validate_schema: the raises and the classification
//
// One walk, as the template's: a fault it raises on fails the walk with the
// template's own message (Runner answers 400 with it), and a construct its
// markdown renderer does not handle clears `ok`, which sends the WHOLE
// toolset to the JSON presentation (render_tool_presentation's RB.bad).
// Raises the template reaches only by a type error (a properties that is not
// a mapping, a oneOf that cannot be iterated, a membership test against a
// number) are refused too, named for what they are.
typedef struct {
    bool ok;
    char *err;
    size_t err_cap;
    char path[512];
    size_t pn;
} k2_walk;

static size_t k2_path_push(k2_walk *w, const char *a, const char *b, const char *c) {
    size_t old = w->pn;
    const char *parts[3] = { a, b, c };
    for (int i = 0; i < 3; i++)
        for (const char *p = parts[i]; p && *p && w->pn + 1 < sizeof w->path; p++)
            w->path[w->pn++] = *p;
    w->path[w->pn] = 0;
    return old;
}
static void k2_path_pop(k2_walk *w, size_t old) { w->pn = old; w->path[old] = 0; }

static bool k2_raise(k2_walk *w, const char *fmt, const char *arg) {
    if (w->err && w->err_cap)
        snprintf(w->err, w->err_cap, fmt, w->path, arg ? arg : "");
    return false;
}

static bool k2_contains_mapping(const jv *v) {
    if (!v) return false;
    if (v->type == J_OBJ) return true;
    if (v->type == J_ARR)
        for (int i = 0; i < v->n; i++)
            if (k2_contains_mapping(v->items[i])) return true;
    return false;
}

// validate_schema(spec, path, lenient, classify=true, in_variant). `rendered`
// is false under $defs, whose members the markdown renderer never reaches
// as parameters (a membership test there cannot raise).
static bool k2_schema(const jv *spec, k2_walk *w, bool lenient, bool in_variant,
                      bool rendered) {
    if (!spec || spec->type != J_OBJ) return true;
    const jv *req = k2_at(spec, "required"), *props = k2_at(spec, "properties");
    if (k2_truthy(props) && props->type != J_OBJ)
        return k2_raise(w, "Schema '%s' has 'properties' but it is not an object.", NULL);
    if (!lenient && req) {
        if (req->type != J_ARR && req->type != J_OBJ)
            return k2_raise(w, "Schema '%s' has 'required' but it is not a list.", NULL);
        if (req->n > 0 && !k2_truthy(props) && !in_variant)
            return k2_raise(w, "Schema '%s' has required fields but no properties "
                               "object to define them.", NULL);
        if (k2_truthy(props))
            for (int i = 0; i < req->n; i++) {
                const char *r = req->type == J_OBJ ? req->keys[i]
                              : req->items[i]->type == J_STR ? req->items[i]->str : NULL;
                if (!r)
                    return k2_raise(w, "Schema '%s' lists a required entry that is "
                                       "not a string.", NULL);
                if (!jv_get((jv *)props, r))
                    return k2_raise(w, "Schema '%s' marks '%s' as required, but that "
                                       "property is not defined in properties.", r);
            }
    }
    if (lenient && rendered && k2_truthy(props) && k2_truthy(req) &&
        (req->type == J_NUM || req->type == J_BOOL))
        return k2_raise(w, "Schema '%s' has 'required' but it is not a list.", NULL);
    for (int i = 0; i < spec->n; i++) {
        const char *k = spec->keys[i];
        const jv *v = spec->items[i];
        char probe[600];
        snprintf(probe, sizeof probe, "|%s|", k);
        if (!strcmp(k, "$ref")) {
            // llama.cpp's jinja has no dict constructor, so the template
            // keeps $ref schemas verbatim in the JSON presentation
            w->ok = false;
        } else if (!strcmp(k, "$defs") || !strcmp(k, "definitions")) {
            if (v->type != J_OBJ) { w->ok = false; continue; }
            for (int d = 0; d < v->n; d++) {
                size_t old = k2_path_push(w, ".$defs.", v->keys[d], NULL);
                bool fine = k2_schema(v->items[d], w, true, false, false);
                k2_path_pop(w, old);
                if (!fine) return false;
            }
        } else if (!strcmp(k, "type")) {
            if (v->type == J_OBJ) w->ok = false;
        } else if (!strcmp(k, "enum")) {
            if (v->type != J_ARR) w->ok = false;
        } else if (!strcmp(k, "items")) {
            // any items shape renders
        } else if (!strcmp(k, "oneOf") || !strcmp(k, "anyOf")) {
            if (v->type != J_ARR) w->ok = false;
        } else if (!strcmp(k, "required")) {
            if (k2_truthy(v) && !k2_truthy(props)) w->ok = false;
        } else if (strstr("|description|default|title|examples|properties|"
                          "patternProperties|additionalProperties|returns|", probe)) {
            // rendered, or carried as an extra the renderer prints
        } else if (v->type == J_OBJ) {
            for (int u = 0; u < v->n; u++)
                if (k2_contains_mapping(v->items[u])) w->ok = false;
        } else if (v->type == J_ARR) {
            if (k2_contains_mapping(v)) w->ok = false;
        }
    }
    if (k2_truthy(props))
        for (int i = 0; i < props->n; i++) {
            size_t old = k2_path_push(w, ".", props->keys[i], NULL);
            bool fine = k2_schema(props->items[i], w, lenient, false, rendered);
            k2_path_pop(w, old);
            if (!fine) return false;
        }
    const jv *it = k2_at(spec, "items");
    if (it) {
        size_t old = k2_path_push(w, "[]", NULL, NULL);
        bool fine = k2_schema(it, w, lenient, false, rendered);
        k2_path_pop(w, old);
        if (!fine) return false;
    }
    for (int k = 0; k < 2; k++) {
        const char *name = k ? "anyOf" : "oneOf";
        const jv *vs = k2_at(spec, name);
        if (!k2_truthy(vs)) continue;
        if (vs->type == J_NUM || vs->type == J_BOOL)
            return k2_raise(w, "Schema '%s' has '%s' but it is not a list.", name);
        for (int i = 0; vs->type == J_ARR && i < vs->n; i++) {
            char idx[48];
            snprintf(idx, sizeof idx, ".%s[%d]", name, i);
            size_t old = k2_path_push(w, idx, NULL, NULL);
            bool fine = k2_schema(vs->items[i], w, lenient, true, rendered);
            k2_path_pop(w, old);
            if (!fine) return false;
        }
    }
    const jv *ap = k2_at(spec, "additionalProperties");
    if (ap && ap->type == J_OBJ) {
        size_t old = k2_path_push(w, ".additionalProperties", NULL, NULL);
        bool fine = k2_schema(ap, w, lenient, false, rendered);
        k2_path_pop(w, old);
        if (!fine) return false;
    }
    const jv *pp = k2_at(spec, "patternProperties");
    if (pp && pp->type == J_OBJ)
        for (int i = 0; i < pp->n; i++) {
            size_t old = k2_path_push(w, ".patternProperties[", pp->keys[i], "]");
            bool fine = k2_schema(pp->items[i], w, lenient, false, rendered);
            k2_path_pop(w, old);
            if (!fine) return false;
        }
    const jv *ret = k2_at(spec, "returns");
    if (ret && ret->type == J_OBJ) {
        size_t old = k2_path_push(w, ".returns", NULL, NULL);
        bool fine = k2_schema(ret, w, lenient, false, rendered);
        k2_path_pop(w, old);
        if (!fine) return false;
    }
    return true;
}

// validate_tools: false with `err` set on a raise; *bad (when non-NULL) is
// set when any tool must render as JSON
static bool k2_validate_tools(const jv *tools, bool *bad, char *err, size_t cap) {
    if (bad) *bad = false;
    if (!tools || tools->type != J_ARR) return true;
    static const char *root_ok[] = { "type", "description", "enum", "default",
        "properties", "required", "optional", "title", "items", "oneOf", "anyOf",
        "additionalProperties", "patternProperties", "returns", "examples",
        "$defs", "definitions", "$ref" };
    static const char *fn_ok[] = { "name", "description", "parameters", "returns",
        "response", "type", "function" };
    for (int i = 0; i < tools->n; i++) {
        const jv *fn = k2_fn(tools->items[i]);
        const char *name = jv_str((jv *)k2_at(fn, "name"), "");
        k2_walk w = { .ok = true, .err = err, .err_cap = cap };
        const jv *p = k2_at(fn, "parameters"), *d = k2_at(fn, "description");
        if (p && p->type == J_STR) {
            snprintf(err, cap, "tool.function.parameters must be a dict, not a JSON "
                               "string. Parse it before passing to the template.");
            return false;
        }
        if (!p || p->type == J_NULL) {
            if (k2_at(fn, "arguments"))
                snprintf(err, cap, "Tool '%.60s' has 'arguments' instead of "
                                   "'parameters'. Rename 'arguments' to 'parameters'.", name);
            else
                snprintf(err, cap, "Tool '%.60s' is missing required 'parameters' field. "
                                   "Each tool must have a 'parameters' dict with 'type', "
                                   "'properties', and 'required' keys.", name);
            return false;
        }
        if (k2_truthy(d) && d->type != J_STR) {
            snprintf(err, cap, "Tool '%.60s' has a description that is not a string.", name);
            return false;
        }
        k2_path_push(&w, "tool.", name, ".parameters");
        if (!k2_schema(p, &w, false, false, true)) return false;
        if (p->type == J_OBJ) {
            for (int k = 0; k < p->n; k++) {
                bool known = false;
                for (size_t r = 0; r < sizeof root_ok / sizeof *root_ok; r++)
                    if (!strcmp(p->keys[k], root_ok[r])) known = true;
                if (!known && (p->items[k]->type == J_OBJ || p->items[k]->type == J_ARR))
                    w.ok = false;
            }
        } else {
            w.ok = false;
        }
        const jv *ret = k2_at(fn, "returns"), *resp = k2_at(fn, "response");
        if (ret && ret->type == J_OBJ) {
            k2_path_pop(&w, 0);
            k2_path_push(&w, "tool.", name, ".returns");
            if (!k2_schema(ret, &w, false, false, true)) return false;
        }
        if (!ret && resp && resp->type == J_OBJ) {
            k2_path_pop(&w, 0);
            k2_path_push(&w, "tool.", name, ".response");
            if (!k2_schema(resp, &w, true, false, true)) return false;
        }
        for (int k = 0; fn && fn->type == J_OBJ && k < fn->n; k++) {
            bool known = false;
            for (size_t r = 0; r < sizeof fn_ok / sizeof *fn_ok; r++)
                if (!strcmp(fn->keys[k], fn_ok[r])) known = true;
            if (!known && (fn->items[k]->type == J_OBJ || fn->items[k]->type == J_ARR))
                w.ok = false;
        }
        if (!w.ok && bad) *bad = true;
    }
    return true;
}

bool template_tools_check(int tmpl, const jv *tools, char *err, size_t err_cap) {
    if (tmpl != TMPL_K2H || !tools || tools->type != J_ARR || !tools->n) return true;
    char why[400] = "";
    if (k2_validate_tools(tools, NULL, why, sizeof why)) return true;
    snprintf(err, err_cap, "this model's template refuses the tool declarations: %s", why);
    return false;
}

// The system turn's tool section between `<|ifm|im_start|>system\n` and the
// caller's text: render_system_with_tools with markdown presentation and
// xml calls.
static void k2_tools_section(const jv *tools, sbuf *out) {
    pl_lit(out, "# Tools\nYou may call one or more tools to assist with the user "
                "query.\n\nAvailable tools are:\n\n");
    bool bad = false;
    char err[400];
    k2_validate_tools(tools, &bad, err, sizeof err);
    if (bad) {
        // render_tools_json: the WHOLE toolset, each tool as tojson
        pl_lit(out, "<ifm|tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "\n</ifm|tools>");
    } else {
        k2_tools_markdown(tools, out);
    }
    pl_lit(out, "\n\nWhen calling tools, you MUST follow the tool-call format "
                "below:\n\n"
                "Wrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> "
                "block. For each call, write the function name at the start of "
                "<ifm|tool_call>, followed by paired <ifm|arg_key> and "
                "<ifm|arg_value> tags for each argument:\n\n<ifm|tool_calls>\n"
                "<ifm|tool_call>$FUNCTION_NAME\n<ifm|arg_key>$PARAMETER_NAME"
                "</ifm|arg_key>\n<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n"
                "...\n</ifm|tool_call>\n</ifm|tool_calls>\n\nString and scalar "
                "parameters should be written as plain text. Array and object "
                "parameters should be written as JSON literals.");
}

// The assistant turn's body after `<|ifm|im_start|>assistant\n`, as the
// template's assistant branch writes it: a think block always (the
// reasoning, or an empty block), the content with its leading newlines
// stripped, then the calls behind a newline when there was content.
// `reason` is the turn's reasoning field and `tag` the block it names
// (ifm|think, ifm|think_fast, ifm|think_faster); with reason NULL the
// content is searched for a closed block the way the template splits one
// out of it. Every framing byte is Runner's (marked), the text the caller's.
void k2h_assistant_body(const char *reason, const char *tag, const char *text,
                        const jv *calls, sbuf *out) {
    const char *c = text ? text : "";
    const char *th = "", *th_e = th;
    bool has_content = c[0] != 0;
    if (!tag) tag = "ifm|think";
    if (reason) {
        th = reason;
        th_e = reason + strlen(reason);
    } else {
        static const char *tags[] = { "ifm|think", "ifm|think_fast", "ifm|think_faster" };
        for (size_t k = 0; k < 3; k++) {
            char open[32], close[32];
            snprintf(open, sizeof open, "<%s>", tags[k]);
            snprintf(close, sizeof close, "</%s>", tags[k]);
            const char *first = strstr(c, close);
            if (!first) continue;
            // content.split(close)[0].rstrip('\n').split(open)[-1].lstrip('\n')
            const char *a = c, *b = first;
            while (b > a && b[-1] == '\n') b--;
            size_t ol = strlen(open);
            for (const char *q = a; q + ol <= b; q++)
                if (!memcmp(q, open, ol)) a = q + ol;
            while (a < b && *a == '\n') a++;
            th = a; th_e = b;
            // content.split(close)[-1].lstrip('\n')
            const char *last = first;
            for (const char *q = strstr(first + 1, close); q; q = strstr(q + 1, close))
                last = q;
            c = last + strlen(close);
            while (*c == '\n') c++;
            has_content = c[0] != 0;
            tag = tags[k];
            break;
        }
    }
    char fr[48];
    snprintf(fr, sizeof fr, "<%s>\n", tag);
    pl_lit(out, fr);
    if (th_e > th) {
        sb_put(out, th, (size_t)(th_e - th));
        snprintf(fr, sizeof fr, "\n</%s>\n", tag);
    } else {
        snprintf(fr, sizeof fr, "</%s>\n", tag);
    }
    pl_lit(out, fr);
    while (*c == '\n') c++;
    sb_put(out, c, strlen(c));
    if (calls && calls->type == J_ARR && calls->n > 0) {
        if (has_content) pl_lit(out, "\n");
        tool_history_render_for(TMPL_K2H, calls, has_content, out);
    }
}

static size_t render_k2h(const chat_msg *msgs, int n_msgs, bool add_assistant,
                         int thinking, const jv *tools, char *out, size_t cap,
                         render_state *st) {
    // The template opens with `{{- bos_token }}`; that token comes from the
    // tokenizer (tokenizer.c prepends it for k2-horizon), never from here
    size_t off = 0;
    int first = n_msgs > 0 && !strcmp(msgs[0].role, "system") ? 1 : 0;
    if (tools && tools->type == J_ARR && tools->n > 0) {
        sbuf decl = {0};
        tools_render_for(TMPL_K2H, tools, &decl);
        if (decl.failed) { free(decl.s); return SIZE_MAX; }
        off = emit_raw(out, cap, off, "<|ifm|im_start|>system\n", NULL, NULL);
        off = emit(out, cap, off, "%s", decl.s ? decl.s : "", NULL);
        free(decl.s);
        if (first && msgs[0].content[0])
            off = emit(out, cap, off, "\n\n%s", msgs[0].content, NULL);
        off = emit_raw(out, cap, off, "<|ifm|im_end|>", NULL, NULL);
    } else if (first) {
        off = emit(out, cap, off, "<|ifm|im_start|>system\n%s<|ifm|im_end|>",
                   msgs[0].content, NULL);
    }
    for (int i = first; i < n_msgs; i++) {
        const char *role = msgs[i].role, *c = msgs[i].content;
        if (!strcmp(role, "user") || !strcmp(role, "system") || !strcmp(role, "tool")) {
            off = emit_raw(out, cap, off, "<|ifm|im_start|>%s\n", role, NULL);
            off = emit(out, cap, off, "%s<|ifm|im_end|>", c, NULL);
        } else if (!strcmp(role, "assistant")) {
            off = emit_raw(out, cap, off, "<|ifm|im_start|>assistant\n", NULL, NULL);
            if (builder_starts(c, "<ifm|think")) {
                // assembled by the serving layer (k2h_assistant_body)
                off = emit(out, cap, off, "%s", c, NULL);
            } else {
                sbuf b = {0};
                k2h_assistant_body(NULL, NULL, c, NULL, &b);
                if (b.failed) { free(b.s); return SIZE_MAX; }
                off = emit(out, cap, off, "%s", b.s ? b.s : "", NULL);
                free(b.s);
            }
            off = emit_raw(out, cap, off, "<|ifm|im_end|>", NULL, NULL);
        }
    }
    if (add_assistant) {
        bool closed = (thinking & THINK_MODE_MASK) == THINK_OFF;
        off = emit_raw(out, cap, off,
                       closed ? "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n"
                              : "<|ifm|im_start|>assistant\n<ifm|think>\n",
                       NULL, NULL);
        st->reasoning_open = !closed;
        st->opener = closed ? NULL : "<ifm|think>\n";
    }
    return off;
}

// TMPL_FLINT (RecursiveSI/flint chat_template.jinja at 2a247be0).
// flint_text(): the template's filter over caller text, its replaces applied
// in its order, each over the whole string (so a spelling the first pass
// leaves behind is not re-examined by it): NUL, <think> and </think> are
// dropped, and the seven role and boundary tokens are HTML-escaped.
static char *flint_text(const char *s) {
    static const char *const from[] = { "<think>", "</think>",
        "<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>",
        "<|user|>", "<|assistant|>", "<|observation|>" };
    static const char *const to[] = { "", "",
        "&lt;|begin_of_text|&gt;", "&lt;|end_of_text|&gt;", "&lt;|system|&gt;",
        "&lt;|developer|&gt;", "&lt;|user|&gt;", "&lt;|assistant|&gt;",
        "&lt;|observation|&gt;" };
    size_t n = strlen(s);
    char *cur = malloc(n + 1);
    if (!cur) return NULL;
    memcpy(cur, s, n + 1);   // a C string holds no NUL to drop
    for (size_t k = 0; k < sizeof from / sizeof *from; k++) {
        if (!strstr(cur, from[k])) continue;
        sbuf b = {0};
        size_t fl = strlen(from[k]);
        for (const char *p = cur, *q; ; p = q + fl) {
            q = strstr(p, from[k]);
            if (!q) { sb_put(&b, p, strlen(p)); break; }
            sb_put(&b, p, (size_t)(q - p));
            sb_put(&b, to[k], strlen(to[k]));
        }
        sb_put(&b, "", 0);
        free(cur);
        if (b.failed || !b.s) { free(b.s); return NULL; }
        cur = b.s;
    }
    return cur;
}

static size_t render_flint(const chat_msg *msgs, int n_msgs, bool add_assistant,
                           const jv *tools, char *out, size_t cap) {
    size_t off = 0;
    sbuf pre = {0};
    if (tools && tools->type == J_ARR && tools->n > 0) {
        tools_render_for(TMPL_FLINT, tools, &pre);
        if (pre.failed) { free(pre.s); return SIZE_MAX; }
    }
    bool pending = true;   // the template's ns.tools_pending
    for (int i = 0; i < n_msgs; i++) {
        const char *role = msgs[i].role;
        if (pending && strcmp(role, "system")) {
            if (pre.s) off = emit(out, cap, off, "%s", pre.s, NULL);
            pending = false;
        }
        const char *tag = !strcmp(role, "system") ? "<|system|>"
                        : !strcmp(role, "developer") ? "<|developer|>"
                        : !strcmp(role, "user") ? "<|user|>" : NULL;
        if (tag || !strcmp(role, "tool")) {
            char *t = flint_text(msgs[i].content);
            if (!t) { free(pre.s); return SIZE_MAX; }
            if (tag) {
                off = emit_raw(out, cap, off, "%s", tag, NULL);
                off = emit(out, cap, off, "%s", t, NULL);
            } else {
                off = emit(out, cap, off, "<|observation|><tool_response>%s"
                                          "</tool_response>", t, NULL);
            }
            free(t);
        } else if (!strcmp(role, "assistant")) {
            // the serving layer wrote <think>R</think> (when the turn had
            // reasoning) and the calls into the content; the template writes
            // the assistant's text unfiltered
            off = emit(out, cap, off, "<|assistant|>%s", msgs[i].content, NULL);
        }
    }
    if (pending && pre.s) off = emit(out, cap, off, "%s", pre.s, NULL);
    free(pre.s);
    if (add_assistant) off = emit_raw(out, cap, off, "<|assistant|>", NULL, NULL);
    return off;
}

size_t render_messages_state(int tmpl, const chat_msg *msgs, int n_msgs,
                             bool add_assistant, int thinking,
                             const jv *tools,
                             char *out, size_t cap, render_state *st) {
    return render_messages_state_rf(tmpl, msgs, n_msgs, add_assistant, thinking,
                                    tools, NULL, out, cap, st);
}

size_t render_messages_state_rf(int tmpl, const chat_msg *msgs, int n_msgs,
                                bool add_assistant, int thinking,
                                const jv *tools, const jv *response_schema,
                                char *out, size_t cap, render_state *st) {
    render_state unused;
    if (!st) st = &unused;
    *st = (render_state){ .reasoning_open = false, .opener = NULL,
                          .think_mode = thinking & THINK_MODE_MASK };
    size_t off = 0;
    if (cap) out[0] = 0;
    switch (tmpl) {
    case TMPL_NEMOTRON:
        return render_nemotron_nano(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_ORNITH:
    case TMPL_QWEN35:
    case TMPL_QWEN35_NOTHINK:
    case TMPL_QWEN36:
    case TMPL_MINICPMV:
    case TMPL_MINICPMV_FIXED:
        return render_qwen35(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_QWEN3_CODER:
        return render_qwen3_coder(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_MIMO:
        return render_mimo(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_SPARK:
    case TMPL_SPARK25:
        return render_spark(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_K2H:
        return render_k2h(msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_FLINT:
        return render_flint(msgs, n_msgs, add_assistant, tools, out, cap);
    case TMPL_QWEN38:
        return render_qwen38(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_QWEN4:
        return render_qwen4(msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_GRANITE42:
    case TMPL_NEMOTRON35:
        return render_granite42(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_HERMES4:
        return render_hermes4(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_CHATML:
    case TMPL_TRINITY:
    case TMPL_CHATML_THINK:
    case TMPL_MELLUM:
    case TMPL_MINICPM5:
        return render_chatml(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_OLMO3:
        return render_olmo3(msgs, n_msgs, add_assistant, out, cap, st);
    case TMPL_LFM2:
    case TMPL_LFM2_8B:
    case TMPL_LFM2_24B:
        return render_lfm2(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_LLAMA3:
        for (int i = 0; i < n_msgs; i++)
            off = emit(out, cap, off,
                       "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>",
                       msgs[i].role, msgs[i].content);
        if (add_assistant)
            off = emit(out, cap, off,
                       "<|start_header_id|>assistant<|end_header_id|>\n\n", NULL, NULL);
        break;
    case TMPL_OLMO2:
        // allenai/OLMo-2-0425-1B-Instruct's template (revision 48d788ec, the same bytes as its GGUF's), branch for
        // branch:
        // - BOS (<|endoftext|>) once, written here. Runner's other families leave BOS to the tokenizer, and that
        //   would give none here: this family's tokenizer.json has no post-processor (a plain encode adds no BOS)
        //   and its GGUF no add_bos_token, so the template is the one source, as it is for the publisher;
        // - system and user: the tag, the content and a newline;
        // - assistant: the tag, the content and the eos, then a newline unless it is the last message;
        // - any other role: nothing (the server refuses the tool protocol by name rather than let it vanish);
        // - the generation prompt after the last message only, so none without messages.
        // After the BOS it is Tulu 3's template on OLMo 2's vocabulary, so the turns are TMPL_TULU3_OLMO2's.
        off = emit(out, cap, off, "<|endoftext|>", NULL, NULL);
        // fall through
    case TMPL_TULU3:
    case TMPL_TULU3_OLMO2: {
        // Tulu 3's template (allenai/Llama-3.1-Tulu-3-8B revision 66694379, and OLMo-2-0325-32B-Instruct's, the same
        // bytes; R4.50.11): OLMo 2's turns, no BOS written. The eos is the file's: Tulu 3's <|end_of_text|>, OLMo
        // 2's <|endoftext|> (TMPL_OLMO2 and TMPL_TULU3_OLMO2).
        const bool l3 = tmpl == TMPL_TULU3;
        for (int i = 0; i < n_msgs; i++) {
            const char *r = msgs[i].role;
            if (!strcmp(r, "system"))
                off = emit(out, cap, off, "<|system|>\n%s\n", msgs[i].content, NULL);
            else if (!strcmp(r, "user"))
                off = emit(out, cap, off, "<|user|>\n%s\n", msgs[i].content, NULL);
            else if (!strcmp(r, "assistant"))
                off = emit(out, cap, off,
                           i + 1 < n_msgs ? (l3 ? "<|assistant|>\n%s<|end_of_text|>\n" : "<|assistant|>\n%s<|endoftext|>\n")
                                          : (l3 ? "<|assistant|>\n%s<|end_of_text|>" : "<|assistant|>\n%s<|endoftext|>"),
                           msgs[i].content, NULL);
        }
        if (add_assistant && n_msgs > 0) off = emit(out, cap, off, "<|assistant|>\n", NULL, NULL);
        break;
    }
    case TMPL_ZEPHYR:
        for (int i = 0; i < n_msgs; i++)
        {   // the role sits inside the control token: template-owned
            off = emit_raw(out, cap, off, "<|%s|>\n", msgs[i].role, NULL);
            off = emit(out, cap, off, "%s</s>\n", msgs[i].content, NULL);
        }
        if (add_assistant)
            off = emit(out, cap, off, "<|assistant|>\n", NULL, NULL);
        break;
    case TMPL_PHI3:
        // same <|role|> framing as zephyr, but turns end with <|end|>
        for (int i = 0; i < n_msgs; i++)
        {
            off = emit_raw(out, cap, off, "<|%s|>\n", msgs[i].role, NULL);
            off = emit(out, cap, off, "%s<|end|>\n", msgs[i].content, NULL);
        }
        // ...and, unlike zephyr, its reference has an `else` arm: with no
        // generation prompt the render ends with the eos token
        // (microsoft/Phi-3.5-mini-instruct spells it '<|endoftext|>').
        if (add_assistant)
            off = emit(out, cap, off, "<|assistant|>\n", NULL, NULL);
        else {
            size_t before = off;
            off = emit(out, cap, off, "<|endoftext|>", NULL, NULL);
            st->close_len = off - before;
        }
        break;
    case TMPL_PHI4:
        // microsoft/Phi-4-mini-instruct: the same tags with no newline
        // anywhere, every role rendered the same way, and the same eos arm.
        for (int i = 0; i < n_msgs; i++) {
            off = emit_raw(out, cap, off, "<|%s|>", msgs[i].role, NULL);
            off = emit(out, cap, off, "%s<|end|>", msgs[i].content, NULL);
        }
        if (add_assistant)
            off = emit(out, cap, off, "<|assistant|>", NULL, NULL);
        else {
            size_t before = off;
            off = emit(out, cap, off, "<|endoftext|>", NULL, NULL);
            st->close_len = off - before;
        }
        break;
    case TMPL_APERTUS:
    case TMPL_APERTUS15:
        return render_apertus(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_HARMONY:
        return render_harmony(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_INKLING2:
        return render_inkling(msgs, n_msgs, tools, out, cap);
    case TMPL_MUSE:
        return render_muse(tmpl, msgs, n_msgs, add_assistant, thinking, tools,
                           response_schema, out, cap, st);
    case TMPL_MUSE15:
        return render_muse15(msgs, n_msgs, add_assistant, thinking, tools, response_schema, out, cap, st);
    case TMPL_GRANITE:
    case TMPL_GRANITE4:
        return render_granite(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_GEMMA4_MAINLINE:
    case TMPL_GEMMA4:
    case TMPL_GEMMA4_BOLT:
        return render_gemma4(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_GEMMA:
        return render_gemma(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_LLAMA2:
    case TMPL_LLAMA2_FALLBACK:
        return render_llama2(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_MISTRAL:
    case TMPL_MISTRAL_V1:
    case TMPL_MISTRAL_NEMO:
        return render_mistral(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_MISTRAL_SYS:
        return render_mistral_sys(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_MISTRAL_V15:
        return render_mistral_v15(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_KIMI_K3:
        return render_kimi_k3(tmpl, msgs, n_msgs, add_assistant, thinking, tools, out, cap, st);
    case TMPL_KIMI: {
        if (tools && tools->type == J_ARR && tools->n > 0) {
            sbuf decl = {0};
            tools_render_for(tmpl, tools, &decl);
            if (decl.failed) { free(decl.s); return SIZE_MAX; }
            off = emit_raw(out, cap, off, "<|im_system|>", NULL, NULL);
            off = emit(out, cap, off, "tool_declare", NULL, NULL);
            off = emit_raw(out, cap, off, "<|im_middle|>", NULL, NULL);
            off = emit(out, cap, off, "%s", decl.s ? decl.s : "", NULL);
            off = emit_raw(out, cap, off, "<|im_end|>", NULL, NULL);
            free(decl.s);
        }
        for (int i = 0; i < n_msgs; i++) {
            const chat_msg *m = &msgs[i];
            const char *role = m->role ? m->role : "user";
            const char *rname = (m->name && m->name[0]) ? m->name : NULL;
            if (!rname && m->source) {
                const char *sn = jv_str(jv_get((jv *)m->source, "name"), NULL);
                if (sn && sn[0]) rname = sn;
            }
            if (!rname) rname = role;
            const char *tag = !strcmp(role, "user") ? "<|im_user|>"
                            : !strcmp(role, "assistant") ? "<|im_assistant|>"
                            : "<|im_system|>";
            off = emit_raw(out, cap, off, tag, NULL, NULL);
            off = emit(out, cap, off, "%s", rname, NULL);
            off = emit_raw(out, cap, off, "<|im_middle|>", NULL, NULL);
            const char *c = m->content ? m->content : "";
            if (!strcmp(role, "tool")) {
                const char *cid = NULL;
                const char *body = c;
                char cid_buf[96];
                if (!strncmp(c, "## Return of ", 13)) {
                    const char *nl = strchr(c + 13, '\n');
                    if (nl && (size_t)(nl - (c + 13)) < sizeof cid_buf) {
                        memcpy(cid_buf, c + 13, (size_t)(nl - (c + 13)));
                        cid_buf[nl - (c + 13)] = '\0';
                        cid = cid_buf;
                        body = nl + 1;
                    }
                } else {
                    cid = m->source ? jv_str(jv_get((jv *)m->source, "tool_call_id"), "") : "";
                }
                if (cid) {
                    char resolved[160];
                    if (!strncmp(cid, "call_", 5) && cid[5]) {
                        bool digits = true;
                        for (const char *d = cid + 5; *d; d++)
                            if (*d < '0' || *d > '9') { digits = false; break; }
                        if (digits) {
                            for (int mi = i - 1; mi >= 0; mi--) {
                                jv *tcs = msgs[mi].source ? jv_get((jv *)msgs[mi].source, "tool_calls") : NULL;
                                if (!tcs || tcs->type != J_ARR) continue;
                                for (int ci = 0; ci < tcs->n; ci++) {
                                    const char *tid = jv_str(jv_get(tcs->items[ci], "id"), NULL);
                                    const char *fnm = jv_str(jv_get(jv_get(tcs->items[ci], "function"), "name"), NULL);
                                    if (tid && !strcmp(tid, cid) && fnm && fnm[0]) {
                                        snprintf(resolved, sizeof resolved, "functions.%s:%s", fnm, cid + 5);
                                        cid = resolved;
                                        mi = -1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    off = emit(out, cap, off, "## Return of %s\n%s", cid, body);
                } else {
                    off = emit(out, cap, off, "%s", c, NULL);
                }
            } else {
                off = emit(out, cap, off, "%s", c, NULL);
            }
            off = emit_raw(out, cap, off, "<|im_end|>", NULL, NULL);
        }
        if (add_assistant) {
            off = emit_raw(out, cap, off, "<|im_assistant|>", NULL, NULL);
            off = emit(out, cap, off, "assistant", NULL, NULL);
            off = emit_raw(out, cap, off, "<|im_middle|>", NULL, NULL);
        }
        break;
    }
    case TMPL_DEEPSEEK2:
        // the template drops any other role silently, as here
        for (int i = 0; i < n_msgs; i++) {
            if (!strcmp(msgs[i].role, "user"))
                off = emit(out, cap, off, "User: %s\n\n", msgs[i].content, NULL);
            else if (!strcmp(msgs[i].role, "assistant"))
                off = emit(out, cap, off, "Assistant: %s<｜end▁of▁sentence｜>",
                           msgs[i].content, NULL);
            else if (!strcmp(msgs[i].role, "system"))
                off = emit(out, cap, off, "%s\n\n", msgs[i].content, NULL);
        }
        if (add_assistant)
            off = emit(out, cap, off, "Assistant:", NULL, NULL);
        break;
    default: // TMPL_RAW: concatenate contents
        for (int i = 0; i < n_msgs; i++)
            off = emit(out, cap, off, "%s", msgs[i].content, NULL);
        break;
    }
    return off;
}

size_t render_messages_with_tools(int tmpl, const chat_msg *msgs, int n_msgs,
                                  bool add_assistant, int thinking,
                                  const jv *tools,
                                  char *out, size_t cap) {
    return render_messages_state(tmpl, msgs, n_msgs, add_assistant, thinking,
                                 tools, out, cap, NULL);
}

size_t render_messages(int tmpl, const chat_msg *msgs, int n_msgs,
                       bool add_assistant, int thinking,
                       char *out, size_t cap) {
    // the legacy entry is the one the byte-comparing tests use: a complete
    // render is handed back as the text the model reads, marks lifted
    size_t n = render_messages_with_tools(tmpl, msgs, n_msgs, add_assistant,
                                          thinking, NULL, out, cap);
    if (n != SIZE_MAX && n < cap) tok_strip_marks(out);
    return n;
}

// ------------------------------------------------- thinking-tag splitter

// Some models interleave thinking blocks with plain text anywhere in a response
// (thought . answer . thought . ...), so the splitter scans the whole stream:
// bytes between open and close tags are reasoning, the rest is content. The
// last strlen(tag)-1 bytes are held back while scanning so a tag split across
// chunk boundaries still resolves.

enum { TS_CONTENT, TS_WS, TS_THINK, TS_NL };   // TS_NL: newlines after a close (trim_nl)

void think_init(think_split *t, const char *open, const char *close) {
    memset(t, 0, sizeof(*t));
    t->open  = open;
    t->close = close;
}

void think_init_reasoning(think_split *t, const char *open, const char *close) {
    think_init(t, open, close);
    if (open) t->state = TS_THINK;
}

void think_trim_newlines(think_split *t, bool on) {
    t->trim_nl = on;
}

void think_free(think_split *t) {
    free(t->buf);
    t->buf = NULL;
    t->n = t->cap = 0;
}

static void ts_keep(think_split *t, const char *b, int n) {
    // b always points into t->buf and n <= what feed() already grew cap to,
    // so no realloc may happen here — it would free the memory b points into
    memmove(t->buf, b, n);
    t->n = n;
}

static const char *ts_find(const char *p, int len, const char *tag, int tl) {
    for (int i = 0; i + tl <= len; i++)
        if (memcmp(p + i, tag, tl) == 0) return p + i;
    return NULL;
}

int think_feed(think_split *t, const char *bytes, int n, think_cb cb, void *ud) {
    if (!t->open) return n > 0 ? cb(ud, 0, bytes, n) : 0;

    if (t->n + n > t->cap) {
        int ncap = t->n + n + 64;
        // realloc into a temp: on failure the old buffer is still valid and must
        // not be leaked or written through a NULL pointer. Abort cleanly (a
        // nonzero return stops the generation stream, like the g->dead path).
        char *nb = realloc(t->buf, (size_t)ncap);
        if (!nb) return 1;
        t->buf = nb;
        t->cap = ncap;
    }
    memcpy(t->buf + t->n, bytes, n);
    t->n += n;
    const char *p = t->buf;
    int len = t->n;
    int ol = (int)strlen(t->open), cl = (int)strlen(t->close);

    for (;;) {
        if (t->state == TS_WS) { // drop whitespace after an open tag
            while (len > 0 && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) {
                p++; len--;
            }
            if (len == 0) { t->n = 0; return 0; }
            t->state = TS_THINK;
        }
        if (t->state == TS_NL) { // drop newlines after a close tag
            while (len > 0 && *p == '\n') { p++; len--; }
            if (len == 0) { t->n = 0; return 0; }
            t->state = TS_CONTENT;
        }
        bool     think = t->state == TS_THINK;
        const char *tag = think ? t->close : t->open;
        int          tl = think ? cl : ol;
        const char   *q = ts_find(p, len, tag, tl);
        if (!q) {
            int hold = tl - 1 < len ? tl - 1 : len;   // possible partial tag
            // reasoning newlines that may turn out to precede the close wait
            // with it: the bytes come back on the next feed
            if (think && t->trim_nl)
                while (hold < len && p[len - hold - 1] == '\n') hold++;
            int rc = len - hold > 0 ? cb(ud, think, p, len - hold) : 0;
            ts_keep(t, p + (len - hold), hold);
            return rc;
        }
        int seg = (int)(q - p);
        if (think && t->trim_nl)
            while (seg > 0 && p[seg - 1] == '\n') seg--;
        int rc = seg > 0 ? cb(ud, think, p, seg) : 0;
        if (rc) { ts_keep(t, q + tl, len - (int)(q - p) - tl); return rc; }
        len -= (int)(q - p) + tl;
        p = q + tl;
        t->state = think ? (t->trim_nl ? TS_NL : TS_CONTENT) : TS_WS;
    }
}

int think_finish(think_split *t, think_cb cb, void *ud) {
    if (!t->open || t->n == 0) { t->n = 0; return 0; }
    // a held partial tag never completed: it is literal text of whichever
    // section we were in (whitespace after an open tag is dropped)
    int rc = t->state == TS_WS || t->state == TS_NL ? 0
           : cb(ud, t->state == TS_THINK, t->buf, t->n);
    t->n = 0;
    return rc;
}

// ------------------------------------------------- tool-call convention

// parse gemma4 tool-call blocks — <|tool_call>call:NAME{json}<tool_call|> —
// out of the content, appending OpenAI tool_calls items to tc. Returns the
// number of calls; content is compacted in place.
// OpenAI "tools" declarations rendered as a system turn, teaching the model
// the call syntax tool_calls_parse reads back. The trained template's native
// declaration macros are more elaborate; this works in practice.
void tools_render(const jv *tools, sbuf *out) {
    if (!tools || tools->type != J_ARR || tools->n == 0) return;
    pl_lit(out, "You have these tools available. To call one, reply with "
                "exactly <|tool_call>call:NAME{json arguments}<tool_call|> "
                "and nothing else. Tools:\n");
    jv_dump(tools, out);
}

// Jinja's string filter for scalar values; collections use tojson.
static void coder_value(const jv *v, sbuf *out) {
    if (!v) return;
    if (v->type == J_STR) sb_lit(out, v->str);
    else if (v->type == J_BOOL) sb_lit(out, v->b ? "True" : "False");
    else if (v->type == J_NULL) sb_lit(out, "None");
    else jv_dump_tojson(v, out);
}

static void coder_field(const char *key, const jv *v, bool trim, sbuf *out) {
    if (!v) return;
    pl_fmt(out, "\n<%s>", key);
    if (trim && v->type == J_STR) {
        const char *e = trim_right(v->str, v->str + strlen(v->str));
        const char *b = trim_left(v->str, e);
        sb_put(out, b, (size_t)(e-b));
    } else coder_value(v, out);
    pl_fmt(out, "</%s>", key);
}

static void coder_extra(const jv *v, const char *handled, sbuf *out) {
    if (!v || v->type != J_OBJ) return;
    for (int i = 0; i < v->n; i++) {
        // Each handled name is delimited, so a key such as "typename"
        // cannot be confused with the handled "type".
        bool skip = false;
        const char *p = handled;
        while (*p) {
            const char *e = strchr(p, '|');
            if (!e) e = p + strlen(p);
            if (strlen(v->keys[i]) == (size_t)(e-p) && !strncmp(v->keys[i],p,e-p)) skip = true;
            p = *e ? e+1 : e;
        }
        if (!skip) coder_field(v->keys[i], v->items[i], false, out);
    }
}

// Qwen3-Coder's declaration; `nemotron` is Nemotron 3.5's copy of it, which
// writes a parameter's `enum` right after its description and the
// parameters' `required` after their other keys, where Qwen3-Coder writes
// both wherever the key falls.
static void coder_declaration(jv *tool, bool nemotron, sbuf *out) {
    jv *fn = jv_get(tool, "function");
    if (!fn) fn = tool;
    pl_lit(out, "<function>");
    coder_field("name", jv_get(fn,"name"), false, out);
    coder_field("description", jv_get(fn,"description"), true, out);
    pl_lit(out, "\n<parameters>");
    jv *params = jv_get(fn,"parameters");
    jv *props = jv_get(params,"properties");
    for (int i=0; props && props->type == J_OBJ && i<props->n; i++) {
        jv *spec = props->items[i];
        pl_fmt(out, "\n<parameter>\n<name>%s</name>",props->keys[i]);
        coder_field("type",jv_get(spec,"type"),false,out);
        coder_field("description",jv_get(spec,"description"),true,out);
        if (nemotron) coder_field("enum",jv_get(spec,"enum"),false,out);
        coder_extra(spec,nemotron ? "name|type|description|enum"
                                  : "name|type|description",out);
        pl_lit(out,"\n</parameter>");
    }
    coder_extra(params,nemotron ? "type|properties|required" : "type|properties",out);
    if (nemotron) coder_field("required",jv_get(params,"required"),false,out);
    pl_lit(out,"\n</parameters>");
    coder_extra(fn,"type|name|description|parameters",out);
    pl_lit(out,"\n</function>");
}

void tools_render_for(int tmpl, const jv *tools, sbuf *out) {
    if (tmpl == TMPL_KIMI || tmpl == TMPL_KIMI_K3) {
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        if (tmpl == TMPL_KIMI_K3) {
            jv *sorted = kimi_k3_deep_sort(tools);
            if (sorted) { jv_dump(sorted, out); jv_free(sorted); return; }
        }
        jv_dump(tools, out);
        return;
    }
    if (tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15) {
        // the [SYSTEM_PROMPT] form: the caller's tools list as one tojson,
        // `[AVAILABLE_TOOLS]` + (tools|tojson) + `[/AVAILABLE_TOOLS]`; the
        // renderer puts the block right after the system prompt
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "[AVAILABLE_TOOLS]");
        jv_dump_tojson(tools, out);
        pl_lit(out, "[/AVAILABLE_TOOLS]");
        return;
    }
    if (tmpl == TMPL_MISTRAL || tmpl == TMPL_MISTRAL_NEMO) {
        // mistralai/Mistral-7B-Instruct-v0.3 and Mistral-Nemo-Instruct-2407
        // chat_template, verbatim: `[AVAILABLE_TOOLS] [` (Nemo: no space),
        // each function as `{"type": "function", "function": {` + its keys in
        // order except `return`, a string value concatenated raw between
        // quotes (no escaping, as the reference does) and any other through
        // tojson, then `}}`; the list closes `][/AVAILABLE_TOOLS]`. The
        // renderer puts the block right before the last user turn.
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, tmpl == TMPL_MISTRAL_NEMO ? "[AVAILABLE_TOOLS][" : "[AVAILABLE_TOOLS] [");
        for (int i = 0; i < tools->n; i++) {
            const jv *fn = jv_get(tools->items[i], "function");
            if (i) pl_lit(out, ", ");
            pl_lit(out, "{\"type\": \"function\", \"function\": {");
            int k = 0;
            for (int j = 0; fn && fn->type == J_OBJ && j < fn->n; j++) {
                const char *key = fn->keys[j];
                const jv *val = fn->items[j];
                if (!strcmp(key, "return")) continue;
                if (k++) pl_lit(out, ", ");
                pl_lit(out, "\"");
                sb_put(out, key, strlen(key));
                if (val && val->type == J_STR) {
                    pl_lit(out, "\": \"");
                    sb_put(out, val->str, strlen(val->str));
                    pl_lit(out, "\"");
                } else {
                    pl_lit(out, "\": ");
                    if (val) jv_dump_tojson(val, out);
                    else     pl_lit(out, "null");
                }
            }
            pl_lit(out, "}}");
        }
        pl_lit(out, "][/AVAILABLE_TOOLS]");
        return;
    }
    if (tmpl == TMPL_NEMOTRON) {
        // nvidia/NVIDIA-Nemotron-Nano-9B-v2 chat_template, verbatim: the
        // unwrapped function objects as one JSON list, then the format note,
        // whose example keeps the template's own doubled braces (they are in
        // a string literal there, not jinja syntax)
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "You can use the following tools to assist the user if required:\n<AVAILABLE_TOOLS>[");
        for (int i = 0; i < tools->n; i++) {
            const jv *fn = jv_get(tools->items[i], "function");
            if (!fn) fn = tools->items[i];
            if (i) pl_lit(out, ", ");
            jv_dump_tojson(fn, out);
        }
        pl_lit(out, "]</AVAILABLE_TOOLS>\n\n"
                    "If you decide to call any tool(s), use the following format:\n"
                    "<TOOLCALL>[{{\"name\": \"tool_name1\", \"arguments\": \"tool_args1\"}}, "
                    "{{\"name\": \"tool_name2\", \"arguments\": \"tool_args2\"}}]</TOOLCALL>\n\n"
                    "The user will execute tool-calls and return responses from tool(s) in this format:\n"
                    "<TOOL_RESPONSE>[{{\"tool_response1\"}}, {{\"tool_response2\"}}]</TOOL_RESPONSE>\n\n"
                    "Based on the tool responses, you can call additional tools if needed, correct "
                    "tool calls if any errors are found, or just respond to the user.");
        return;
    }
    if (tmpl == TMPL_FLINT) {
        // flint's tool_preamble: a <|system|> turn of its own, each
        // declaration's FUNCTION object as tojson(ensure_ascii=False), then
        // the call-format line; render_flint places it. The template's
        // source puts each object on a line of its own, but trim_blocks eats
        // the newline after every `{%- set fn ... %}` and `{%- endfor %}`, so
        // as rendered the objects run together and `</tools>` follows the last
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "<|system|>\n# Tools\n\nYou may call one or more functions to "
                    "assist with the user query.\n\nYou are provided with function "
                    "signatures within <tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            const jv *fn = jv_get(tools->items[i], "function");
            if (!fn) fn = tools->items[i];
            jv_dump_tojson(fn, out);
        }
        pl_lit(out, "</tools>\n\nFor each function call, output the function name "
                    "and arguments within the following XML format:\n<tool_call>"
                    "{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>"
                    "{arg-value-1}</arg_value>...</tool_call>\n");
        return;
    }
    if (tmpl == TMPL_K2H) {
        // K2-Horizon's tool section of the system turn (render_system_with_
        // tools, markdown presentation and xml calls); render_k2h frames it
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        k2_tools_section(tools, out);
        return;
    }
    if (tmpl_spark(tmpl)) {
        // Spark's system block: each declaration's FUNCTION object, one per
        // line inside <tools>; X2.6 writes it as `tojson(separators=(',',
        // ':'))` after a blank line, X2.5 as plain `tojson` with no blank
        // line before the heading
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, tmpl == TMPL_SPARK
                    ? "\n\n## Tools\nYou have access to the following functions:\n<tools>"
                    : "## Tools\nYou have access to the following functions:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            const jv *fn = jv_get(tools->items[i], "function");
            if (!fn) fn = tools->items[i];
            pl_lit(out, "\n");
            if (tmpl == TMPL_SPARK) jv_dump(fn, out);
            else jv_dump_tojson(fn, out);
        }
        pl_lit(out, "\n</tools>");
        return;
    }
    if (tmpl_lfm2(tmpl)) {
        // chat_template.jinja: `List of tools: [`, each declaration's tojson
        // joined by `, `, then `]`
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "List of tools: [");
        for (int i = 0; i < tools->n; i++) {
            if (i) pl_lit(out, ", ");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "]");
        return;
    }
    if (tmpl == TMPL_MIMO) {
        // MiMo's render_tools macro, verbatim
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "You are provided with the following tools:\n\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "\n</tools>");
        return;
    }
    if (tmpl == TMPL_MINICPM5) {
        // openbmb/MiniCPM5-2B chat_template.jinja, the tool_definitions
        // block verbatim: the declarations as tojson, then the guideline
        // text that spells the XML call shape and the CDATA rule.
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "# Tools\n\nYou are provided with function signatures "
                    "within <tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "\n</tools>\n\nTool usage guidelines:\n"
                    "- You may call zero or more functions. If no function calls "
                    "are needed, just answer normally and do not include any "
                    "<function ... </function>.\n"
                    "- When calling a function, return an XML object within "
                    "<function ... </function> using:\n"
                    "<function name=\"function-name\"><param name=\"param-name\">"
                    "param-value</param></function>\n"
                    "- param-value may be multi-line. If it contains <, & or "
                    "newline characters, wrap it in a CDATA block: "
                    "<param name=\"param-name\"><![CDATA[...multi-line value...]]>"
                    "</param>");
        return;
    }
    bool qwen = tmpl_chatml_plain(tmpl) || tmpl_chatml_think(tmpl);
    if (tmpl == TMPL_GRANITE4) {
        // ibm-granite/granite-4.0-h-* and granite-4.1-* chat_template,
        // verbatim (tools_system_message_prefix / _suffix)
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "You are a helpful assistant with access to the following tools. You may call one or more tools to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "\n</tools>\n\nFor each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.");
        return;
    }
    if (tmpl == TMPL_HERMES4) {
        // NousResearch/Hermes-4-14B chat_template, verbatim: appended to the
        // system text, the tools one per line, no instruction after the
        // example call
        if (!tools || tools->type != J_ARR || tools->n == 0) return;
        pl_lit(out, "\n\n# Tools\n\nYou are a function calling AI model. You may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n</tool_call>");
        return;
    }
    if (!tmpl_ornith_like(tmpl) && !tmpl_granite42_like(tmpl) &&
        tmpl != TMPL_QWEN38 && tmpl != TMPL_QWEN3_CODER && !qwen) {
        tools_render(tools, out);
        return;
    }
    if (!tools || tools->type != J_ARR || tools->n == 0) return;
    if (qwen) {
        pl_lit(out,
            "# Tools\n\nYou may call one or more functions to assist with the "
            "user query.\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            pl_lit(out, "\n");
            jv_dump_tojson(tools->items[i], out);
        }
        pl_lit(out,
            "\n</tools>\n\nFor each function call, return a json object with "
            "function name and arguments within <tool_call></tool_call> XML "
            "tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call>");
        return;
    }
    pl_lit(out, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (int i = 0; i < tools->n; i++) {
        pl_lit(out, "\n");
        if (tmpl == TMPL_QWEN3_CODER || tmpl == TMPL_NEMOTRON35) {
            coder_declaration(tools->items[i], tmpl == TMPL_NEMOTRON35, out);
            continue;
        }
        if (tmpl == TMPL_GRANITE42) {
            // granite 4.2 unwraps the OpenAI envelope (`tool.function` when
            // present) and writes the function object itself through its
            // tool_to_json macro: `"key": value` members joined by ", ",
            // minus `defer_loading` and `strict` (chat_template.jinja:1-11,
            // 58-65). ornith writes the WRAPPED declaration below.
            const jv *fn = jv_get(tools->items[i], "function");
            if (!fn) fn = tools->items[i];
            pl_lit(out, "{");
            if (fn->type == J_OBJ) {
                int first = 1;
                for (int k = 0; k < fn->n; k++) {
                    if (!strcmp(fn->keys[k], "defer_loading") ||
                        !strcmp(fn->keys[k], "strict")) continue;
                    if (!first) pl_lit(out, ", ");
                    first = 0;
                    pl_fmt(out, "\"%s\": ", fn->keys[k]);
                    jv_dump_tojson(fn->items[k], out);
                }
            }
            pl_lit(out, "}");
            continue;
        }
        // spaced for the same reason as muse above: ornith.jinja:50 is
        // `{{- tool | tojson }}`.
        jv_dump_tojson(tools->items[i], out);
    }
    // Verbatim from ornith.jinja:53. It was a PARAPHRASE until 2026-08-14 --
    // same instructions, fewer words, `value_2` for the multi-line example --
    // and paraphrasing a system prompt is not a stylistic liberty: this text
    // is what the model was instruction-tuned against, so every token that
    // differs is a token it never saw here. The reference's second example
    // value spans lines precisely BECAUSE it is teaching that a parameter may
    // (the shortened `value_2` taught the opposite by omission), and its
    // reminder list is four explicit rules where the paraphrase was three
    // clauses that dropped the "no function call available" case entirely.
    pl_lit(out,
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
        "following format with NO suffix:\n\n<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\nthat can span\n"
        "multiple lines\n</parameter>\n"
        "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner "
        "<function=...></function> block must be nested within "
        "<tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in "
        "natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like "
        "normal with your current knowledge and do not tell the user about "
        "function calls\n</IMPORTANT>");
}

const char *tool_result_name(const jv *messages, int message_index) {
    if (!messages || messages->type != J_ARR || message_index < 0 ||
        message_index >= messages->n) return NULL;
    jv *result = messages->items[message_index];
    const char *name = jv_str(jv_get(result, "name"), NULL);
    if (name && name[0]) return name;
    const char *id = jv_str(jv_get(result, "tool_call_id"), NULL);
    if (!id) return NULL;
    for (int i = 0; i < message_index; i++) {
        jv *calls = jv_get(messages->items[i], "tool_calls");
        if (!calls || calls->type != J_ARR) continue;
        for (int k = 0; k < calls->n; k++) {
            const char *candidate = jv_str(jv_get(calls->items[k], "id"), NULL);
            if (!candidate || strcmp(candidate, id)) continue;
            jv *fn = jv_get(calls->items[k], "function");
            const char *fname = jv_str(jv_get(fn, "name"), NULL);
            // A MATCH with no usable name keeps looking, and failing that
            // falls through to the id below. Returning here instead -- which
            // this did until 2026-08-14 -- made finding the call WORSE than
            // not finding it: an unmatched id still resolves to the id
            // itself, while a matched-but-nameless call resolved to NULL and
            // the turn was rendered for the template's `unknown` fallback.
            // server.c's harmony_result_name already scanned on for this
            // reason; the two now agree on everything except the final id
            // step, which Harmony deliberately does not take (it would author
            // a turn as a function named after an identifier).
            if (fname && fname[0]) return fname;
        }
    }
    return id[0] ? id : NULL;
}

// gemma-4's `format_argument` macro with escape_keys=False, which is how the
// reference writes a tool call's arguments. It is NOT JSON: object keys are
// bare, strings are delimited by the <|"|> token rather than by quotes (and
// are NOT escaped inside it), and members come out in `| dictsort` order.
//
//   {%- elif argument is string -%} {{- '<|"|>' + argument + '<|"|>' -}}
//   {%- elif argument is mapping -%} ... {%- if escape_keys -%} ... {%- else -%}
//                                        {{- key -}} {%- endif -%}
//
// The whole point of the <|"|> token is that a string argument needs no
// escaping: the delimiter is a token the vocabulary reserves, so a quote or a
// backslash in the value is ordinary text. Verified against the reference
// (2026-08-14): `{"s": 'he said "hi" \\ x'}` renders `s:<|"|>he said "hi" \ x
// <|"|>` with nothing escaped. g4_format_argument, which renders it, is up
// with the declaration macros it shares with -- the reference has one macro
// for both, and so does this file.

// The Mistral templates raise unless a tool call id is 9 alphanumeric
// characters. An id of that shape passes through; any other (OpenAI's
// `call_...`, Runner's own `call_0`) maps to 9 base-36 characters of its
// FNV-1a hash, so a call and the result that names it map alike.
void mistral_call_id(const char *id, char out[10]) {
    size_t n = id ? strlen(id) : 0;
    bool ok = n == 9;
    for (size_t i = 0; ok && i < n; i++)
        ok = (id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'z') ||
             (id[i] >= 'A' && id[i] <= 'Z');
    if (ok) { memcpy(out, id, 10); return; }
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)id[i]; h *= 1099511628211ULL; }
    static const char D[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 9; i++) { out[i] = D[h % 36]; h /= 36; }
    out[9] = 0;
}

// LFM2's format_arg_value: a string single-quoted with \\, ', \n and \r
// escaped (the template's four replaces, in its order), a list or mapping as
// its tojson, anything else as Jinja's `string` filter (True/False/None, a
// number as Python prints it).
// Python's repr() of a JSON value, which its str() is for anything but a
// string: a string quoted with ' unless it holds a ' and no ", escaping the
// backslash, that quote, \n, \r, \t and the other C0 bytes; True, False and
// None; a number as Jinja's string filter prints it; lists and dicts with
// ", " and ": " between.
static void lfm2_py_repr(const jv *v, sbuf *out) {
    if (v->type == J_STR) {
        char q = strchr(v->str, '\'') && !strchr(v->str, '"') ? '"' : '\'';
        sb_put(out, &q, 1);
        for (const unsigned char *p = (const unsigned char *)v->str; *p; p++) {
            if (*p == '\\')      sb_lit(out, "\\\\");
            else if (*p == q)    { sb_lit(out, "\\"); sb_put(out, &q, 1); }
            else if (*p == '\n') sb_lit(out, "\\n");
            else if (*p == '\r') sb_lit(out, "\\r");
            else if (*p == '\t') sb_lit(out, "\\t");
            else if (*p < 0x20 || *p == 0x7f) sb_fmt(out, "\\x%02x", *p);
            else sb_put(out, (const char *)p, 1);
        }
        sb_put(out, &q, 1);
    } else if (v->type == J_ARR || v->type == J_OBJ) {
        sb_lit(out, v->type == J_ARR ? "[" : "{");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_lit(out, ", ");
            if (v->type == J_OBJ) {
                jv key = { .type = J_STR, .str = v->keys[i] };
                lfm2_py_repr(&key, out);
                sb_lit(out, ": ");
            }
            lfm2_py_repr(v->items[i], out);
        }
        sb_lit(out, v->type == J_ARR ? "]" : "}");
    } else {
        coder_value(v, out);
    }
}

// LFM2.5-8B's format_arg_value (TMPL_LFM2_8B): a string between single
// quotes exactly as it is, a mapping as its tojson, anything else (a list
// included) as Python's str().
static void lfm2_8b_arg_value(const jv *v, sbuf *out) {
    if (v->type == J_STR) {
        sb_lit(out, "'");
        sb_put(out, v->str, strlen(v->str));
        sb_lit(out, "'");
    } else if (v->type == J_OBJ) {
        jv_dump_tojson(v, out);
    } else {
        lfm2_py_repr(v, out);
    }
}

static void lfm2_arg_value(const jv *v, sbuf *out) {
    if (v->type != J_STR) {
        if (v->type == J_ARR || v->type == J_OBJ) jv_dump_tojson(v, out);
        else coder_value(v, out);
        return;
    }
    sb_lit(out, "'");
    for (const char *c = v->str; *c; c++) {
        if (*c == '\\') sb_lit(out, "\\\\");
        else if (*c == '\'') sb_lit(out, "\\'");
        else if (*c == '\n') sb_lit(out, "\\n");
        else if (*c == '\r') sb_lit(out, "\\r");
        else sb_put(out, c, 1);
    }
    sb_lit(out, "'");
}

// A replayed call's arguments as the renderers below read them: the parsed document, or NULL for arguments that are
// not JSON, which each family writes its own way (`{}`, no parameters, the text as sent). An allocation failure is
// neither: it fails `out`, whose prompt every caller refuses (5xx), rather than replay the call without its arguments.
static jv *history_args(const char *s, sbuf *out) {
    bool oom = false;
    jv *v = s ? json_parse_ex(s, strlen(s), &oom) : NULL;
    if (oom) out->failed = true;
    return v;
}

void tool_history_render_for(int tmpl, const jv *calls,
                             bool turn_has_text, sbuf *out) {
    if (!calls || calls->type != J_ARR) return;
    if (tmpl == TMPL_KIMI_K3) {
        if (calls->n == 0) return;
        pl_lit(out, "<|open|>");
        sb_lit(out, "tools");
        pl_lit(out, "<|sep|>");
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            const char *name = jv_str(jv_get(fn, "name"), "");
            jv *args = jv_get(fn, "arguments");
            pl_lit(out, "<|open|>");
            sb_lit(out, "call tool=\"");
            for (const char *p = name; *p; p++) {
                if (*p == '&') sb_lit(out, "&amp;");
                else if (*p == '"') sb_lit(out, "&quot;");
                else sb_put(out, p, 1);
            }
            sb_fmt(out, "\" index=\"%d\"", i + 1);
            pl_lit(out, "<|sep|>");
            jv *parsed = NULL;
            const jv *obj = NULL;
            if (args && args->type == J_OBJ) obj = args;
            else if (args && args->type == J_STR && args->str[0]) {
                parsed = history_args(args->str, out);
                if (parsed && parsed->type == J_OBJ) obj = parsed;
            }
            if (obj) {
                for (int k = 0; k < obj->n; k++) {
                    const char *ak = obj->keys[k];
                    const jv *av = obj->items[k];
                    const char *atp = kimi_k3_xtml_type(av);
                    pl_lit(out, "<|open|>");
                    sb_lit(out, "argument key=\"");
                    for (const char *p = ak; *p; p++) {
                        if (*p == '&') sb_lit(out, "&amp;");
                        else if (*p == '"') sb_lit(out, "&quot;");
                        else sb_put(out, p, 1);
                    }
                    sb_fmt(out, "\" type=\"%s\"", atp);
                    pl_lit(out, "<|sep|>");
                    if (av && av->type == J_STR) sb_put(out, av->str, strlen(av->str));
                    else if (av) jv_dump_tojson(av, out);
                    else sb_lit(out, "null");
                    pl_lit(out, "<|close|>");
                    sb_lit(out, "argument");
                    pl_lit(out, "<|sep|>");
                }
            } else if (args && args->type == J_STR && args->str[0]) {
                pl_lit(out, "<|open|>");
                sb_lit(out, "json type=\"object\"");
                pl_lit(out, "<|sep|>");
                sb_put(out, args->str, strlen(args->str));
                pl_lit(out, "<|close|>");
                sb_lit(out, "json");
                pl_lit(out, "<|sep|>");
            }
            jv_free(parsed);
            pl_lit(out, "<|close|>");
            sb_lit(out, "call");
            pl_lit(out, "<|sep|>");
        }
        pl_lit(out, "<|close|>");
        sb_lit(out, "tools");
        pl_lit(out, "<|sep|>");
        (void)turn_has_text;
        return;
    }
    if (tmpl == TMPL_KIMI) {
        if (calls->n == 0) return;
        pl_lit(out, "<|tool_calls_section_begin|>");
        for (int i = 0; i < calls->n; i++) {
            jv *tc_item = calls->items[i];
            jv *fn = jv_get(tc_item, "function");
            const char *raw_id = jv_str(jv_get(tc_item, "id"), "");
            const char *name = jv_str(jv_get(fn, "name"), "");
            jv *args = jv_get(fn, "arguments");
            pl_lit(out, "<|tool_call_begin|>");
            bool synth = !raw_id[0];
            if (!synth && !strncmp(raw_id, "call_", 5) && raw_id[5] && name[0]) {
                synth = true;
                for (const char *d = raw_id + 5; *d; d++)
                    if (*d < '0' || *d > '9') { synth = false; break; }
            }
            if (synth && name[0]) {
                const char *idx_s = raw_id[0] ? raw_id + 5 : NULL;
                if (idx_s) sb_fmt(out, "functions.%s:%s", name, idx_s);
                else       sb_fmt(out, "functions.%s:%d", name, i);
            } else {
                sb_put(out, raw_id, strlen(raw_id));
            }
            pl_lit(out, "<|tool_call_argument_begin|>");
            if (args && args->type == J_STR) {
                sb_put(out, args->str, strlen(args->str));
            } else if (args) {
                jv_dump_tojson(args, out);
            } else {
                sb_lit(out, "{}");
            }
            pl_lit(out, "<|tool_call_end|>");
        }
        pl_lit(out, "<|tool_calls_section_end|>");
        (void)turn_has_text;
        return;
    }
    // The [SYSTEM_PROMPT] form, after the turn's text: `[TOOL_CALLS]` + name
    // + `[ARGS]` + arguments per call, a string as is ('' as `{}`), anything
    // else through tojson. The renderer adds the turn's `</s>`.
    if (tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15) {
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            const char *name = jv_str(jv_get(fn, "name"), "");
            jv *args = jv_get(fn, "arguments");
            pl_lit(out, "[TOOL_CALLS]");
            sb_put(out, name, strlen(name));
            pl_lit(out, "[ARGS]");
            if (args && args->type == J_STR) {
                if (args->str[0]) sb_put(out, args->str, strlen(args->str));
                else sb_lit(out, "{}");
            } else if (args) {
                jv_dump_tojson(args, out);
            } else {
                sb_lit(out, "{}");
            }
        }
        (void)turn_has_text;
        return;
    }
    // K2-Horizon (render_tool_calls_block, xml): one <ifm|tool_calls> block,
    // each call `\n<ifm|tool_call>NAME\n` then `<ifm|arg_key>K</ifm|arg_key>
    // \n<ifm|arg_value>V</ifm|arg_value>\n` per member (a string raw,
    // anything else tojson) and `</ifm|tool_call>`, the block closed by
    // `\n</ifm|tool_calls>`. The newline in front of the block, when the turn
    // had content, is k2h_assistant_body's.
    if (tmpl == TMPL_K2H) {
        int k2_calls = 0;
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            const char *name = jv_str(jv_get(fn, "name"), NULL);
            const char *args = jv_str(jv_get(fn, "arguments"), "{}");
            if (!name) continue;
            if (!k2_calls++) pl_lit(out, "<ifm|tool_calls>");
            pl_lit(out, "\n<ifm|tool_call>");
            sb_put(out, name, strlen(name));
            pl_lit(out, "\n");
            jv *obj = history_args(args, out);
            for (int k = 0; obj && obj->type == J_OBJ && k < obj->n; k++) {
                pl_lit(out, "<ifm|arg_key>");
                sb_put(out, obj->keys[k], strlen(obj->keys[k]));
                pl_lit(out, "</ifm|arg_key>\n<ifm|arg_value>");
                if (obj->items[k]->type == J_STR)
                    sb_put(out, obj->items[k]->str, strlen(obj->items[k]->str));
                else
                    jv_dump_tojson(obj->items[k], out);
                pl_lit(out, "</ifm|arg_value>\n");
            }
            jv_free(obj);
            pl_lit(out, "</ifm|tool_call>");
        }
        if (k2_calls) pl_lit(out, "\n</ifm|tool_calls>");
        (void)turn_has_text;
        return;
    }
    // LFM2 writes a turn's calls as ONE Python list straight after the text:
    // `<|tool_call_start|>[name(key=value, ...), ...]<|tool_call_end|>`, the
    // keys in the order the arguments object carries them. OpenAI's JSON
    // string is parsed first, as the template's error message asks a caller
    // to; arguments that are not an object write an empty argument list
    // (the template refuses them). TMPL_LFM2_8B spells the values its own
    // way (lfm2_8b_arg_value).
    if (tmpl_lfm2(tmpl)) {
        if (!calls->n) return;
        pl_lit(out, "<|tool_call_start|>[");
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            if (!fn) fn = calls->items[i];
            const char *name = jv_str(jv_get(fn, "name"), "");
            jv *args = jv_get(fn, "arguments");
            jv *parsed = args && args->type == J_STR
                             ? history_args(args->str, out) : NULL;
            const jv *obj = parsed ? parsed : args;
            if (i) sb_lit(out, ", ");
            sb_put(out, name, strlen(name));
            sb_lit(out, "(");
            if (obj && obj->type == J_OBJ)
                for (int k = 0; k < obj->n; k++) {
                    if (k) sb_lit(out, ", ");
                    sb_put(out, obj->keys[k], strlen(obj->keys[k]));
                    sb_lit(out, "=");
                    if (tmpl == TMPL_LFM2_8B) lfm2_8b_arg_value(obj->items[k], out);
                    else lfm2_arg_value(obj->items[k], out);
                }
            sb_lit(out, ")");
            jv_free(parsed);
        }
        pl_lit(out, "]<|tool_call_end|>");
        (void)turn_has_text;
        return;
    }
    // Mistral v0.3 and Nemo: the turn is the calls alone (the reference's
    // tool_calls branch writes no content), `[TOOL_CALLS] [` (Nemo: no
    // space), then each call as its function object's tojson with the id
    // spliced in before the close: `{"name": N, "arguments": A, "id": "ID"}`.
    // The reference reads arguments as a mapping, so OpenAI's JSON string is
    // parsed and re-dumped in tojson's spacing (verbatim when it does not
    // parse). The renderer adds the turn's `</s>`.
    if (tmpl_mistral_tools(tmpl)) {
        if (!calls->n) return;
        pl_lit(out, tmpl == TMPL_MISTRAL_NEMO ? "[TOOL_CALLS][" : "[TOOL_CALLS] [");
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            jv *name = jv_get(fn, "name");
            jv *args = jv_get(fn, "arguments");
            char id9[10];
            mistral_call_id(jv_str(jv_get(calls->items[i], "id"), ""), id9);
            if (i) pl_lit(out, ", ");
            pl_lit(out, "{\"name\": ");
            if (name) jv_dump_tojson(name, out);
            else      pl_lit(out, "\"\"");
            pl_lit(out, ", \"arguments\": ");
            jv *parsed = args && args->type == J_STR
                             ? history_args(args->str, out) : NULL;
            if (parsed)    jv_dump_tojson(parsed, out);
            else if (args && args->type == J_STR) sb_put(out, args->str, strlen(args->str));
            else if (args) jv_dump_tojson(args, out);
            else           pl_lit(out, "{}");
            jv_free(parsed);
            pl_lit(out, ", \"id\": \"");
            sb_put(out, id9, 9);
            pl_lit(out, "\"}");
        }
        pl_lit(out, "]");
        return;
    }
    // Nemotron Nano writes a turn's calls as ONE block, a JSON list:
    // `<TOOLCALL>[{"name": "N", "arguments": A}, ...]</TOOLCALL>`, after the
    // trimmed text and a blank line when there was text. The arguments go in
    // verbatim when they are a string, as OpenAI's are (the reference's
    // `fn.arguments is string` branch); the name is concatenated raw.
    if (tmpl == TMPL_NEMOTRON) {
        if (!calls->n) return;
        if (turn_has_text) pl_lit(out, "\n\n");
        pl_lit(out, "<TOOLCALL>[");
        for (int i = 0; i < calls->n; i++) {
            jv *fn = jv_get(calls->items[i], "function");
            const char *name = jv_str(jv_get(fn, "name"), "");
            const char *args = jv_str(jv_get(fn, "arguments"), "{}");
            if (i) pl_lit(out, ", ");
            pl_lit(out, "{\"name\": \"");
            sb_put(out, name, strlen(name));
            pl_lit(out, "\", \"arguments\": ");
            sb_put(out, args, strlen(args));
            pl_lit(out, "}");
        }
        pl_lit(out, "]</TOOLCALL>");
        return;
    }
    // Harmony history is one native recipient turn per call. The server
    // expands those turns before rendering; concatenating the generic marker
    // into assistant content would teach a second, conflicting protocol.
    if (tmpl == TMPL_HARMONY) return;
    int muse_calls = 0;
    int ap_calls = 0;
    int qwen_calls = 0;
    // ornith frames each call relative to what precedes it: the first opens
    // with "\n\n" when the turn carried visible text and with nothing when it
    // did not, every later one with "\n" (ornith.jinja:106-114).
    //
    // `turn_has_text` is a PARAMETER rather than a test on `out`, because at
    // entry `out` already holds ornith's <think> wrapper -- an emptiness test
    // there answers "did anything get written", not "did the model say
    // something", and a first attempt at that put "\n\n" after every
    // </think>. The caller knows the answer; it passes it down.
    int orn_calls = 0;
    for (int i = 0; i < calls->n; i++) {
        jv *fn = jv_get(calls->items[i], "function");
        const char *name = jv_str(jv_get(fn, "name"), NULL);
        const char *args = jv_str(jv_get(fn, "arguments"), "{}");
        if (!name) continue;
        if (tmpl_argkv(tmpl)) {
            // <tool_call>NAME then <arg_key>K</arg_key><arg_value>V</arg_value>
            // per member (a string raw, anything else tojson with Python's
            // default separators), no separator around or between calls
            pl_fmt(out, "<tool_call>%s", name);
            jv *obj = history_args(args, out);
            if (obj && obj->type == J_OBJ) {
                for (int k = 0; k < obj->n; k++) {
                    pl_fmt(out, "<arg_key>%s</arg_key><arg_value>", obj->keys[k]);
                    if (obj->items[k]->type == J_STR)
                        sb_put(out, obj->items[k]->str, strlen(obj->items[k]->str));
                    else
                        jv_dump_tojson(obj->items[k], out);
                    pl_lit(out, "</arg_value>");
                }
            }
            pl_lit(out, "</tool_call>");
            jv_free(obj);
            continue;
        }
        if (tmpl == TMPL_MIMO) {
            // MiMo's render_tool_calls: no separator before or between calls,
            // a mapping's members as <parameter=K>V</parameter> with a string
            // value raw and anything else as tojson; arguments that are not
            // an object go in as the string they are (its `is string` arm)
            pl_fmt(out, "<tool_call><function=%s>", name);
            jv *obj = history_args(args, out);
            if (obj && obj->type == J_OBJ) {
                for (int k = 0; k < obj->n; k++) {
                    pl_fmt(out, "<parameter=%s>", obj->keys[k]);
                    if (obj->items[k]->type == J_STR)
                        sb_put(out, obj->items[k]->str, strlen(obj->items[k]->str));
                    else
                        jv_dump_tojson(obj->items[k], out);
                    pl_lit(out, "</parameter>");
                }
            } else if (args[0]) {
                sb_put(out, args, strlen(args));
            }
            pl_lit(out, "</function></tool_call>");
            jv_free(obj);
            continue;
        }
        if (tmpl == TMPL_MINICPM5) {
            // chat_template.jinja: a newline before every call except a
            // first one on a turn that said nothing, then
            // <function name="N"><param name="K">V</param>...</function>.
            // A string value holding '<', '&' or a newline is wrapped in
            // CDATA; other values print as the template's `{{ param_value }}`
            // does for the shapes it meets (True/False/None, numbers).
            if (qwen_calls++ || turn_has_text) pl_lit(out, "\n");
            pl_lit(out, "<function name=\"");
            sb_put(out, name, strlen(name));
            pl_lit(out, "\">");
            jv *obj = history_args(args, out);
            if (obj && obj->type == J_OBJ) {
                for (int k = 0; k < obj->n; k++) {
                    pl_lit(out, "<param name=\"");
                    sb_put(out, obj->keys[k], strlen(obj->keys[k]));
                    pl_lit(out, "\">");
                    const jv *v = obj->items[k];
                    if (v->type == J_STR && strpbrk(v->str, "<&\n")) {
                        pl_lit(out, "<![CDATA[");
                        sb_put(out, v->str, strlen(v->str));
                        pl_lit(out, "]]>");
                    } else coder_value(v, out);
                    pl_lit(out, "</param>");
                }
            }
            pl_lit(out, "</function>");
            jv_free(obj);
            continue;
        }
        if (tmpl_hermes_json(tmpl)) {
            // (Granite 4 follows Qwen's rule here.)
            // Hermes 4 writes the newline before EVERY call, the first of a
            // turn that said nothing included; Qwen only between things
            if (tmpl == TMPL_HERMES4 || qwen_calls++ || turn_has_text)
                pl_lit(out, "\n");
            pl_lit(out, "<tool_call>\n{\"name\": \"");
            sb_esc(out, name, strlen(name));
            pl_lit(out, "\", \"arguments\": ");
            jv *obj = history_args(args, out);
            if (obj) jv_dump_tojson(obj, out);
            else pl_lit(out, "{}");
            jv_free(obj);
            pl_lit(out, "}\n</tool_call>");
            continue;
        }
        if (tmpl_apertus(tmpl)) {
            if (!ap_calls++) pl_lit(out, "<|tools_prefix|>[");
            else pl_lit(out, ", ");
            pl_lit(out, "{\"");
            sb_esc(out, name, strlen(name));
            pl_lit(out, "\": ");
            sb_lit(out, args);
            pl_lit(out, "}");
            continue;
        }
        if (is_gemma4(tmpl)) {
            // The wire format hands runner `arguments` as a JSON STRING; the
            // reference is handed the parsed mapping and runs it through
            // format_argument. Replaying the JSON text verbatim -- which this
            // did until 2026-08-14 -- put a shape in the history that the
            // model's own template never writes: `{"city": "Oslo"}` where the
            // reference writes `{city:<|"|>Oslo<|"|>}`.
            jv *g4 = history_args(args, out);
            pl_fmt(out, "<|tool_call>call:%s", name);
            if (g4 && g4->type == J_OBJ) g4_format_argument(g4, false, out);
            else pl_lit(out, "{}");
            pl_lit(out, "<tool_call|>");
            jv_free(g4);
            continue;
        }
        if (tmpl == TMPL_MUSE15) {
            // each call its own `to=NAME` message: the first header is the renderer's, every later one (and the
            // first, after the turn's commentary text) closes the message before it
            if (muse_calls++ || turn_has_text) {
                pl_lit(out, "<|eom|><|start|>assistant to=");
                m15_esc(out, name, 1);
                pl_lit(out, "<|message|>");
            }
            if (!m15_atem(out, calls->items[i])) out->failed = true;
            continue;
        }
        if (!tmpl_ornith_like(tmpl) && !tmpl_granite42_like(tmpl) &&
            tmpl != TMPL_QWEN38 && tmpl != TMPL_QWEN3_CODER && tmpl != TMPL_MUSE) {
            pl_fmt(out, "<|tool_call>call:%s%s<tool_call|>", name, args);
            continue;
        }
        jv *obj = history_args(args, out);
        if (tmpl == TMPL_MUSE) {
            if (muse_calls++)
                pl_fmt(out, "<|eom|><|start|>assistant to=%s<|message|>",
                       name);
            pl_fmt(out, "<atem:function_calls>\n<atem:invoke name=\"%s\">\n",
                   name);
            if (obj && obj->type == J_OBJ) {
                for (int k = 0; k < obj->n; k++) {
                    pl_fmt(out, "<atem:parameter name=\"%s\">", obj->keys[k]);
                    if (obj->items[k]->type == J_STR)
                        sb_put(out, obj->items[k]->str,
                               strlen(obj->items[k]->str));
                    else
                        jv_dump(obj->items[k], out);
                    pl_lit(out, "</atem:parameter>\n");
                }
            }
            pl_lit(out, "</atem:invoke>\n</atem:function_calls>");
            jv_free(obj);
            continue;
        }
        // Runner emitted no separator at all, so two calls in one turn came
        // out as `</tool_call><tool_call>` -- a shape the reference never
        // writes.
        if (tmpl_granite42_like(tmpl)) {
            // granite 4.2 writes `(content | trim) ~ '\n'` and then every
            // call as `<tool_call>...</tool_call>\n` (chat_template.jinja:
            // 95-118), so the first call follows the trimmed text, or the
            // seeded thought block, after exactly one newline.
            if (!orn_calls++)
                while (out->n && strchr(" \t\n\r\f\v", out->s[out->n - 1]))
                    out->n--;
            pl_lit(out, "\n");
        } else if (orn_calls++) pl_lit(out, "\n");
        else if (turn_has_text) pl_lit(out, "\n\n");
        pl_fmt(out, "<tool_call>\n<function=%s>\n", name);
        if (obj && obj->type == J_OBJ) {
            for (int k = 0; k < obj->n; k++) {
                pl_fmt(out, "<parameter=%s>\n", obj->keys[k]);
                // A string goes in raw. Qwen 3.8 and 3.6 write every other
                // value through tojson (`args_value | string if args_value
                // is string else args_value | tojson`); Qwen3-Coder, ornith,
                // Qwen 3.5, granite 4.2 and Nemotron 3.5 write a mapping or
                // a list through tojson and any other value through
                // Python's str() (`True`, `None`). Both with tojson's spaced
                // separators: the compact JSON written here until
                // 2026-10-30 was a shape none of the six references writes.
                if (obj->items[k]->type == J_STR)
                    sb_put(out, obj->items[k]->str, strlen(obj->items[k]->str));
                else if (tmpl == TMPL_QWEN38 || tmpl == TMPL_QWEN36)
                    jv_dump_tojson(obj->items[k], out);
                else
                    coder_value(obj->items[k], out);
                pl_lit(out, "\n</parameter>\n");
            }
        }
        pl_lit(out, "</function>\n</tool_call>");
        jv_free(obj);
    }
    if (tmpl_apertus(tmpl) && ap_calls)
        pl_lit(out, "]<|tools_suffix|>");
}

bool tools_system_fold(int tmpl, sbuf *ts, const char *system) {
    if ((!tmpl_ornith_like(tmpl) && !tmpl_granite42_like(tmpl)) || !ts || !ts->n ||
        !system || !system[0])
        return false;
    if (tmpl_ornith_like(tmpl)) {
        sb_lit(ts, "\n\n");
        sb_put(ts, system, strlen(system));
        return true;
    }
    // granite 4.2: the caller's text FIRST, the declarations after a blank line
    sbuf g = {0};
    sb_put(&g, system, strlen(system));
    sb_lit(&g, "\n\n");
    if (ts->s) sb_put(&g, ts->s, ts->n);
    // a declaration turn that already ran out stays failed: the copy would carry its truncated text as a whole one
    if (g.failed || ts->failed) { free(g.s); ts->failed = true; return true; }
    free(ts->s);
    *ts = g;
    return true;
}

// True when `text` holds anything the model would read as content, i.e. a
// non-whitespace byte. This is `message_has_text` reduced to a flat string:
// the Anthropic/Responses surfaces have already flattened their content parts
// by the time they reach the shared assembler below, so the array walk that
// version does is not needed here.
static bool history_text_visible(const char *text) {
    for (const char *p = text; p && *p; p++)
        if (!strchr(" \t\n\r\f\v", *p)) return true;
    return false;
}

// Build a one-element OpenAI tool_calls array from a function name and its
// arguments (already a JSON string, e.g. Responses `arguments` verbatim or an
// Anthropic `input` object run through jv_dump). Returns an owned jv the caller
// frees, or NULL on OOM. This is the adapter the typed surfaces use to reach
// the SAME serializer the chat path does: whatever vocabulary carried the call
// in, it becomes the one shape tool_history_render_for reads.
jv *tool_call_synth(const char *name, const char *args_json, const char *id) {
    if (!name) return NULL;
    if (!args_json || !args_json[0]) args_json = "{}";
    sbuf b = {0};
    sb_lit(&b, "[{\"function\":{\"name\":\"");
    sb_esc(&b, name, strlen(name));
    sb_lit(&b, "\",\"arguments\":\"");
    sb_esc(&b, args_json, strlen(args_json));
    sb_lit(&b, "\"}");
    if (id) {   // Mistral's call turn names the call
        sb_lit(&b, ",\"id\":\"");
        sb_esc(&b, id, strlen(id));
        sb_lit(&b, "\"");
    }
    sb_lit(&b, "}]");
    jv *out = b.failed || !b.s ? NULL : json_parse(b.s, b.n);
    free(b.s);
    return out;
}

// Assemble the flattened content of an assistant turn that carries tool CALLS,
// in the family's native protocol -- the identical bytes handle_chat's
// message_text produces, because it is the same ordering wrapped around the
// same tool_history_render_for serializer. `text` is the turn's already-
// flattened visible text (may be NULL/empty); `calls` is an OpenAI-shaped
// tool_calls array. `out` must be empty on entry (or hold only framing the
// caller prepended, e.g. ornith's <think> block). *turn_name is set to the name
// the assistant chat_msg must carry (muse addresses its turn ` to=NAME`) or
// NULL when the family needs none.
//
// This is the one place the CALL ordering lives -- gemma4 renders its calls
// before the visible text (NVIDIA's gemma4-bolt form after it, as the other
// families do), muse emits no visible text at all beside a call, and every
// other family appends the calls after the text. message_text delegates
// here so the chat path and the typed surfaces cannot drift.
void assistant_calls_render(int tmpl, const char *text, const jv *calls,
                            sbuf *out, const char **turn_name) {
    if (turn_name) *turn_name = NULL;
    if (tmpl == TMPL_K2H && calls && calls->type == J_ARR && calls->n > 0) {
        // the whole assistant body: think block, content, calls
        k2h_assistant_body(NULL, NULL, text, calls, out);
        return;
    }
    if (tmpl == TMPL_MUSE15 && calls && calls->type == J_ARR && calls->n > 0) {
        // the reference writes the turn's text, when there is any, as its own `to=commentary` message ahead of
        // the calls (`if body`: whitespace is text)
        bool body = text && *text;
        if (body) m15_esc_runs(out, text);
        tool_history_render_for(tmpl, calls, body, out);
        if (turn_name)
            *turn_name = body ? "commentary"
                              : jv_str(jv_get(jv_get(calls->items[0], "function"), "name"), NULL);
        return;
    }
    bool has_text = history_text_visible(text);
    bool muse_calls = (tmpl == TMPL_MUSE || tmpl_mistral_tools(tmpl)) &&
                      calls && calls->type == J_ARR && calls->n > 0;
    bool calls_first = is_gemma4(tmpl) && tmpl != TMPL_GEMMA4_BOLT;
    if (calls_first) tool_history_render_for(tmpl, calls, has_text, out);
    if (!muse_calls && text) {
        const char *b = text, *e = text + strlen(text);
        if ((tmpl == TMPL_QWEN3_CODER || tmpl == TMPL_NEMOTRON) &&
            calls && calls->type == J_ARR && calls->n) {
            e = trim_right(b,e); b = trim_left(b,e);
        }
        sb_put(out,b,(size_t)(e-b));
    }
    if (!calls_first) tool_history_render_for(tmpl, calls, has_text, out);
    if (muse_calls && tmpl == TMPL_MUSE && turn_name) {
        jv *fn = jv_get(calls->items[0], "function");
        *turn_name = jv_str(jv_get(fn, "name"), NULL);
    }
}

// Wrap a replayed tool RESULT in the family's native protocol and return the
// role the turn files under. Ornith's reference frames a result as a
// <tool_response> block inside a USER turn (its render loop keys on that
// content prefix); every other family carries the result plain -- chatml wraps
// it in the template, gemma4/muse/harmony name it on the turn header. `out` is
// written the (possibly wrapped) content. Shared by message_text and the typed
// surfaces so a result is framed the same way whatever surface replayed it.
const char *tool_result_wrap(int tmpl, const char *result, sbuf *out) {
    return tool_result_wrap_id(tmpl, result, NULL, out);
}

// Mistral v0.3 and Nemo carry a result in its own block that names the call:
// `[TOOL_RESULTS] {"content": RESULT, "call_id": "ID"}[/TOOL_RESULTS]` (Nemo:
// no space), the result text inserted as is (the reference's `|string`).
const char *tool_result_wrap_id(int tmpl, const char *result, const char *call_id,
                                 sbuf *out) {
    if (tmpl == TMPL_KIMI) {
        sb_fmt(out, "## Return of %s\n", call_id ? call_id : "");
        if (result) sb_put(out, result, strlen(result));
        return "tool";
    }
    if (tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15) {
        // the [SYSTEM_PROMPT] form names no call: `[TOOL_RESULTS]` + the
        // result as is (the reference's |string) + `[/TOOL_RESULTS]`
        pl_lit(out, "[TOOL_RESULTS]");
        if (result) sb_put(out, result, strlen(result));
        pl_lit(out, "[/TOOL_RESULTS]");
        return "tool";
    }
    if (tmpl_mistral_tools(tmpl)) {
        char id9[10];
        mistral_call_id(call_id ? call_id : "", id9);
        pl_lit(out, tmpl == TMPL_MISTRAL_NEMO ? "[TOOL_RESULTS]{\"content\": "
                                              : "[TOOL_RESULTS] {\"content\": ");
        if (result) sb_put(out, result, strlen(result));
        pl_lit(out, ", \"call_id\": \"");
        sb_put(out, id9, 9);
        pl_lit(out, "\"}[/TOOL_RESULTS]");
        return "tool";
    }
    if (tmpl_ornith_like(tmpl)) {
        pl_lit(out, "<tool_response>\n");
        if (result) sb_put(out, result, strlen(result));
        pl_lit(out, "\n</tool_response>");
        return "user";
    }
    if (result) sb_put(out, result, strlen(result));
    return "tool";
}

// ------------------------------------------- strict tool-call envelope

// The discriminator value of the no-call branch. It shares a namespace with
// the declared tool names, so a tool actually called "final" is rejected
// rather than silently shadowed.
#define FINAL_BRANCH "final"

// what the final branch accepts when the caller asked for plain text
#define FINAL_TEXT_SCHEMA \
    "{\"type\":\"object\",\"properties\":{\"content\":{\"type\":\"string\"}}," \
    "\"required\":[\"content\"]}"

static void envelope_branch(sbuf *s, bool first, const char *name,
                            const jv *args_schema, const char *args_literal) {
    if (!first) sb_lit(s, ",");
    // property order matters: schema.c dispatches the union on `tool`, so the
    // discriminator must be decided before `args` is sampled
    sb_lit(s, "{\"type\":\"object\",\"properties\":{\"tool\":{\"const\":\"");
    sb_esc(s, name, strlen(name));
    sb_lit(s, "\"},\"args\":");
    if (args_schema) jv_dump(args_schema, s);
    else             sb_lit(s, args_literal);
    sb_lit(s, "},\"required\":[\"tool\",\"args\"]}");
}

// tools[i].function.name, or NULL when the declaration is unusable
static const char *tool_name_of(jv *tool, char *err, int errcap) {
    if (!tool || tool->type != J_OBJ) {
        snprintf(err, errcap, "each tools[] entry must be an object");
        return NULL;
    }
    // A wrong TYPE is not the same as an absent one. jv_str hands back the
    // default for both, so `"type": 42` used to be read as "function" and the
    // declaration was accepted -- the caller's mistake answered 200 and the
    // model shown a tool the request never actually declared properly. Same
    // rule the rest of the request surface already applies: null reads as
    // absent, anything else of the wrong type is an error.
    if (!jv_str_ok(jv_get(tool, "type"))) {
        snprintf(err, errcap, "tools[].type must be a string");
        return NULL;
    }
    const char *type = jv_str(jv_get(tool, "type"), "function");
    if (strcmp(type, "function") != 0) {
        snprintf(err, errcap, "tools[].type must be \"function\"");
        return NULL;
    }
    jv *fn = jv_get(tool, "function");
    if (!fn || fn->type != J_OBJ) {
        snprintf(err, errcap, "tools[].function must be an object");
        return NULL;
    }
    // The renderers below read description with a "" default, so a wrong type
    // there silently dropped the description out of the prompt on some
    // families and rendered it inconsistently on others. Refuse it once here
    // rather than let each renderer decide what a number means.
    if (!jv_str_ok(jv_get(fn, "description"))) {
        snprintf(err, errcap, "tools[].function.description must be a string");
        return NULL;
    }
    const char *name = jv_str(jv_get(fn, "name"), NULL);
    if (!name || !name[0]) {
        snprintf(err, errcap, "tools[].function.name must be a non-empty string");
        return NULL;
    }
    if (!strcmp(name, FINAL_BRANCH)) {
        snprintf(err, errcap,
                 "tool name \"" FINAL_BRANCH "\" is reserved for the no-call branch");
        return NULL;
    }
    return name;
}

static int tool_choice_kind(jv *choice, const char **named, char *err, int errcap) {
    *named = NULL;
    if (!choice || choice->type == J_NULL) return TCH_AUTO;
    if (choice->type == J_STR) {
        if (!strcmp(choice->str, "auto"))     return TCH_AUTO;
        if (!strcmp(choice->str, "none"))     return TCH_NONE;
        if (!strcmp(choice->str, "required")) return TCH_REQUIRED;
    } else if (choice->type == J_OBJ) {
        jv *tv = jv_get(choice, "type");
        const char *type = tv ? jv_str(tv, "") : "function";   /* absent is "function"; a wrong type is not */
        const char *name = jv_str(jv_get(jv_get(choice, "function"), "name"), NULL);
        if (!strcmp(type, "function") && name && name[0]) {
            *named = name;
            return TCH_NAMED;
        }
    }
    snprintf(err, errcap, "tool_choice must be \"auto\", \"none\", \"required\" "
                          "or {\"type\":\"function\",\"function\":{\"name\":...}}");
    return -1;
}

int tool_envelope_build(jv *tools, jv *choice, jv *final_schema,
                        tool_envelope *out, char *err, int errcap) {
    return tool_envelope_build_ex(tools, choice, final_schema, false,
                                  out, err, errcap);
}

// Bound on a parallel turn's call count. An unbounded array under a token
// budget is a truncation waiting to happen, and sval_close would have to
// close it mid-call; a small cap keeps every legal document completable.
// One bound for the generic envelope's array and the native grammars.
#define PARALLEL_MAX_CALLS NATIVE_PARALLEL_MAX_CALLS

// Is a tool's parameter schema a JSON Schema at all? Not "does this engine
// compile it" (a native-protocol turn is parsed, not constrained, and takes
// schemas outside the supported subset on purpose), only the structural
// rules every JSON Schema obeys: a schema is an object or a boolean, `type`
// names real types, `properties` is an object of schemas, `required` a list
// of strings, `items` and the combinators hold schemas. A family whose calls
// are constrained refused {"type":"nonsense"} when it compiled it; a family
// whose calls are parsed answered 200 and generated against a declaration
// that means nothing. Both now say so. False with the reason in err.
static bool tool_schema_sane(const jv *s, int depth, char *err, int errcap) {
    static const char *const TYPES[] = { "object", "array", "string", "number",
                                         "integer", "boolean", "null" };
    if (!s || s->type == J_BOOL) return true;
    if (depth > 48) { snprintf(err, errcap, "nested too deeply"); return false; }
    if (s->type != J_OBJ) {
        snprintf(err, errcap, "a schema must be an object");
        return false;
    }
    jv *t = jv_get((jv *)s, "type");
    for (int i = 0; t && i < (t->type == J_ARR ? t->n : 1); i++) {
        const jv *one = t->type == J_ARR ? t->items[i] : t;
        bool ok = false;
        for (size_t k = 0; one->type == J_STR && k < sizeof TYPES / sizeof *TYPES; k++)
            ok = ok || !strcmp(one->str, TYPES[k]);
        if (!ok) {
            snprintf(err, errcap, "\"type\" is not a JSON Schema type%s%.40s%s",
                     one->type == J_STR ? " (\"" : "",
                     one->type == J_STR ? one->str : "",
                     one->type == J_STR ? "\")" : "");
            return false;
        }
    }
    jv *props = jv_get((jv *)s, "properties");
    if (props && props->type != J_OBJ) {
        snprintf(err, errcap, "\"properties\" must be an object");
        return false;
    }
    for (int i = 0; props && i < props->n; i++)
        if (!tool_schema_sane(props->items[i], depth + 1, err, errcap)) return false;
    jv *req = jv_get((jv *)s, "required");
    if (req && req->type != J_ARR) {
        snprintf(err, errcap, "\"required\" must be an array of strings");
        return false;
    }
    for (int i = 0; req && i < req->n; i++)
        if (req->items[i]->type != J_STR) {
            snprintf(err, errcap, "\"required\" must be an array of strings");
            return false;
        }
    jv *en = jv_get((jv *)s, "enum");
    if (en && en->type != J_ARR) {
        snprintf(err, errcap, "\"enum\" must be an array");
        return false;
    }
    static const char *const SUB[] = { "items", "additionalProperties", "not",
                                       "anyOf", "oneOf", "allOf", "prefixItems" };
    for (size_t k = 0; k < sizeof SUB / sizeof *SUB; k++) {
        jv *v = jv_get((jv *)s, SUB[k]);
        if (!v) continue;
        if (v->type == J_ARR) {
            for (int i = 0; i < v->n; i++)
                if (!tool_schema_sane(v->items[i], depth + 1, err, errcap)) return false;
        } else if (!tool_schema_sane(v, depth + 1, err, errcap)) {
            return false;
        }
    }
    return true;
}

bool tool_parallel_default(int tmpl, const jv *choice) {
    if (choice && choice->type == J_OBJ) return false;   // one named function
    (void)tmpl;      // every native parallel grammar takes 1..N calls now
    return true;
}

int tool_envelope_build_ex(jv *tools, jv *choice, jv *final_schema,
                           bool parallel, tool_envelope *out,
                           char *err, int errcap) {
    memset(out, 0, sizeof(*out));
    err[0] = 0;

    const char *named = NULL;
    int kind = tool_choice_kind(choice, &named, err, errcap);
    if (kind < 0) return TOOL_ENVELOPE_INVALID;

    bool have_tools = tools && tools->type == J_ARR && tools->n > 0;
    if (!have_tools && tools && tools->type != J_ARR && tools->type != J_NULL) {
        snprintf(err, errcap, "tools must be an array");
        return TOOL_ENVELOPE_INVALID;
    }
    if (!have_tools) {
        // asking for a tool call with nothing to call is a contradiction, not
        // a request to answer normally
        if (kind == TCH_REQUIRED || kind == TCH_NAMED) {
            snprintf(err, errcap, "tool_choice requires a non-empty tools array");
            return TOOL_ENVELOPE_INVALID;
        }
        return TOOL_ENVELOPE_NONE;
    }
    for (int i = 0; i < tools->n; i++) {
        jv *fn = jv_get(tools->items[i], "function");
        char why[128];
        if (fn && !tool_schema_sane(jv_get(fn, "parameters"), 0, why, sizeof why)) {
            snprintf(err, errcap, "tool \"%.60s\": parameters is not a JSON "
                     "Schema: %s", jv_str(jv_get(fn, "name"), "?"), why);
            return TOOL_ENVELOPE_INVALID;
        }
    }
    if (kind == TCH_NONE)
        return TOOL_ENVELOPE_NONE;   // not a union this engine can express
    // schema.c caps a discriminated union at 60 branches; the final branch
    // takes one of them under "auto"
    if (tools->n > 59) {
        snprintf(err, errcap, "too many tools (max 59)");
        return TOOL_ENVELOPE_INVALID;
    }

    out->kind = kind;
    if (kind == TCH_NAMED) {
        out->named = strdup(named);
        if (!out->named) {
            snprintf(err, errcap, "out of memory building tool choice");
            return TOOL_ENVELOPE_OOM;
        }
    }
    out->final_is_text = final_schema == NULL;
    out->parallel = parallel;
    out->max_calls = parallel ? PARALLEL_MAX_CALLS : 1;

    sbuf schema = { 0 }, turn = { 0 };
    int failure = TOOL_ENVELOPE_INVALID;
    if (parallel)
        // One uniform array: a direct answer is a single-element array
        // holding the final branch, so the model never has to choose between
        // two document shapes — only how many entries to emit.
        sb_fmt(&schema, "{\"type\":\"object\",\"properties\":{\"calls\":"
                        "{\"type\":\"array\",\"minItems\":1,\"maxItems\":%d,"
                        "\"items\":", PARALLEL_MAX_CALLS);
    sb_lit(&schema, "{\"oneOf\":[");
    // The wording matters as much as the schema: sampling is constrained to
    // the union either way, but a model that does not understand the choice
    // spends its one branch on a tool call for a question that needed none.
    // So the no-call branch is stated FIRST and named as the default.
    sb_lit(&turn, "Reply with exactly one JSON object and nothing else.\n");
    if (parallel) {
        // The wording carries as much weight as the schema: sampling is
        // constrained either way, but a model that misreads the shape spends
        // its calls badly. State the container once, then the entry forms.
        sb_fmt(&turn, "The object is {\"calls\": [ ... ]} — a list of 1 to %d "
                      "entries, each one of the forms below. Put every tool "
                      "call you want made this turn in that list.\n",
               PARALLEL_MAX_CALLS);
    }
    if (kind == TCH_AUTO) {
        sb_lit(&turn, parallel ? "To answer the user directly, use one entry:\n"
                               : "To answer the user directly, reply:\n");
        if (out->final_is_text)
            sb_lit(&turn, "  {\"tool\": \"" FINAL_BRANCH "\", "
                          "\"args\": {\"content\": \"<your answer>\"}}\n");
        else
            sb_lit(&turn, "  {\"tool\": \"" FINAL_BRANCH "\", "
                          "\"args\": <the JSON object you were asked for>}\n");
        sb_lit(&turn, parallel ? "To call tools instead, use one entry each:\n"
                               : "To call a tool instead, reply:\n");
        sb_lit(&turn, "  {\"tool\": \"<tool name>\", \"args\": {<arguments>}}\n"
                      "Call a tool only when it is needed to answer; "
                      "otherwise answer directly.\n");
        if (parallel)
            sb_lit(&turn, "Do not mix an answer entry with tool-call entries; "
                          "either answer or call tools.\n");
    } else {
        sb_lit(&turn, "You must call a tool. Reply:\n"
                      "  {\"tool\": \"<tool name>\", \"args\": {<arguments>}}\n");
        if (kind == TCH_NAMED)
            sb_lit(&turn, "You must call the tool named below.\n");
    }
    sb_lit(&turn, "Available tools:\n");

    int emitted = 0;
    for (int i = 0; i < tools->n; i++) {
        const char *name = tool_name_of(tools->items[i], err, errcap);
        if (!name) goto bad;
        for (int j = 0; j < i; j++) {
            const char *prev = jv_str(jv_get(jv_get(tools->items[j], "function"),
                                             "name"), NULL);
            if (prev && !strcmp(prev, name)) {
                snprintf(err, errcap, "duplicate tool name '%.60s'", name);
                goto bad;
            }
        }
        if (kind == TCH_NAMED && strcmp(name, named) != 0) continue;

        jv *fn = jv_get(tools->items[i], "function");
        jv *params = jv_get(fn, "parameters");
        if (params && params->type != J_OBJ && params->type != J_NULL) {
            snprintf(err, errcap, "tools[].function.parameters must be an object");
            goto bad;
        }
        // no parameters declared: any object, which is as tight as this
        // compiler can express without a properties map. Local $refs are
        // inlined first: in the envelope they would resolve against the
        // envelope, not against the tool's own parameters. One that cannot be
        // inlined is embedded as sent and refused by the compiler, by name,
        // only if this envelope is what constrains the turn: a family that
        // parses its native syntax renders such a tool, as its reference does.
        jv *own = NULL;
        if (params && params->type == J_OBJ) {
            char why[128];
            jv *r = schema_resolve_refs(params, &own, why, sizeof why);
            if (r) params = r;
            else if (!out->ref_err) {
                char m[200];
                snprintf(m, sizeof m, "tool \"%.60s\": %s", name, why);
                out->ref_err = strdup(m);
            }
        }
        // Parameters that resolve to false (a root $ref to false) admit no
        // call. They stay false in the envelope, which the compiler refuses,
        // with the tool's name as the reason; {"type":"object"} in their
        // place admitted any arguments.
        bool none = params && params->type == J_BOOL && !params->b;
        if (none && !out->ref_err) {
            char m[200];
            snprintf(m, sizeof m, "tool \"%.60s\": its parameters admit no value (they resolve to false)", name);
            out->ref_err = strdup(m);
        }
        envelope_branch(&schema, emitted == 0, name,
                        params && (params->type == J_OBJ || none) ? params : NULL,
                        "{\"type\":\"object\"}");
        jv_free(own);
        emitted++;

        jv_dump(tools->items[i], &turn);
        sb_lit(&turn, "\n");
    }
    if (kind == TCH_NAMED && emitted == 0) {
        snprintf(err, errcap, "tool_choice names a tool that is not declared");
        goto bad;
    }
    if (kind == TCH_AUTO) {
        jv *own = NULL;
        jv *fs = final_schema;
        if (fs) {   // as above: unresolvable stays as sent, for the compiler
            char why[128];
            jv *r = schema_resolve_refs(final_schema, &own, why, sizeof why);
            if (r) fs = r;
            else if (!out->ref_err) out->ref_err = strdup(why);
        }
        envelope_branch(&schema, emitted == 0, FINAL_BRANCH, fs, FINAL_TEXT_SCHEMA);
        jv_free(own);
    }
    sb_lit(&schema, "]}");
    if (parallel)
        sb_lit(&schema, "}},\"required\":[\"calls\"]}");

    if (schema.failed || turn.failed || !schema.s || !turn.s) {
        snprintf(err, errcap, "out of memory building the tool envelope");
        failure = TOOL_ENVELOPE_OOM;
        goto bad;
    }
    out->schema_src = schema.s;
    out->system_turn = turn.s;
    out->tools = tools;   // borrowed declarations, including a generic grammar
    return TOOL_ENVELOPE_READY;
bad:
    free(schema.s);
    free(turn.s);
    free(out->named);
    free(out->ref_err);
    memset(out, 0, sizeof(*out));
    return failure;
}

void tool_envelope_free(tool_envelope *e) {
    if (!e) return;
    free(e->schema_src);
    free(e->ref_err);
    e->ref_err = NULL;
    free(e->system_turn);
    free(e->named);
    if (e->owns_tools) jv_free(e->tools);
    e->tools = NULL;
    e->owns_tools = false;
    e->schema_src = e->system_turn = e->named = NULL;
}

const jv *tool_decl_native(int tmpl, bool strict, bool atem_tool_calling,
                           jv *tools, tool_envelope *env, bool *skip_generic) {
    bool qwen = tmpl_hermes_json(tmpl);
    // The function/parameter XML families. Qwen3-Coder's turn is constrained
    // to the XML grammar (schema_tools.c) as it has been since the template was
    // admitted; Qwen 3.8, Granite 4.2 and Ornith speak the same wire protocol
    // and are parsed by the same demultiplexer, but their sampler is not
    // constrained: their templates open a reasoning block the XML grammar
    // has no branch for, and a constrained turn there is a separate,
    // measured decision (template.h, tool_envelope.parse_only). Both choices
    // reach the client through one parser, so a call is a call on every
    // surface, streamed or buffered.
    bool xml = tmpl == TMPL_QWEN38 || tmpl == TMPL_QWEN4 || tmpl_granite42_like(tmpl) ||
               tmpl_ornith_like(tmpl) || tmpl == TMPL_QWEN3_CODER;
    // A required or named choice on these families is held by the XML
    // grammar, and that grammar has no way to enforce some schemas (a string
    // parameter with minLength, maxLength or pattern: the value is raw text
    // up to the closing tag). Such a request used to be answered 400, so a
    // tool that worked on every JSON family failed on Granite 4.2, Qwen 3.8,
    // Ornith and Qwen3-Coder (15 of 120 agent-torture requests on Granite
    // 4.2 8B, 2026-10-02). It takes the generic envelope for this one
    // request instead, as gemma4 does for a schema its syntax cannot spell:
    // the request is kept and the constraint is enforced, in JSON. Decided
    // here, before any rendering, so prompt and grammar switch together.
    bool xml_fellback = false;
    if (strict && xml && tools && env->kind != TCH_AUTO) {
        char why[192] = "";
        if (!schema_qwen_xml_constrainable(
                tools, env->kind == TCH_NAMED ? env->named : NULL,
                env->parallel, why, sizeof(why))) {
            if (schema_err_oom(why)) {
                // A failed probe cannot decide which protocol the model should use.
                env->decl_oom = true;
            } else {
                fprintf(stderr, "tools: function-XML syntax unavailable for this "
                                "request (%s); using the generic envelope\n", why);
                xml_fellback = true;
            }
        }
    }
    if (strict && tmpl_lfm2(tmpl) && env->kind == TCH_AUTO) {
        // LFM2's own Python call list, parsed on the way out and never
        // constrained, as MiniCPM5's XML is: a required or named choice takes
        // the generic envelope for that one request. The 8B's revision writes
        // its strings raw, so its model does too (TP_LFM2_RAW).
        env->proto = tmpl == TMPL_LFM2_8B ? TP_LFM2_RAW : TP_LFM2;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl == TMPL_KIMI_K3 && env->kind == TCH_AUTO) {
        env->proto = TP_KIMI_K3;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl == TMPL_KIMI && env->kind == TCH_AUTO) {
        env->proto = TP_KIMI;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl == TMPL_K2H && env->kind == TCH_AUTO) {
        // K2-Horizon's <ifm|tool_calls> blocks, parsed on the way out and
        // never constrained; a required or named choice takes the generic
        // envelope, as Spark's does
        env->proto = TP_IFM_ARGKV;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl_argkv(tmpl) && env->kind == TCH_AUTO) {
        // Spark's own GLM-style calls, parsed on the way out and never
        // constrained; a required or named choice takes the generic envelope
        env->proto = TP_ARGKV;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl == TMPL_MIMO && env->kind == TCH_AUTO) {
        // MiMo's calls are Qwen3-Coder's XML written compact, which the XML
        // parser reads (it skips the framing whitespace the compact form
        // omits). Parsed, never constrained: the XML grammar writes the
        // newline-framed form, so a required or named choice takes the
        // generic envelope for that request.
        env->proto = TP_QWEN_XML;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && tmpl == TMPL_MINICPM5 && env->kind == TCH_AUTO) {
        // MiniCPM5's own XML, parsed on the way out and never constrained:
        // an auto turn is the model's free turn in the syntax its template
        // taught it. A required or named choice has no grammar here yet and
        // takes the generic envelope for that one request, as an XML family
        // does for a schema its grammar cannot hold (xml_fellback above).
        env->proto = TP_MINICPM_XML;
        env->tools = tools;
        env->parse_only = true;
        env->max_calls = TOOL_STREAM_MAX_CALLS;
    } else if (strict && xml && !xml_fellback) {
        env->proto = TP_QWEN_XML;
        env->tools = tools;
        // One contract for the four: an auto turn is the model's own free
        // turn in its native syntax, parsed (Qwen3-Coder-30B-A3B under the
        // XML grammar at its own temperature read 2 of 6 on the 2026-09-14
        // report's cases, the model fighting the raw-string grammar's
        // closers; unconstrained, the family writes its format as trained).
        // A required or named choice keeps the grammar, because a prompt
        // alone cannot enforce a choice the caller insisted on.
        if (env->kind == TCH_AUTO) {
            env->parse_only = true;
            // a parser bound, not a grammar's: the model was never told how
            // many calls a turn may carry, so parallel_tool_calls is not
            // the limit
            env->max_calls = TOOL_STREAM_MAX_CALLS;
        }
    } else if (strict && qwen) {
        env->proto = TP_QWEN;
        env->tools = tools;
    } else if (strict && is_muse(tmpl)) {
        env->proto = TP_MUSE_USER;
        env->tools = tools;
        if (atem_tool_calling) {
            char why[192];
            if (!tools || schema_atem_constrainable(tools, why, sizeof(why))) {
                env->proto = TP_ATEM;
                env->commentary = tmpl == TMPL_MUSE15;
            } else if (schema_err_oom(why)) {
                // A failed probe cannot decide which protocol the model should use.
                env->decl_oom = true;
            } else {
                fprintf(stderr, "tools: muse native atem syntax unavailable for "
                                "this request (%s); using the generic envelope\n",
                        why);
            }
        }
    } else if (strict && tmpl == TMPL_HARMONY) {
        env->proto = TP_HARMONY;
        env->tools = tools;
    } else if (strict && tmpl == TMPL_NEMOTRON) {
        // Nemotron Nano's own protocol (suite R2.4.4): one <TOOLCALL> block
        // holding a JSON list of calls. Its arguments are plain JSON, so
        // every schema the generic envelope compiles compiles here too and
        // there is no fallback. An auto turn is the model's free turn,
        // parsed, as on the XML families; required and named are held by
        // the grammar (schema_compile_nemotron_turn).
        env->proto = TP_NEMOTRON;
        env->tools = tools;
        if (env->kind == TCH_AUTO) {
            env->parse_only = true;
            env->max_calls = TOOL_STREAM_MAX_CALLS;
        }
    } else if (strict && (tmpl == TMPL_MISTRAL || tmpl == TMPL_MISTRAL_NEMO)) {
        // Mistral v0.3 and Nemo's own protocol (suite R2.4.3): `[TOOL_CALLS]`
        // and a JSON list of calls. `[TOOL_CALLS]` is a control token, which
        // decodes to nothing unless a grammar admits it by its spelling, so
        // every choice is constrained, auto included (prose that may hand
        // off to the list at the marker). Plain JSON arguments: no fallback.
        env->proto = TP_MISTRAL;
        env->tools = tools;
    } else if (strict && (tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15)) {
        // the [SYSTEM_PROMPT] form's `[TOOL_CALLS]name[ARGS]{...}`: control
        // tokens again, so every choice is constrained, auto included; plain
        // JSON arguments, no fallback
        env->proto = TP_MISTRAL_SYS;
        env->tools = tools;
    } else if (strict && is_gemma4(tmpl)) {
        // Decided 2026-08-27 (owner, option c of the recorded three): a
        // tools[] the native compiler cannot constrain -- an untyped
        // parameter is the common case -- no longer 400s the request. It
        // falls back to the GENERIC envelope for this one request, losing
        // native syntax rather than the request, and the same schema now
        // behaves on gemma4 as it does on gpt-oss. The probe runs HERE,
        // before any rendering, because prompt and grammar must switch
        // together: native declarations with a generic grammar (or the
        // reverse) teach the model one protocol and constrain it to another.
        char why[192];
        // tools==NULL is the --tool-info introspection asking which protocol
        // this family natively speaks; there is nothing to probe and the
        // answer is native. Every serving request that reaches here has a
        // tools[] (the envelope is only built when one is declared).
        if (!tools || schema_gemma4_constrainable(tools, why, sizeof(why))) {
            env->proto = TP_GEMMA4;
            env->tools = tools;
        } else if (schema_err_oom(why)) {
            // A failed probe cannot decide which protocol the model should use.
            env->decl_oom = true;
        } else {
            fprintf(stderr, "tools: gemma4 native syntax unavailable for this "
                            "request (%s); using the generic envelope\n", why);
        }
    } else if (strict && tmpl == TMPL_INKLING2) {
        char why[192];
        if (!tools || schema_inkling2_constrainable(tools, why, sizeof(why))) {
            env->proto = TP_INKLING2;
            env->tools = tools;
        } else if (schema_err_oom(why)) {
            // A failed probe cannot decide which protocol the model should use.
            env->decl_oom = true;
        } else {
            fprintf(stderr, "tools: inkling2 native syntax unavailable for this "
                            "request (%s); using the generic envelope\n", why);
        }
    }
    // gemma4 and Apertus render declarations whenever tools are present,
    // strict or not: tool_choice is a concept their templates lack, so
    // tool_choice:"none" must not fall through to the generic block -- a
    // second, untrained protocol -- for a turn that will not call anything
    // anyway. muse and Harmony render theirs only on the strict path
    // (env->proto gates them). A strict gemma4 request that fell back to
    // the generic envelope is the one exception: it must render the generic
    // system turn, because that envelope is now its grammar.
    bool g4_native = is_gemma4(tmpl) &&
                     (env->proto == TP_GEMMA4 || !strict);
    // Qwen 3.8's declarations sit between its reasoning preamble and the
    // caller's system text, an order only its renderer can produce, so it
    // takes the structured tools like the qwen families do (never strict:
    // its native protocol is the function XML, parsed like ornith's).
    // Ornith and granite 4.2 render their declarations through
    // tools_render_for (the caller's system-turn merge), so they are not in
    // skip_generic's list even though their protocol is native.
    // An XML family that fell back renders the generic system turn too.
    bool xml_in_template = (tmpl == TMPL_QWEN38 || tmpl == TMPL_QWEN4 ||
                            tmpl == TMPL_QWEN3_CODER) && !xml_fellback;
    // Nemotron Nano renders its declarations whenever tools are present,
    // like gemma4: its template has no tool_choice, so `none` keeps the
    // native list rather than a second, untrained protocol.
    // Mistral v0.3 and Nemo likewise: their templates have no tool_choice.
    bool nemo_native = tmpl == TMPL_NEMOTRON || tmpl == TMPL_MISTRAL ||
                       tmpl == TMPL_MISTRAL_NEMO || tmpl == TMPL_MISTRAL_SYS ||
                       tmpl == TMPL_MISTRAL_V15;
    // MiniCPM5 declares in its template like the qwen families: whenever
    // its own protocol is in force, and on a non-strict request (tool_choice
    // none) too, since its template has no notion of tool_choice. A strict
    // required or named choice fell back to the generic envelope above, and
    // that envelope then renders its own teaching turn.
    bool mcp_decl = (tmpl == TMPL_MINICPM5 &&
                     (!strict || env->proto == TP_MINICPM_XML)) ||
                    // LFM2 the same way: its declarations are its template's
                    (tmpl_lfm2(tmpl) && (!strict || proto_lfm2(env->proto))) ||
                    (tmpl == TMPL_MIMO &&
                     (!strict || env->proto == TP_QWEN_XML)) ||
                    (tmpl_argkv(tmpl) &&
                     (!strict || env->proto == TP_ARGKV)) ||
                    (tmpl == TMPL_K2H &&
                     (!strict || env->proto == TP_IFM_ARGKV)) ||
                    (tmpl == TMPL_KIMI &&
                     (!strict || env->proto == TP_KIMI)) ||
                    (tmpl == TMPL_KIMI_K3 &&
                     (!strict || env->proto == TP_KIMI_K3));
    bool ink_native = tmpl == TMPL_INKLING2 && (env->proto == TP_INKLING2 || !strict);
    *skip_generic = qwen || g4_native || nemo_native || tmpl_apertus(tmpl) ||
                    mcp_decl || ink_native ||
                    (is_muse(tmpl) && env->proto == TP_ATEM) ||
                    tmpl == TMPL_HARMONY || xml_in_template;
    return qwen || xml_in_template || mcp_decl || ink_native ||
           (is_muse(tmpl) && env->proto == TP_ATEM) ||
           (tmpl == TMPL_HARMONY && env->proto == TP_HARMONY) ||
           g4_native || nemo_native || tmpl_apertus(tmpl)
               ? tools : NULL;
}

// Muse-Glimmer-1.5's namespace declarations ({"type": "namespace", "name", "description", "defer_loading",
// "tools": [function, ...]}), as the functions they make callable: each member an OpenAI function named
// "NS.MEMBER", the recipient and invoke name the model writes (its template lists "NS.*" and the members under
// their full names). Plain functions pass as they are. The renderer keeps the declarations themselves. NULL when
// there is no namespace, or (with *error and why) when one cannot be called by name: a name that is missing or has a
// '.', a member that is not a function object, two declarations under one name.
jv *muse15_flatten_tools(const jv *tools, char *why, size_t cap, int *error) {
    *error = 0;
    if (!tools || tools->type != J_ARR) return NULL;
    bool any = false;
    for (int i = 0; i < tools->n; i++)
        if (tools->items[i]->type == J_OBJ &&
            !strcmp(jv_str(jv_get(tools->items[i], "type"), ""), "namespace")) any = true;
    if (!any) return NULL;
    sbuf b = {0};
    sb_lit(&b, "[");
    int n = 0;
    for (int i = 0; i < tools->n; i++) {
        const jv *tool = tools->items[i];
        if (tool->type != J_OBJ) { snprintf(why, cap, "tools[%d] must be an object", i); goto fail; }
        if (strcmp(jv_str(jv_get((jv *)tool, "type"), "function"), "namespace")) {
            if (n++) sb_lit(&b, ",");
            jv_dump(tool, &b);
            continue;
        }
        const char *ns = jv_str(jv_get((jv *)tool, "name"), NULL);
        if (!ns || !*ns || strchr(ns, '.')) {
            snprintf(why, cap, "tools[%d]: a namespace needs a name without '.', the separator of its members' "
                     "names", i);
            goto fail;
        }
        const jv *description = jv_get((jv *)tool, "description");
        if (description && description->type != J_STR && description->type != J_NULL) {
            snprintf(why, cap, "tools[%d].description must be a string", i);
            goto fail;
        }
        const jv *members = jv_get((jv *)tool, "tools");
        if (!members || members->type != J_ARR) {
            snprintf(why, cap, "tools[%d].tools must be a list of functions", i);
            goto fail;
        }
        for (int k = 0; k < members->n; k++) {
            const jv *m = members->items[k];
            jv *kind = jv_get((jv *)m, "type");
            if (kind && strcmp(jv_str(kind, ""), "function")) {
                snprintf(why, cap, "tools[%d].tools[%d] must be a function", i, k);
                goto fail;
            }
            const jv *f = m->type == J_OBJ && jv_get((jv *)m, "function") ? jv_get((jv *)m, "function") : m;
            const char *mn = f->type == J_OBJ ? jv_str(jv_get((jv *)f, "name"), NULL) : NULL;
            const jv *desc = f->type == J_OBJ ? jv_get((jv *)f, "description") : NULL;
            const jv *params = f->type == J_OBJ ? jv_get((jv *)f, "parameters") : NULL;
            if (!mn || !*mn || strchr(mn, '.')) {
                snprintf(why, cap, "tools[%d].tools[%d]: a namespace member needs a function name without '.'", i, k);
                goto fail;
            }
            if ((desc && desc->type != J_STR && desc->type != J_NULL) ||
                (params && params->type != J_OBJ && params->type != J_NULL)) {
                snprintf(why, cap, "tools[%d].tools[%d]: description must be a string and parameters an object", i, k);
                goto fail;
            }
            if (n++) sb_lit(&b, ",");
            sb_lit(&b, "{\"type\":\"function\",\"function\":{\"name\":\"");
            sb_esc(&b, ns, strlen(ns));
            sb_lit(&b, ".");
            sb_esc(&b, mn, strlen(mn));
            sb_lit(&b, "\"");
            if (desc && desc->type == J_STR) { sb_lit(&b, ",\"description\":"); jv_dump(desc, &b); }
            if (params && params->type == J_OBJ) { sb_lit(&b, ",\"parameters\":"); jv_dump(params, &b); }
            sb_lit(&b, "}}");
        }
    }
    sb_lit(&b, "]");

    jv *flat = b.failed ? NULL : json_parse(b.s, b.n);
    free(b.s);
    if (!flat || flat->type != J_ARR) {
        jv_free(flat);
        snprintf(why, cap, "out of memory reading the tool declarations");
        *error = 500;
        return NULL;
    }
    for (int i = 0; i < flat->n; i++) {
        const char *a = jv_str(jv_get(jv_get(flat->items[i], "function"), "name"), NULL);
        for (int k = 0; a && k < i; k++) {
            const char *c = jv_str(jv_get(jv_get(flat->items[k], "function"), "name"), NULL);
            if (c && !strcmp(a, c)) {
                snprintf(why, cap, "tools: two declarations are both named \"%.80s\"", a);
                jv_free(flat);
                *error = 400;
                return NULL;
            }
        }
    }
    return flat;
fail:
    free(b.s);
    *error = 400;
    return NULL;
}

// Muse-Glimmer-1.5 on /v1/responses: a call to a namespace member goes out under the member's name and its
// namespace's, as the client declared them ("name": "read", "namespace": "files"), where the model's recipient is
// "files.read". Read off the request's own declarations, never by splitting at a '.': a plain function may carry a
// dot in its name (muse15_flatten_tools refuses the declarations that would make the two collide).
bool muse15_ns_split(const jv *tools, const char *flat, const char **ns, size_t *ns_n, const char **member) {
    for (int i = 0; flat && tools && tools->type == J_ARR && i < tools->n; i++) {
        const jv *t = tools->items[i];
        if (t->type != J_OBJ || strcmp(jv_str(jv_get((jv *)t, "type"), ""), "namespace")) continue;
        const char *n = jv_str(jv_get((jv *)t, "name"), NULL);
        size_t l = n ? strlen(n) : 0;
        if (!l || strncmp(flat, n, l) || flat[l] != '.') continue;
        const jv *grp = jv_get((jv *)t, "tools");
        for (int k = 0; grp && grp->type == J_ARR && k < grp->n; k++) {
            const jv *m = grp->items[k];
            const jv *f = m->type == J_OBJ && jv_get((jv *)m, "function") ? jv_get((jv *)m, "function") : m;
            const char *mn = f->type == J_OBJ ? jv_str(jv_get((jv *)f, "name"), NULL) : NULL;
            if (mn && !strcmp(mn, flat + l + 1)) { *ns = n; *ns_n = l; *member = flat + l + 1; return true; }
        }
    }
    return false;
}

const char *tool_envelope_protocol_name(const tool_envelope *e) {
    switch (e ? e->proto : TP_GENERIC) {
        case TP_ATEM:       return "atem";
        case TP_MUSE_PLAIN: return "atem";
        case TP_MUSE15_PLAIN: return "atem";
        case TP_HARMONY:    return "harmony";
        case TP_GEMMA4:     return "gemma4";
        case TP_INKLING2:
        case TP_INKLING_PLAIN: return "inkling2";
        case TP_QWEN:       return "qwen_json";
        case TP_QWEN_XML:   return "qwen3_xml";
        case TP_MINICPM_XML: return "minicpm5_xml";
        case TP_LFM2:       return "lfm2_python";
        case TP_LFM2_RAW:   return "lfm2_python_raw";
        case TP_ARGKV:      return "argkv_xml";
        case TP_IFM_ARGKV:  return "ifm_argkv_xml";
        case TP_KIMI:       return "kimi_section";
        case TP_KIMI_K3:
        case TP_KIMI_K3_PLAIN: return "kimi_k3_xtml";
        case TP_NEMOTRON:   return "nemotron_json";
        case TP_MISTRAL:    return "mistral_json";
        case TP_MISTRAL_SYS: return "mistral_args";
        default: break;
    }
    return "generic";
}

bool tmpl_no_tool_protocol(int tmpl) {
    return tmpl == TMPL_OLMO2 || tmpl == TMPL_TULU3 || tmpl == TMPL_TULU3_OLMO2;
}

const char *tool_protocol_name(int tmpl, bool *native) {
    // OLMo 3 (R4.50.2): no tool protocol is offered on it. The template's own function fields pass through as the
    // caller writes them, and the OpenAI protocol is refused, so "generic" (the marker fallback) would be untrue.
    // OLMo 2 Instruct (R4.50.10): none either; its template renders a tool turn as nothing, and the protocol is
    // refused on it by name. Tulu 3 (R4.50.11): the same.
    if (tmpl == TMPL_OLMO3 || tmpl_no_tool_protocol(tmpl)) { *native = false; return "none"; }
    tool_envelope env = {0};
    bool skip_generic = false;
    // strict + atem_tool_calling: each family's NATIVE default
    tool_decl_native(tmpl, true, true, NULL, &env, &skip_generic);
    *native = true;
    switch (env.proto) {
        case TP_ATEM:     return "atem";
        case TP_HARMONY:  return "harmony";
        case TP_GEMMA4:   return "gemma4";
        case TP_INKLING2: return "inkling2";
        case TP_QWEN:     return "qwen_json";
        case TP_QWEN_XML: return "qwen3_xml";
        case TP_MINICPM_XML: return "minicpm5_xml";
        case TP_LFM2:     return "lfm2_python";
        case TP_LFM2_RAW: return "lfm2_python_raw";
        case TP_ARGKV: return "argkv_xml";
        case TP_IFM_ARGKV: return "ifm_argkv_xml";
        case TP_NEMOTRON: return "nemotron_json";
        case TP_MISTRAL:  return "mistral_json";
        case TP_MISTRAL_SYS: return "mistral_args";
        default: break;
    }
    *native = false;
    return "generic";
}

// Map ONE envelope entry. Shared by the single-call document and each element
// of the parallel form so the two cannot drift in how they render a call.
// `index` numbers the call ids; returns 1 when a call was appended, 0 for the
// final branch, -1 when the entry is malformed.
static int envelope_entry_map(const tool_envelope *e, jv *v, int index,
                              sbuf *content, sbuf *tc) {
    if (!v || v->type != J_OBJ) return -1;
    const char *tool = jv_str(jv_get(v, "tool"), NULL);
    jv *args = jv_get(v, "args");
    if (!tool) return -1;

    if (!strcmp(tool, FINAL_BRANCH)) {
        if (e->final_is_text) {
            const char *text = jv_str(jv_get(args, "content"), "");
            sb_put(content, text, strlen(text));
        } else if (args) {
            // the caller asked for a schema-shaped answer: hand back its own
            // document verbatim, not a field lifted out of it
            jv_dump(args, content);
        }
        return 0;
    }

    // OpenAI carries arguments as a JSON *string*, so the document is dumped
    // and then escaped into the field
    sbuf a = { 0 };
    if (args) jv_dump(args, &a);
    else      sb_lit(&a, "{}");
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\","
               "\"function\":{\"name\":\"", index);
    sb_esc(tc, tool, strlen(tool));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, a.s ? a.s : "{}", a.s ? a.n : 2);
    sb_lit(tc, "\"}}");
    if (a.failed) tc->failed = true;
    free(a.s);
    return 1;
}

static const char *atem_find(const char *p, const char *end,
                             const char *needle) {
    size_t n = strlen(needle);
    if (p > end || n > (size_t)(end - p)) return NULL;
    const char *last = end - n;
    for (; p <= last; p++)
        if (!memcmp(p, needle, n)) return p;
    return NULL;
}

static const char *atem_attr(const char *p, const char *end, const char *key,
                             const char **value_end) {
    size_t kn = strlen(key);
    const char *k = atem_find(p, end, key);
    if (!k || k >= end || k + kn >= end || k[kn] != '"') return NULL;
    const char *v = k + kn + 1;
    const char *q = memchr(v, '"', (size_t)(end - v));
    if (!q) return NULL;
    *value_end = q;
    return v;
}

// The `</atem:invoke>` that closes the invoke opening at `inv`, or NULL while
// it is still open. Its parameters are stepped over in order, each to its own
// `</atem:parameter>`: the grammar ends a raw value only there, so a value
// may spell the invoke's closing tag (R6.68.71).
static const char *atem_invoke_close(const char *inv, const char *end) {
    static const char PAR[] = "<atem:parameter name=\"";
    static const char PAR_END[] = "</atem:parameter>";
    const char *name_end = NULL;
    if (!atem_attr(inv, end, "name=", &name_end)) return NULL;
    const char *q = atem_find(name_end, end, ">");
    while (q) {
        const char *par = atem_find(q, end, PAR);
        const char *close = atem_find(q, end, "</atem:invoke>");
        if (!close || !par || close < par) return close;
        q = atem_find(par, end, PAR_END);
        if (q) q += sizeof(PAR_END) - 1;
    }
    return NULL;
}

// The invoked tool's declared parameters, as sent.
static jv *atem_tool_params(jv *tools, const char *tool, size_t tool_n) {
    if (!tools || tools->type != J_ARR) return NULL;
    for (int i = 0; i < tools->n; i++) {
        jv *fn = jv_get(tools->items[i], "function");
        if (!fn) fn = tools->items[i];
        const char *name = jv_str(jv_get(fn, "name"), "");
        if (strlen(name) == tool_n && !memcmp(name, tool, tool_n))
            return jv_get(fn, "parameters");
    }
    return NULL;
}

static jv *atem_param_schema(jv *params, const char *param, size_t param_n) {
    jv *props = jv_get(params, "properties");
    if (!props || props->type != J_OBJ) return NULL;
    for (int k = 0; k < props->n; k++)
        if (strlen(props->keys[k]) == param_n &&
            !memcmp(props->keys[k], param, param_n)) return props->items[k];
    return NULL;
}

static const char *atem_enum_recovery(jv *choices, const char *raw,
                                      size_t raw_n) {
    const char *best = jv_str(choices->items[0], "");
    size_t best_prefix = 0;
    for (int i = 0; i < choices->n; i++) {
        const char *candidate = jv_str(choices->items[i], NULL);
        if (!candidate) continue;
        size_t candidate_n = strlen(candidate), prefix = 0;
        size_t limit = raw_n < candidate_n ? raw_n : candidate_n;
        while (prefix < limit && raw[prefix] == candidate[prefix]) prefix++;
        if (prefix > best_prefix) {
            best = candidate;
            best_prefix = prefix;
        }
    }
    return best;
}

// A cut-off argument of a JSON-spelled parameter (object, array, number,
// integer, boolean, null) is replaced by the value a forced close writes for
// the same parameter: schema_fill, read from the parameter as the compiler
// reads it, so the recovery and the validator read one decision. For a number
// that is 0 when the bounds allow it, else the edge nearest 0, else the exact
// witness (R2.19.1); a const's or an enum's first member; an array's minItems
// of its items' fill; an object's required properties, each its fill. Until
// R2.21 only numbers read it, and the other types got a literal whatever the
// schema said (false under const true, [] under minItems 1, {} with a
// required property). False when there is no value the compiled schema
// accepts (an allocation failed, or the compiler refuses the schema): the
// call then fails, as it does on every other error.
static bool atem_value_recovery(sbuf *out, jv *schema) {
    enum { FILL_CAP = 16384 };   // a fill past this does not fit and fails the call
    char *b = malloc(FILL_CAP);
    bool ok = b && schema_fill(schema, b, FILL_CAP) == 1;
    if (ok) sb_fmt(out, "%s", b);
    free(b);
    return ok;
}

static int atem_map(const tool_envelope *e, const char *doc, size_t n,
                    sbuf *content, sbuf *tc) {
    jv *tools = e ? e->tools : NULL;
    const char *p = doc, *end = doc + n;
    int calls = 0;
    sbuf args = {0};
    jv *own = NULL;
    while (p < end) {
        const char *inv = atem_find(p, end, "<atem:invoke name=\"");
        if (!inv || inv >= end) break;
        const char *name_end = NULL;
        const char *name = atem_attr(inv, end, "name=", &name_end);
        if (!name) return -1;
        const char *open_end = atem_find(name_end, end, ">");
        const char *inv_end = open_end ? atem_invoke_close(inv, end) : NULL;
        if (!open_end || !inv_end || inv_end > end) return -1;

        // The invoked tool's parameters as the compiler reads them (R2.19.1):
        // local $refs inlined and a one-member allOf collapsed, the resolution
        // the atem grammar compiles from, so a parameter behind a $ref or a
        // wrapper is typed and recovered as the schema it resolves to.
        // Parameters that do not resolve (a remote or recursive reference)
        // are read as sent; an allocation failure fails the call instead, or
        // a $ref'd number would be read as an untyped string.
        jv *decl = atem_tool_params(tools, name, (size_t)(name_end - name));
        if (decl) {
            char why[160];
            jv *r = schema_resolve_refs(decl, &own, why, (int)sizeof(why));
            if (r) decl = r;
            else if (schema_err_oom(why)) goto fail;
        }
        args = (sbuf){0};
        sb_lit(&args, "{");
        int params = 0;
        const char *q = open_end + 1;
        while (q < inv_end) {
            const char *par = atem_find(q, inv_end,
                                        "<atem:parameter name=\"");
            if (!par || par >= inv_end) break;
            const char *pn_end = NULL;
            const char *pn = atem_attr(par, inv_end, "name=", &pn_end);
            const char *val = pn_end ? atem_find(pn_end, inv_end, ">") : NULL;
            if (!pn || !val || val >= inv_end) goto fail;
            val++;
            const char *close = atem_find(val, inv_end, "</atem:parameter>");
            if (!close || close > inv_end) goto fail;
            if (params++) sb_lit(&args, ",");
            sb_lit(&args, "\""); sb_esc(&args, pn, (size_t)(pn_end - pn));
            sb_lit(&args, "\":");
            size_t vn = (size_t)(close - val);
            jv *ps = atem_param_schema(decl, pn, (size_t)(pn_end - pn));
            const char *pt = jv_str(jv_get(ps, "type"), "string");
            bool json_value = !strcmp(pt, "object") || !strcmp(pt, "array") ||
                              !strcmp(pt, "integer") || !strcmp(pt, "number") ||
                              !strcmp(pt, "boolean") || !strcmp(pt, "null");
            // a parse that ran out of memory is not a cut-off value: the
            // argument may be whole and valid, so the call fails rather than
            // replace it (R2.21)
            bool arg_oom = false;
            jv *structured = json_value ? json_parse_ex(val, vn, &arg_oom) : NULL;
            if (arg_oom) goto fail;
            if (structured) { jv_dump(structured, &args); jv_free(structured); }
            else if (json_value) {
                // A token-budget close may leave a raw prefix that is not
                // valid JSON (empty, `-`, `tru`, `[1,`, ...). The native atem
                // value itself is untyped text; the declared parameter's fill
                // keeps the recovered OpenAI arguments executable and inside
                // the schema.
                if (!atem_value_recovery(&args, ps)) goto fail;
            } else {
                const char *sv = val;
                size_t sn = vn;
                jv *choices = jv_get(ps, "enum");
                if (choices && choices->type == J_ARR && choices->n) {
                    bool member = false;
                    for (int z = 0; z < choices->n; z++) {
                        const char *candidate = jv_str(choices->items[z], NULL);
                        if (candidate && strlen(candidate) == vn &&
                            !memcmp(candidate, val, vn)) member = true;
                    }
                    if (!member) {
                        const char *fallback = atem_enum_recovery(
                            choices, val, vn);
                        sv = fallback;
                        sn = strlen(fallback);
                    }
                }
                sb_lit(&args, "\""); sb_esc(&args, sv, sn); sb_lit(&args, "\"");
            }
            q = close + strlen("</atem:parameter>");
        }
        sb_lit(&args, "}");
        if (args.failed) goto fail;
        if (calls) sb_lit(tc, ",");
        sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\","
                   "\"function\":{\"name\":\"", calls);
        sb_esc(tc, name, (size_t)(name_end - name));
        sb_lit(tc, "\",\"arguments\":\"");
        sb_esc(tc, args.s, args.n);
        sb_lit(tc, "\"}}");
        free(args.s);
        args = (sbuf){0};
        jv_free(own);
        own = NULL;
        calls++;
        p = inv_end + strlen("</atem:invoke>");
    }
    // No invoke block: not a call. The direct answer (` to=user<|message|>`)
    // is the demultiplexer's to forward, the one reader of the turn's framing.
    return calls ? calls : -1;
fail:
    free(args.s);
    jv_free(own);
    return -1;
}

bool muse_user_payload_strip(sbuf *payload) {
    if (!payload || !payload->s) return false;
    const char *message = atem_find(payload->s, payload->s + payload->n, "<|message|>");
    if (!message) return false;
    size_t off = (size_t)(message - payload->s) + strlen("<|message|>");
    memmove(payload->s, payload->s + off, payload->n - off);
    payload->n -= off;
    payload->s[payload->n] = 0;
    return true;
}

static bool harmony_declares(const tool_envelope *e, const char *name,
                             size_t name_n) {
    if (!e->tools || e->tools->type != J_ARR) return false;
    for (int i = 0; i < e->tools->n; i++) {
        jv *fn = jv_get(e->tools->items[i], "function");
        const char *declared = jv_str(jv_get(fn, "name"), NULL);
        if (declared && strlen(declared) == name_n &&
            !memcmp(declared, name, name_n)) return true;
    }
    return false;
}

static int harmony_map(const tool_envelope *e, const char *doc, size_t n,
                       sbuf *reasoning, sbuf *content, sbuf *tc) {
    const char *p = doc, *end = doc + n;
    static const char analysis[] = "<|channel|>analysis<|message|>";
    static const char commentary[] = "<|channel|>commentary<|message|>";
    static const char final[] = "<|channel|>final<|message|>";
    static const char handoff_text[] = "<|end|><|start|>assistant";
    // schema_tools.c bounds the analysis region by the LONGER form, the one
    // that already names a channel. Searching for the short form here would
    // stop at the first "<|end|><|start|>assistant" the model typed as body
    // text — legal under the schema, since inside a free-text region the
    // control tokens are masked and the handoff can only be spelled out
    // byte-by-byte — and then fail every following compare. Only the search
    // uses the longer form; p still advances by the short one, so "<|channel|>"
    // is left in place for the final/call_prefix compares below.
    static const char handoff_channel[] = "<|end|><|start|>assistant<|channel|>";
    static const char call_prefix[] =
        "<|channel|>commentary to=functions.";
    static const char call_header[] = "<|constrain|>json<|message|>";
    if ((size_t)(end - p) >= sizeof(analysis) - 1 &&
        !memcmp(p, analysis, sizeof(analysis) - 1)) {
        p += sizeof(analysis) - 1;
        const char *handoff = atem_find(p, end, handoff_channel);
        if (!handoff) return -1;
        if (reasoning) sb_put(reasoning, p, (size_t)(handoff - p));
        p = handoff + sizeof(handoff_text) - 1;
    }
    if ((size_t)(end - p) >= sizeof(final) - 1 &&
        !memcmp(p, final, sizeof(final) - 1)) {
        p += sizeof(final) - 1;
        const char *body_end = end;
        static const char ret[] = "<|return|>";
        if ((size_t)(body_end - p) >= sizeof(ret) - 1 &&
            !memcmp(body_end - (sizeof(ret) - 1), ret, sizeof(ret) - 1))
            body_end -= sizeof(ret) - 1;
        if (e->final_is_text) {
            sb_put(content, p, (size_t)(body_end - p));
        } else {
            jv *answer = json_parse(p, (size_t)(body_end - p));
            if (!answer) return -1;
            jv_dump(answer, content);
            jv_free(answer);
        }
        return content->failed ? -1 : 0;
    }
    if ((size_t)(end - p) >= sizeof(call_prefix) - 1 &&
        !memcmp(p, call_prefix, sizeof(call_prefix) - 1)) {
        p += sizeof(call_prefix) - 1;
    } else {
        if ((size_t)(end - p) < sizeof(commentary) - 1 ||
            memcmp(p, commentary, sizeof(commentary) - 1)) return -1;
        p += sizeof(commentary) - 1;
        const char *handoff = atem_find(p, end, handoff_text);
        if (!handoff) return -1;
        sb_put(content, p, (size_t)(handoff - p));
        p = handoff + sizeof(handoff_text) - 1;
        if ((size_t)(end - p) < sizeof(call_prefix) - 1 ||
            memcmp(p, call_prefix, sizeof(call_prefix) - 1)) return -1;
        p += sizeof(call_prefix) - 1;
    }
    const char *header = atem_find(p, end, call_header);
    if (!header || header == p ||
        !harmony_declares(e, p, (size_t)(header - p)))
        return -1;
    const char *args_text = header + sizeof(call_header) - 1;
    jv *args = json_parse(args_text, (size_t)(end - args_text));
    if (!args) return -1;
    sbuf canonical = {0};
    jv_dump(args, &canonical);
    jv_free(args);
    sb_lit(tc, "{\"id\":\"call_0\",\"type\":\"function\","
               "\"function\":{\"name\":\"");
    sb_esc(tc, p, (size_t)(header - p));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, canonical.s ? canonical.s : "{}",
           canonical.s ? canonical.n : 2);
    sb_lit(tc, "\"}}");
    bool failed = canonical.failed || tc->failed;
    free(canonical.s);
    return failed ? -1 : 1;
}

// ------------------------------------------------- gemma4 native turn -> API
//
static const char *trim_left(const char *p, const char *end);
static const char *trim_right(const char *p, const char *end);

// One Qwen2.5/Qwen3 native block. Its body is ordinary JSON, unlike gemma4's
// similarly named but non-JSON format_argument dialect. Appends one OpenAI
// tool_calls[] entry without a leading comma and advances *pp past the close.
static bool qwen_one_call(const char **pp, const char *end, int index,
                          sbuf *tc) {
    static const char OPEN[] = "<tool_call>";
    static const char CLOSE[] = "</tool_call>";
    const char *p = *pp;
    if ((size_t)(end - p) < sizeof(OPEN) - 1 ||
        memcmp(p, OPEN, sizeof(OPEN) - 1)) return false;
    const char *body = trim_left(p + sizeof(OPEN) - 1, end);
    // A string argument may spell the closing tag; the tag that closes the
    // call is the first one after which the body is a JSON document.
    const char *close = atem_find(body, end, CLOSE);
    jv *call = NULL;
    while (close) {
        const char *body_end = trim_right(body, close);
        call = json_parse(body, (size_t)(body_end - body));
        if (call) break;
        close = atem_find(close + sizeof(CLOSE) - 1, end, CLOSE);
    }
    if (!close) return false;
    const char *name = call && call->type == J_OBJ
        ? jv_str(jv_get(call, "name"), NULL) : NULL;
    jv *args = call && call->type == J_OBJ ? jv_get(call, "arguments") : NULL;
    if (!name || !args) { jv_free(call); return false; }
    sbuf encoded = {0};
    jv_dump(args, &encoded);
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\","
               "\"function\":{\"name\":\"", index);
    sb_esc(tc, name, strlen(name));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, encoded.s ? encoded.s : "{}", encoded.s ? encoded.n : 2);
    sb_lit(tc, "\"}}");
    free(encoded.s);
    jv_free(call);
    *pp = close + sizeof(CLOSE) - 1;
    return !tc->failed;
}

// The inverse of g4_format_argument. A caller of the OpenAI API must never see
// `{city:<|"|>Oslo<|"|>}` in `arguments` -- that field is documented to be a
// JSON string, clients json.loads() it, and handing them the model's native
// spelling would break every one of them. So the native value is re-emitted as
// JSON here, which is the same service atem_map performs for muse.
//
// Reading is bounded by `end` throughout rather than by NUL: a truncated
// document is the NORMAL case on this path (the constraint closer completes
// it, but a client that hung up mid-stream leaves a partial buffer), and a
// scan past the end would read whatever the allocator left there.
static const char G4_Q[] = "<|\"|>";

// Nesting bound, the same 128 json.c refuses past. This reader recurses once
// per level over text the MODEL produced, and on the unconstrained path
// (declarations rendered natively, no envelope built) nothing bounds that
// text: a generation that opens one bracket per token would recurse once per
// token and run the thread's stack out. A document deeper than this is not a
// call; the bytes stay content.
#define G4_MAX_DEPTH 128

static bool g4_json_value(const char **pp, const char *end, sbuf *out,
                          int depth);

static bool g4_json_string(const char **pp, const char *end, sbuf *out) {
    const char *p = *pp + sizeof(G4_Q) - 1;
    const char *close = atem_find(p, end, G4_Q);
    if (!close) return false;
    sb_lit(out, "\"");
    sb_esc(out, p, (size_t)(close - p));
    sb_lit(out, "\"");
    *pp = close + sizeof(G4_Q) - 1;
    return true;
}

static bool g4_json_object(const char **pp, const char *end, sbuf *out,
                           int depth) {
    if (depth >= G4_MAX_DEPTH) return false;
    const char *p = *pp + 1;                       // past '{'
    sb_lit(out, "{");
    bool first = true;
    while (p < end && *p != '}') {
        if (!first) {
            if (*p != ',') return false;
            p++;
            sb_lit(out, ",");
        }
        first = false;
        const char *colon = p;
        while (colon < end && *colon != ':') colon++;
        if (colon >= end || colon == p) return false;
        sb_lit(out, "\"");
        sb_esc(out, p, (size_t)(colon - p));
        sb_lit(out, "\":");
        p = colon + 1;
        if (!g4_json_value(&p, end, out, depth + 1)) return false;
    }
    if (p >= end) return false;
    sb_lit(out, "}");
    *pp = p + 1;
    return true;
}

static bool g4_json_array(const char **pp, const char *end, sbuf *out,
                          int depth) {
    if (depth >= G4_MAX_DEPTH) return false;
    const char *p = *pp + 1;                       // past '['
    sb_lit(out, "[");
    bool first = true;
    while (p < end && *p != ']') {
        if (!first) {
            if (*p != ',') return false;
            p++;
            sb_lit(out, ",");
        }
        first = false;
        if (!g4_json_value(&p, end, out, depth + 1)) return false;
    }
    if (p >= end) return false;
    sb_lit(out, "]");
    *pp = p + 1;
    return true;
}

static bool g4_json_value(const char **pp, const char *end, sbuf *out,
                          int depth) {
    const char *p = *pp;
    if (p >= end) return false;
    if ((size_t)(end - p) >= sizeof(G4_Q) - 1 &&
        !memcmp(p, G4_Q, sizeof(G4_Q) - 1))
        return g4_json_string(pp, end, out);
    if (*p == '{') return g4_json_object(pp, end, out, depth);
    if (*p == '[') return g4_json_array(pp, end, out, depth);
    static const char *const words[] = { "true", "false", "null" };
    for (size_t i = 0; i < sizeof(words) / sizeof(*words); i++) {
        size_t wn = strlen(words[i]);
        if ((size_t)(end - p) >= wn && !memcmp(p, words[i], wn)) {
            sb_put(out, words[i], wn);
            *pp = p + wn;
            return true;
        }
    }
    // a number: the one value type spelled identically in both languages
    const char *q = p;
    while (q < end && (strchr("+-.eE", *q) || (*q >= '0' && *q <= '9'))) q++;
    if (q == p) return false;
    sb_put(out, p, (size_t)(q - p));
    *pp = q;
    return true;
}

// The `<tool_call|>` that closes the call block at `p`, or NULL while it is
// still open: the first one outside a <|"|> string. The delimiter is a
// reserved token no value contains, so a value may spell the closing tag and
// the strings are told apart by counting delimiters (R6.68.71).
static const char *g4_block_close(const char *p, const char *end) {
    bool in_str = false;
    for (;;) {
        const char *q = atem_find(p, end, G4_Q);
        const char *c = atem_find(p, end, "<tool_call|>");
        if (!c) return NULL;
        if (!in_str && (!q || c < q)) return c;
        if (!q) return NULL;               // inside a string still arriving
        in_str = !in_str;
        p = q + sizeof(G4_Q) - 1;
    }
}

// `<|tool_call>call:NAME{ARGS}<tool_call|>` starting at *pp. Appends one
// tool_calls[] item (without the separating comma) and returns true.
static bool g4_one_call(const char **pp, const char *end, int index, sbuf *tc) {
    static const char OPEN[] = "<|tool_call>call:";
    static const char CLOSE[] = "<tool_call|>";
    const char *p = *pp;
    if ((size_t)(end - p) < sizeof(OPEN) - 1 ||
        memcmp(p, OPEN, sizeof(OPEN) - 1)) return false;
    p += sizeof(OPEN) - 1;
    const char *brace = p;
    while (brace < end && *brace != '{') brace++;
    if (brace >= end || brace == p) return false;
    const char *args_at = brace;
    sbuf args = {0};
    if (!g4_json_object(&args_at, end, &args, 0) || args.failed) {
        free(args.s);
        return false;
    }
    // What a client is handed as `arguments` is a JSON document. The reader
    // above copies a number as the run of digits, signs and points it finds
    // and a key as often as it is written, which an unconstrained turn can
    // make `.5`, `1-2` or the same key twice (R6.68.73): not a call then.
    jv *args_doc = json_parse(args.s, args.n);
    if (!args_doc) { free(args.s); return false; }
    jv_free(args_doc);
    // the block close is optional here: a document the constraint closer
    // finished carries it, one cut off by a dropped connection may not, and
    // the arguments are already complete either way
    if ((size_t)(end - args_at) >= sizeof(CLOSE) - 1 &&
        !memcmp(args_at, CLOSE, sizeof(CLOSE) - 1))
        args_at += sizeof(CLOSE) - 1;
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\","
               "\"function\":{\"name\":\"", index);
    sb_esc(tc, p, (size_t)(brace - p));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, args.s ? args.s : "{}", args.s ? args.n : 2);
    sb_lit(tc, "\"}}");
    free(args.s);
    *pp = args_at;
    return !tc->failed;
}


// ---- what the three XML call readers share (R6.68.74: function/parameter XML,
// MiniCPM5's <function name=...>, the arg-key/arg-value pairs). Each finds
// its own tags; from there a member is typed and a call finished here, so the
// three cannot drift in what they take for a value or refuse as a call.
enum { XML_MAX_PARAMS = 64 };
typedef struct {
    struct { const char *key; size_t key_n; sbuf json; int declared; } mem[XML_MAX_PARAMS];
    int n;
} xml_members;

static void xml_members_free(xml_members *ms) {
    for (int i = 0; i < ms->n; i++) free(ms->mem[i].json.s);
    ms->n = 0;
}

// The declared function called `name` (n bytes), or NULL.
static jv *tool_fn_named(const tool_envelope *env, const char *name, size_t n) {
    for (int i = 0; env->tools && i < env->tools->n; i++) {
        jv *f = jv_get(env->tools->items[i], "function");
        if (!f) f = env->tools->items[i];
        const char *declared = jv_str(jv_get(f, "name"), "");
        if (strlen(declared) == n && !memcmp(declared, name, n)) return f;
    }
    return NULL;
}

// One member: the value text [v, e) of parameter `key`, typed by the
// function's declaration. A declared string is the text as it is, never
// guessed to be JSON; any other declared type must parse (Python's True,
// False and None included); an undeclared or untyped parameter is JSON when
// it parses and a string otherwise. False refuses the call.
static bool xml_member_add(xml_members *ms, jv *fn, const char *key, size_t key_n,
                           const char *v, const char *e) {
    if (ms->n == XML_MAX_PARAMS) return false;
    jv *props = jv_get(jv_get(fn, "parameters"), "properties");
    jv *spec = NULL;
    int declared = INT_MAX;
    for (int i = 0; props && props->type == J_OBJ && i < props->n; i++)
        if (strlen(props->keys[i]) == key_n && !memcmp(props->keys[i], key, key_n)) {
            spec = props->items[i];
            declared = i;
        }
    const char *type = jv_str(jv_get(spec, "type"), "");
    ms->mem[ms->n].key = key;
    ms->mem[ms->n].key_n = key_n;
    ms->mem[ms->n].declared = declared;
    sbuf *val = &ms->mem[ms->n].json;
    memset(val, 0, sizeof *val);
    ms->n++;
    jv *value = NULL;
    if (strcmp(type, "string")) {
        const char *b = trim_left(v, e), *z = trim_right(b, e);
        value = json_parse(b, (size_t)(z - b));
        if (!value && z - b == 4 && !memcmp(b, "True", 4)) value = json_parse("true", 4);
        if (!value && z - b == 5 && !memcmp(b, "False", 5)) value = json_parse("false", 5);
        if (!value && z - b == 4 && !memcmp(b, "None", 4)) value = json_parse("null", 4);
        if (!value && type[0]) return false;
    }
    if (value) { jv_dump(value, val); jv_free(value); }
    else { sb_lit(val, "\""); sb_esc(val, v, (size_t)(e - v)); sb_lit(val, "\""); }
    return !val->failed;
}

// The call: its members as one arguments object, the declared ones in the
// order of the declaration (the validator takes an object in its schema's
// property order, and a reader must not lean on the model for that order),
// then the undeclared in the order they came. A key written twice, arguments
// the declaration's schema refuses, or a name other than the one a named
// choice asked for is no call. Appends the tool_calls item to `tc`; frees
// the members either way.
static bool xml_call_emit(const tool_envelope *env, jv *fn, const char *name, size_t name_n,
                          xml_members *ms, int index, sbuf *tc) {
    sbuf args = {0};
    sb_lit(&args, "{");
    bool used[XML_MAX_PARAMS] = {0};
    for (int k = 0; k < ms->n; k++) {
        int pick = -1;
        for (int i = 0; i < ms->n; i++)
            if (!used[i] && (pick < 0 || ms->mem[i].declared < ms->mem[pick].declared)) pick = i;
        used[pick] = true;
        if (k) sb_lit(&args, ",");
        sb_lit(&args, "\"");
        sb_esc(&args, ms->mem[pick].key, ms->mem[pick].key_n);
        sb_lit(&args, "\":");
        sb_put(&args, ms->mem[pick].json.s ? ms->mem[pick].json.s : "", ms->mem[pick].json.n);
    }
    sb_lit(&args, "}");
    xml_members_free(ms);
    // json_parse refuses a key written twice
    jv *obj = args.failed ? NULL : json_parse(args.s, args.n);
    bool ok = obj != NULL;
    jv_free(obj);
    jv *params = ok ? jv_get(fn, "parameters") : NULL;
    if (params) {
        // the same required/type/bound checks a constrained turn is held to
        char err[192];
        snode *schema = schema_compile(params, err, sizeof err);
        sval state;
        if (schema) sval_init(&state, schema);
        ok = schema && sval_feed(&state, args.s, (int)args.n) && state.done;
        schema_free(schema);
    }
    if (env->kind == TCH_NAMED &&
        (!env->named || strlen(env->named) != name_n || memcmp(env->named, name, name_n)))
        ok = false;
    if (ok) {
        sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", index);
        sb_esc(tc, name, name_n);
        sb_lit(tc, "\",\"arguments\":\"");
        sb_esc(tc, args.s, args.n);
        sb_lit(tc, "\"}}");
        ok = !tc->failed;
    }
    free(args.s);
    return ok;
}

// Parse a complete native XML call using the declared types. In particular,
// raw strings are never guessed to be JSON. Malformed members reject the
// whole call; a partial argument list must not become an executable call.
//
// R2.10: on a parse-only envelope (an auto turn, the model's free turn), a
// call whose function block is complete may be closed by the NEXT call's
// `<tool_call>` instead of its own `</tool_call>`. Nemotron 3.5 Lightning at
// temperature 0 writes three openers, each with a complete function, and one
// closer at the end. The block is the model's own call by every member; only
// the framing between calls is missing. vLLM's Python qwen3coder parser
// (v0.11.0: <tool_call>(.*?)</tool_call>, then every <function=...</function>
// inside) recovers such calls; its Rust parser (2026-10-22) and llama.cpp's
// qwen3-coder PEG parser (2026-10-31) require the closer, and llama.cpp
// constrains the turn after its first opener so the case cannot arise there.
// Runner's auto turn is unconstrained by measurement (template.c's qwen3_xml
// envelope), so the parser is the only place to decide. *implicit reports
// the tolerance; NULL (a constrained turn, which the grammar framed) keeps
// the closer required. A last call with no closer at all stays a fault.
static bool coder_one_call(const tool_envelope *env, const char **pp,
                           const char *end, int index, sbuf *tc, bool *implicit) {
    const char *p = *pp;
    if (end-p < 11 || memcmp(p,"<tool_call>",11)) return false;
    p = trim_left(p+11,end);
    if (end-p < 10 || memcmp(p,"<function=",10)) return false;
    const char *name = p+10, *ne = memchr(name,'>',(size_t)(end-name));
    if (!ne || ne == name) return false;
    jv *fn = tool_fn_named(env, name, (size_t)(ne-name));
    if (!fn) return false;
    xml_members ms = { .n = 0 };
    p=trim_left(ne+1,end);
    while (end-p >= 11 && !memcmp(p,"<parameter=",11)) {
        const char *key=p+11, *ke=memchr(key,'>',(size_t)(end-key));
        const char *ve=ke ? atem_find(ke+1,end,"</parameter>") : NULL;
        if (!ke || ke==key || !ve) goto bad;
        const char *v=ke+1, *e=ve;
        // Remove only the template's framing newline, preserving spaces and
        // interior newlines in file contents and shell commands.
        if (v<e && *v=='\r') v++;
        if (v<e && *v=='\n') v++;
        if (e>v && e[-1]=='\n') { e--; if (e>v && e[-1]=='\r') e--; }
        if (!xml_member_add(&ms, fn, key, (size_t)(ke-key), v, e)) goto bad;
        p=trim_left(ve+12,end);
    }
    if (end-p<11 || memcmp(p,"</function>",11)) goto bad;
    p=trim_left(p+11,end);
    const char *after;
    bool closed_by_next = false;
    if (end-p >= 12 && !memcmp(p,"</tool_call>",12)) after = p+12;
    else if (implicit && env->parse_only && end-p >= 11 && !memcmp(p,"<tool_call>",11)) {
        after = p;   // the next call's opener: left for the caller to read
        closed_by_next = true;
    } else goto bad;
    if (!xml_call_emit(env, fn, name, (size_t)(ne-name), &ms, index, tc)) return false;
    *pp=after;
    if (closed_by_next) *implicit = true;
    return true;
bad:
    xml_members_free(&ms);
    return false;
}

static bool qwen_call_for(const tool_envelope *e, const char **p,
                          const char *end, int index, sbuf *tc, bool *implicit) {
    return e->proto==TP_QWEN_XML ? coder_one_call(e,p,end,index,tc,implicit)
                               : qwen_one_call(p,end,index,tc);
}

// RUNNER_TOOL_TRACE=1: the document a native-protocol mapper was handed
// and its verdict, on stderr. The buffered turn's bytes are otherwise
// invisible once the demultiplexer refuses them (the client sees only
// finish_reason "error"), and reading the code alone did not say which
// byte a fixture model's constrained call had put where.
static bool tool_trace_on(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *v = getenv("RUNNER_TOOL_TRACE");
        on = v && *v && strcmp(v, "0") ? 1 : 0;
    }
    return on == 1;
}


// MiniCPM5's native call, bare in the content (no <tool_call> framing):
//   <function name="N"><param name="K">V</param>...</function>
// A string value may arrive wrapped as <![CDATA[...]]>; the wrapper ends at
// the first `]]></param>`, so an inner `]]>` followed by more text stays in
// the value, and a bare '<' or '&' in an unwrapped value is text up to the
// `</param>` that closes it. Values are typed by the declaration as
// coder_one_call types them: a string parameter is the bytes as written,
// anything else parses as JSON with the template's True/False/None spellings.
// Malformed or truncated members reject the whole call; half a call never
// becomes an executable one.
#define MCP_CALL_OPEN "<function name=\""

// Where a block that opens at `p` ends: one past its `</function>`, with
// CDATA sections skipped so a value may spell the closing tag. 0 while the
// block is still open.
static size_t mcp_block_end(const char *p, size_t n) {
    size_t i = 0;
    for (;;) {
        const char *cd = atem_find(p + i, p + n, "<![CDATA[");
        const char *fe = atem_find(p + i, p + n, "</function>");
        if (!fe) return 0;
        if (cd && cd < fe) {
            const char *ce = atem_find(cd + 9, p + n, "]]>");
            if (!ce) return 0;
            i = (size_t)(ce + 3 - p);
            continue;
        }
        return (size_t)(fe + 11 - p);
    }
}

static bool mcp_one_call(const tool_envelope *env, const char **pp,
                         const char *end, int index, sbuf *tc) {
    const char *p = *pp;
    size_t ol = strlen(MCP_CALL_OPEN);
    if ((size_t)(end-p) < ol || memcmp(p, MCP_CALL_OPEN, ol)) return false;
    const char *name = p+ol, *ne = memchr(name, '"', (size_t)(end-name));
    if (!ne || ne == name || ne+1 >= end || ne[1] != '>') return false;
    jv *fn = tool_fn_named(env, name, (size_t)(ne-name));
    if (!fn) return false;
    xml_members ms = { .n = 0 };
    p = trim_left(ne+2, end);
    while ((size_t)(end-p) >= 13 && !memcmp(p, "<param name=\"", 13)) {
        const char *key=p+13, *ke=memchr(key,'"',(size_t)(end-key));
        if (!ke || ke==key || ke+1>=end || ke[1]!='>') goto bad;
        const char *v = ke+2, *e, *after;
        if ((size_t)(end-v) >= 9 && !memcmp(v, "<![CDATA[", 9)) {
            v += 9;
            e = atem_find(v, end, "]]></param>");
            if (!e) goto bad;
            after = e + 11;
        } else {
            e = atem_find(v, end, "</param>");
            if (!e) goto bad;
            after = e + 8;
        }
        if (!xml_member_add(&ms, fn, key, (size_t)(ke-key), v, e)) goto bad;
        p = trim_left(after, end);
    }
    if ((size_t)(end-p) < 11 || memcmp(p,"</function>",11)) goto bad;
    p += 11;
    if (!xml_call_emit(env, fn, name, (size_t)(ne-name), &ms, index, tc)) return false;
    *pp=p;
    return true;
bad:
    xml_members_free(&ms);
    return false;
}

// Spark's GLM-style call, bare in the content:
//   <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
// The template escapes nothing, so a value may itself spell </arg_value> or
// </tool_call>. A value therefore ends at the first </arg_value> that a valid
// continuation follows (<arg_key> or </tool_call>, optional whitespace
// between), and the block at the </tool_call> that closes the call so read.
// Values are typed by the declaration as the other XML parsers type them.
// K2-Horizon writes the same pairs in its own tags, one call per
// <ifm|tool_call> inside a <ifm|tool_calls> block (IFM_TAGS).
typedef struct { const char *open, *close, *key, *key_end, *val, *val_end; } argkv_tags;
static const argkv_tags SPARK_TAGS = { "<tool_call>", "</tool_call>", "<arg_key>",
                                       "</arg_key>", "<arg_value>", "</arg_value>" };
static const argkv_tags IFM_TAGS = { "<ifm|tool_call>", "</ifm|tool_call>",
                                     "<ifm|arg_key>", "</ifm|arg_key>",
                                     "<ifm|arg_value>", "</ifm|arg_value>" };
#define ARGKV_OPEN "<tool_call>"

typedef struct { const char *k, *ke, *v, *ve; } argkv_member;

// Do the n bytes at p begin `tag` (1), not (-1), or is it still open (0)?
static int argkv_at(const char *p, size_t n, const char *tag) {
    size_t tl = strlen(tag);
    if (n < tl) return memcmp(p, tag, n) ? -1 : 0;
    return memcmp(p, tag, tl) ? -1 : 1;
}

// Structure of one block at p: 1 complete (*end past its close, the name and
// members filled), 0 still open, -1 not this shape at all.
static int argkv_scan(const argkv_tags *t, const char *p, size_t n, size_t *end,
                      const char **name, const char **name_e,
                      argkv_member *mem, int cap, int *n_mem) {
    const char *z = p + n;
    size_t cl = strlen(t->close), kl = strlen(t->key), kel = strlen(t->key_end);
    size_t vl = strlen(t->val), vel = strlen(t->val_end);
    int r = argkv_at(p, n, t->open);
    if (r <= 0) return r;
    const char *q = p + strlen(t->open);
    const char *ak = atem_find(q, z, t->key);
    const char *tc = atem_find(q, z, t->close);
    const char *ne = ak && (!tc || ak < tc) ? ak : tc;
    if (!ne) return 0;
    *name = trim_left(q, ne); *name_e = trim_right(*name, ne);
    if (*name_e == *name) return -1;
    q = ne; *n_mem = 0;
    for (;;) {
        q = trim_left(q, z);
        size_t left = (size_t)(z - q);
        if (left >= cl && !memcmp(q, t->close, cl)) {
            *end = (size_t)(q + cl - p);
            return 1;
        }
        if (left < kl) return argkv_at(q, left, t->key) < 0 &&
                              argkv_at(q, left, t->close) < 0 ? -1 : 0;
        if (memcmp(q, t->key, kl)) return -1;
        const char *k = q + kl, *ke = atem_find(k, z, t->key_end);
        if (!ke) return 0;
        // Spark writes the value tag straight after the key's close, K2-
        // Horizon after a newline
        const char *v = trim_left(ke + kel, z);
        r = argkv_at(v, (size_t)(z - v), t->val);
        if (r <= 0) return r;
        v += vl;
        const char *ve = NULL, *after = NULL, *from = v;
        for (;;) {
            const char *c = atem_find(from, z, t->val_end);
            if (!c) return 0;
            const char *u = trim_left(c + vel, z);
            size_t rest = (size_t)(z - u);
            int ck = argkv_at(u, rest, t->key), cc = argkv_at(u, rest, t->close);
            if (ck == 1 || cc == 1) { ve = c; after = c + vel; break; }
            if (ck == 0 || cc == 0) return 0;  // wait for the bytes that decide
            from = c + 1;                      // a spelled closing tag inside V
        }
        if (*n_mem == cap) return -1;
        mem[(*n_mem)++] = (argkv_member){ k, ke, v, ve };
        q = after;
    }
}

static size_t argkv_block_end_t(const argkv_tags *t, const char *p, size_t n) {
    const char *name, *ne; argkv_member mem[64]; int nm; size_t end = 0;
    int r = argkv_scan(t, p, n, &end, &name, &ne, mem, 64, &nm);
    if (r == 1) return end;
    if (r == 0) return 0;
    // not this shape: the block ends at its first close and is dropped there
    const char *c = atem_find(p, p + n, t->close);
    return c ? (size_t)(c + strlen(t->close) - p) : 0;
}
static size_t argkv_block_end(const char *p, size_t n) {
    return argkv_block_end_t(&SPARK_TAGS, p, n);
}
static size_t ifm_block_end(const char *p, size_t n) {
    return argkv_block_end_t(&IFM_TAGS, p, n);
}

static bool argkv_one_call_t(const argkv_tags *t, const tool_envelope *env,
                             const char **pp, const char *end, int index,
                             sbuf *tc) {
    const char *p = *pp, *name, *ne;
    argkv_member raw[XML_MAX_PARAMS]; int nraw = 0; size_t blk = 0;
    if (argkv_scan(t, p, (size_t)(end - p), &blk, &name, &ne, raw, XML_MAX_PARAMS, &nraw) != 1)
        return false;
    jv *fn = tool_fn_named(env, name, (size_t)(ne-name));
    if (!fn) return false;
    xml_members ms = { .n = 0 };
    for (int m = 0; m < nraw; m++) {
        const char *key = trim_left(raw[m].k, raw[m].ke), *ke = trim_right(key, raw[m].ke);
        if (ke == key || !xml_member_add(&ms, fn, key, (size_t)(ke-key), raw[m].v, raw[m].ve)) {
            xml_members_free(&ms);
            return false;
        }
    }
    if (!xml_call_emit(env, fn, name, (size_t)(ne-name), &ms, index, tc)) return false;
    *pp=p+blk;
    return true;
}
static bool argkv_one_call(const tool_envelope *env, const char **pp,
                           const char *end, int index, sbuf *tc) {
    return argkv_one_call_t(&SPARK_TAGS, env, pp, end, index, tc);
}
static bool ifm_one_call(const tool_envelope *env, const char **pp,
                         const char *end, int index, sbuf *tc) {
    return argkv_one_call_t(&IFM_TAGS, env, pp, end, index, tc);
}

// The bare-block XML families (MiniCPM5, Spark, K2-Horizon): one buffered mapper and one
// streaming demultiplexer, told apart by what opens a call, where a block
// ends, how one call is read and what ends the turn.
// `frame_open` / `frame_close` (K2-Horizon's <ifm|tool_calls> block around
// its calls) are framing, never content: the text in front of the frame is
// the turn's content less the one newline the template writes before it,
// and the frame tokens themselves are dropped wherever they stand.
static size_t kimi_block_end(const char *p, size_t n) {
    static const char CLOSE[] = "<|tool_call_end|>";
    const char *c = atem_find(p, p + n, CLOSE);
    return c ? (size_t)(c + (sizeof CLOSE - 1) - p) : 0;
}
static bool kimi_one_call(const tool_envelope *env, const char **pp,
                          const char *end, int index, sbuf *tc) {
    static const char OPEN[]  = "<|tool_call_begin|>";
    static const char ARG[]   = "<|tool_call_argument_begin|>";
    static const char CLOSE[] = "<|tool_call_end|>";
    const char *p = *pp;
    size_t olen = sizeof OPEN - 1, alen = sizeof ARG - 1, clen = sizeof CLOSE - 1;
    if ((size_t)(end - p) < olen + alen + clen || memcmp(p, OPEN, olen) != 0)
        return false;
    const char *id0 = p + olen;
    const char *arg_tag = atem_find(id0, end, ARG);
    if (!arg_tag) return false;
    const char *close_tag = atem_find(arg_tag + alen, end, CLOSE);
    if (!close_tag) return false;

    // Extract function name from `functions.<name>:<idx>`, `<name>:<idx>`, or `<name>`
    const char *nm0 = trim_left(id0, arg_tag);
    const char *nm1 = trim_right(nm0, arg_tag);
    if ((size_t)(nm1 - nm0) > 10 && !memcmp(nm0, "functions.", 10))
        nm0 += 10;
    const char *colon = memchr(nm0, ':', (size_t)(nm1 - nm0));
    if (colon) nm1 = colon;
    nm1 = trim_right(nm0, nm1);
    if (nm1 <= nm0) return false;

    jv *fn = tool_fn_named(env, nm0, (size_t)(nm1 - nm0));
    if (env && env->tools && !fn) return false;

    const char *a0 = trim_left(arg_tag + alen, close_tag);
    const char *a1 = trim_right(a0, close_tag);
    jv *obj = a1 > a0 ? json_parse(a0, (size_t)(a1 - a0)) : NULL;
    if (!obj || obj->type != J_OBJ) { jv_free(obj); return false; }
    sbuf encoded = {0};
    jv_dump(obj, &encoded);
    jv_free(obj);
    if (encoded.failed || !encoded.s) { free(encoded.s); return false; }
    if (fn) {
        jv *params = jv_get(fn, "parameters");
        if (params) {
            char err[192];
            snode *schema = schema_compile(params, err, sizeof err);
            if (schema) {
                sval st;
                sval_init(&st, schema);
                bool valid = sval_feed(&st, encoded.s, (int)encoded.n) && st.done;
                schema_free(schema);
                if (!valid) { free(encoded.s); return false; }
            } else if (schema_err_oom(err)) {
                free(encoded.s);
                return false;
            }
        }
    }

    if (index) sb_lit(tc, ",");
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", index);
    sb_esc(tc, nm0, (size_t)(nm1 - nm0));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, encoded.s ? encoded.s : "{}", encoded.s ? encoded.n : 2);
    sb_lit(tc, "\"}}");
    free(encoded.s);
    if (tc->failed) return false;
    *pp = close_tag + clen;
    return true;
}

typedef struct {
    const char *open, *turn_end, *name;
    size_t (*block_end)(const char *p, size_t n);
    bool (*one_call)(const tool_envelope *, const char **, const char *, int, sbuf *);
    const char *frame_open, *frame_close;
    bool strip_frame_nl;
} xml_proto;
static const xml_proto MCP_XP   = { MCP_CALL_OPEN, "<|im_end|>", "minicpm5",
                                    mcp_block_end, mcp_one_call, NULL, NULL, false };
static const xml_proto ARGKV_XP = { ARGKV_OPEN, "<｜end▁of▁sentence｜>", "spark",
                                    argkv_block_end, argkv_one_call, NULL, NULL, false };
static const xml_proto IFM_XP   = { "<ifm|tool_call>", "<|ifm|im_end|>", "k2-horizon",
                                    ifm_block_end, ifm_one_call,
                                    "<ifm|tool_calls>", "</ifm|tool_calls>", true };
static const xml_proto KIMI_XP  = { "<|tool_call_begin|>", "<|im_end|>", "kimi",
                                    kimi_block_end, kimi_one_call,
                                    "<|tool_calls_section_begin|>", "<|tool_calls_section_end|>", false };
static const xml_proto *xml_proto_of(const tool_envelope *e) {
    return e && e->proto == TP_ARGKV ? &ARGKV_XP
         : e && e->proto == TP_IFM_ARGKV ? &IFM_XP
         : e && e->proto == TP_KIMI ? &KIMI_XP : &MCP_XP;
}
static bool proto_bare_xml(int p) {
    return p == TP_MINICPM_XML || p == TP_ARGKV || p == TP_IFM_ARGKV || p == TP_KIMI;
}

// The buffered turn: prose up to the first call is content, each call maps
// through the family's reader, the turn ends at its end marker. A call that
// does not parse against its declaration refuses the document, a call past
// max_calls too.

// Nemotron Nano's native turn: optional text, then ONE block
// `<TOOLCALL>[{"name": "N", "arguments": {...}}, ...]</TOOLCALL>` holding the
// turn's calls as a JSON list, then the turn end `<SPECIAL_12>`.
#define NEMO_CALL_OPEN "<TOOLCALL>"
#define NEMO_CALL_END  "</TOOLCALL>"
#define NEMO_TURN_END  "<SPECIAL_12>"

// Mistral v0.3 and Nemo write the same list behind `[TOOL_CALLS]` with no
// closing tag: the block ends at the `]` after which the body parses.
#define MISTRAL_CALL_OPEN "[TOOL_CALLS]"
#define MISTRAL_TURN_END  "</s>"

// The [SYSTEM_PROMPT] form writes one call a marker, `[TOOL_CALLS]name[ARGS]`
// and the arguments as JSON, the next call opening with its own marker.
typedef struct { const char *open, *close, *turn_end; } list_proto;
static const list_proto NEMO_LP = { NEMO_CALL_OPEN, NEMO_CALL_END, NEMO_TURN_END };
static const list_proto MISTRAL_LP = { MISTRAL_CALL_OPEN, NULL, MISTRAL_TURN_END };
static const list_proto MSYS_LP = { MISTRAL_CALL_OPEN, NULL, MISTRAL_TURN_END };
static const list_proto *list_proto_of(const tool_envelope *e) {
    return e && e->proto == TP_MISTRAL ? &MISTRAL_LP
         : e && e->proto == TP_MISTRAL_SYS ? &MSYS_LP : &NEMO_LP;
}

// One [SYSTEM_PROMPT]-form call at *pp (which starts at the marker): the name
// up to `[ARGS]`, then the shortest prefix that parses as a JSON object (a
// string argument may spell a `}`). Appended to `tc` in OpenAI form, id from
// `index`. Returns 1, or -1 for a block that is not one such call (yet).
static int msys_block_call(const char **pp, const char *end, int index, int max, sbuf *tc) {
    const char *p = *pp;
    size_t ol = strlen(MISTRAL_CALL_OPEN);
    if (max < 1 || (size_t)(end - p) < ol || memcmp(p, MISTRAL_CALL_OPEN, ol)) return -1;
    const char *name = p + ol;
    const char *args = atem_find(name, end, "[ARGS]");
    if (!args || args == name) return -1;
    // the bytes a declared name cannot hold (msys_call refuses them): a
    // bracket here is another marker, a line break a call that broke off
    for (const char *c = name; c < args; c++)
        if (*c == '\n' || *c == '\t' || *c == '\r' || *c == '[') return -1;
    const char *body = args + strlen("[ARGS]");
    jv *obj = NULL;
    const char *close = memchr(body, '}', (size_t)(end - body));
    while (close) {
        obj = json_parse(body, (size_t)(close + 1 - body));
        if (obj) break;
        close = memchr(close + 1, '}', (size_t)(end - close - 1));
    }
    if (!close || !obj || obj->type != J_OBJ) { jv_free(obj); return -1; }
    jv_free(obj);
    if (index) sb_lit(tc, ",");
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", index);
    sb_esc(tc, name, (size_t)(args - name));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, body, (size_t)(close + 1 - body));
    sb_lit(tc, "\"}}");
    *pp = close + 1;
    return tc->failed ? -1 : 1;
}

// One block at *pp (which starts at the opener): its calls appended to `tc`
// in OpenAI form, ids from `index`. A string argument may spell the closing
// tag, so the close is the first one after which the body is a JSON list.
// Returns the call count, -1 for a block that is not a list of
// {name, arguments} entries or that carries more than `max` of them.
static int nemotron_block_calls(const list_proto *lp, const char **pp,
                                const char *end, int index, int max, sbuf *tc) {
    if (lp == &MSYS_LP) return msys_block_call(pp, end, index, max, tc);
    const char *p = *pp;
    size_t ol = strlen(lp->open), cl = lp->close ? strlen(lp->close) : 1;
    if ((size_t)(end - p) < ol || memcmp(p, lp->open, ol)) return -1;
    const char *body = trim_left(p + ol, end);
    // with no closing tag the terminator is the list's own `]`, kept in
    // the parsed span
    const char *close = lp->close ? atem_find(body, end, lp->close)
                                  : memchr(body, ']', (size_t)(end - body));
    jv *arr = NULL;
    while (close) {
        arr = json_parse(body, lp->close ? (size_t)(trim_right(body, close) - body)
                                         : (size_t)(close + 1 - body));
        if (arr) break;
        close = lp->close ? atem_find(close + cl, end, lp->close)
                          : memchr(close + 1, ']', (size_t)(end - close - 1));
    }
    if (!close || !arr || arr->type != J_ARR || arr->n < 1 || arr->n > max) {
        jv_free(arr);
        return -1;
    }
    sbuf out = {0};
    for (int i = 0; i < arr->n; i++) {
        jv *call = arr->items[i];
        const char *name = call->type == J_OBJ ? jv_str(jv_get(call, "name"), NULL) : NULL;
        jv *args = call->type == J_OBJ ? jv_get(call, "arguments") : NULL;
        if (!name || !name[0] || !args) { free(out.s); jv_free(arr); return -1; }
        sbuf encoded = {0};
        if (args->type == J_STR) sb_put(&encoded, args->str, strlen(args->str));
        else jv_dump(args, &encoded);
        if (i) sb_lit(&out, ",");
        sb_fmt(&out, "{\"id\":\"call_%d\",\"type\":\"function\","
                     "\"function\":{\"name\":\"", index + i);
        sb_esc(&out, name, strlen(name));
        sb_lit(&out, "\",\"arguments\":\"");
        sb_esc(&out, encoded.s ? encoded.s : "{}", encoded.s ? encoded.n : 2);
        sb_lit(&out, "\"}}");
        free(encoded.s);
    }
    int n = arr->n;
    jv_free(arr);
    if (out.failed) { free(out.s); return -1; }
    if (index) sb_lit(tc, ",");
    sb_put(tc, out.s, out.n);
    free(out.s);
    *pp = close + cl;
    return tc->failed ? -1 : n;
}


// ---- LFM2's pythonic call lists
//
// LFM2's template writes a turn's calls as one Python list between two
// control tokens, `<|tool_call_start|>[name(key=value, ...), ...]
// <|tool_call_end|>`, each value as format_arg_value spells it: a string
// single-quoted with its backslashes, quotes and line breaks escaped, a list
// or mapping as tojson, anything else as Jinja's `string` filter (True,
// False, None, a number). This reads that back with a strict literal grammar
// and evaluates nothing: strings in either quote style with Python's
// escapes, numbers, True/False/None (and the true/false/null of the tojson'd
// containers), lists and dicts nested. A name, a call, an operator, a tuple,
// a positional argument or any other expression where a value belongs makes
// the block not a call list.
#define LFM_CALL_OPEN  "<|tool_call_start|>"
#define LFM_CALL_CLOSE "<|tool_call_end|>"

// PY_MORE: the text ran out where more could still make it parse.
enum { PY_BAD = -1, PY_MORE = 0, PY_OK = 1 };

typedef struct { const char *p, *end; } pyrd;

static void py_ws(pyrd *r) {
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\t' ||
                             *r->p == '\n' || *r->p == '\r')) r->p++;
}

static bool py_idch(char c, bool first) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' ||
           (!first && c >= '0' && c <= '9') || (unsigned char)c >= 0x80;
}

static void py_utf8(sbuf *o, uint32_t cp) {
    char b[4];
    int n;
    if (cp < 0x80) { b[0] = (char)cp; n = 1; }
    else if (cp < 0x800) { b[0] = (char)(0xC0 | cp >> 6); b[1] = (char)(0x80 | (cp & 0x3F)); n = 2; }
    else if (cp < 0x10000) {
        b[0] = (char)(0xE0 | cp >> 12); b[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        b[2] = (char)(0x80 | (cp & 0x3F)); n = 3;
    } else {
        b[0] = (char)(0xF0 | cp >> 18); b[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        b[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); b[3] = (char)(0x80 | (cp & 0x3F)); n = 4;
    }
    sb_put(o, b, (size_t)n);
}

static int py_hex(pyrd *r, int digits, uint32_t *cp) {
    uint32_t v = 0;
    for (int i = 0; i < digits; i++) {
        if (r->p >= r->end) return PY_MORE;
        char c = *r->p++;
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
              : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return PY_BAD;
        v = v * 16 + (uint32_t)d;
    }
    *cp = v;
    return PY_OK;
}

// A quoted string at r->p, its decoded bytes into `o`. Python's escapes; an
// unknown one keeps its backslash as Python's does; a raw line break inside
// the quotes is refused, as Python refuses it in a single-quoted string.
static int py_string(pyrd *r, sbuf *o) {
    char q = *r->p++;
    while (r->p < r->end) {
        char c = *r->p++;
        if (c == q) return PY_OK;
        if (c == '\n' || c == '\r') return PY_BAD;
        if (c != '\\') { sb_put(o, &c, 1); continue; }
        if (r->p >= r->end) return PY_MORE;
        char e = *r->p++;
        uint32_t cp;
        int rc;
        switch (e) {
        case '\n': break;                              // a line continuation
        case '\\': case '\'': case '"': sb_put(o, &e, 1); break;
        case 'n': sb_lit(o, "\n"); break;
        case 'r': sb_lit(o, "\r"); break;
        case 't': sb_lit(o, "\t"); break;
        case 'b': sb_lit(o, "\b"); break;
        case 'f': sb_lit(o, "\f"); break;
        case 'v': sb_lit(o, "\v"); break;
        case 'a': sb_lit(o, "\a"); break;
        case 'x': case 'u': case 'U':
            rc = py_hex(r, e == 'x' ? 2 : e == 'u' ? 4 : 8, &cp);
            if (rc != PY_OK) return rc;
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp < 0xE000)) return PY_BAD;
            py_utf8(o, cp);
            break;
        case 'N': return PY_BAD;                       // \N{NAME} is not read
        default:
            if (e >= '0' && e <= '7') {
                cp = (uint32_t)(e - '0');
                for (int k = 0; k < 2 && r->p < r->end && *r->p >= '0' && *r->p <= '7'; k++)
                    cp = cp * 8 + (uint32_t)(*r->p++ - '0');
                py_utf8(o, cp);
            } else {
                sb_lit(o, "\\");
                sb_put(o, &e, 1);
            }
        }
    }
    return PY_MORE;
}

// A number at r->p into `o` as JSON: an optional minus, digits with an
// optional fraction and exponent. Python's `.5` and `5.` are written 0.5 and
// 5.0; a leading zero before another digit, an underscore, a suffix or a
// second point is refused.
static int py_number(pyrd *r, sbuf *o) {
    const char *s = r->p;
    if (*r->p == '-') r->p++;
    const char *d0 = r->p;
    while (r->p < r->end && *r->p >= '0' && *r->p <= '9') r->p++;
    const char *d1 = r->p;
    const char *f0 = NULL, *f1 = NULL;
    if (r->p < r->end && *r->p == '.') {
        f0 = ++r->p;
        while (r->p < r->end && *r->p >= '0' && *r->p <= '9') r->p++;
        f1 = r->p;
    }
    if (d1 == d0 && (!f0 || f1 == f0)) return r->p >= r->end ? PY_MORE : PY_BAD;
    if (d1 - d0 > 1 && *d0 == '0') return PY_BAD;
    const char *e0 = NULL;
    if (r->p < r->end && (*r->p == 'e' || *r->p == 'E')) {
        e0 = r->p++;
        if (r->p < r->end && (*r->p == '+' || *r->p == '-')) r->p++;
        const char *x0 = r->p;
        while (r->p < r->end && *r->p >= '0' && *r->p <= '9') r->p++;
        if (r->p == x0) return r->p >= r->end ? PY_MORE : PY_BAD;
    }
    if (r->p >= r->end) return PY_MORE;                // it could still grow
    if (py_idch(*r->p, false) || *r->p == '.') return PY_BAD;
    if (*s == '-') sb_lit(o, "-");
    if (d1 == d0) sb_lit(o, "0"); else sb_put(o, d0, (size_t)(d1 - d0));
    if (f0) {
        sb_lit(o, ".");
        if (f1 == f0) sb_lit(o, "0"); else sb_put(o, f0, (size_t)(f1 - f0));
    }
    if (e0) sb_put(o, e0, (size_t)(r->p - e0));
    return PY_OK;
}

static int py_keyword(pyrd *r, sbuf *o) {
    static const char *const word[] = { "True", "False", "None", "true", "false", "null" };
    static const char *const json[] = { "true", "false", "null", "true", "false", "null" };
    size_t avail = (size_t)(r->end - r->p);
    bool prefix = false;
    for (int i = 0; i < 6; i++) {
        size_t wl = strlen(word[i]);
        if (avail < wl) { if (!memcmp(r->p, word[i], avail)) prefix = true; continue; }
        if (memcmp(r->p, word[i], wl)) continue;
        if (avail == wl) return PY_MORE;                // `Truex` is a name
        if (py_idch(r->p[wl], false)) return PY_BAD;
        r->p += wl;
        sb_lit(o, json[i]);
        return PY_OK;
    }
    return prefix ? PY_MORE : PY_BAD;
}

static int py_value(pyrd *r, sbuf *o, int depth);

// `[v, ...]` or `{"k": v, ...}` (string keys only), a trailing comma allowed
static int py_container(pyrd *r, sbuf *o, int depth) {
    bool dict = *r->p == '{';
    char close = dict ? '}' : ']';
    r->p++;
    sb_lit(o, dict ? "{" : "[");
    for (int n = 0;; n++) {
        py_ws(r);
        if (r->p >= r->end) return PY_MORE;
        if (*r->p == close) { r->p++; sb_put(o, &close, 1); return PY_OK; }
        if (n) {
            if (*r->p != ',') return PY_BAD;
            r->p++;
            py_ws(r);
            if (r->p >= r->end) return PY_MORE;
            if (*r->p == close) { r->p++; sb_put(o, &close, 1); return PY_OK; }
            sb_lit(o, ",");
        }
        if (dict) {
            if (*r->p != '\'' && *r->p != '"') return PY_BAD;
            sbuf k = {0};
            int rc = py_string(r, &k);
            if (rc == PY_OK) { sb_lit(o, "\""); sb_esc(o, k.s ? k.s : "", k.n); sb_lit(o, "\":"); }
            free(k.s);
            if (rc != PY_OK) return rc;
            py_ws(r);
            if (r->p >= r->end) return PY_MORE;
            if (*r->p != ':') return PY_BAD;
            r->p++;
        }
        int rc = py_value(r, o, depth + 1);
        if (rc != PY_OK) return rc;
    }
}

static int py_value(pyrd *r, sbuf *o, int depth) {
    if (depth > 32) return PY_BAD;
    py_ws(r);
    if (r->p >= r->end) return PY_MORE;
    char c = *r->p;
    if (c == '\'' || c == '"') {
        sbuf s = {0};
        int rc = py_string(r, &s);
        if (rc == PY_OK) { sb_lit(o, "\""); sb_esc(o, s.s ? s.s : "", s.n); sb_lit(o, "\""); }
        free(s.s);
        return rc;
    }
    if (c == '[' || c == '{') return py_container(r, o, depth);
    if (c == '-' || c == '.' || (c >= '0' && c <= '9')) return py_number(r, o);
    return py_keyword(r, o);
}

// LFM2.5-8B's template writes a string argument raw between single quotes
// ("'" + arg_value + "'"), so a quote inside one is not escaped and a
// backslash is itself. Whether the quote at `p - 1` ends the value is then a
// question of what follows it, read here: `, KEY =` (the next argument), or
// `)` then `, NAME (` (the next call) or `]` and the closing marker (the end
// of the list); trailing commas as the strict grammar allows them. PY_MORE
// when the text runs out before that is decided.
static int py_raw_end(const char *p, const char *end) {
    pyrd r = { p, end };
    py_ws(&r);
    if (r.p >= end) return PY_MORE;
    if (*r.p == ',') {
        r.p++;
        py_ws(&r);
        if (r.p >= end) return PY_MORE;
        if (*r.p != ')') {
            if (!py_idch(*r.p, true)) return PY_BAD;
            while (r.p < end && py_idch(*r.p, false)) r.p++;
            py_ws(&r);
            if (r.p >= end) return PY_MORE;
            if (*r.p != '=') return PY_BAD;
            if (r.p + 1 >= end) return PY_MORE;
            return r.p[1] == '=' ? PY_BAD : PY_OK;
        }
    }
    if (*r.p != ')') return PY_BAD;
    r.p++;
    py_ws(&r);
    if (r.p >= end) return PY_MORE;
    if (*r.p == ',') {
        r.p++;
        py_ws(&r);
        if (r.p >= end) return PY_MORE;
        if (*r.p != ']') {
            if (!py_idch(*r.p, true)) return PY_BAD;
            while (r.p < end && (py_idch(*r.p, false) || *r.p == '-' || *r.p == '.')) r.p++;
            py_ws(&r);
            if (r.p >= end) return PY_MORE;
            return *r.p == '(' ? PY_OK : PY_BAD;
        }
    }
    if (*r.p != ']') return PY_BAD;
    r.p++;
    py_ws(&r);
    size_t left = (size_t)(end - r.p), cl = strlen(LFM_CALL_CLOSE);
    if (left < cl) return memcmp(r.p, LFM_CALL_CLOSE, left) ? PY_BAD : PY_MORE;
    return memcmp(r.p, LFM_CALL_CLOSE, cl) ? PY_BAD : PY_OK;
}

// A raw single-quoted value at r->p (TP_LFM2_RAW): its bytes as they are, up
// to the first quote a valid continuation follows (py_raw_end), line breaks
// and backslashes included. What the text cannot say, it does not guess: a
// value that itself spells such a continuation (`x', n='y`) reads as where
// that continuation says it ends, as it would to any reader of what the
// template writes.
static int py_raw_string(pyrd *r, sbuf *o) {
    const char *s = ++r->p;
    for (const char *q = s; q < r->end; q++) {
        if (*q != '\'') continue;
        int rc = py_raw_end(q + 1, r->end);
        if (rc == PY_BAD) continue;
        if (rc == PY_MORE) return PY_MORE;
        sb_lit(o, "\"");
        sb_esc(o, s, (size_t)(q - s));
        sb_lit(o, "\"");
        r->p = q + 1;
        return PY_OK;
    }
    return PY_MORE;
}

// The call list at r->p: `[` call (`,` call)* `,`? `]`, a call being NAME
// `(` (KEY `=` value (`,` KEY `=` value)* `,`?)? `)` with no key repeated.
// Each call is appended to `calls` as an OpenAI tool_calls item, ids from
// `index`. *n_calls counts them; more than `max` is not a call list. `raw`
// reads a single-quoted argument value as TP_LFM2_RAW writes it; strings
// inside a list or mapping keep Python's escapes, as their repr and tojson do.
static int py_call_list(pyrd *r, int index, int max, bool raw, sbuf *calls, int *n_calls) {
    py_ws(r);
    if (r->p >= r->end) return PY_MORE;
    if (*r->p != '[') return PY_BAD;
    r->p++;
    for (int n = 0;; n++) {
        py_ws(r);
        if (r->p >= r->end) return PY_MORE;
        if (n) {
            if (*r->p == ']') { r->p++; *n_calls = n; return PY_OK; }
            if (*r->p != ',') return PY_BAD;
            r->p++;
            py_ws(r);
            if (r->p >= r->end) return PY_MORE;
            if (*r->p == ']') { r->p++; *n_calls = n; return PY_OK; }
        }
        if (n >= max || !py_idch(*r->p, true)) return PY_BAD;
        const char *nm = r->p;
        while (r->p < r->end && (py_idch(*r->p, false) || *r->p == '-' || *r->p == '.')) r->p++;
        size_t nl = (size_t)(r->p - nm);
        py_ws(r);
        if (r->p >= r->end) return PY_MORE;
        if (*r->p != '(') return PY_BAD;
        r->p++;
        sbuf args = {0};
        const char *keys[64];
        size_t kls[64];
        int nk = 0, rc = PY_OK;
        sb_lit(&args, "{");
        for (;;) {
            py_ws(r);
            if (r->p >= r->end) { rc = PY_MORE; break; }
            if (*r->p == ')') { r->p++; break; }
            if (nk) {
                if (*r->p != ',') { rc = PY_BAD; break; }
                r->p++;
                py_ws(r);
                if (r->p >= r->end) { rc = PY_MORE; break; }
                if (*r->p == ')') { r->p++; break; }
            }
            if (nk == 64 || !py_idch(*r->p, true)) { rc = PY_BAD; break; }
            const char *k = r->p;
            while (r->p < r->end && py_idch(*r->p, false)) r->p++;
            size_t kl = (size_t)(r->p - k);
            py_ws(r);
            if (r->p >= r->end) { rc = PY_MORE; break; }
            if (*r->p != '=' || (r->p + 1 < r->end && r->p[1] == '=')) { rc = PY_BAD; break; }
            if (r->p + 1 >= r->end) { rc = PY_MORE; break; }
            r->p++;
            for (int j = 0; j < nk; j++)
                if (kls[j] == kl && !memcmp(keys[j], k, kl)) rc = PY_BAD;
            if (rc != PY_OK) break;
            keys[nk] = k; kls[nk] = kl;
            if (nk++) sb_lit(&args, ",");
            sb_lit(&args, "\"");
            sb_esc(&args, k, kl);
            sb_lit(&args, "\":");
            py_ws(r);
            if (raw && r->p < r->end && *r->p == '\'') rc = py_raw_string(r, &args);
            else rc = py_value(r, &args, 1);
            if (rc != PY_OK) break;
        }
        if (rc != PY_OK) { free(args.s); return rc; }
        sb_lit(&args, "}");
        if (index + n) sb_lit(calls, ",");
        sb_fmt(calls, "{\"id\":\"call_%d\",\"type\":\"function\","
                      "\"function\":{\"name\":\"", index + n);
        sb_esc(calls, nm, nl);
        sb_lit(calls, "\",\"arguments\":\"");
        sb_esc(calls, args.s ? args.s : "{}", args.s ? args.n : 2);
        sb_lit(calls, "\"}}");
        free(args.s);
    }
}

static int envelope_map_by_stream(const tool_envelope *e, const char *doc, size_t n,
                                  bool truncated, sbuf *reasoning, sbuf *content,
                                  sbuf *tc);

// One finished turn, mapped into the channels a client receives. Every
// native protocol is read by its stream demultiplexer, run over the whole
// turn: a buffered response then carries exactly the content and calls a
// streamed one would have, because there is no second reader to disagree
// with it (R6.68.34). Harmony is the one protocol whose demultiplexer holds
// the turn and calls its mapper at the end, so it is called directly; the
// generic JSON envelope is a JSON document and is read by the JSON parser.
int tool_envelope_map_turn(const tool_envelope *e, const char *doc, size_t n,
                           bool truncated, sbuf *reasoning, sbuf *content,
                           sbuf *tc) {
    if (!e || !doc || !content || !tc) return -1;
    if (e->proto == TP_HARMONY) return harmony_map(e, doc, n, reasoning, content, tc);
    if (e->proto != TP_GENERIC && e->proto != TP_MUSE_USER)
        return envelope_map_by_stream(e, doc, n, truncated, reasoning, content, tc);
    return tool_envelope_map(e, doc, n, content, tc);
}

int tool_envelope_map_channels(const tool_envelope *e, const char *doc,
                               size_t n, sbuf *reasoning, sbuf *content,
                               sbuf *tc) {
    return tool_envelope_map_turn(e, doc, n, false, reasoning, content, tc);
}

int tool_envelope_map(const tool_envelope *e, const char *doc, size_t n,
                      sbuf *content, sbuf *tc) {
    if (!e || !doc || !content || !tc) return -1;
    if (e->proto == TP_HARMONY) return harmony_map(e, doc, n, NULL, content, tc);
    if (e->proto != TP_GENERIC && e->proto != TP_MUSE_USER)
        return envelope_map_by_stream(e, doc, n, false, NULL, content, tc);
    if (e->proto == TP_MUSE_USER) {
        const char *end = doc + n;
        const char *message = atem_find(doc, end, "<|message|>");
        if (!message) return -1;
        message += strlen("<|message|>");
        n -= (size_t)(message - doc);
        doc = message;
    }
    jv *v = json_parse(doc, n);
    if (!v || v->type != J_OBJ) { jv_free(v); return -1; }

    if (e->parallel) {
        jv *calls = jv_get(v, "calls");
        if (!calls || calls->type != J_ARR) { jv_free(v); return -1; }
        int emitted = 0;
        for (int i = 0; i < calls->n; i++) {
            if (emitted) sb_lit(tc, ",");
            int rc = envelope_entry_map(e, calls->items[i], emitted, content, tc);
            if (rc < 0) { jv_free(v); return -1; }
            // a final branch contributes content and no comma-separated item,
            // so the separator above must key off what was actually emitted
            if (rc == 0 && emitted) tc->n -= 1;
            emitted += rc;
        }
        jv_free(v);
        return emitted;
    }

    int rc = envelope_entry_map(e, v, 0, content, tc);
    jv_free(v);
    return rc;
}

// ------------------------------------- streaming envelope demultiplexer
//
// The buffered mapper above parses a finished document. A stream has no
// finished document to parse, so the same decision is made incrementally:
// hold bytes back until the discriminator is known, then forward everything
// after it to the channel that branch selected. Holding back is what keeps
// envelope syntax out of the client's `content` — by the time a byte is
// forwarded, it is already known to be assistant text or tool arguments.

enum { TS_TOOL, TS_ARGS, TS_FINAL_KEY, TS_FINAL_STR, TS_VALUE, TS_ATEM,
       TS_HARMONY,
       // gemma4's native turn: an optional thought block, then either call
       // blocks or prose. Prose gets its own passthrough state rather than
       // being held to the end of the turn -- unlike TS_ATEM, whose answer
       // branch waits for <|eot|> before the client sees a byte.
       TS_G4_START, TS_G4_THOUGHT, TS_G4_CALLS, TS_G4_TEXT,
       TS_INK_START, TS_INK_HEADER, TS_INK_THINK, TS_INK_BODY_TEXT,
       TS_INK_CALL, TS_INK_TEXT,
       TS_K3_START, TS_K3_THINK, TS_K3_RESP, TS_K3_TOOLS,
       TS_QWEN_START, TS_QWEN_CALLS, TS_QWEN_TEXT,
       // MiniCPM5's native turn: prose, then bare <function name=...> blocks
       // (no <tool_call> framing), each held until its </function> closes
       TS_MCP_START, TS_MCP_CALLS, TS_MCP_TEXT,
       TS_NEMO_START, TS_NEMO_TEXT, TS_NEMO_BLOCK,
       // LFM2's native turn: prose, then one Python call list between its
       // markers, held until the parser decides it
       TS_LFM_TEXT, TS_LFM_BLOCK,
       TS_MUSE_HEADER, TS_MUSE_CONTENT,
       // Muse-Glimmer-1.5's plain turn: a message header, then its text (ts_m15_plain)
       TS_M15_HEAD, TS_M15_BODY,
       // parallel_tool_calls: between two entries of {"calls":[...]}. A
       // value ending inside TS_VALUE/TS_FINAL_STR leaves the entry's own
       // closing '}' unread (they only consume the value itself), so this
       // state looks for it, then for the ',' that starts another entry or
       // the ']' that ends the array.
       TS_ENTRY_SEP,
       TS_DONE };

// The demultiplexers hold a model's output by length, and a model can write
// a NUL byte (a byte-fallback token): strstr stops there, so a tag behind a
// NUL stayed invisible until the buffer moved past it, and the same turn
// parsed differently by how its bytes were chunked (R6.68.19, found by the
// tool_stream fuzz harness). Every search over model output goes through
// atem_find, the bounded search the buffered parsers already used.
static const char *head_find(const tool_stream *s, const char *needle) {
    return s->head ? atem_find(s->head, s->head + s->head_n, needle) : NULL;
}

static void head_put(tool_stream *s, const char *b, size_t n) {
    if (s->head_n + n + 1 > s->head_cap) {
        size_t cap = s->head_cap ? s->head_cap * 2 : 128;
        while (cap < s->head_n + n + 1) cap *= 2;
        // a failed growth faults the turn: ending it as a clean one read an
        // allocation failure as a turn with no call (codex on #897)
        char *tmp = realloc(s->head, cap);
        if (!tmp) { s->fault = true; s->state = TS_DONE; return; }
        s->head = tmp;
        s->head_cap = cap;
    }
    memcpy(s->head + s->head_n, b, n);
    s->head_n += n;
    s->head[s->head_n] = 0;
}

static void head_drop(tool_stream *s, size_t upto) {
    memmove(s->head, s->head + upto, s->head_n - upto);
    s->head_n -= upto;
    if (s->head) s->head[s->head_n] = 0;
}

// What counts as framing around a call in the stream: the four whitespace
// bytes and the prompt builder's two mark bytes, exactly what trim_left and
// trim_right skip. The stream held back only the whitespace, so a mark byte
// before a call was forwarded as content when it arrived on its own and
// trimmed away when it arrived with the opener: one turn, two contents, by
// chunk size (R6.68.19, the tool_stream fuzz harness's second finding). A
// mark is not valid UTF-8 and means nothing in a model's output; the point
// is that both readers treat it the same.
static bool ts_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || is_mark(c);
}

// index just past `"key" :` within head, or -1 while it has not arrived
static long head_after_key(const tool_stream *s, const char *quoted_key) {
    if (!s->head) return -1;
    const char *at = head_find(s, quoted_key);
    if (!at) return -1;
    size_t i = (size_t)(at - s->head) + strlen(quoted_key);
    while (i < s->head_n && ts_ws(s->head[i])) i++;
    if (i >= s->head_n) return -1;
    if (s->head[i] != ':') return -1;
    return (long)(i + 1);
}

// with head[i] at an opening quote, the index just past the closing one
static long head_str_end(const tool_stream *s, size_t i) {
    for (size_t j = i + 1; j < s->head_n; j++) {
        if (s->head[j] == '\\') { j++; continue; }
        if (s->head[j] == '"') return (long)(j + 1);
    }
    return -1;
}

// An entry's value (a tool's args, or the final branch's content) just
// finished. For the plain single-call envelope that is the whole document:
// TS_DONE swallows whatever trails it, exactly as before this function
// existed. For the parallel {"calls":[...]} document it is only ONE array
// element: emit call_end for a tool branch, reset the per-entry parsing
// state, and hand off whatever of the input chunk is left over. That
// leftover may already hold the entry's closing '}' and the next entry
// besides — a real token stream, and especially the truncation closer, can
// deliver all of that in one piece.
static int ts_entry_close(tool_stream *s, const char *rest, int rest_n, int rc) {
    if (rc) { s->state = TS_DONE; return rc; }
    if (!(s->env && s->env->parallel)) { s->state = TS_DONE; return 0; }
    bool was_called = s->called;
    free(s->name);
    s->name = NULL;
    s->called = false;
    s->depth = 0;
    s->started = false;
    s->in_str = false;
    s->esc = false;
    s->n_pend = 0;
    s->state = TS_ENTRY_SEP;
    if (was_called && s->sink.call_end) {
        rc = s->sink.call_end(s->sink.ud);
        if (rc) { s->state = TS_DONE; return rc; }
    }
    return rest_n > 0 ? tool_stream_feed(s, rest, rest_n) : 0;
}

// ts_value's pending run [*run, upto) of its input: forwarded when there is
// one, then closed. Returns the sink's result, or `rc` when nothing was sent.
static int ts_flush_run(const tool_stream *s, int (*emit_fn)(void *, const char *, int),
                        const char *b, int *run, int upto, int rc) {
    if (*run >= 0 && upto > *run && emit_fn) rc = emit_fn(s->sink.ud, b + *run, upto - *run);
    *run = -1;
    return rc;
}

// forward raw JSON text of the selected value, dropping insignificant
// whitespace so the concatenated deltas are the same document the buffered
// path re-serializes
static int ts_value(tool_stream *s, const char *b, int n) {
    int rc = 0, run = -1;
    int (*emit_fn)(void *, const char *, int) =
        s->called ? s->sink.call_args : s->sink.content;
    for (int i = 0; i < n && !rc; i++) {
        char c = b[i];
        if (s->in_str) {
            if (s->esc)            s->esc = false;
            else if (c == '\\')    s->esc = true;
            else if (c == '"') {
                s->in_str = false;
                if (s->depth == 0) { // a bare string value ends here
                    if (run < 0) run = i;
                    rc = ts_flush_run(s, emit_fn, b, &run, i + 1, rc);
                    return ts_entry_close(s, b + i + 1, n - (i + 1), rc);
                }
            }
            if (run < 0) run = i;
            continue;
        }
        if (ts_ws(c)) { rc = ts_flush_run(s, emit_fn, b, &run, i, rc); continue; }
        if (s->depth == 0 && s->started) {
            // a scalar value has begun and this byte closes our parent; it
            // is not consumed here (a bare scalar has no delimiter of its
            // own), so it is still the first byte of what is left over
            if (c == ',' || c == '}' || c == ']') {
                rc = ts_flush_run(s, emit_fn, b, &run, i, rc);
                return ts_entry_close(s, b + i, n - i, rc);
            }
        }
        s->started = true;
        if (c == '"')                    s->in_str = true;
        else if (c == '{' || c == '[')   s->depth++;
        else if (c == '}' || c == ']') {
            if (--s->depth <= 0) {
                if (run < 0) run = i;
                rc = ts_flush_run(s, emit_fn, b, &run, i + 1, rc);
                return ts_entry_close(s, b + i + 1, n - (i + 1), rc);
            }
        }
        if (run < 0) run = i;
    }
    rc = ts_flush_run(s, emit_fn, b, &run, n, rc);
    return rc;
}

// forward the `final` branch's content string, unescaped, so a streamed
// answer is byte-identical to the buffered one
static int ts_final_str(tool_stream *s, const char *b, int n) {
    int rc = 0;
    for (int i = 0; i < n && !rc; i++) {
        char c = b[i];
        if (s->n_pend) {
            if (s->n_pend < (int)sizeof(s->pend)) s->pend[s->n_pend++] = c;
            char out[4];
            int outn = 0;
            int used = json_unescape(s->pend, (size_t)s->n_pend, out, &outn);
            if (used == 0) continue;             // still ambiguous
            if (used < 0) { s->n_pend = 0; continue; }  // drop a bad escape
            if (outn && s->sink.content)
                rc = s->sink.content(s->sink.ud, out, outn);
            // json_unescape may have declined a trailing byte (the lookahead
            // that proved there was no surrogate pair): replay it
            int left = s->n_pend - used;
            memmove(s->pend, s->pend + used, (size_t)left);
            s->n_pend = 0;
            if (left > 0 && !rc) {
                char tail[sizeof(s->pend)];
                memcpy(tail, s->pend, (size_t)left);
                rc = ts_final_str(s, tail, left);
                if (s->state != TS_FINAL_STR) return rc;
            }
            continue;
        }
        if (c == '"') {
            // the string closed; the args object that holds it has not
            s->args_open = true;
            return ts_entry_close(s, b + i + 1, n - (i + 1), rc);
        }
        if (c == '\\') { s->pend[0] = c; s->n_pend = 1; continue; }
        int run = i;
        while (i < n && b[i] != '"' && b[i] != '\\') i++;
        if (s->sink.content) rc = s->sink.content(s->sink.ud, b + run, i - run);
        i--;
    }
    return rc;
}

// advance through the undecided prefix; returns non-zero when a sink asked to
// stop. Runs until it needs more input or the branch has been resolved.
static int ts_resolve(tool_stream *s) {
    for (;;) {
        switch (s->state) {
        case TS_TOOL: {
            long p = head_after_key(s, "\"tool\"");
            if (p < 0) return 0;
            size_t i = (size_t)p;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i >= s->head_n) return 0;
            if (s->head[i] != '"') { s->fault = true; s->state = TS_DONE; return 0; }
            long e = head_str_end(s, i);
            if (e < 0) return 0;
            // the name as the JSON parser reads it, escapes decoded: the
            // buffered mapper compares and reports the decoded name, and a
            // raw copy handed a client `sav\u0065` for a tool named `save`
            jv *jn = json_parse(s->head + i, (size_t)e - i);
            const char *decoded = jn && jn->type == J_STR ? jn->str : NULL;
            s->name = decoded ? strdup(decoded) : NULL;
            jv_free(jn);
            if (!s->name) { s->fault = true; s->state = TS_DONE; return 0; }
            s->called = strcmp(s->name, FINAL_BRANCH) != 0;
            if (s->called) s->any_called = true;
            head_drop(s, (size_t)e);
            s->state = TS_ARGS;
            // announce the call the moment the discriminator resolves: that
            // is the earliest point at which it is known, and telling the
            // client early is the reason to stream at all
            if (s->called && s->sink.call_begin) {
                int rc = s->sink.call_begin(s->sink.ud, s->name);
                if (rc) return rc;
            }
            break;
        }
        case TS_ARGS: {
            long p = head_after_key(s, "\"args\"");
            if (p < 0) return 0;
            size_t i = (size_t)p;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i >= s->head_n) return 0;   // wait for the first value byte
            head_drop(s, i);
            if (s->called) {
                s->state = TS_VALUE;
            } else if (s->env && s->env->final_is_text) {
                s->state = TS_FINAL_KEY;
            } else {
                // the caller asked for a schema-shaped answer: its own
                // document is the reply, forwarded verbatim
                s->state = TS_VALUE;
            }
            break;
        }
        case TS_FINAL_KEY: {
            long p = head_after_key(s, "\"content\"");
            if (p < 0) return 0;
            size_t i = (size_t)p;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i >= s->head_n) return 0;
            if (s->head[i] != '"') { s->fault = true; s->state = TS_DONE; return 0; }
            head_drop(s, i + 1);
            s->state = TS_FINAL_STR;
            break;
        }
        case TS_ENTRY_SEP: {
            // the value just forwarded leaves its entry's own closing '}'
            // unread; find it, then a ',' before another entry or the ']'
            // that ends the calls array. Peek only -- nothing is dropped
            // until the outcome is known, so a split chunk just waits for
            // more bytes and re-scans the same prefix next time.
            if (!s->head) return 0;
            size_t i = 0;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i >= s->head_n) return 0;
            if (s->args_open) {
                // a final branch forwarded only its content string, so its
                // args object closes before the entry does. Without this the
                // entry's own '}' was read as the separator, the scan gave
                // up, and a call after a final branch was never announced.
                if (s->head[i] != '}') { s->fault = true; s->state = TS_DONE; return 0; }
                i++;
                while (i < s->head_n && ts_ws(s->head[i])) i++;
                if (i >= s->head_n) return 0;
            }
            if (s->head[i] != '}') { s->fault = true; s->state = TS_DONE; return 0; }
            i++;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i >= s->head_n) return 0;
            if (s->head[i] == ']') {
                head_drop(s, i + 1);
                s->args_open = false;
                s->state = TS_DONE;
                return 0;
            }
            if (s->head[i] != ',') { s->fault = true; s->state = TS_DONE; return 0; }
            i++;
            head_drop(s, i);
            s->args_open = false;
            s->state = TS_TOOL;
            break;
        }
        default: {
            // a streaming state: drain whatever is still buffered into it
            if (!s->head_n) return 0;
            char *buf = s->head;
            size_t n = s->head_n;
            s->head = NULL;
            s->head_n = s->head_cap = 0;
            int rc = tool_stream_feed(s, buf, (int)n);
            free(buf);
            return rc;
        }
        }
    }
}

void tool_stream_init(tool_stream *s, const tool_envelope *e,
                      const tool_stream_sink *sink) {
    memset(s, 0, sizeof(*s));
    s->env = e;
    if (sink) s->sink = *sink;
    s->state = e && e->proto == TP_HARMONY ? TS_HARMONY
             : e && e->proto == TP_GEMMA4 ? TS_G4_START
             : e && (e->proto == TP_INKLING2 || e->proto == TP_INKLING_PLAIN) ? TS_INK_START
             : e && (e->proto == TP_KIMI_K3 || e->proto == TP_KIMI_K3_PLAIN) ? TS_K3_START
             : e && (e->proto == TP_QWEN || e->proto == TP_QWEN_XML) ? TS_QWEN_START
             : e && proto_bare_xml(e->proto) ? TS_MCP_START
             : e && (e->proto == TP_NEMOTRON || e->proto == TP_MISTRAL ||
                     e->proto == TP_MISTRAL_SYS) ? TS_NEMO_START
             : e && proto_lfm2(e->proto) ? TS_LFM_TEXT
             : e && e->proto == TP_ATEM ? TS_ATEM
             : e && e->proto == TP_MUSE15_PLAIN ? TS_M15_HEAD
             : e && e->proto == TP_MUSE_PLAIN ? TS_MUSE_HEADER : TS_TOOL;
}

// The calls a reader left in `tc` (OpenAI tool_calls items, comma-separated)
// go to the sink one at a time: begin, the arguments whole, end. Every
// native reader's block ends here, so a call is announced the same way
// whichever family wrote it. False when `tc` does not hold such items; *rc
// is the sink's own stop.
static bool ts_emit_calls(tool_stream *s, const sbuf *tc, int *rc) {
    sbuf wrapped = {0};
    sb_lit(&wrapped, "[");
    if (tc->s) sb_put(&wrapped, tc->s, tc->n);
    sb_lit(&wrapped, "]");
    jv *arr = wrapped.failed ? NULL : json_parse(wrapped.s, wrapped.n);
    free(wrapped.s);
    bool ok = arr && arr->type == J_ARR && arr->n > 0;
    *rc = 0;
    for (int i = 0; ok && !*rc && i < arr->n; i++) {
        jv *fn = jv_get(arr->items[i], "function");
        const char *name = jv_str(jv_get(fn, "name"), NULL);
        const char *args = jv_str(jv_get(fn, "arguments"), NULL);
        if (!name || !args) { ok = false; break; }
        s->called = s->any_called = true;
        s->n_calls++;
        if (s->sink.call_begin) *rc = s->sink.call_begin(s->sink.ud, name);
        if (!*rc && s->sink.call_args)
            *rc = s->sink.call_args(s->sink.ud, args, (int)strlen(args));
        if (!*rc && s->sink.call_end) *rc = s->sink.call_end(s->sink.ud);
    }
    jv_free(arr);
    return ok;
}

static int ts_muse_header(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    if (s->state == TS_DONE) return 0;
    const char *message = s->head ? head_find(s, "<|message|>") : NULL;
    if (!message) return 0;
    size_t off = (size_t)(message - s->head) + strlen("<|message|>");
    head_drop(s, off);
    s->state = TS_MUSE_CONTENT;
    int rc = s->head_n && s->sink.content
               ? s->sink.content(s->sink.ud, s->head, (int)s->head_n) : 0;
    s->head_n = 0;
    if (s->head) s->head[0] = 0;
    return rc;
}

// Muse-Glimmer-1.5: text for the content channel from a turn of several messages (commentary, then the answer or
// a call): each message's text after the first is set apart by a blank line, in stream and buffered alike.
static int ts_m15_boundary(tool_stream *s) {
    return s->sink.boundary ? s->sink.boundary(s->sink.ud)
         : s->sink.content ? s->sink.content(s->sink.ud, "\n\n", 2) : 0;
}

static int ts_m15_content(tool_stream *s, const char *text, size_t n) {
    if (!n || !s->sink.content) return 0;
    int rc = s->m15_text ? ts_m15_boundary(s) : 0;
    s->m15_text = true;
    return rc ? rc : s->sink.content(s->sink.ud, text, (int)n);
}

// Muse-Glimmer-1.5's plain turn (TP_MUSE15_PLAIN, chat with no tools), message by message as its template writes
// it: a header -- ` to=R<|message|>` after the generation prompt's `<|start|>assistant`, `<|start|>assistant
// to=R<|message|>` after the previous message's <|eom|> -- then the message's text up to its <|eom|> (another
// message follows) or <|eot|> (the turn's end). Text addressed to=self is reasoning; every other recipient's
// (commentary, user, anything else) is content, each message after the first set apart by a blank line. Headers
// are framing and never content. completion.c spells the four controls for the turn. A prompt that already opened
// the answer (THINK_OFF writes `to=user<|message|>`) leaves no header: text that cannot begin one is the answer's.
#define M15_MSG "<|message|>"
static const char *const M15_OPENERS[] = { "<|start|>assistant to=", "assistant to=", " to=" };

static int ts_m15_forward(tool_stream *s, const char *text, size_t n) {
    if (!n) return 0;
    if (s->m15_self)
        return s->sink.reasoning ? s->sink.reasoning(s->sink.ud, text, (int)n) : 0;
    int rc = 0;
    if (s->m15_new && s->m15_text) rc = ts_m15_boundary(s);
    s->m15_new = false;
    s->m15_text = true;
    return rc ? rc : s->sink.content ? s->sink.content(s->sink.ud, text, (int)n) : 0;
}

// the longest tail of the held bytes that is a strict prefix of <|eom|> or <|eot|>: it may still become one
static size_t ts_m15_held_tail(const tool_stream *s) {
    static const char *const ends[] = { "<|eom|>", "<|eot|>" };
    size_t best = 0;
    for (int k = 0; k < 2; k++)
        for (size_t l = strlen(ends[k]) - 1; l > best; l--)
            if (s->head_n >= l && !memcmp(s->head + s->head_n - l, ends[k], l)) { best = l; break; }
    return best;
}

static int ts_m15_plain(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    for (;;) {
        if (s->state == TS_DONE || !s->head_n) return 0;
        if (s->state == TS_M15_HEAD) {
            size_t ol = 0;
            bool maybe = false;
            for (int k = 0; k < 3 && !ol; k++) {
                size_t l = strlen(M15_OPENERS[k]);
                if (s->head_n >= l && !memcmp(s->head, M15_OPENERS[k], l)) ol = l;
                else if (s->head_n < l && !memcmp(s->head, M15_OPENERS[k], s->head_n)) maybe = true;
            }
            if (!ol && maybe) return 0;
            const char *msg = ol ? head_find(s, M15_MSG) : NULL;
            if (ol && !msg && s->head_n <= ol + 256) return 0;   // the recipient is still arriving
            if (!ol || !msg) {
                // no header here: the prompt left the answer open, or the text is not the protocol; content
                s->m15_self = false;
                s->m15_new = true;
                s->state = TS_M15_BODY;
                continue;
            }
            const char *rcp = s->head + ol;
            s->m15_self = msg - rcp == 4 && !memcmp(rcp, "self", 4);
            s->m15_new = true;
            head_drop(s, (size_t)(msg - s->head) + strlen(M15_MSG));
            s->state = TS_M15_BODY;
            continue;
        }
        const char *eom = head_find(s, "<|eom|>"), *eot = head_find(s, "<|eot|>");
        const char *end = eom && (!eot || eom < eot) ? eom : eot;
        size_t upto = end ? (size_t)(end - s->head) : s->head_n - ts_m15_held_tail(s);
        int rc = ts_m15_forward(s, s->head, upto);
        if (end) {
            head_drop(s, upto + strlen("<|eom|>"));
            s->state = end == eot ? TS_DONE : TS_M15_HEAD;
        } else {
            head_drop(s, upto);
        }
        if (rc || !end) return rc;
    }
}

static int ts_atem(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    if (s->state == TS_DONE) return 0;
    bool commentary = s->env && s->env->commentary;
    for (;;) {
        const char *inv = s->head ? head_find(s, "<atem:invoke name=\"") : NULL;
        const char *user = s->head ? head_find(s, " to=user<|message|>") : NULL;
        const char *eot = user ? atem_find(user, s->head + s->head_n, "<|eot|>") : NULL;
        // Muse-Glimmer-1.5's commentary message, read in the turn's order like the rest: its text is content, and
        // it ends where the next message begins (<|eom|>). The model's own end of turn after it ends it too.
        const char *com = commentary ? head_find(s, " to=commentary<|message|>") : NULL;
        if (com && (!inv || com < inv) && (!user || com < user)) {
            const char *body = com + strlen(" to=commentary<|message|>");
            const char *eom = atem_find(body, s->head + s->head_n, "<|eom|>");
            const char *end = eom ? eom : atem_find(body, s->head + s->head_n, "<|eot|>");
            if (!end) return 0;
            int rc = ts_m15_content(s, body, (size_t)(end - body));
            head_drop(s, (size_t)(end - s->head) + strlen(eom ? "<|eom|>" : "<|eot|>"));
            if (rc) return rc;
            if (!eom) { s->state = TS_DONE; return 0; }
            continue;
        }
        // The turn's order decides, not how its bytes were chunked: an answer
        // to the user that closed before any invoke opens ended the turn
        // there. Looking for the invoke first lost that answer whenever its
        // <|eot|> and a later invoke's opening arrived in one feed: the
        // reader waited for the invoke to close and finished with a fault,
        // where the same bytes one at a time gave the answer (R6.68.117).
        if (user && eot && (!inv || eot < inv)) {
            user += strlen(" to=user<|message|>");
            int rc = commentary ? ts_m15_content(s, user, (size_t)(eot - user))
                   : s->sink.content
                       ? s->sink.content(s->sink.ud, user, (int)(eot - user)) : 0;
            s->state = TS_DONE;
            return rc;
        }
        if (inv) {
            const char *close = atem_invoke_close(inv, s->head + s->head_n);
            if (!close) return 0;
            size_t upto = (size_t)(close - s->head) + strlen("</atem:invoke>");
            sbuf content = {0}, tc = {0};
            int mapped = atem_map(s->env, inv, upto - (size_t)(inv - s->head),
                                  &content, &tc);
            int rc = 0;
            // a closed invoke that is not a call: dropped, and the turn
            // reports it as every protocol's reader does (one valid call
            // beside it used to make the turn a clean one)
            if (mapped != 1 || !ts_emit_calls(s, &tc, &rc)) s->fault = true;
            free(content.s); free(tc.s);
            head_drop(s, upto);
            if (rc) return rc;
            continue;
        }
        return 0;
    }
}

// True when `head` is a strict, incomplete prefix of `lit` -- i.e. it could
// still become it once more bytes arrive. An empty head (still NULL before
// the first byte is held) is a prefix of anything, and is answered without
// memcmp: its pointers are declared nonnull even at length zero.
static bool ts_partial(const tool_stream *s, const char *lit) {
    size_t ln = strlen(lit);
    return s->head_n < ln &&
           (s->head_n == 0 || !memcmp(s->head, lit, s->head_n));
}

static bool ts_starts(const tool_stream *s, const char *lit) {
    size_t ln = strlen(lit);
    return s->head_n >= ln && !memcmp(s->head, lit, ln);
}

#define G4_CALL_OPEN   "<|tool_call>"
#define G4_THOUGHT     "<|channel>thought\n"
#define G4_THOUGHT_END "<channel|>"
#define G4_TURN_END    "<turn|>"

#define QWEN_CALL_OPEN "<tool_call>"
#define QWEN_CALL_END  "</tool_call>"
#define QWEN_TURN_END  "<|im_end|>"

// True when a held `<tool_call>` block opens (or could still open) a
// function: `<tool_call>`, optional whitespace, then a prefix of
// `<function=`. A block that never does is prose that mentioned the tag.
static bool ts_qwen_block_is_call(const tool_stream *s) {
    size_t at = strlen(QWEN_CALL_OPEN);
    while (at < s->head_n && ts_ws(s->head[at])) at++;
    size_t left = s->head_n - at, fl = strlen("<function=");
    size_t k = left < fl ? left : fl;
    return !memcmp(s->head + at, "<function=", k);
}

// How far the function block held at `p` (`<tool_call>`, `<function=NAME>`,
// its parameters) has come: *fe is one past the `</function>` that follows
// the parameters, NULL while a parameter or the function is still open. Each
// parameter is stepped over to its own `</parameter>`, so a value may spell
// `</function>` or `</tool_call>` (R6.68.71). False for a block that is not
// of this shape, which the caller reads by its first closing tag.
static bool coder_block_scan(const char *p, const char *end, const char **fe) {
    static const char FN[] = "<function=", PAR[] = "<parameter=";
    static const char PAR_END[] = "</parameter>", FN_END[] = "</function>";
    *fe = NULL;
    p = trim_left(p + strlen(QWEN_CALL_OPEN), end);
    size_t left = (size_t)(end - p);
    if (left < sizeof(FN) - 1) return !memcmp(p, FN, left);
    if (memcmp(p, FN, sizeof(FN) - 1)) return false;
    const char *q = memchr(p, '>', left);
    if (!q) return true;
    for (q = trim_left(q + 1, end);; ) {
        left = (size_t)(end - q);
        if (left < sizeof(PAR) - 1 && !memcmp(q, PAR, left)) return true;
        if (left >= sizeof(PAR) - 1 && !memcmp(q, PAR, sizeof(PAR) - 1)) {
            const char *pe = atem_find(q, end, PAR_END);
            if (!pe) return true;
            q = trim_left(pe + sizeof(PAR_END) - 1, end);
            continue;
        }
        if (left < sizeof(FN_END) - 1) return !memcmp(q, FN_END, left);
        if (memcmp(q, FN_END, sizeof(FN_END) - 1)) return false;
        *fe = q + sizeof(FN_END) - 1;
        return true;
    }
}

static int ts_qwen(tool_stream *s, const char *bytes, int n) {
    head_put(s,bytes,(size_t)n);
    bool lenient = s->env && s->env->parse_only;
    for (;;) {
        if (s->state==TS_DONE || !s->head_n) return 0;
        if (s->state==TS_QWEN_CALLS) {
            if (lenient) {
                // What follows the opener decides what the opener was. A
                // second opener (Granite 4.2 8B at temperature 1.0 writes
                // `<tool_call>\n<tool_call>\n<function=` in about half its
                // calls) makes the first one stray framing: dropped, and the
                // call behind it is still a call. Prose makes it a mention,
                // content like the sentence around it. Only `<function=`
                // makes it a call, held until its close. A prefix of either
                // marker waits for the bytes that decide.
                size_t at=strlen(QWEN_CALL_OPEN);
                while (at<s->head_n && ts_ws(s->head[at])) at++;
                size_t left=s->head_n-at, ol=strlen(QWEN_CALL_OPEN), fl=strlen("<function=");
                if (!left) return 0;
                size_t ko=left<ol?left:ol, kf=left<fl?left:fl;
                if (!memcmp(s->head+at,QWEN_CALL_OPEN,ko)) {
                    if (left<ol) return 0;
                    head_drop(s,at);
                    continue;
                }
                if (memcmp(s->head+at,"<function=",kf)) {
                    // An opener on a line of its own that no function follows
                    // is stray framing (Granite 4.2 8B opens an answer with
                    // `<tool_call>\n` now and then): dropped with its line
                    // break. One inside a sentence is a mention: content.
                    bool own_line = s->head[ol]=='\n' ||
                                    (s->head[ol]=='\r' && ol+1<s->head_n && s->head[ol+1]=='\n');
                    int rc=0;
                    if (own_line) head_drop(s,at);
                    else {
                        rc=s->sink.content
                            ? s->sink.content(s->sink.ud,s->head,(int)ol) : 0;
                        head_drop(s,ol);
                    }
                    s->state=TS_QWEN_TEXT;
                    if (rc) return rc;
                    continue;
                }
            }
            // Hold the whole native call until its arguments are complete.
            // Never emit a callable event for malformed or partial XML.
            const char *close=head_find(s, QWEN_CALL_END);
            // R2.10, parse-only: a complete function block followed by the
            // next call's opener ends this call too (coder_one_call decides
            // whether it is one), so the call goes out when the opener
            // arrives and stands even if the turn never writes a closer
            const char *next=NULL;
            if (lenient) {
                // a function block ends where its structure does: the tags a
                // value spells are not the block's (R6.68.71)
                const char *fe=NULL, *he=s->head+s->head_n;
                if (s->env->proto==TP_QWEN_XML && coder_block_scan(s->head,he,&fe)) {
                    if (!fe) return 0;
                    close=atem_find(fe,he,QWEN_CALL_END);
                } else {
                    fe=head_find(s, "</function>");
                    if (fe) fe+=strlen("</function>");
                }
                if (fe) {
                    const char *q=fe;
                    while (q<he && ts_ws(*q)) q++;
                    size_t ol=strlen(QWEN_CALL_OPEN);
                    if ((size_t)(he-q)>=ol && !memcmp(q,QWEN_CALL_OPEN,ol) && (!close || q<close))
                        next=q;
                }
            }
            if (!close && !next) return 0;
            const char *at=s->head;
            sbuf tc={0};
            bool past_bound = lenient && s->n_calls >= s->env->max_calls;
            bool closed_by_next = false;
            if (past_bound || !qwen_call_for(s->env,&at,s->head+s->head_n,0,&tc,&closed_by_next)) {
                free(tc.s);
                // Only a closer settles a block that does not parse: an
                // opener-shaped run inside a value still arriving is no end
                if (!close) return 0;
                // Constrained: the grammar produced this block, so a block that
                // does not map is a harness fault and the turn holds until
                // finish reports it. Parse-only: the model wrote an invalid
                // call. It is neither content (framing never is) nor a call
                // (nothing is invented for it): the block is dropped, the
                // fault recorded for the finish reason, and the turn goes on
                // so a valid call after it still arrives.
                if (!lenient) return 0;
                s->fault=true;
                if (tool_trace_on())
                    fprintf(stderr, "tool-trace: parse-only block %s, dropped "
                                    "(%zu bytes):\n%.*s\n",
                            past_bound ? "past max_calls" : "not a valid call",
                            (size_t)(close-s->head)+strlen(QWEN_CALL_END),
                            (int)((size_t)(close-s->head)+strlen(QWEN_CALL_END)),
                            s->head);
                head_drop(s,(size_t)(close-s->head)+strlen(QWEN_CALL_END));
                s->state=TS_QWEN_TEXT;s->skip_ws=true;
                continue;
            }
            int rc=0;
            if (!ts_emit_calls(s,&tc,&rc)) rc=-1;
            else if (closed_by_next) s->implicit_close = true;
            free(tc.s);
            // closed by the next call's opener (R2.10): `at` is that opener,
            // which the text state below hands back to the call state
            head_drop(s,(size_t)(at-s->head));
            // the newline the template writes after a call is framing; what
            // the model says after it is content (below), as before a call
            s->state=TS_QWEN_TEXT;s->skip_ws=true;
            if (rc) return rc;
            continue;
        }
        if (s->skip_ws) {
            size_t i=0;
            while (i<s->head_n && ts_ws(s->head[i])) i++;
            if (i) head_drop(s,i);
            if (!s->head_n) return 0;
            s->skip_ws=false;
        }
        const char *open=head_find(s, QWEN_CALL_OPEN);
        const char *stop=head_find(s, QWEN_TURN_END);
        if (stop && (!open || stop<open)) {
            int rc=stop>s->head && s->sink.content
                ? s->sink.content(s->sink.ud,s->head,(int)(stop-s->head)) : 0;
            s->state=TS_DONE;s->head_n=0;return rc;
        }
        if (open) {
            size_t prefix=(size_t)(open-s->head);
            // Leading whitespace alone is framing, as on the buffered path.
            bool white=true;
            for (size_t i=0;i<prefix;i++) if (!ts_ws(s->head[i])) white=false;
            int rc=prefix && s->sink.content &&
                   !(s->state==TS_QWEN_START && white)
                ? s->sink.content(s->sink.ud,s->head,(int)prefix) : 0;
            head_drop(s,prefix);s->state=TS_QWEN_CALLS;
            if (rc) return rc;
            continue;
        }
        size_t keep=0;
        const char *markers[]={QWEN_CALL_OPEN,QWEN_TURN_END};
        for (int m=0;m<2;m++) {
            size_t k=strlen(markers[m])-1;
            if (k>s->head_n) k=s->head_n;
            while (k && memcmp(s->head+s->head_n-k,markers[m],k)) k--;
            if (k>keep) keep=k;
        }
        size_t emit=s->head_n-keep;
        if (s->state==TS_QWEN_START) {
            bool white=true;
            for (size_t i=0;i<emit;i++) if (!ts_ws(s->head[i])) white=false;
            if (white) return 0;
        }
        int rc=emit && s->sink.content
            ? s->sink.content(s->sink.ud,s->head,(int)emit) : 0;
        head_drop(s,emit);s->state=TS_QWEN_TEXT;return rc;
    }
}

// MiniCPM5, streamed: prose goes out as it comes, a <function name="...>
// block is held until mcp_block_end sees its close and goes out whole as one
// call, the turn end stops the stream. The family is never constrained, so
// every block is parse-only: one that does not map is dropped with the fault
// recorded, and the turn goes on so a valid call after it still arrives. A
// prose mention of the opener is held like a call until the turn ends, then
// dropped as a fault (tool_stream_finish_ex): the opener is the family's own
// call syntax, not a tag prose has a reason to spell.
static int ts_mcp(tool_stream *s, const char *bytes, int n) {
    const xml_proto *xp = xml_proto_of(s->env);
    head_put(s,bytes,(size_t)n);
    for (;;) {
        if (s->state==TS_DONE || !s->head_n) return 0;
        if (s->state==TS_MCP_CALLS) {
            size_t close=xp->block_end(s->head,s->head_n);
            if (!close) return 0;
            const char *at=s->head;
            sbuf tc={0};
            bool past_bound = s->env && s->n_calls >= s->env->max_calls;
            if (past_bound || !xp->one_call(s->env,&at,s->head+s->head_n,0,&tc)) {
                free(tc.s);
                s->fault=true;
                if (tool_trace_on())
                    fprintf(stderr, "tool-trace: %s block %s, dropped (%zu bytes):\n%.*s\n",
                            xp->name, past_bound ? "past max_calls" : "not a valid call",
                            close, (int)close, s->head);
                head_drop(s,close);
                s->state=TS_MCP_TEXT;s->skip_ws=true;
                continue;
            }
            int rc=0;
            if (!ts_emit_calls(s,&tc,&rc)) rc=-1;
            free(tc.s);
            head_drop(s,(size_t)(at-s->head));
            s->state=TS_MCP_TEXT;s->skip_ws=true;
            if (rc) return rc;
            continue;
        }
        if (s->skip_ws) {
            size_t i=0;
            while (i<s->head_n && ts_ws(s->head[i])) i++;
            if (i) head_drop(s,i);
            if (!s->head_n) return 0;
            s->skip_ws=false;
        }
        const char *open=head_find(s, xp->open);
        const char *stop=head_find(s, xp->turn_end);
        // K2-Horizon's frame around its calls: the prose in front of it is
        // content less the newline the template writes there, the frame
        // token itself is dropped
        const char *fo=xp->frame_open ? head_find(s, xp->frame_open) : NULL;
        const char *fc=xp->frame_close ? head_find(s, xp->frame_close) : NULL;
        const char *frame=fo && (!fc || fo<fc) ? fo : fc;
        if (frame && (!open || frame<open) && (!stop || frame<stop)) {
            size_t prefix=(size_t)(frame-s->head), emitn=prefix;
            if (xp->strip_frame_nl && emitn && s->head[emitn-1]=='\n') emitn--;
            bool white=true;
            for (size_t i=0;i<emitn;i++) if (!ts_ws(s->head[i])) white=false;
            int rc=0;
            if (emitn && !(s->state==TS_MCP_START && white)) {
                if (s->sink.content) rc=s->sink.content(s->sink.ud,s->head,(int)emitn);
                s->state=TS_MCP_TEXT;
            }
            head_drop(s,prefix+strlen(frame==fo ? xp->frame_open : xp->frame_close));
            s->skip_ws=true;
            if (rc) return rc;
            continue;
        }
        if (stop && (!open || stop<open)) {
            int rc=stop>s->head && s->sink.content
                ? s->sink.content(s->sink.ud,s->head,(int)(stop-s->head)) : 0;
            s->state=TS_DONE;s->head_n=0;return rc;
        }
        if (open) {
            size_t prefix=(size_t)(open-s->head);
            bool white=true;
            for (size_t i=0;i<prefix;i++) if (!ts_ws(s->head[i])) white=false;
            int rc=prefix && s->sink.content &&
                   !(s->state==TS_MCP_START && white)
                ? s->sink.content(s->sink.ud,s->head,(int)prefix) : 0;
            head_drop(s,prefix);s->state=TS_MCP_CALLS;
            if (rc) return rc;
            continue;
        }
        size_t keep=0;
        // a newline that may stand before a frame token is held with it:
        // the branch above drops that newline for the opening and the closing
        // token alike, so both are held, or a turn fed a byte at a time kept
        // the newline before a closing token that a turn fed whole dropped
        // (the daily fuzz run of 2026-11-12, R6.68.103)
        char nl_frame[64]="", nl_close[64]="";
        if (xp->frame_open && xp->strip_frame_nl) snprintf(nl_frame,sizeof nl_frame,"\n%s",xp->frame_open);
        if (xp->frame_close && xp->strip_frame_nl) snprintf(nl_close,sizeof nl_close,"\n%s",xp->frame_close);
        const char *markers[]={xp->open,xp->turn_end,
                               xp->frame_open ? xp->frame_open : xp->open,
                               xp->frame_close ? xp->frame_close : xp->open,
                               nl_frame[0] ? nl_frame : xp->open,
                               nl_close[0] ? nl_close : xp->open};
        for (int m=0;m<6;m++) {
            size_t k=strlen(markers[m])-1;
            if (k>s->head_n) k=s->head_n;
            while (k && memcmp(s->head+s->head_n-k,markers[m],k)) k--;
            if (k>keep) keep=k;
        }
        size_t emit=s->head_n-keep;
        if (s->state==TS_MCP_START) {
            bool white=true;
            for (size_t i=0;i<emit;i++) if (!ts_ws(s->head[i])) white=false;
            if (white) return 0;
        }
        int rc=emit && s->sink.content
            ? s->sink.content(s->sink.ud,s->head,(int)emit) : 0;
        head_drop(s,emit);s->state=TS_MCP_TEXT;return rc;
    }
}

// Nemotron Nano, streamed: text goes out as it comes (leading whitespace and
// the blank line before a block are framing), a `<TOOLCALL>` block is held
// until it closes and its calls go out whole, each on its own index, and the
// turn end stops the stream. A block that does not parse is a fault on a
// constrained turn (the grammar wrote it) and, parse-only, is dropped with
// the fault recorded so a later block still arrives.
// LFM2's native turn (TP_LFM2, parse-only). Text streams as it comes, a tail
// that could still become the opener held back. From the opener on, the
// block is held until the parser decides it: a call list followed by the
// closing marker is the turn's calls; a list refused anywhere -- a name, an
// operator or any other expression where a value belongs, more calls than
// the turn may carry, a close that is not the marker -- was never a call,
// and the opener goes out as text with the scan resuming after it.
static int ts_lfm2(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    const size_t ol = strlen(LFM_CALL_OPEN), cl = strlen(LFM_CALL_CLOSE);
    for (;;) {
        if (s->state == TS_DONE || !s->head_n) return 0;
        if (s->state == TS_LFM_BLOCK) {
            pyrd r = { s->head + ol, s->head + s->head_n };
            sbuf tc = {0};
            int got = 0;
            int max = s->env ? s->env->max_calls - s->n_calls : 1;
            int prc = py_call_list(&r, 0, max > 0 ? max : 0,
                                   s->env && s->env->proto == TP_LFM2_RAW, &tc, &got);
            if (prc == PY_OK) {
                py_ws(&r);
                size_t left = (size_t)(s->head + s->head_n - r.p);
                if (left < cl && !memcmp(r.p, LFM_CALL_CLOSE, left)) {
                    free(tc.s);
                    return 0;                          // wait for the close
                }
                if (left >= cl && !memcmp(r.p, LFM_CALL_CLOSE, cl)) {
                    int rc = 0;
                    if (!ts_emit_calls(s, &tc, &rc)) rc = -1;
                    free(tc.s);
                    head_drop(s, (size_t)(r.p + cl - s->head));
                    s->state = TS_LFM_TEXT;
                    if (rc) return rc;
                    continue;
                }
                prc = PY_BAD;                          // a list, but not closed
            }
            free(tc.s);
            if (prc == PY_MORE) return 0;
            if (tool_trace_on())
                fprintf(stderr, "tool-trace: lfm2 block is not a call list; kept as text\n");
            int rc = s->sink.content ? s->sink.content(s->sink.ud, s->head, (int)ol) : 0;
            head_drop(s, ol);
            s->state = TS_LFM_TEXT;
            if (rc) return rc;
            continue;
        }
        const char *open = head_find(s, LFM_CALL_OPEN);
        if (open) {
            size_t pre = (size_t)(open - s->head);
            int rc = pre && s->sink.content ? s->sink.content(s->sink.ud, s->head, (int)pre) : 0;
            head_drop(s, pre);
            s->state = TS_LFM_BLOCK;
            if (rc) return rc;
            continue;
        }
        size_t keep = ol - 1;
        if (keep > s->head_n) keep = s->head_n;
        while (keep && memcmp(s->head + s->head_n - keep, LFM_CALL_OPEN, keep)) keep--;
        size_t emit = s->head_n - keep;
        int rc = emit && s->sink.content ? s->sink.content(s->sink.ud, s->head, (int)emit) : 0;
        head_drop(s, emit);
        return rc;
    }
}

// Whether a held LFM2 block has begun a call: the opener, `[` and a name
// followed by `(`. One that has not was prose that spelled the marker.
static bool ts_lfm2_block_began_call(const tool_stream *s) {
    pyrd r = { s->head + strlen(LFM_CALL_OPEN), s->head + s->head_n };
    py_ws(&r);
    if (r.p >= r.end || *r.p != '[') return false;
    r.p++;
    py_ws(&r);
    if (r.p >= r.end || !py_idch(*r.p, true)) return false;
    while (r.p < r.end && (py_idch(*r.p, false) || *r.p == '-' || *r.p == '.')) r.p++;
    py_ws(&r);
    return r.p < r.end && *r.p == '(';
}

static int ts_nemotron(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    const list_proto *lp = list_proto_of(s->env);
    bool lenient = s->env && s->env->parse_only;
    for (;;) {
        if (s->state == TS_DONE || !s->head_n) return 0;
        if (s->state == TS_NEMO_BLOCK) {
            const char *at = s->head;
            sbuf tc = {0};
            int max = s->env ? s->env->max_calls - s->n_calls : 1;
            int got = nemotron_block_calls(lp, &at, s->head + s->head_n, 0,
                                           max > 0 ? max : 0, &tc);
            if (got < 0) {
                free(tc.s);
                // a constrained turn's block is held until it parses; the
                // finish reports one that never does
                if (!lenient || !lp->close) return 0;
                // not closed yet, or closed but not a list of calls
                const char *close = head_find(s, NEMO_CALL_END);
                bool parses = false;
                while (close) {
                    const char *body = trim_left(s->head + strlen(NEMO_CALL_OPEN), close);
                    jv *a = json_parse(body, (size_t)(trim_right(body, close) - body));
                    parses = a != NULL;
                    jv_free(a);
                    if (parses) break;
                    close = atem_find(close + strlen(NEMO_CALL_END), s->head + s->head_n, NEMO_CALL_END);
                }
                if (!close) return 0;                 // wait for the close
                s->fault = true;
                head_drop(s, (size_t)(close - s->head) + strlen(NEMO_CALL_END));
                s->state = TS_NEMO_TEXT; s->skip_ws = true;
                continue;
            }
            int rc = 0;
            if (!ts_emit_calls(s, &tc, &rc)) rc = -1;
            free(tc.s);
            head_drop(s, (size_t)(at - s->head));
            s->state = TS_NEMO_TEXT; s->skip_ws = true;
            if (rc) return rc;
            continue;
        }
        if (s->skip_ws) {
            size_t i = 0;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            if (i) head_drop(s, i);
            if (!s->head_n) return 0;
            s->skip_ws = false;
        }
        const char *open = head_find(s, lp->open);
        const char *stop = head_find(s, lp->turn_end);
        if (stop && (!open || stop < open)) {
            int rc = stop > s->head && s->sink.content
                ? s->sink.content(s->sink.ud, s->head, (int)(stop - s->head)) : 0;
            s->state = TS_DONE; s->head_n = 0; return rc;
        }
        if (open) {
            size_t prefix = (size_t)(open - s->head);
            size_t keep = (size_t)(trim_right(s->head, open) - s->head);
            bool white = trim_left(s->head, open) == open;
            int rc = keep && !(s->state == TS_NEMO_START && white) && s->sink.content
                ? s->sink.content(s->sink.ud, s->head, (int)keep) : 0;
            head_drop(s, prefix); s->state = TS_NEMO_BLOCK;
            if (rc) return rc;
            continue;
        }
        size_t keep = 0;
        const char *markers[] = { lp->open, lp->turn_end };
        for (int m = 0; m < 2; m++) {
            size_t k = strlen(markers[m]) - 1;
            if (k > s->head_n) k = s->head_n;
            while (k && memcmp(s->head + s->head_n - k, markers[m], k)) k--;
            if (k > keep) keep = k;
        }
        // trailing whitespace is held too: it may be the framing before a block
        size_t emit = s->head_n - keep;
        while (emit && ts_ws(s->head[emit - 1])) emit--;
        if (s->state == TS_NEMO_START) {
            bool white = true;
            for (size_t i = 0; i < emit; i++) if (!ts_ws(s->head[i])) white = false;
            if (white) return 0;
        }
        int rc = emit && s->sink.content
            ? s->sink.content(s->sink.ud, s->head, (int)emit) : 0;
        head_drop(s, emit); s->state = TS_NEMO_TEXT; return rc;
    }
}

static int ts_gemma4(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    for (;;) {
        switch (s->state) {
        case TS_DONE: return 0;
        case TS_G4_START:
            if (!s->head_n) return 0;
            if (ts_starts(s, G4_THOUGHT)) {
                head_drop(s, strlen(G4_THOUGHT));
                s->state = TS_G4_THOUGHT;
                break;
            }
            if (ts_starts(s, G4_CALL_OPEN)) { s->state = TS_G4_CALLS; break; }
            // Still ambiguous only while the buffer is a prefix of a marker.
            // Anything else -- including a '<' that starts neither -- is prose,
            // and the grammar could not have produced it any other way.
            if (ts_partial(s, G4_THOUGHT) || ts_partial(s, G4_CALL_OPEN))
                return 0;
            s->state = TS_G4_TEXT;
            break;
        case TS_G4_THOUGHT: {
            const char *at = s->head ? head_find(s, G4_THOUGHT_END) : NULL;
            if (!at) return 0;                  // hold: reasoning is not a
                                                // stream the client can act on
            size_t upto = (size_t)(at - s->head);
            int rc = upto && s->sink.reasoning
                       ? s->sink.reasoning(s->sink.ud, s->head, (int)upto) : 0;
            head_drop(s, upto + strlen(G4_THOUGHT_END));
            s->state = TS_G4_START;
            if (rc) return rc;
            break;
        }
        case TS_G4_CALLS: {
            if (!ts_starts(s, G4_CALL_OPEN)) {
                if (ts_partial(s, G4_CALL_OPEN)) return 0;
                s->state = TS_G4_TEXT;
                break;
            }
            const char *close = g4_block_close(s->head, s->head + s->head_n);
            if (!close) return 0;
            size_t upto = (size_t)(close - s->head) + strlen("<tool_call|>");
            sbuf tc = {0};
            const char *at = s->head;
            int rc = 0;
            if (g4_one_call(&at, s->head + upto, 0, &tc) && !tc.failed) {
                // mapped, but not to a call the client can read
                if (!ts_emit_calls(s, &tc, &rc)) s->fault = true;
            } else {
                // a closed block that is not a call: dropped, and the turn
                // reports it, as every other protocol's reader does (it was
                // dropped in silence, a clean turn with a call missing)
                s->fault = true;
            }
            free(tc.s);
            head_drop(s, upto);
            if (rc) return rc;
            break;
        }
        case TS_G4_TEXT: {
            const char *at = s->head ? head_find(s, G4_TURN_END) : NULL;
            // a call after prose: the family's format is call-first, but a
            // turn asked for a word before acting writes the prose and then
            // the opener, and that opener is a call, not content
            const char *call = s->head ? head_find(s, G4_CALL_OPEN) : NULL;
            if (call && (!at || call < at)) {
                size_t prefix = (size_t)(call - s->head);
                int rc = prefix && s->sink.content
                           ? s->sink.content(s->sink.ud, s->head, (int)prefix) : 0;
                head_drop(s, prefix);
                s->state = TS_G4_CALLS;
                if (rc) return rc;
                break;
            }
            size_t emit_n = s->head_n;
            bool done = false;
            if (at) {
                emit_n = (size_t)(at - s->head);
                done = true;
            } else {
                // hold back the longest tail that could still become the turn
                // close or a call opener: emitting it would put framing in
                // the client's content
                size_t keep = 0;
                const char *markers[] = { G4_TURN_END, G4_CALL_OPEN };
                for (int m = 0; m < 2; m++) {
                    size_t k = strlen(markers[m]) - 1;
                    if (k > emit_n) k = emit_n;
                    for (; k > 0; k--)
                        if (!memcmp(s->head + emit_n - k, markers[m], k)) break;
                    if (k > keep) keep = k;
                }
                emit_n -= keep;
            }
            int rc = emit_n && s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)emit_n) : 0;
            head_drop(s, done ? emit_n + strlen(G4_TURN_END) : emit_n);
            if (done) s->state = TS_DONE;
            if (rc) return rc;
            if (!done) return 0;
            break;
        }
        default: return 0;
        }
    }
}

// ---- Thinking Machines Inkling 2 native channel & tool-call stream
//
// Inkling 2 generates zero or more blocks delimited by <|message_model|>
// [RECIPIENT] <|content_*|> BODY <|end_message|>, ending with
// <|content_model_end_sampling|> (EOS). Reasoning lives in
// <|content_thinking|>, visible text in <|content_text|> (or
// <|content_tool_error|> / <|content_invoke_tool_text|>), and tool calls in
// <|content_invoke_tool_json|> holding {"name": NAME, "args": {...}}.
#define INK_MSG_MODEL "<|message_model|>"
#define INK_END_MSG   "<|end_message|>"
#define INK_END_TURN  "<|content_model_end_sampling|>"
#define INK_THINK     "<|content_thinking|>"
#define INK_TEXT      "<|content_text|>"
#define INK_ERR       "<|content_tool_error|>"
#define INK_TOOL_TEXT "<|content_invoke_tool_text|>"
#define INK_TOOL_JSON "<|content_invoke_tool_json|>"

#define INK_MSG_USER  "<|message_user|>"
#define INK_MSG_SYS   "<|message_system|>"
#define INK_MSG_TOOL  "<|message_tool|>"

int template_inkling_spell_ids(tokenizer *tok, int *out, int cap, bool include_tool_json) {
    if (!tok || !out || cap <= 0) return 0;
    static const char *const tags[] = {
        INK_MSG_MODEL,
        INK_THINK,
        INK_TEXT,
        INK_END_MSG,
        INK_TOOL_TEXT,
        INK_ERR,
        INK_TOOL_JSON,
    };
    int count = (int)(sizeof tags / sizeof *tags);
    if (!include_tool_json) count--;
    int n = 0;
    for (int i = 0; i < count && n < cap; i++) {
        int id = tok_find(tok, tags[i]);
        if (id >= 0 && tok_is_control(tok, id)) out[n++] = id;
    }
    return n;
}

int template_inkling_turn_header_stops(tokenizer *tok, int *out, int cap) {
    if (!tok || !out || cap <= 0) return 0;
    static const char *const hdrs[] = { INK_MSG_USER, INK_MSG_SYS, INK_MSG_TOOL };
    int n = 0;
    for (size_t i = 0; i < sizeof hdrs / sizeof *hdrs && n < cap; i++) {
        int id = tok_find(tok, hdrs[i]);
        if (id >= 0 && tok_is_control(tok, id)) out[n++] = id;
    }
    return n;
}

bool template_is_inkling_turn_header(const char *sp) {
    return sp && (!strcmp(sp, INK_MSG_USER) || !strcmp(sp, INK_MSG_SYS) ||
                  !strcmp(sp, INK_MSG_TOOL));
}

enum { INK_BAD = -1, INK_MORE = 0, INK_OK = 1 };

static bool ink_valid_header_name(const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        char c = p[i];
        if (c == '<' || c == '\n' || c == '\r' || c == '\t') return false;
    }
    return true;
}

// Parse one JSON tool call body starting right after <|content_invoke_tool_json|>
// up to its closing <|end_message|>. Advances *pp past <|end_message|> and
// appends one OpenAI tool_calls[] entry to tc (without leading comma).
static int inkling_parse_call(const tool_envelope *env, const char *hdr_name,
                              size_t hdr_n, const char **pp, const char *end,
                              int index, sbuf *tc) {
    const char *body = trim_left(*pp, end);
    const char *close = atem_find(body, end, INK_END_MSG);
    jv *obj = NULL;
    while (close) {
        const char *bend = trim_right(body, close);
        obj = json_parse(body, (size_t)(bend - body));
        if (obj) break;
        close = atem_find(close + strlen(INK_END_MSG), end, INK_END_MSG);
    }
    if (!close) {
        // Turn terminator reached without a parseable closed call: cannot grow.
        return atem_find(*pp, end, INK_END_TURN) ? INK_BAD : INK_MORE;
    }
    if (obj->type != J_OBJ || obj->n != 2) { jv_free(obj); return INK_BAD; }
    const char *name = jv_str(jv_get(obj, "name"), NULL);
    jv *args = jv_get(obj, "args");
    if (!name || !name[0] || !args || args->type != J_OBJ) {
        jv_free(obj);
        return INK_BAD;
    }
    if (hdr_n && (strlen(name) != hdr_n || memcmp(name, hdr_name, hdr_n))) {
        jv_free(obj);
        return INK_BAD;
    }
    jv *fn = NULL;
    if (env && env->tools) {
        fn = tool_fn_named(env, name, strlen(name));
        if (!fn) { jv_free(obj); return INK_BAD; }
        if (env->kind == TCH_NAMED &&
            (!env->named || strcmp(env->named, name))) {
            jv_free(obj);
            return INK_BAD;
        }
    }
    sbuf encoded = {0};
    jv_dump(args, &encoded);
    if (encoded.failed || !encoded.s) {
        jv_free(obj);
        free(encoded.s);
        return INK_BAD;
    }
    if (fn) {
        jv *params = jv_get(fn, "parameters");
        if (params) {
            char err[192];
            snode *schema = schema_compile(params, err, sizeof err);
            sval st;
            if (schema) sval_init(&st, schema);
            bool valid = schema && sval_feed(&st, encoded.s, (int)encoded.n) && st.done;
            schema_free(schema);
            if (!valid) {
                jv_free(obj);
                free(encoded.s);
                return INK_BAD;
            }
        }
    }
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", index);
    sb_esc(tc, name, strlen(name));
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, encoded.s, encoded.n);
    sb_lit(tc, "\"}}");
    jv_free(obj);
    free(encoded.s);
    if (tc->failed) return INK_BAD;
    *pp = close + strlen(INK_END_MSG);
    return INK_OK;
}

static size_t ts_tail_keep(const tool_stream *s, const char *const *markers, int n_markers) {
    size_t keep = 0;
    for (int m = 0; m < n_markers; m++) {
        size_t k = strlen(markers[m]) - 1;
        if (k > s->head_n) k = s->head_n;
        while (k && memcmp(s->head + s->head_n - k, markers[m], k)) k--;
        if (k > keep) keep = k;
    }
    return keep;
}

static bool ts_ink_drop_undeclared(tool_stream *s) {
    s->fault = true;
    const char *close = head_find(s, INK_END_MSG);
    if (close) {
        head_drop(s, (size_t)(close - s->head) + strlen(INK_END_MSG));
        s->state = TS_INK_START;
        return true;
    }
    s->head_n = 0;
    s->state = TS_DONE;
    return false;
}

static int ts_inkling(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    bool no_tools = s->env && s->env->proto == TP_INKLING_PLAIN;
    bool lenient = s->env && s->env->parse_only;
    static const char *const START_MARKERS[] = {
        INK_MSG_MODEL, INK_END_MSG, INK_END_TURN, INK_THINK, INK_TEXT,
        INK_ERR, INK_TOOL_TEXT, INK_TOOL_JSON
    };
    static const char *const END_MARKERS[] = { INK_END_MSG, INK_END_TURN };
    for (;;) {
        switch (s->state) {
        case TS_DONE:
            return 0;
        case TS_INK_START: {
            if (!s->head_n) return 0;
            if (ts_starts(s, INK_END_TURN)) {
                s->state = TS_DONE;
                s->head_n = 0;
                return 0;
            }
            if (ts_starts(s, INK_END_MSG)) {
                head_drop(s, strlen(INK_END_MSG));
                break;
            }
            if (ts_starts(s, INK_MSG_MODEL)) {
                head_drop(s, strlen(INK_MSG_MODEL));
                free(s->name);
                s->name = NULL;
                s->state = TS_INK_HEADER;
                break;
            }
            if (ts_starts(s, INK_THINK)) {
                head_drop(s, strlen(INK_THINK));
                s->state = TS_INK_THINK;
                break;
            }
            const char *txt_tag = ts_starts(s, INK_TEXT) ? INK_TEXT
                                : ts_starts(s, INK_ERR) ? INK_ERR
                                : ts_starts(s, INK_TOOL_TEXT) ? INK_TOOL_TEXT : NULL;
            if (txt_tag) {
                head_drop(s, strlen(txt_tag));
                s->state = TS_INK_BODY_TEXT;
                break;
            }
            if (ts_starts(s, INK_TOOL_JSON)) {
                head_drop(s, strlen(INK_TOOL_JSON));
                free(s->name);
                s->name = NULL;
                if (no_tools) {
                    if (ts_ink_drop_undeclared(s)) break;
                    return 0;
                }
                s->state = TS_INK_CALL;
                break;
            }
            bool partial = false;
            for (int m = 0; m < (int)(sizeof START_MARKERS / sizeof *START_MARKERS); m++)
                if (ts_partial(s, START_MARKERS[m])) { partial = true; break; }
            if (partial) return 0;
            s->state = TS_INK_TEXT;
            break;
        }
        case TS_INK_HEADER: {
            const char *tags[] = { INK_THINK, INK_TEXT, INK_ERR, INK_TOOL_TEXT,
                                   INK_TOOL_JSON, INK_END_MSG, INK_END_TURN };
            const char *hit = NULL;
            int hit_idx = -1;
            for (int i = 0; i < (int)(sizeof tags / sizeof *tags); i++) {
                const char *at = head_find(s, tags[i]);
                if (at && (!hit || at < hit)) { hit = at; hit_idx = i; }
            }
            if (!hit) return 0;
            size_t hlen = (size_t)(hit - s->head);
            size_t tlen = strlen(tags[hit_idx]);
            if (hit_idx == 0) { // <|content_thinking|>
                head_drop(s, hlen + tlen);
                s->state = TS_INK_THINK;
                break;
            }
            if (hit_idx >= 1 && hit_idx <= 3) { // text channels
                head_drop(s, hlen + tlen);
                s->state = TS_INK_BODY_TEXT;
                break;
            }
            if (hit_idx == 4) { // <|content_invoke_tool_json|>
                free(s->name);
                s->name = NULL;
                if (no_tools) {
                    head_drop(s, hlen + tlen);
                    if (ts_ink_drop_undeclared(s)) break;
                    return 0;
                }
                if (hlen > 0) {
                    if (!ink_valid_header_name(s->head, hlen)) {
                        s->fault = true;
                        s->state = TS_DONE;
                        return 0;
                    }
                    s->name = malloc(hlen + 1);
                    if (!s->name) { s->fault = true; s->state = TS_DONE; return 0; }
                    memcpy(s->name, s->head, hlen);
                    s->name[hlen] = 0;
                }
                head_drop(s, hlen + tlen);
                s->state = TS_INK_CALL;
                break;
            }
            // <|end_message|> or <|content_model_end_sampling|> before any channel
            s->fault = true;
            head_drop(s, hlen + tlen);
            s->state = hit_idx == 6 ? TS_DONE : TS_INK_START;
            break;
        }
        case TS_INK_THINK:
        case TS_INK_BODY_TEXT: {
            bool is_think = s->state == TS_INK_THINK;
            const char *endm = head_find(s, INK_END_MSG);
            const char *endt = head_find(s, INK_END_TURN);
            const char *hit = endm && (!endt || endm < endt) ? endm : endt;
            if (hit) {
                size_t upto = (size_t)(hit - s->head);
                int rc = 0;
                if (upto) {
                    rc = is_think
                       ? (s->sink.reasoning ? s->sink.reasoning(s->sink.ud, s->head, (int)upto) : 0)
                       : (s->sink.content ? s->sink.content(s->sink.ud, s->head, (int)upto) : 0);
                }
                bool done = hit == endt;
                head_drop(s, upto + strlen(done ? INK_END_TURN : INK_END_MSG));
                s->state = done ? TS_DONE : TS_INK_START;
                if (done) s->head_n = 0;
                if (rc) return rc;
                if (done) return 0;
                break;
            }
            size_t keep = ts_tail_keep(s, END_MARKERS, 2);
            size_t emit = s->head_n - keep;
            int rc = 0;
            if (emit) {
                rc = is_think
                   ? (s->sink.reasoning ? s->sink.reasoning(s->sink.ud, s->head, (int)emit) : 0)
                   : (s->sink.content ? s->sink.content(s->sink.ud, s->head, (int)emit) : 0);
                head_drop(s, emit);
            }
            return rc;
        }
        case TS_INK_CALL: {
            const char *at = s->head ? s->head : "";
            const char *end = at + s->head_n;
            sbuf tc = {0};
            bool past_bound = s->env && s->env->max_calls > 0 && s->n_calls >= s->env->max_calls;
            int prc = inkling_parse_call(s->env, s->name, s->name ? strlen(s->name) : 0,
                                         &at, end, 0, &tc);
            if (prc == INK_MORE) {
                free(tc.s);
                return 0;
            }
            if (prc == INK_BAD || past_bound) {
                free(tc.s);
                free(s->name);
                s->name = NULL;
                s->fault = true;
                if (!lenient) { s->state = TS_DONE; return 0; }
                const char *close = head_find(s, INK_END_MSG);
                if (close) {
                    head_drop(s, (size_t)(close - s->head) + strlen(INK_END_MSG));
                    s->state = TS_INK_START;
                    break;
                }
                s->head_n = 0;
                s->state = TS_DONE;
                return 0;
            }
            int rc = 0;
            if (!ts_emit_calls(s, &tc, &rc)) s->fault = true;
            free(tc.s);
            free(s->name);
            s->name = NULL;
            head_drop(s, (size_t)(at - s->head));
            s->state = TS_INK_START;
            if (rc) return rc;
            break;
        }
        case TS_INK_TEXT: {
            const char *hit = NULL;
            for (int m = 0; m < (int)(sizeof START_MARKERS / sizeof *START_MARKERS); m++) {
                const char *at = head_find(s, START_MARKERS[m]);
                if (at && (!hit || at < hit)) hit = at;
            }
            if (hit) {
                size_t prefix = (size_t)(hit - s->head);
                int rc = prefix && s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)prefix) : 0;
                head_drop(s, prefix);
                s->state = TS_INK_START;
                if (rc) return rc;
                break;
            }
            size_t keep = ts_tail_keep(s, START_MARKERS,
                                       (int)(sizeof START_MARKERS / sizeof *START_MARKERS));
            size_t emit = s->head_n - keep;
            int rc = emit && s->sink.content
                   ? s->sink.content(s->sink.ud, s->head, (int)emit) : 0;
            head_drop(s, emit);
            return rc;
        }
        default:
            return 0;
        }
    }
}

#define K3_END_TURN   "<|end_of_msg|>"
#define K3_OPEN_THINK "<|open|>think<|sep|>"
#define K3_END_THINK  "<|close|>think<|sep|>"
#define K3_OPEN_RESP  "<|open|>response<|sep|>"
#define K3_END_RESP   "<|close|>response<|sep|>"
#define K3_OPEN_TOOLS "<|open|>tools<|sep|>"
#define K3_END_TOOLS  "<|close|>tools<|sep|>"
#define K3_END_MSG    "<|close|>message<|sep|>"
#define K3_OPEN_CALL  "<|open|>call "
#define K3_END_CALL   "<|close|>call<|sep|>"

static bool k3_unescape_attr(const char *p, const char *end, const char *attr_key, sbuf *out) {
    char pat[32];
    int pn = snprintf(pat, sizeof pat, "%s=\"", attr_key);
    if (pn <= 0 || (size_t)pn >= sizeof pat) return false;
    const char *at = atem_find(p, end, pat);
    if (!at) return false;
    at += pn;
    while (at < end && *at != '"') {
        if (!strncmp(at, "&quot;", 6)) { sb_lit(out, "\""); at += 6; }
        else if (!strncmp(at, "&amp;", 5)) { sb_lit(out, "&"); at += 5; }
        else { sb_put(out, at, 1); at++; }
    }
    return at < end && *at == '"' && !out->failed;
}

static bool k3_parse_one_call(const tool_envelope *env, const char *blk, const char *blk_end,
                              int index, sbuf *tc) {
    if ((size_t)(blk_end - blk) < strlen(K3_OPEN_CALL) + strlen(K3_END_CALL) ||
        memcmp(blk, K3_OPEN_CALL, strlen(K3_OPEN_CALL)) != 0)
        return false;
    const char *hdr_sep = atem_find(blk, blk_end, "<|sep|>");
    if (!hdr_sep) return false;
    sbuf tname = {0};
    if (!k3_unescape_attr(blk, hdr_sep, "tool", &tname) || !tname.s || !tname.n) {
        free(tname.s);
        return false;
    }
    jv *fn = tool_fn_named(env, tname.s, tname.n);
    if (env && env->tools && !fn) { free(tname.s); return false; }

    const char *cur = hdr_sep + 7;
    const char *body_end = blk_end - strlen(K3_END_CALL);
    sbuf args_json = {0};
    bool has_raw_json = false;
    if ((size_t)(body_end - cur) >= strlen("<|open|>json ") &&
        !memcmp(cur, "<|open|>json ", strlen("<|open|>json "))) {
        const char *jsep = atem_find(cur, body_end, "<|sep|>");
        const char *jend = jsep ? atem_find(jsep + 7, body_end, "<|close|>json<|sep|>") : NULL;
        if (!jsep || !jend) { free(tname.s); return false; }
        sb_put(&args_json, jsep + 7, (size_t)(jend - (jsep + 7)));
        has_raw_json = true;
    } else {
        sb_lit(&args_json, "{");
        int n_args = 0;
        while (cur < body_end) {
            while (cur < body_end && ts_ws(*cur)) cur++;
            if (cur >= body_end) break;
            static const char AOPEN[]  = "<|open|>argument ";
            static const char ACLOSE[] = "<|close|>argument<|sep|>";
            if ((size_t)(body_end - cur) < sizeof(AOPEN) - 1 ||
                memcmp(cur, AOPEN, sizeof(AOPEN) - 1) != 0) {
                free(tname.s); free(args_json.s); return false;
            }
            const char *asep = atem_find(cur, body_end, "<|sep|>");
            const char *acls = asep ? atem_find(asep + 7, body_end, ACLOSE) : NULL;
            if (!asep || !acls) { free(tname.s); free(args_json.s); return false; }
            sbuf akey = {0}, atype = {0};
            if (!k3_unescape_attr(cur, asep, "key", &akey) || !akey.s ||
                !k3_unescape_attr(cur, asep, "type", &atype) || !atype.s) {
                free(akey.s); free(atype.s); free(tname.s); free(args_json.s);
                return false;
            }
            if (n_args++) sb_lit(&args_json, ",");
            sb_lit(&args_json, "\"");
            sb_esc(&args_json, akey.s, akey.n);
            sb_lit(&args_json, "\":");
            const char *v0 = asep + 7;
            size_t vn = (size_t)(acls - v0);
            if (!strcmp(atype.s, "string")) {
                sb_lit(&args_json, "\"");
                sb_esc(&args_json, v0, vn);
                sb_lit(&args_json, "\"");
            } else {
                jv *pv = vn > 0 ? json_parse(v0, vn) : NULL;
                if (!pv) {
                    free(akey.s); free(atype.s); free(tname.s); free(args_json.s);
                    return false;
                }
                jv_dump(pv, &args_json);
                jv_free(pv);
            }
            free(akey.s); free(atype.s);
            cur = acls + (sizeof(ACLOSE) - 1);
        }
        sb_lit(&args_json, "}");
    }
    (void)has_raw_json;
    if (args_json.failed || !args_json.s) {
        free(tname.s); free(args_json.s); return false;
    }
    jv *obj = json_parse(args_json.s, args_json.n);
    if (!obj || obj->type != J_OBJ) {
        jv_free(obj); free(tname.s); free(args_json.s); return false;
    }
    sbuf clean_args = {0};
    jv_dump(obj, &clean_args);
    jv_free(obj);
    free(args_json.s);
    if (clean_args.failed || !clean_args.s) {
        free(tname.s); free(clean_args.s); return false;
    }
    if (fn) {
        jv *params = jv_get(fn, "parameters");
        if (params) {
            char err[192];
            snode *schema = schema_compile(params, err, sizeof err);
            if (schema) {
                sval st;
                sval_init(&st, schema);
                bool valid = sval_feed(&st, clean_args.s, (int)clean_args.n) && st.done;
                schema_free(schema);
                if (!valid) { free(tname.s); free(clean_args.s); return false; }
            } else if (schema_err_oom(err)) {
                free(tname.s); free(clean_args.s); return false;
            }
        }
    }
    if (index) sb_lit(tc, ",");
    sb_fmt(tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", index);
    sb_esc(tc, tname.s, tname.n);
    sb_lit(tc, "\",\"arguments\":\"");
    sb_esc(tc, clean_args.s, clean_args.n);
    sb_lit(tc, "\"}}");
    free(tname.s);
    free(clean_args.s);
    return !tc->failed;
}

static int ts_kimi_k3(tool_stream *s, const char *bytes, int n) {
    head_put(s, bytes, (size_t)n);
    bool no_tools = s->env && s->env->proto == TP_KIMI_K3_PLAIN;
    static const char *const K3_START_TAGS[] = {
        K3_END_TURN, K3_END_MSG, K3_OPEN_THINK, K3_OPEN_RESP, K3_OPEN_TOOLS,
        "<|open|>message role=\"assistant\"<|sep|>"
    };
    static const char *const K3_THINK_ENDS[] = { K3_END_THINK, K3_END_TURN };
    static const char *const K3_RESP_ENDS[]  = { K3_END_RESP, K3_END_MSG, K3_END_TURN };
    for (;;) {
        if (!s->head_n || s->state == TS_DONE) return 0;
        switch (s->state) {
        case TS_K3_START: {
            while (s->head_n && is_mark(s->head[0])) head_drop(s, 1);
            if (!s->head_n) return 0;
            if (ts_starts(s, K3_END_TURN)) { s->state = TS_DONE; s->head_n = 0; return 0; }
            if (ts_starts(s, K3_END_MSG)) { head_drop(s, strlen(K3_END_MSG)); break; }
            if (ts_starts(s, "<|open|>message role=\"assistant\"<|sep|>")) {
                head_drop(s, strlen("<|open|>message role=\"assistant\"<|sep|>"));
                break;
            }
            if (ts_starts(s, K3_OPEN_THINK)) {
                head_drop(s, strlen(K3_OPEN_THINK));
                s->state = TS_K3_THINK;
                break;
            }
            if (ts_starts(s, K3_OPEN_RESP)) {
                head_drop(s, strlen(K3_OPEN_RESP));
                s->state = TS_K3_RESP;
                break;
            }
            if (ts_starts(s, K3_OPEN_TOOLS)) {
                head_drop(s, strlen(K3_OPEN_TOOLS));
                if (no_tools) { s->fault = true; s->state = TS_DONE; s->head_n = 0; return 0; }
                s->state = TS_K3_TOOLS;
                break;
            }
            bool partial = false;
            for (int m = 0; m < (int)(sizeof K3_START_TAGS / sizeof *K3_START_TAGS); m++)
                if (ts_partial(s, K3_START_TAGS[m])) { partial = true; break; }
            if (partial) return 0;
            // Prompt pre-seeded <|open|>response<|sep|> (THINK_OFF)
            s->state = TS_K3_RESP;
            break;
        }
        case TS_K3_THINK: {
            const char *ec = head_find(s, K3_END_THINK);
            const char *et = head_find(s, K3_END_TURN);
            const char *hit = ec && (!et || ec < et) ? ec : et;
            if (hit) {
                size_t upto = (size_t)(hit - s->head);
                int rc = upto && s->sink.reasoning
                       ? s->sink.reasoning(s->sink.ud, s->head, (int)upto) : 0;
                bool done = (hit == et);
                head_drop(s, upto + strlen(done ? K3_END_TURN : K3_END_THINK));
                s->state = done ? TS_DONE : TS_K3_START;
                if (done) s->head_n = 0;
                if (rc || done) return rc;
                break;
            }
            size_t keep = ts_tail_keep(s, K3_THINK_ENDS, 2);
            size_t emit = s->head_n - keep;
            int rc = emit && s->sink.reasoning
                   ? s->sink.reasoning(s->sink.ud, s->head, (int)emit) : 0;
            head_drop(s, emit);
            return rc;
        }
        case TS_K3_RESP: {
            const char *er = head_find(s, K3_END_RESP);
            const char *em = head_find(s, K3_END_MSG);
            const char *et = head_find(s, K3_END_TURN);
            const char *hit = er;
            const char *tag = K3_END_RESP;
            if (em && (!hit || em < hit)) { hit = em; tag = K3_END_MSG; }
            if (et && (!hit || et < hit)) { hit = et; tag = K3_END_TURN; }
            if (hit) {
                size_t upto = (size_t)(hit - s->head);
                int rc = upto && s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)upto) : 0;
                bool done = (hit == et);
                head_drop(s, upto + strlen(tag));
                s->state = done ? TS_DONE : TS_K3_START;
                if (done) s->head_n = 0;
                if (rc || done) return rc;
                break;
            }
            size_t keep = ts_tail_keep(s, K3_RESP_ENDS, 3);
            size_t emit = s->head_n - keep;
            int rc = emit && s->sink.content
                   ? s->sink.content(s->sink.ud, s->head, (int)emit) : 0;
            head_drop(s, emit);
            return rc;
        }
        case TS_K3_TOOLS: {
            while (s->head_n && ts_ws(s->head[0])) head_drop(s, 1);
            if (!s->head_n) return 0;
            if (ts_starts(s, K3_END_TOOLS)) {
                head_drop(s, strlen(K3_END_TOOLS));
                s->state = TS_K3_START;
                break;
            }
            if (ts_starts(s, K3_END_TURN)) {
                s->fault = true;
                s->state = TS_DONE;
                s->head_n = 0;
                return 0;
            }
            if (ts_partial(s, K3_END_TOOLS) || ts_partial(s, K3_OPEN_CALL)) return 0;
            if (!ts_starts(s, K3_OPEN_CALL)) {
                s->fault = true;
                const char *ct = head_find(s, K3_END_TOOLS);
                if (ct) {
                    head_drop(s, (size_t)(ct - s->head) + strlen(K3_END_TOOLS));
                    s->state = TS_K3_START;
                    break;
                }
                return 0;
            }
            const char *ce = head_find(s, K3_END_CALL);
            if (!ce) return 0;
            size_t blk_len = (size_t)(ce - s->head) + strlen(K3_END_CALL);
            sbuf tc = {0};
            bool past_bound = s->env && s->n_calls >= s->env->max_calls;
            int rc = 0;
            if (!past_bound && k3_parse_one_call(s->env, s->head, s->head + blk_len, 0, &tc)) {
                if (!ts_emit_calls(s, &tc, &rc)) s->fault = true;
            } else {
                s->fault = true;
            }
            free(tc.s);
            head_drop(s, blk_len);
            if (rc) return rc;
            break;
        }
        default:
            return 0;
        }
    }
}

int tool_stream_feed(tool_stream *s, const char *bytes, int n) {
    if (n <= 0) return 0;
    switch (s->state) {
    case TS_DONE:      return 0;   // trailing envelope syntax: not the client's
    case TS_HARMONY:
        head_put(s, bytes, (size_t)n);
        return 0;
    case TS_ATEM:      return ts_atem(s, bytes, n);
    case TS_M15_HEAD:
    case TS_M15_BODY:  return ts_m15_plain(s, bytes, n);
    case TS_G4_START:
    case TS_G4_THOUGHT:
    case TS_G4_CALLS:
    case TS_G4_TEXT:   return ts_gemma4(s, bytes, n);
    case TS_INK_START:
    case TS_INK_HEADER:
    case TS_INK_THINK:
    case TS_INK_BODY_TEXT:
    case TS_INK_CALL:
    case TS_INK_TEXT:  return ts_inkling(s, bytes, n);
    case TS_K3_START:
    case TS_K3_THINK:
    case TS_K3_RESP:
    case TS_K3_TOOLS:  return ts_kimi_k3(s, bytes, n);
    case TS_QWEN_START:
    case TS_QWEN_CALLS:
    case TS_QWEN_TEXT: return ts_qwen(s, bytes, n);
    case TS_MCP_START:
    case TS_MCP_CALLS:
    case TS_MCP_TEXT:  return ts_mcp(s, bytes, n);
    case TS_NEMO_START:
    case TS_NEMO_TEXT:
    case TS_NEMO_BLOCK: return ts_nemotron(s, bytes, n);
    case TS_LFM_TEXT:
    case TS_LFM_BLOCK: return ts_lfm2(s, bytes, n);
    case TS_MUSE_HEADER:return ts_muse_header(s, bytes, n);
    case TS_MUSE_CONTENT:
        return s->sink.content ? s->sink.content(s->sink.ud, bytes, n) : 0;
    case TS_VALUE:     return ts_value(s, bytes, n);
    case TS_FINAL_STR: return ts_final_str(s, bytes, n);
    default:
        head_put(s, bytes, (size_t)n);
        return ts_resolve(s);
    }
}

int tool_stream_finish(tool_stream *s) { return tool_stream_finish_ex(s, false); }

int tool_stream_finish_ex(tool_stream *s, bool truncated) {
    if (!s) return 0;
    // gemma4 streams as it goes, so finishing is only about the tail the
    // states deliberately hold back: the partial `<turn|>` match in TS_G4_TEXT
    // (which never arrived because the model stopped on its end token instead)
    // and an unclosed thought. A partial CALL block is dropped rather than
    // guessed at -- the constraint closer completes truncated calls, so
    // reaching here with one means the connection died mid-block, and half a
    // call is not a call.
    if (s->state == TS_QWEN_START || s->state == TS_QWEN_CALLS ||
        s->state == TS_QWEN_TEXT) {
        int rc = s->state == TS_QWEN_CALLS ? -1 : 0;
        bool framing = s->state == TS_QWEN_CALLS ||
                       (s->state == TS_QWEN_START &&
                        ts_partial(s, QWEN_CALL_OPEN));
        if (s->state == TS_QWEN_CALLS && s->env && s->env->parse_only) {
            // No grammar closed this block, so what it means depends on why
            // the turn ended. A budget or deadline cut: a truncated call,
            // dropped and never completed, and the caller keeps "length".
            // The model's own end: a block that never opened a function was
            // prose that mentioned the tag and goes out as content; one that
            // did is a call the model abandoned, a protocol fault.
            if (truncated) rc = 0;
            else if (!ts_qwen_block_is_call(s)) { rc = 0; framing = false; }
            else s->fault = true;
        }
        if (s->head_n && !framing && s->sink.content)
            rc = s->sink.content(s->sink.ud, s->head, (int)s->head_n);
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_MCP_START || s->state == TS_MCP_CALLS ||
        s->state == TS_MCP_TEXT) {
        // A held <function name="...> block that never closed is half a call:
        // dropped, never completed, and a protocol fault unless a budget or
        // deadline cut the turn. A partial opener at the tail is framing.
        int rc = 0;
        const xml_proto *xp = xml_proto_of(s->env);
        bool framing = s->state == TS_MCP_CALLS ||
                       (s->state == TS_MCP_START && ts_partial(s, xp->open)) ||
                       (xp->frame_open && (ts_partial(s, xp->frame_open) ||
                                           ts_partial(s, xp->frame_close)));
        if (s->state == TS_MCP_CALLS && !truncated) s->fault = true;
        if (s->head_n && !framing && s->sink.content)
            rc = s->sink.content(s->sink.ud, s->head, (int)s->head_n);
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_LFM_TEXT || s->state == TS_LFM_BLOCK) {
        // Held text (a tail that never became the opener) is text. A block
        // the parser never decided: a budget or deadline cut drops it, half
        // a call, and the caller keeps "length"; the model's own end with a
        // call begun is an abandoned call, a protocol fault; a block that
        // never began one was prose that spelled the marker, and is text.
        int rc = 0;
        bool drop = false;
        if (s->state == TS_LFM_BLOCK) {
            if (truncated) drop = true;
            else if (ts_lfm2_block_began_call(s)) { drop = true; s->fault = true; }
        }
        if (s->head_n && !drop && s->sink.content)
            rc = s->sink.content(s->sink.ud, s->head, (int)s->head_n);
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_NEMO_START || s->state == TS_NEMO_TEXT ||
        s->state == TS_NEMO_BLOCK) {
        // held whitespace is framing; a block that never closed is half a
        // call: dropped, and a fault unless a budget or deadline cut it
        int rc = 0;
        if (s->state == TS_NEMO_BLOCK) {
            if (!truncated) s->fault = true;
        } else {
            size_t i = 0;
            while (i < s->head_n && ts_ws(s->head[i])) i++;
            const list_proto *lp = list_proto_of(s->env);
            bool partial = ts_partial(s, lp->open) || ts_partial(s, lp->turn_end);
            if (i < s->head_n && !partial && s->sink.content)
                rc = s->sink.content(s->sink.ud, s->head, (int)s->head_n);
        }
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_G4_START || s->state == TS_G4_THOUGHT ||
        s->state == TS_G4_CALLS || s->state == TS_G4_TEXT) {
        int rc = 0;
        bool framing = s->state == TS_G4_CALLS ||
                       (s->state == TS_G4_START &&
                        (ts_partial(s, G4_THOUGHT) || ts_partial(s, G4_CALL_OPEN)));
        // a call block the model left open is an abandoned call, the fault
        // every other protocol reports; only a budget or deadline cut makes
        // it a truncated one, dropped without a fault
        if (s->state == TS_G4_CALLS && ts_starts(s, G4_CALL_OPEN) && !truncated)
            s->fault = true;
        if (s->head_n && !framing) {
            if (s->state == TS_G4_THOUGHT)
                rc = s->sink.reasoning
                       ? s->sink.reasoning(s->sink.ud, s->head, (int)s->head_n) : 0;
            else
                rc = s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)s->head_n) : 0;
        }
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_K3_START || s->state == TS_K3_THINK ||
        s->state == TS_K3_RESP || s->state == TS_K3_TOOLS) {
        int rc = 0;
        bool framing = s->state == TS_K3_TOOLS ||
                       (s->state == TS_K3_START &&
                        (ts_partial(s, K3_END_TURN) || ts_partial(s, K3_END_MSG) ||
                         ts_partial(s, K3_OPEN_THINK) || ts_partial(s, K3_OPEN_RESP) ||
                         ts_partial(s, K3_OPEN_TOOLS)));
        if (s->state == TS_K3_TOOLS && !truncated) s->fault = true;
        if (s->head_n && !framing) {
            if (s->state == TS_K3_THINK)
                rc = s->sink.reasoning
                       ? s->sink.reasoning(s->sink.ud, s->head, (int)s->head_n) : 0;
            else if (s->state == TS_K3_RESP)
                rc = s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)s->head_n) : 0;
        }
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_INK_START || s->state == TS_INK_HEADER ||
        s->state == TS_INK_THINK || s->state == TS_INK_BODY_TEXT ||
        s->state == TS_INK_CALL || s->state == TS_INK_TEXT) {
        int rc = 0;
        bool framing = s->state == TS_INK_CALL || s->state == TS_INK_HEADER ||
                       (s->state == TS_INK_START &&
                        (ts_partial(s, INK_MSG_MODEL) || ts_partial(s, INK_END_MSG) ||
                         ts_partial(s, INK_END_TURN) ||
                         ts_partial(s, INK_THINK) || ts_partial(s, INK_TEXT) ||
                         ts_partial(s, INK_ERR) || ts_partial(s, INK_TOOL_TEXT) ||
                         ts_partial(s, INK_TOOL_JSON)));
        if ((s->state == TS_INK_CALL || (s->state == TS_INK_HEADER && s->head_n)) &&
            !truncated)
            s->fault = true;
        if (s->head_n && !framing) {
            if (s->state == TS_INK_THINK)
                rc = s->sink.reasoning
                       ? s->sink.reasoning(s->sink.ud, s->head, (int)s->head_n) : 0;
            else
                rc = s->sink.content
                       ? s->sink.content(s->sink.ud, s->head, (int)s->head_n) : 0;
        }
        free(s->name);
        s->name = NULL;
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_M15_HEAD || s->state == TS_M15_BODY) {
        // A message's held tail that never became a marker is its text; a header left unfinished is framing
        int rc = s->state == TS_M15_BODY ? ts_m15_forward(s, s->head, s->head_n) : 0;
        s->head_n = 0;
        s->state = TS_DONE;
        return rc;
    }
    if (s->state == TS_ATEM) {
        // What the feed left held. An answer whose <|eot|> never arrived is
        // still the answer, to its last byte (the buffered mapper always read
        // it so; the stream dropped it). An invoke that never closed is half
        // a call, and a turn with no call and no answer is not the protocol:
        // both are a fault unless a budget or deadline cut the turn.
        int rc = 0;
        const char *end = s->head ? s->head + s->head_n : NULL;
        const char *inv = s->head ? head_find(s, "<atem:invoke name=\"") : NULL;
        const char *user = !inv && s->head ? head_find(s, " to=user<|message|>") : NULL;
        // Muse-Glimmer-1.5: a commentary message the turn ended in (the model's own end, or a cut) is its text
        const char *com = !inv && !user && s->env && s->env->commentary
                        ? head_find(s, " to=commentary<|message|>") : NULL;
        if (user) {
            user += strlen(" to=user<|message|>");
            if (user < end)
                rc = s->env && s->env->commentary ? ts_m15_content(s, user, (size_t)(end - user))
                   : s->sink.content ? s->sink.content(s->sink.ud, user, (int)(end - user)) : 0;
        } else if (com) {
            com += strlen(" to=commentary<|message|>");
            if (com < end) rc = ts_m15_content(s, com, (size_t)(end - com));
        } else if (!truncated && (inv || (!s->any_called && !s->m15_text))) s->fault = true;
        s->head_n = 0;
        s->state = TS_DONE;
        if (s->fault) rc = -1;
        return rc;
    }
    if (s->state == TS_TOOL || s->state == TS_ARGS || s->state == TS_FINAL_KEY ||
        s->state == TS_FINAL_STR || s->state == TS_VALUE ||
        s->state == TS_ENTRY_SEP) {
        // The generic envelope ended before its document did: no branch
        // resolved, or a value left open. The grammar closes a cut turn to a
        // whole document, so on a turn the model ended this is a document
        // that is not the envelope, the one the buffered mapper refuses; it
        // used to end as a clean, empty turn.
        if (!truncated) s->fault = true;
        s->state = TS_DONE;
    }
    if (s->state == TS_DONE && s->fault) return -1;
    if (s->state != TS_HARMONY) return 0;
    sbuf reasoning = {0}, content = {0}, tc = {0};
    int mapped = tool_envelope_map_channels(
        s->env, s->head ? s->head : "", s->head_n,
        &reasoning, &content, &tc);
    int rc = 0;
    if (mapped < 0) { rc = -1; goto done; }
    if (reasoning.n && s->sink.reasoning)
        rc = s->sink.reasoning(s->sink.ud, reasoning.s, (int)reasoning.n);
    if (!rc && content.n && s->sink.content)
        rc = s->sink.content(s->sink.ud, content.s, (int)content.n);
    if (!rc && mapped == 1 && !ts_emit_calls(s, &tc, &rc)) rc = -1;
done:
    free(reasoning.s); free(content.s); free(tc.s);
    s->state = TS_DONE;
    return rc;
}

bool tool_stream_called(const tool_stream *s) { return s->any_called; }

// tool_stream_map's sinks: content appended verbatim, each call rendered as
// one OpenAI tool_calls[] item in the shape tool_calls_parse produces.
typedef struct {
    sbuf *content, *tc; int n; sbuf args; sbuf *reasoning;
    bool open;        // a call was begun and not ended
    size_t open_at;   // tc's length before that call, to take it back out
    tool_turn_order *order;   // Muse-Glimmer-1.5: the turn's order, or NULL
    bool text_open;           // the order's last entry is text a message boundary joins
} map_sink;

void tool_turn_order_free(tool_turn_order *o) {
    if (!o) return;
    free(o->v);
    *o = (tool_turn_order){0};
}

static tool_turn_seg *order_push(tool_turn_order *o) {
    if (o->failed) return NULL;
    if (o->n == o->cap) {
        int cap = o->cap ? o->cap * 2 : 8;
        tool_turn_seg *v = cap > o->cap ? realloc(o->v, sizeof *v * (size_t)cap) : NULL;
        if (!v) { o->failed = true; return NULL; }
        o->v = v;
        o->cap = cap;
    }
    return &o->v[o->n++];
}

static int map_content(void *ud, const char *b, int n) {
    map_sink *m = ud;
    if (m->order && n > 0) {
        if (m->text_open && m->order->n) {
            m->order->v[m->order->n - 1].len += (size_t)n;
        } else {
            tool_turn_seg *g = order_push(m->order);
            if (g) *g = (tool_turn_seg){ .call = false, .off = m->content->n, .len = (size_t)n };
        }
        m->text_open = true;
    }
    sb_put(m->content, b, (size_t)n);
    return 0;
}
// a message boundary (Muse-Glimmer-1.5): the content string's blank line; in the order it belongs to the text item
// it joins, and after a call to none (the next text is an item of its own)
static int map_boundary(void *ud) {
    map_sink *m = ud;
    if (m->order && m->text_open && m->order->n) m->order->v[m->order->n - 1].len += 2;
    sb_put(m->content, "\n\n", 2);
    return 0;
}
static int map_reasoning(void *ud, const char *b, int n) {
    map_sink *m = ud;
    if (m->reasoning) sb_put(m->reasoning, b, (size_t)n);
    return 0;
}
static int map_call_begin(void *ud, const char *name) {
    map_sink *m = ud;
    m->open_at = m->tc->n;
    if (m->n) sb_lit(m->tc, ",");
    sb_fmt(m->tc, "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":"
                  "{\"name\":\"", m->n);
    sb_esc(m->tc, name, (int)strlen(name));
    sb_lit(m->tc, "\",\"arguments\":\"");
    m->args.n = 0;
    m->open = true;
    return 0;
}
static int map_call_args(void *ud, const char *b, int n) {
    map_sink *m = ud; sb_put(&m->args, b, (size_t)n); return 0;
}
static int map_call_end(void *ud) {
    map_sink *m = ud;
    // arguments whose buffer failed are not the call's: the mapping fails
    // (tc's failure is what its callers read), never "arguments":""
    if (m->args.failed) m->tc->failed = true;
    sb_esc(m->tc, m->args.s ? m->args.s : "", (int)m->args.n);
    sb_lit(m->tc, "\"}}");
    if (m->order) {
        // entered when it commits: a call a cut turn leaves open never reaches here
        tool_turn_seg *g = order_push(m->order);
        if (g) *g = (tool_turn_seg){ .call = true, .index = m->n };
        m->text_open = false;
    }
    m->n++;
    m->open = false;
    return 0;
}

int tool_stream_map(const tool_envelope *e, const char *doc, size_t n,
                    bool truncated, sbuf *content, sbuf *tc, int *n_calls) {
    return tool_stream_map_ex(e, doc, n, truncated, content, tc, n_calls, NULL);
}

int tool_stream_map_channels_ex(const tool_envelope *e, const char *doc, size_t n,
                                bool truncated, sbuf *reasoning, sbuf *content,
                                sbuf *tc, int *n_calls, bool *implicit_close) {
    map_sink m = { content, tc, 0, {0}, reasoning, false, 0, NULL, false };
    tool_stream_sink sink = { &m, reasoning ? map_reasoning : NULL, map_content,
                              map_call_begin, map_call_args, map_call_end, NULL };
    tool_stream s;
    tool_stream_init(&s, e, &sink);
    int rc = n ? tool_stream_feed(&s, doc, (int)n) : 0;
    int fin = tool_stream_finish_ex(&s, truncated);
    if (implicit_close) *implicit_close = s.implicit_close;
    tool_stream_free(&s);
    free(m.args.s);
    *n_calls = m.n;
    if ((reasoning && reasoning->failed) || content->failed || tc->failed)
        return -1;
    return rc || fin ? -1 : 0;
}

int tool_stream_map_ex(const tool_envelope *e, const char *doc, size_t n,
                       bool truncated, sbuf *content, sbuf *tc, int *n_calls,
                       bool *implicit_close) {
    return tool_stream_map_channels_ex(e, doc, n, truncated, NULL, content,
                                       tc, n_calls, implicit_close);
}

// The buffered mapper for a strict native envelope: the demultiplexer over
// the whole turn. Strict means the turn IS the protocol, so a turn the
// demultiplexer faults, or one the model ended inside a call, maps to nothing
// and returns -1 (the caller reports the fault); the outputs are appended to
// only on success. `truncated` is the caller's turn_cut, passed to the
// finish as the streamed path passes it: a call a budget or deadline cut is
// dropped and the rest of the turn kept, in both paths. (The grammar's closer
// completes a cut call, so this is the turn whose closer could not.)
static int envelope_map_by_stream_o(const tool_envelope *e, const char *doc, size_t n, bool truncated,
                                    sbuf *reasoning, sbuf *content, sbuf *tc,
                                    tool_turn_order *order);
static int envelope_map_by_stream(const tool_envelope *e, const char *doc, size_t n,
                                  bool truncated, sbuf *reasoning, sbuf *content,
                                  sbuf *tc) {
    return envelope_map_by_stream_o(e, doc, n, truncated, reasoning, content, tc, NULL);
}

int tool_envelope_map_turn_ordered(const tool_envelope *e, const char *doc, size_t n, bool truncated,
                                   sbuf *reasoning, sbuf *content, sbuf *tc,
                                   tool_turn_order *order) {
    if (!e || !doc || !content || !tc || !order) return -1;
    order->n = 0;
    order->failed = false;
    if (e->proto == TP_HARMONY || e->proto == TP_GENERIC || e->proto == TP_MUSE_USER) return -1;
    return envelope_map_by_stream_o(e, doc, n, truncated, reasoning, content, tc, order);
}

// `order` (Muse-Glimmer-1.5), when given, is kept from this same pass: its text slices index the mapped content
// as appended to `content`, its calls the committed calls; a recording that failed, or whose calls are not the
// committed ones, fails the mapping before anything is appended.
static int envelope_map_by_stream_o(const tool_envelope *e, const char *doc, size_t n, bool truncated,
                                    sbuf *reasoning, sbuf *content, sbuf *tc,
                                    tool_turn_order *order) {
    sbuf r = {0}, c = {0}, t = {0};
    map_sink m = { &c, &t, 0, {0}, &r, false, 0, order, false };
    tool_stream_sink sink = { &m, map_reasoning, map_content, map_call_begin,
                              map_call_args, map_call_end, order ? map_boundary : NULL };
    tool_stream s;
    tool_stream_init(&s, e, &sink);
    int rc = n ? tool_stream_feed(&s, doc, (int)n) : 0;
    int fin = tool_stream_finish_ex(&s, truncated);
    tool_stream_free(&s);
    free(m.args.s);
    // half a call is not a call: a cut one comes back out of the list
    if (m.open && truncated) { t.n = m.open_at; m.open = false; }
    int got = m.n;
    if (rc || fin || m.open || r.failed || c.failed || t.failed) got = -1;
    if (order && got >= 0) {
        // the order's calls are exactly the committed calls, each once and in order, and its text lies in the
        // mapped content
        int calls = 0;
        for (int i = 0; i < order->n && !order->failed; i++) {
            const tool_turn_seg *g = &order->v[i];
            if (g->call ? g->index != calls++ : g->off + g->len > c.n) order->failed = true;
        }
        if (order->failed || calls != m.n) got = -1;
        else for (int i = 0; i < order->n; i++)
            if (!order->v[i].call) order->v[i].off += content->n;   // appended after what content holds
    }
    // the outputs are appended to only on success, ordered or not
    if (got >= 0) {
        if (reasoning && r.n) sb_put(reasoning, r.s, r.n);
        if (c.n) sb_put(content, c.s, c.n);
        if (t.n) sb_put(tc, t.s, t.n);
        if ((reasoning && reasoning->failed) || content->failed || tc->failed) got = -1;
    }
    if (order && got < 0) order->n = 0;   // a mapping that failed, at any step, keeps no order
    free(r.s); free(c.s); free(t.s);
    return got;
}

void tool_stream_free(tool_stream *s) {
    if (!s) return;
    free(s->head);
    free(s->name);
    s->head = NULL;
    s->name = NULL;
    s->head_n = s->head_cap = 0;
}

int tool_calls_parse(sbuf *content, sbuf *tc) {
    if (!content->s) return 0;
    static const char OPEN[] = "<|tool_call>call:";
    static const char CLOSE[] = "<tool_call|>";
    int n_calls = 0;
    char *w = content->s; // write cursor for the compacted content
    const char *p = content->s, *end = content->s + content->n;
    while (p < end) {
        const char *o = atem_find(p, end, OPEN);
        if (!o) {
            memmove(w, p, end - p);
            w += end - p;
            break;
        }
        memmove(w, p, o - p);
        w += o - p;
        const char *name = o + sizeof(OPEN) - 1;
        const char *brace = name;
        while (brace < end && *brace != '{' && *brace != '<' && brace - name < 128)
            brace++;
        // brace-match the args object (string- and escape-aware)
        const char *q = brace;
        int depth = 0;
        bool in_str = false;
        if (brace < end && *brace == '{') {
            for (; q < end; q++) {
                if (in_str) {
                    if (*q == '\\') q++;
                    else if (*q == '"') in_str = false;
                } else if (*q == '"') in_str = true;
                else if (*q == '{') depth++;
                else if (*q == '}' && --depth == 0) { q++; break; }
            }
        }
        // Not a call: the marker stands in ordinary prose, or the token budget
        // cut the arguments off before their closing brace. Either way the
        // bytes are content and the MARKER IS PART OF THEM. Skipping it here
        // moved the read cursor 17 bytes past the write cursor while the scan
        // publishes a new length only when it found a call, so a document with
        // no call at all came back at its original length with 17 bytes of its
        // own tail repeated on the end.
        // ... or the braces match around text that is not JSON (R6.68.73):
        // `arguments` is a document a client parses, never the model's bytes
        // on trust.
        jv *args_doc = brace < end && *brace == '{' && depth == 0
                           ? json_parse(brace, (size_t)(q - brace)) : NULL;
        if (!args_doc) {
            memmove(w, o, (size_t)(name - o));
            w += name - o;
            p = name;
            continue;
        }
        jv_free(args_doc);
        sb_fmt(tc, "%s{\"id\":\"call_%d\",\"type\":\"function\",\"function\":"
                   "{\"name\":\"", n_calls ? "," : "", n_calls);
        sb_esc(tc, name, (int)(brace - name));
        sb_lit(tc, "\",\"arguments\":\"");
        sb_esc(tc, brace, (int)(q - brace));
        sb_lit(tc, "\"}}");
        n_calls++;
        p = q;
        if (end - p >= (int)sizeof(CLOSE) - 1 &&
            memcmp(p, CLOSE, sizeof(CLOSE) - 1) == 0)
            p += sizeof(CLOSE) - 1;
    }
    if (n_calls) content->n = (int)(w - content->s);
    return n_calls;
}

// Whitespace trimming with the prompt marks transparent: a builder's mark
// around a literal newline must not keep that newline from being trimmed
// the way the reference template trims it. emit_n() restores the mark the
// trim stepped over, so the span it emits stays balanced.
static bool is_mark(char c) { return c == PROMPT_RAW_OPEN || c == PROMPT_RAW_CLOSE; }

static const char *trim_left(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || is_mark(*p))) p++;
    return p;
}

static const char *trim_right(const char *p, const char *end) {
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' ||
                       end[-1] == '\r' || end[-1] == '\n' || is_mark(end[-1]))) end--;
    return end;
}

static int qwen_tool_calls_parse(sbuf *content, sbuf *tc) {
    if (!content->s) return 0;
    static const char OPEN[] = "<tool_call>";
    char *w = content->s;
    const char *p = content->s, *end = content->s + content->n;
    int n_calls = 0;
    while (p < end) {
        const char *o = atem_find(p, end, OPEN);
        if (!o || o >= end) {
            memmove(w, p, (size_t)(end - p));
            w += end - p;
            break;
        }
        memmove(w, p, (size_t)(o - p));
        w += o - p;
        size_t before = tc->n;
        if (n_calls) sb_lit(tc, ",");
        const char *at = o;
        if (!qwen_one_call(&at, end, n_calls, tc)) {
            tc->n = before;
            if (tc->s) tc->s[tc->n] = 0;
            memmove(w, o, 1);
            w++;
            p = o + 1;
            continue;
        }
        n_calls++;
        p = at;
    }
    if (n_calls) content->n = (size_t)(w - content->s);
    return n_calls;
}

// Qwen3.5/Ornith's qwen3_xml dialect. Parameter bodies are JSON when they
// parse as JSON; ordinary text is preserved as a JSON string.
static int ornith_tool_calls_parse(sbuf *content, sbuf *tc) {
    if (!content->s) return 0;
    static const char OPEN[] = "<tool_call>";
    static const char FN[] = "<function=";
    static const char FN_END[] = "</function>";
    static const char CLOSE[] = "</tool_call>";
    static const char PARAM[] = "<parameter=";
    static const char PARAM_END[] = "</parameter>";
    char *w = content->s;
    const char *p = content->s, *end = content->s + content->n;
    int n_calls = 0;
    while (p < end) {
        const char *o = atem_find(p, end, OPEN);
        if (!o || o >= end) {
            memmove(w, p, (size_t)(end - p));
            w += end - p;
            break;
        }
        const char *f = trim_left(o + sizeof(OPEN) - 1, end);
        if (end - f < (int)sizeof(FN) - 1 ||
            memcmp(f, FN, sizeof(FN) - 1) != 0) {
            memmove(w, p, (size_t)(o + 1 - p));
            w += o + 1 - p;
            p = o + 1;
            continue;
        }
        const char *name = f + sizeof(FN) - 1;
        const char *name_end = memchr(name, '>', (size_t)(end - name));
        const char *fn_end = name_end ? atem_find(name_end + 1, end, FN_END) : NULL;
        const char *close = fn_end ? trim_left(fn_end + sizeof(FN_END) - 1, end) : NULL;
        if (!name_end || !fn_end || !close ||
            end - close < (int)sizeof(CLOSE) - 1 ||
            memcmp(close, CLOSE, sizeof(CLOSE) - 1) != 0) {
            memmove(w, p, (size_t)(o + 1 - p));
            w += o + 1 - p;
            p = o + 1;
            continue;
        }
        memmove(w, p, (size_t)(o - p));
        w += o - p;
        sb_fmt(tc, "%s{\"id\":\"call_%d\",\"type\":\"function\",\"function\":"
                   "{\"name\":\"", n_calls ? "," : "", n_calls);
        sb_esc(tc, name, (int)(name_end - name));
        sb_lit(tc, "\",\"arguments\":\"{");
        const char *a = name_end + 1;
        bool first = true;
        while (a < fn_end) {
            const char *po = atem_find(a, fn_end, PARAM);
            if (!po || po >= fn_end) break;
            const char *pn = po + sizeof(PARAM) - 1;
            const char *pn_end = memchr(pn, '>', (size_t)(fn_end - pn));
            const char *pv_end = pn_end ? atem_find(pn_end + 1, fn_end, PARAM_END) : NULL;
            if (!pn_end || !pv_end || pv_end > fn_end) break;
            const char *pv = trim_left(pn_end + 1, pv_end);
            const char *pe = trim_right(pv, pv_end);
            sb_lit(tc, first ? "\\\"" : ",\\\"");
            sb_esc(tc, pn, (int)(pn_end - pn));
            sb_lit(tc, "\\\":");
            jv *value = json_parse(pv, (size_t)(pe - pv));
            sbuf encoded = {0};
            if (value) {
                jv_dump(value, &encoded);
                jv_free(value);
            } else {
                sb_lit(&encoded, "\"");
                sb_esc(&encoded, pv, (int)(pe - pv));
                sb_lit(&encoded, "\"");
            }
            sb_esc(tc, encoded.s, encoded.n);
            free(encoded.s);
            first = false;
            a = pv_end + sizeof(PARAM_END) - 1;
        }
        sb_lit(tc, "}\"}}");
        n_calls++;
        p = close + sizeof(CLOSE) - 1;
    }
    if (n_calls) content->n = (int)(w - content->s);
    return n_calls;
}

// gemma4 on the UNCONSTRAINED path.
//
// The generic parser above recognises `<|tool_call>call:NAME{...}` -- it is
// the marker runner itself replays for the families with no native protocol
// -- and copies the braced region into `arguments` VERBATIM. For gemma4 that
// region is `{city:<|"|>Oslo<|"|>}`, which is not JSON, so a client calling
// json.loads() on it fails. Its brace matcher is JSON-aware too: it tracks
// `"` as a string delimiter, and a quote inside a gemma4 <|"|> string would
// desync it.
//
// This path became reachable for gemma4 on 2026-08-14. Declarations are now
// rendered natively whenever tools are present -- including under
// `tool_choice:"none"`, where no envelope is built -- so a model that calls
// anyway lands here rather than in gemma4_map. Same conversion, driven from
// the same g4_one_call the strict path uses, so the two cannot disagree
// about what an argument means.
static int gemma4_tool_calls_parse(sbuf *content, sbuf *tc) {
    if (!content->s) return 0;
    static const char OPEN[] = "<|tool_call>";
    int n_calls = 0;
    char *w = content->s;
    const char *p = content->s, *end = content->s + content->n;
    while (p < end) {
        const char *o = atem_find(p, end, OPEN);
        if (!o) { memmove(w, p, (size_t)(end - p)); w += end - p; break; }
        memmove(w, p, (size_t)(o - p));
        w += o - p;
        const char *at = o;
        size_t before = tc->n;
        if (n_calls) sb_lit(tc, ",");
        if (!g4_one_call(&at, end, n_calls, tc)) {
            // not a well-formed call after all (truncated, or the marker in
            // ordinary text): leave the bytes as content and move past the
            // marker so the scan cannot loop on it
            tc->n = before;
            if (tc->s) tc->s[tc->n] = 0;
            memmove(w, o, sizeof(OPEN) - 1);
            w += sizeof(OPEN) - 1;
            p = o + sizeof(OPEN) - 1;
            continue;
        }
        n_calls++;
        p = at;
    }
    if (n_calls) content->n = (size_t)(w - content->s);
    return n_calls;
}

static int inkling2_tool_calls_parse(sbuf *content, sbuf *tc) {
    if (!content->s) return 0;
    int n_calls = 0;
    char *w = content->s;
    const char *p = content->s, *end = content->s + content->n;
    while (p < end) {
        const char *m = atem_find(p, end, INK_MSG_MODEL);
        const char *j = atem_find(p, end, INK_TOOL_JSON);
        if (!j && !m) {
            memmove(w, p, (size_t)(end - p));
            w += end - p;
            break;
        }
        const char *block = NULL, *hdr_name = NULL;
        size_t hdr_n = 0;
        const char *json_at = NULL;
        if (m && (!j || m < j)) {
            const char *after_m = m + strlen(INK_MSG_MODEL);
            const char *next_lt = memchr(after_m, '<', (size_t)(end - after_m));
            if (next_lt && (size_t)(end - next_lt) >= strlen(INK_TOOL_JSON) &&
                !memcmp(next_lt, INK_TOOL_JSON, strlen(INK_TOOL_JSON)) &&
                ink_valid_header_name(after_m, (size_t)(next_lt - after_m))) {
                block = m;
                hdr_name = after_m;
                hdr_n = (size_t)(next_lt - after_m);
                json_at = next_lt + strlen(INK_TOOL_JSON);
            } else {
                size_t pass = (size_t)(after_m - p);
                memmove(w, p, pass);
                w += pass;
                p = after_m;
                continue;
            }
        } else {
            block = j;
            json_at = j + strlen(INK_TOOL_JSON);
        }
        memmove(w, p, (size_t)(block - p));
        w += block - p;
        const char *at = json_at;
        size_t before = tc->n;
        if (n_calls) sb_lit(tc, ",");
        if (inkling_parse_call(NULL, hdr_name, hdr_n, &at, end, n_calls, tc) != INK_OK) {
            tc->n = before;
            if (tc->s) tc->s[tc->n] = 0;
            size_t skip = (size_t)(json_at - block);
            memmove(w, block, skip);
            w += skip;
            p = json_at;
            continue;
        }
        n_calls++;
        p = at;
        if (n_calls && (size_t)(end - p) >= strlen(INK_END_TURN) &&
            !memcmp(p, INK_END_TURN, strlen(INK_END_TURN)))
            p += strlen(INK_END_TURN);
    }
    if (n_calls) content->n = (size_t)(w - content->s);
    return n_calls;
}

int tool_calls_parse_for(int tmpl, sbuf *content, sbuf *tc) {
    return tmpl_hermes_json(tmpl)
                               ? qwen_tool_calls_parse(content, tc)
         : tmpl_ornith_like(tmpl) || tmpl == TMPL_QWEN38 || tmpl == TMPL_QWEN4 ||
           tmpl_granite42_like(tmpl) ? ornith_tool_calls_parse(content, tc)
         : is_gemma4(tmpl)     ? gemma4_tool_calls_parse(content, tc)
         : tmpl == TMPL_INKLING2 ? inkling2_tool_calls_parse(content, tc)
                               : tool_calls_parse(content, tc);
}

const struct jv *template_inkling_effort_none(void) {
    static char none_str[] = "none";
    static const jv none = { .type = J_STR, .str = none_str };
    return &none;
}

const struct jv *req_inkling_effort(const struct jv *req) {
    const jv *v = inkling_kwarg(req);
    if (v) return v;
    return req_thinking_mode((struct jv *)req) == THINK_OFF
               ? template_inkling_effort_none()
               : NULL;
}
