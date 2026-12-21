// Chat template detection and rendering.
//
// Detection reads the GGUF's own chat_template string, so these tests pass the
// marker text directly rather than needing a model per family. A tokenizer is
// still required for the fallback path that looks for special tokens, and any
// fixture vocabulary serves for that.
#include "runner.h"
#include "json.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Builder output carries prompt marks (tokenizer.h, PROMPT_RAW_OPEN): these
// tests compare the text the model reads, so every builder call is wrapped
// to lift the marks first. `(f)(...)` calls the real function past the macro.
static void strip_sb_(sbuf *b) { if (b && b->s) b->n = tok_strip_marks(b->s); }
static const char *tool_result_wrap_s_(int t, const char *r, sbuf *o) {
    const char *k = (tool_result_wrap)(t, r, o); strip_sb_(o); return k;
}
static size_t render_mwt_s_(int t, const chat_msg *m, int n, bool a, int th, const jv *tl,
                            char *o, size_t c) {
    size_t k = (render_messages_with_tools)(t, m, n, a, th, tl, o, c);
    if (k != SIZE_MAX && k < c) tok_strip_marks(o);
    return k;
}
#define assistant_calls_render(t, x, c, o, e) ((assistant_calls_render)(t, x, c, o, e), strip_sb_(o))
#define tool_history_render_for(t, c, s, o) ((tool_history_render_for)(t, c, s, o), strip_sb_(o))
#define tools_render_for(t, tl, o) ((tools_render_for)(t, tl, o), strip_sb_(o))
#define tools_render(tl, o) ((tools_render)(tl, o), strip_sb_(o))
#define tool_result_wrap(t, r, o) tool_result_wrap_s_(t, r, o)
#define render_messages_with_tools(t, m, n, a, th, tl, o, c) render_mwt_s_(t, m, n, a, th, tl, o, c)

#define FIXTURE "tests/fixtures/vocab-bpe-llama3.gguf"

// Most template fixtures exercise only the ordinary role/content surface.
// Spell those fields by name so additions to chat_msg remain zero-initialized
// without turning every concise conversation fixture into compiler noise.
#define CHAT_MSG(role_, content_) \
    { .role = (role_), .content = (content_) }
#define NAMED_CHAT_MSG(role_, content_, name_) \
    { .role = (role_), .content = (content_), .name = (name_) }

// Llama-2 and Mistral both frame turns with [INST], and runner used to send
// both down the Llama-2 path. Mistral's own template accepts only user and
// assistant roles and has no <<SYS>> block, so wrapping a system prompt in one
// feeds it markers it never saw in training. <<SYS>> is what separates them.
static void test_detect_llama2_vs_mistral(tokenizer *t) {
    const char *llama2 =
        "{% if messages[0]['role'] == 'system' %}[INST] <<SYS>>\n"
        "{{ messages[0]['content'] }}\n<</SYS>>\n\n{% endif %}";
    const char *mistral =
        "{{ bos_token }}{% for message in messages %}"
        "{{ '[INST] ' + message['content'] + '[/INST]' }}{% endfor %}";

    assert(template_detect(llama2, t) == TMPL_LLAMA2);
    assert(template_detect(mistral, t) == TMPL_MISTRAL);
}

// "Mistral" is not one framing. Three are in circulation, and the difference
// between them is a SPACE next to each instruction marker -- which is not
// cosmetic: on Mistral-7B-Instruct-v0.3, measured on hardware, `[INST] What is
// 2+2? [/INST]` is 11 SentencePiece tokens and `[INST] What is 2+2?[/INST]` is
// 10. Each divergent space costs a token the model was not trained to see
// there.
//
// The three, with the fragments below copied from the checkpoints' own
// tokenizer_config.json chat_template (fetched 2026-08-14):
//
//   v0.1 / v0.2   ' [INST] ' ... ' [/INST]'   byte-identical templates
//                 (sha256[:16] 796853172235ab3a for both), system text folded
//                 into the FIRST user turn
//   v0.3 / Small  "[INST] " ... "[/INST]"     byte-identical templates
//   -2409         (sha256[:16] e16746b40344d6c5 for both), system text folded
//                 into the LAST user turn
//   Nemo-2407     "[INST]" ... "[/INST]"      (sha256[:16] e4676cb56dffea77),
//                 no space anywhere, system text into the LAST user turn
//
// Detection reads the TEMPLATE TEXT, one line from the <<SYS>> split that
// already separates llama-2 from Mistral, because the template IS the
// artifact: a vocabulary size or a model name is a description of the
// checkpoint and can drift from it independently, while the template cannot
// drift from itself. The predicate is a rendered fact, not a spelling:
//
//   a space immediately before [/INST]  -> the v0.1/v0.2 form
//   otherwise, no space after [INST]    -> Nemo
//   otherwise                           -> the v0.3 form
//
// v0.3 is the default because its form is shared by Mistral-Small-2409 and the
// wider derivative population; Nemo is the outlier, not the rule.
static void test_detect_mistral_variants(tokenizer *t) {
    // mistralai/Mistral-7B-Instruct-v0.1 and -v0.2 (identical templates)
    const char *v1 =
        "{%- if message['role'] == 'user' %}\n"
        "    {%- if loop.first and system_message is defined %}\n"
        "        {{- ' [INST] ' + system_message + '\\n\\n'"
        " + message['content'] + ' [/INST]' }}\n"
        "    {%- else %}\n"
        "        {{- ' [INST] ' + message['content'] + ' [/INST]' }}\n"
        "    {%- endif %}\n"
        "{%- endif %}";
    // mistralai/Mistral-7B-Instruct-v0.3 and Mistral-Small-Instruct-2409
    const char *v3 =
        "{%- if loop.last and system_message is defined %}\n"
        "    {{- \"[INST] \" + system_message + \"\\n\\n\""
        " + message[\"content\"] + \"[/INST]\" }}\n"
        "{%- else %}\n"
        "    {{- \"[INST] \" + message[\"content\"] + \"[/INST]\" }}\n"
        "{%- endif %}";
    // mistralai/Mistral-Nemo-Instruct-2407
    const char *nemo =
        "{%- if loop.last and system_message is defined %}\n"
        "    {{- \"[INST]\" + system_message + \"\\n\\n\""
        " + message[\"content\"] + \"[/INST]\" }}\n"
        "{%- else %}\n"
        "    {{- \"[INST]\" + message[\"content\"] + \"[/INST]\" }}\n"
        "{%- endif %}";

    assert(template_detect(v1, t) == TMPL_MISTRAL_V1);
    assert(template_detect(v3, t) == TMPL_MISTRAL);
    assert(template_detect(nemo, t) == TMPL_MISTRAL_NEMO);

    // A Mistral-shaped template this build has never seen renders the v0.3
    // form rather than guessing: that is the population, and it is also what
    // `--chat-template mistral` selects.
    const char *unknown =
        "{{ bos_token }}{% for m in messages %}"
        "{{ '[INST] ' + m['content'] + '[/INST]' }}{% endfor %}";
    assert(template_detect(unknown, t) == TMPL_MISTRAL);

    // llama-2 keeps its own path: <<SYS>> is still what splits the families,
    // and llama-2's template also writes ' [/INST]' with a leading space, so
    // the variant predicate must never be reached for it.
    const char *llama2 =
        "{% if messages[0]['role'] == 'system' %}[INST] <<SYS>>\n"
        "{{ messages[0]['content'] }}\n<</SYS>>\n\n{% endif %}"
        "{{ content + ' [/INST]' }}";
    assert(template_detect(llama2, t) == TMPL_LLAMA2);
}

// Every expected string below was produced by rendering the checkpoint's OWN
// chat_template through jinja with transformers' semantics (trim_blocks and
// lstrip_blocks on), then removing the leading BOS -- which runner never
// spells into a template because the tokenizer prepends it at encode time.
// They are not derived from runner's own output; that is the mistake this
// family's four-year-old rendering was.
static void test_render_mistral_v1(void) {
    char out[512];
    const chat_msg user[] = { CHAT_MSG("user", "HI") };
    const chat_msg sys_user[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI") };
    const chat_msg turns[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "U1"),
                               CHAT_MSG("assistant", "A1"), CHAT_MSG("user", "U2") };

    render_messages(TMPL_MISTRAL_V1, user, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, " [INST] HI [/INST]") == 0);

    // system text leads the FIRST user turn in this form
    render_messages(TMPL_MISTRAL_V1, sys_user, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, " [INST] SYS\n\nHI [/INST]") == 0);

    render_messages(TMPL_MISTRAL_V1, turns, 4, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, " [INST] SYS\n\nU1 [/INST] A1</s> [INST] U2 [/INST]")
           == 0);
}

static void test_render_mistral_v3(void) {
    char out[512];
    const chat_msg user[] = { CHAT_MSG("user", "HI") };
    const chat_msg sys_user[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI") };
    const chat_msg turns[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "U1"),
                               CHAT_MSG("assistant", "A1"), CHAT_MSG("user", "U2") };

    render_messages(TMPL_MISTRAL, user, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] HI[/INST]") == 0);

    render_messages(TMPL_MISTRAL, sys_user, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] SYS\n\nHI[/INST]") == 0);

    // and here is the difference that is not whitespace: the system text goes
    // to the LAST user turn, not the first
    render_messages(TMPL_MISTRAL, turns, 4, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] U1[/INST] A1</s>[INST] SYS\n\nU2[/INST]") == 0);

    // the assistant turn is ' ' + content|trim + eos in this form, so an empty
    // one is a bare ' </s>' and a padded one loses its padding
    const chat_msg empty[] = { CHAT_MSG("user", "U1"), CHAT_MSG("assistant", ""),
                               CHAT_MSG("user", "U2") };
    render_messages(TMPL_MISTRAL, empty, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] U1[/INST] </s>[INST] U2[/INST]") == 0);

    const chat_msg padded[] = { CHAT_MSG("user", "U1"), CHAT_MSG("assistant", "  A1  "),
                                CHAT_MSG("user", "U2") };
    render_messages(TMPL_MISTRAL, padded, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] U1[/INST] A1</s>[INST] U2[/INST]") == 0);
}

static void test_render_mistral_nemo(void) {
    char out[512];
    const chat_msg user[] = { CHAT_MSG("user", "HI") };
    const chat_msg turns[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "U1"),
                               CHAT_MSG("assistant", "A1"), CHAT_MSG("user", "U2") };

    render_messages(TMPL_MISTRAL_NEMO, user, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST]HI[/INST]") == 0);

    render_messages(TMPL_MISTRAL_NEMO, turns, 4, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST]U1[/INST]A1</s>[INST]SYS\n\nU2[/INST]") == 0);

    // Nemo does NOT trim the assistant turn -- v0.3 does. Same conversation,
    // two different byte strings, which is the whole reason the variants are
    // separate renderers rather than one with a spacing switch.
    const chat_msg padded[] = { CHAT_MSG("user", "U1"), CHAT_MSG("assistant", "  A1  "),
                                CHAT_MSG("user", "U2") };
    render_messages(TMPL_MISTRAL_NEMO, padded, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST]U1[/INST]  A1  </s>[INST]U2[/INST]") == 0);
}

// The one place runner deliberately does NOT follow the v0.3 and Nemo
// references. Their fold is `loop.last`: the system text is attached only when
// the LAST message is a user turn, so a conversation ending in an assistant
// turn -- a prefill or continuation request -- renders with the caller's
// system prompt silently discarded. Verified against both templates on
// 2026-08-14: [system, user, assistant] renders '[INST] U1[/INST] A1</s>',
// with no SYS anywhere.
//
// Runner attaches it to the last USER turn instead. Every conversation that
// ends with a user turn -- which is every generation request -- renders
// byte-identically to the reference; only the prefill shape differs, and it
// differs by keeping a system prompt the caller sent rather than dropping it.
static void test_render_mistral_keeps_system_on_a_prefill(void) {
    const chat_msg msgs[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "U1"),
                              CHAT_MSG("assistant", "A1") };
    char out[512];

    render_messages(TMPL_MISTRAL, msgs, 3, false, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST] SYS\n\nU1[/INST] A1</s>") == 0);
    render_messages(TMPL_MISTRAL_NEMO, msgs, 3, false, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "[INST]SYS\n\nU1[/INST]A1</s>") == 0);
}

// phi3 uses zephyr's <|role|> framing but terminates turns with <|end|>
// rather than </s>, so the terminator is what tells them apart.
// Trinity Nano's ChatML wraps the assistant span in UNTRIMMED generation
// tags, which leave a blank line after the header and after the turn (read
// as transformers reads them); a trimmed tag is plain ChatML. The generation
// prompt and every other turn are chatml's.
static void test_trinity_blank_lines(void) {
    assert(template_detect("<|im_start|>{{ x }}\n    {% generation %}\n", NULL) == TMPL_TRINITY);
    assert(template_detect("<|im_start|>{%- generation %}", NULL) == TMPL_CHATML);
    assert(template_from_name("trinity") == TMPL_TRINITY);
    assert(!strcmp(template_name(TMPL_TRINITY), "trinity"));
    const chat_msg hist[] = {
        CHAT_MSG("system", "S"), CHAT_MSG("user", "Q1"),
        CHAT_MSG("assistant", "A1"), CHAT_MSG("user", "Q2"),
    };
    char out[2048];
    render_messages(TMPL_TRINITY, hist, 4, true, THINK_DEFAULT, out, sizeof out);
    assert(!strcmp(out, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n"
                        "<|im_start|>assistant\n\nA1<|im_end|>\n\n"
                        "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n"));
    char plain[2048];
    render_messages(TMPL_CHATML, hist, 4, true, THINK_DEFAULT, plain, sizeof plain);
    assert(!strstr(plain, "assistant\n\n"));
}

// R2.4.8: one table holds every family and its name, read both ways. Every family has a name of its own,
// the flag gives it back, and the fallback's name is refused (it is detection's answer, not a choice).
// The anchors are names users type, from the manual's --chat-template list.
static void test_every_family_name_round_trips(void) {
    for (int t = 0; t < TMPL_COUNT; t++) {
        const char *n = template_name(t);
        assert(n && *n);
        assert(t == TMPL_RAW || strcmp(n, "raw") != 0);   // a family the table lost would read back as raw
        if (t == TMPL_LLAMA2_FALLBACK) assert(template_from_name(n) == -1);
        else assert(template_from_name(n) == t);
        for (int u = 0; u < t; u++) assert(strcmp(n, template_name(u)) != 0);
    }
    assert(!strcmp(template_name(TMPL_LLAMA2_FALLBACK), "llama2-fallback"));
    assert(!strcmp(template_name(-1), "raw") && !strcmp(template_name(TMPL_COUNT), "raw"));
    assert(template_from_name("no-such-family") == -1);
    assert(template_from_name("chatml") == TMPL_CHATML);
    assert(template_from_name("mistral-nemo") == TMPL_MISTRAL_NEMO);
    assert(template_from_name("k2-horizon") == TMPL_K2H);
    assert(template_from_name("gemma4-mainline") == TMPL_GEMMA4_MAINLINE);
}

static void test_detect_zephyr_vs_phi3(tokenizer *t) {
    const char *zephyr = "{{'<|user|>\n' + message['content'] + '</s>\n'}}";
    const char *phi3   = "{{'<|user|>\n' + message['content'] + '<|end|>\n'}}";
    assert(template_detect(zephyr, t) == TMPL_ZEPHYR);
    assert(template_detect(phi3, t) == TMPL_PHI3);

    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    render_messages(TMPL_PHI3, msgs, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|user|>\nHI<|end|>\n<|assistant|>\n") == 0);
}

// Phi-3's reference closes an un-prompted render with the eos token:
//
//   {% if add_generation_prompt %}{{ '<|assistant|>\n' }}
//   {% else %}{{ eos_token }}{% endif %}
//
// -- microsoft/Phi-3.5-mini-instruct tokenizer_config.json, whose eos_token is
// '<|endoftext|>'. Runner emitted nothing in the else branch, so a render with
// add_assistant=false stopped one token short of the reference.
//
// Reachability, stated plainly rather than inflated: every HTTP path renders
// with add_assistant=true, so no server request takes this branch today. It is
// reachable through render_messages(), which template.h publishes, and through
// the conformance gate's *-nogen rows. A published renderer that renders the
// wrong bytes is a bug at whatever severity.
//
// Zephyr shares the <|role|> framing but NOT this branch: its reference emits
// the generation prompt inside the loop and nothing at all otherwise
// (HuggingFaceH4/zephyr-7b-beta), so the assertion below pins them apart.
static void test_phi3_without_generation_prompt_ends_with_eos(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO") };
    char out[512];

    render_messages(TMPL_PHI3, msgs, 2, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|user|>\nHI<|end|>\n"
                       "<|assistant|>\nYO<|end|>\n"
                       "<|endoftext|>") == 0);

    // with the generation prompt, nothing changes
    render_messages(TMPL_PHI3, msgs, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|user|>\nHI<|end|>\n"
                       "<|assistant|>\nYO<|end|>\n"
                       "<|assistant|>\n") == 0);

    render_messages(TMPL_ZEPHYR, msgs, 2, false, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "<|user|>\nHI</s>\n<|assistant|>\nYO</s>\n") == 0);
}

// Apertus (Swiss AI) frames turns with <|role_start|>...<|role_end|>. The
// prefix "<|user_start|>" contains no substring the other families key on, but
// detection order still matters: the Apertus vocabulary inherits Mistral's
// [/INST] tokens, so anything that reached the [INST] branch or the tok_find
// fallback would come back TMPL_MISTRAL or TMPL_LLAMA2.
//
// Ground truth for the rendering is the model's own chat_template.jinja
// rendered by jinja2 (swiss-ai/Apertus-8B-Instruct-2509).
static void test_detect_and_render_apertus(tokenizer *t) {
    const char *apertus =
        "{%- set user_token = '<|user_start|>' -%}"
        "{%- set end_user_token = '<|user_end|>' -%}"
        "{%- set assistant_token = '<|assistant_start|>' -%}"
        "{%- set end_assistant_token = '<|assistant_end|>' -%}";
    assert(template_detect(apertus, t) == TMPL_APERTUS);

    // The reference template always emits the developer block; with thinking
    // and tools off it is this exact constant.
    const chat_msg msgs[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "YO"), CHAT_MSG("user", "BYE"),
    };
    char out[1024];
    render_messages(TMPL_APERTUS, msgs, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|system_start|>SYS<|system_end|>"
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>HI<|user_end|>"
        "<|assistant_start|>YO<|assistant_end|>"
        "<|user_start|>BYE<|user_end|>"
        "<|assistant_start|>") == 0);
}

// With no system message the reference template substitutes a default one that
// embeds strftime_now('%Y-%m-%d') -- a live date. Runner omits it, exactly as
// it already omits Llama-3.2's "Cutting Knowledge Date" header, and emits the
// developer block so the turn framing still matches.
static void test_render_apertus_without_system(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    render_messages(TMPL_APERTUS, msgs, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>HI<|user_end|>"
        "<|assistant_start|>") == 0);
}

// Two adjacent assistant messages are ONE assistant turn in this family, not
// two. The reference tracks `ns.in_assistant` and emits <|assistant_start|>
// only when it is false, closing with <|assistant_end|> at the next user turn
// or the end of the conversation:
//
//   {%- elif message.role == 'assistant' -%}
//       {%- if not ns.in_assistant -%}
//           {{ assistant_token }}
//           {%- set ns.in_assistant = true -%}
//       {%- endif -%}
//
// so the two contents are CONCATENATED with no separator between them.
// Expected bytes below are what swiss-ai/Apertus-8B-Instruct-2509's
// chat_template.jinja renders through jinja2 for these conversations, minus
// the two documented runner omissions (BOS, and the default system message
// carrying strftime_now()) -- not what runner produced.
static void test_apertus_consecutive_assistant(void) {
    char out[1024];
    const char *dev = "<|developer_start|>Deliberation: disabled\n"
                      "Tool Capabilities: disabled<|developer_end|>";
    char want[1024];

    // mid-conversation: one turn, contents concatenated, closed by the user
    const chat_msg mid[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "YO"), CHAT_MSG("assistant", "AND"), CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_APERTUS, mid, 5, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof(want), "<|system_start|>SYS<|system_end|>%s"
             "<|user_start|>HI<|user_end|>"
             "<|assistant_start|>YOAND<|assistant_end|>"
             "<|user_start|>BYE<|user_end|><|assistant_start|>", dev);
    assert(strcmp(out, want) == 0);

    // three in a row collapse just as two do
    const chat_msg three[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO"),
        CHAT_MSG("assistant", "AND"), CHAT_MSG("assistant", "ALSO"), CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_APERTUS, three, 6, true, THINK_DEFAULT, out,
                    sizeof(out));
    snprintf(want, sizeof(want), "<|system_start|>SYS<|system_end|>%s"
             "<|user_start|>HI<|user_end|>"
             "<|assistant_start|>YOANDALSO<|assistant_end|>"
             "<|user_start|>BYE<|user_end|><|assistant_start|>", dev);
    assert(strcmp(out, want) == 0);

    // trailing: the merged turn still CLOSES, and the generation prompt opens
    // the next one -- the reference's end-of-loop `{%- if ns.in_assistant ...`
    const chat_msg trail[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "YO"), CHAT_MSG("assistant", "AND"),
    };
    render_messages(TMPL_APERTUS, trail, 4, true, THINK_DEFAULT, out,
                    sizeof(out));
    snprintf(want, sizeof(want), "<|system_start|>SYS<|system_end|>%s"
             "<|user_start|>HI<|user_end|>"
             "<|assistant_start|>YOAND<|assistant_end|><|assistant_start|>",
             dev);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_APERTUS, trail, 4, false, THINK_DEFAULT, out,
                    sizeof(out));
    snprintf(want, sizeof(want), "<|system_start|>SYS<|system_end|>%s"
             "<|user_start|>HI<|user_end|>"
             "<|assistant_start|>YOAND<|assistant_end|>", dev);
    assert(strcmp(out, want) == 0);

    // ...and consecutive USER turns are NOT merged: the reference has no
    // in_user state, so each one is its own <|user_start|>...<|user_end|>.
    const chat_msg uu[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"), CHAT_MSG("user", "AGAIN"),
    };
    render_messages(TMPL_APERTUS, uu, 3, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof(want), "<|system_start|>SYS<|system_end|>%s"
             "<|user_start|>HI<|user_end|><|user_start|>AGAIN<|user_end|>"
             "<|assistant_start|>", dev);
    assert(strcmp(out, want) == 0);
}

// Apertus tool ground truth is swiss-ai/Apertus-8B-Instruct-2509's
// chat_template.jinja at b946d40447b2b597999b9c86d44bee0b452c919f,
// fetched 2026-08-21. Unlike the generic Runner protocol, the reference puts
// TypeScript declarations in the
// developer block, uses <|tools_prefix|>/<|tools_suffix|> for assistant calls,
// and appends a raw bracketed result list inside that same assistant turn.
static void test_apertus_tool_turns(void) {
    const char *tool_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get the current weather for a city.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"city\":{\"type\":\"string\",\"description\":\"City name.\"}},"
        "\"required\":[\"city\"]}}}]";
    const char *call_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\": \\\"Oslo\\\"}\"}}]";
    jv *tools = json_parse(tool_src, strlen(tool_src));
    jv *calls = json_parse(call_src, strlen(call_src));
    assert(tools != NULL && calls != NULL);

    // Declared tools replace the disabled literal with render_tools(tools).
    const chat_msg declared[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "Weather in Oslo?"),
    };
    char out[4096];
    render_messages_with_tools(TMPL_APERTUS, declared, 2, true,
                               THINK_DEFAULT, tools, out, sizeof(out));
    assert(strcmp(out,
        "<|system_start|>SYS<|system_end|>"
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities:\n"
        "// Get the current weather for a city.\n"
        "type get_weather = (_: {\n"
        "// City name.\n"
        "city: string\n"
        "}) => any;<|developer_end|>"
        "<|user_start|>Weather in Oslo?<|user_end|>"
        "<|assistant_start|>") == 0);

    // Calls use Apertus's own markers and preserve the JSON argument string.
    sbuf call = {0};
    assistant_calls_render(TMPL_APERTUS, NULL, calls, &call, NULL);
    assert(call.s != NULL);
    assert(strcmp(call.s,
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|>") == 0);

    // A result has no role tokens of its own. It is a list appended inside the
    // assistant turn that made the call, then the completed turn closes.
    const chat_msg result[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("assistant", call.s),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
    };
    render_messages(TMPL_APERTUS, result, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>Weather in Oslo?<|user_end|>"
        "<|assistant_start|>"
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|>[{\"temp_c\": -3}]"
        "<|assistant_end|><|assistant_start|>") == 0);

    // In a text+calls turn the text precedes the call with no invented
    // separator. After the result, a later assistant message continues the
    // same open turn; this is the tool-aware widening marked in template.c.
    sbuf spoke = {0};
    assistant_calls_render(TMPL_APERTUS, "Let me look that up.", calls,
                           &spoke, NULL);
    assert(spoke.s != NULL);
    const chat_msg text_calls[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("assistant", spoke.s),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
        CHAT_MSG("assistant", "It is -3 C in Oslo."),
        CHAT_MSG("user", "Coat?"),
    };
    render_messages(TMPL_APERTUS, text_calls, 5, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>Weather in Oslo?<|user_end|>"
        "<|assistant_start|>Let me look that up."
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|>[{\"temp_c\": -3}]It is -3 C in Oslo."
        "<|assistant_end|><|user_start|>Coat?<|user_end|>"
        "<|assistant_start|>") == 0);

    free(spoke.s);
    free(call.s);
    jv_free(calls);
    jv_free(tools);
}

// Apertus v1.5 (swiss-ai/Apertus-v1.5-8B chat_template.jinja at 1519de0a):
// 2509's framing, with each tool result list between <|tool_output_start|>
// and <|tool_output_end|> where 2509 writes `[` and `]`; results still joined
// by ", ". The token in the template selects the variant; 2509's has none.
static void test_apertus15_tool_outputs(tokenizer *t) {
    const char *v15 =
        "{%- set assistant_token = '<|assistant_start|>' -%}"
        "{%- set tool_output_start_token = '<|tool_output_start|>' -%}"
        "{%- set tool_output_end_token = '<|tool_output_end|>' -%}";
    const char *v2509 = "{%- set assistant_token = '<|assistant_start|>' -%}";
    assert(template_detect(v15, t) == TMPL_APERTUS15);
    assert(template_detect(v2509, t) == TMPL_APERTUS);
    assert(tmpl_apertus(TMPL_APERTUS) && tmpl_apertus(TMPL_APERTUS15));
    assert(template_from_name("apertus15") == TMPL_APERTUS15);
    assert(!strcmp(template_name(TMPL_APERTUS15), "apertus15"));

    const char *call_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\": \\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(call_src, strlen(call_src));
    assert(calls != NULL);
    sbuf call = {0};
    assistant_calls_render(TMPL_APERTUS15, NULL, calls, &call, NULL);
    assert(call.s != NULL);
    assert(strcmp(call.s,
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|>") == 0);

    char out[4096];
    const chat_msg result[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("assistant", call.s),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
    };
    render_messages(TMPL_APERTUS15, result, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>Weather in Oslo?<|user_end|>"
        "<|assistant_start|>"
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|><|tool_output_start|>{\"temp_c\": -3}<|tool_output_end|>"
        "<|assistant_end|><|assistant_start|>") == 0);

    // two results in one list, then the reply continues the open turn
    const chat_msg two[] = {
        CHAT_MSG("user", "Weather in Oslo and Bergen?"),
        CHAT_MSG("assistant", call.s),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
        CHAT_MSG("tool", "{\"temp_c\": 4}"),
        CHAT_MSG("assistant", "Cold in Oslo, mild in Bergen."),
        CHAT_MSG("user", "Coat?"),
    };
    render_messages(TMPL_APERTUS15, two, 6, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|developer_start|>Deliberation: disabled\n"
        "Tool Capabilities: disabled<|developer_end|>"
        "<|user_start|>Weather in Oslo and Bergen?<|user_end|>"
        "<|assistant_start|>"
        "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Oslo\"}}]"
        "<|tools_suffix|><|tool_output_start|>{\"temp_c\": -3}, {\"temp_c\": 4}"
        "<|tool_output_end|>Cold in Oslo, mild in Bergen."
        "<|assistant_end|><|user_start|>Coat?<|user_end|>"
        "<|assistant_start|>") == 0);

    // the same turns under 2509's renderer keep the bracketed list
    render_messages(TMPL_APERTUS, result, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out, "<|tools_suffix|>[{\"temp_c\": -3}]<|assistant_end|>") != NULL);

    free(call.s);
    jv_free(calls);
}

static void test_detect_by_marker(tokenizer *t) {
    assert(template_detect("<|im_start|>system", t) == TMPL_CHATML);
    assert(template_detect("<|start_header_id|>system<|end_header_id|>", t) == TMPL_LLAMA3);
    assert(template_detect("<start_of_turn>user", t) == TMPL_GEMMA);
    assert(template_detect("<|user|>", t) == TMPL_ZEPHYR);
}

static void test_detect_and_render_ornith(tokenizer *t) {
    const char *ornith =
        "{% if tools %}<tools>{% endif %}"
        "<tool_call>\\n<function=example_function_name>"
        "{% if add_generation_prompt %}<think>\\n{% endif %}"
        "<|im_start|>";
    assert(template_detect(ornith, t) == TMPL_ORNITH);

    const chat_msg msgs[] = {
        CHAT_MSG("system", "SYS"),
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "<think>\nPLAN\n</think>\n\nANSWER"),
    };
    char out[1024];
    render_messages(TMPL_ORNITH, msgs, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|im_start|>system\nSYS<|im_end|>\n"
        "<|im_start|>user\nHI<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nPLAN\n</think>\n\nANSWER<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n") == 0);
}

// enable_thinking=false is a request NOT to reason, and the ornith reference
// answers it with an ALREADY-CLOSED thought block:
//
//   {%- if add_generation_prompt %}
//       {{- '<|im_start|>assistant\n' }}
//       {%- if enable_thinking is defined and enable_thinking is false %}
//           {{- '<think>\n\n</think>\n\n' }}
//       {%- else %}
//           {{- '<think>\n' }}
//       {%- endif %}
//   {%- endif %}
//
// (ornith-ai/Ornith-1.0-9B tokenizer_config.json, rendered through jinja2 with
// transformers' trim_blocks/lstrip_blocks; the same three renders are the
// ornith/think-on and ornith/think-off rows of the conformance gate.)
//
// Runner used to emit the OPEN block in every mode, so a caller asking for no
// reasoning got the exact construct that starts it. Both other modes are
// asserted too: the reference's `else` covers THINK_ON *and* the undefined
// case, so neither may grow a closed block.
static void test_ornith_thinking_off_closes_the_thought_block(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    const char *head = "<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n";

    render_messages(TMPL_ORNITH, msgs, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);

    char open_block[512];
    snprintf(open_block, sizeof(open_block), "%s<think>\n", head);
    render_messages(TMPL_ORNITH, msgs, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, open_block) == 0);
    render_messages(TMPL_ORNITH, msgs, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, open_block) == 0);

    // no generation prompt: no thought block in any mode
    render_messages(TMPL_ORNITH, msgs, 1, false, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n") == 0);
}

typedef struct { char reason[128], content[128]; int nr, nc; } split_capture;

static int capture_split(void *ud, int reasoning, const char *bytes, int n) {
    split_capture *c = ud;
    char *dst = reasoning ? c->reason : c->content;
    int *len = reasoning ? &c->nr : &c->nc;
    memcpy(dst + *len, bytes, n);
    *len += n;
    dst[*len] = 0;
    return 0;
}

static void test_ornith_split_starts_inside_prompted_think(void) {
    think_split split;
    split_capture got = {0};
    think_init_reasoning(&split, "<think>", "</think>");
    const char *generated = "Thinking Process:</think>answer";
    think_feed(&split, generated, strlen(generated), capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "Thinking Process:"));
    assert(!strcmp(got.content, "answer"));
    think_free(&split);
}

// The newlines at </think> are framing. The publishers' templates read a turn
// back with them stripped: Qwen/Qwen3.5-35B-A3B chat_template.jinja lines
// 95-96, `content.split('</think>')[0].rstrip('\n')` for the reasoning and
// `content.split('</think>')[-1].lstrip('\n')` for the answer (Qwen3-8B lines
// 39-40, the same); Qwen/Qwen3.8-27B line 103 and its reasoning line apply
// `|trim`. With trim_nl the split returns what those templates read: no
// trailing newline on the reasoning, no leading blank line on the content.
// Measured on Hemmingway-1.5 (qwen35, the 3.8 template) on 2026-11-01:
// reasoning_content ended "\n" and content began "\n\n".
static void test_think_close_newlines_are_framing(void) {
    const char *generated = "Paris is the capital.\n\nOne sentence.\n</think>\n\n"
                            "The capital of France is Paris.\nDone.";
    for (int bytewise = 0; bytewise < 2; bytewise++) {
        think_split split;
        split_capture got = {0};
        think_init_reasoning(&split, "<think>", "</think>");
        think_trim_newlines(&split, true);
        if (bytewise)
            for (size_t i = 0; i < strlen(generated); i++)
                think_feed(&split, generated + i, 1, capture_split, &got);
        else
            think_feed(&split, generated, strlen(generated), capture_split, &got);
        think_finish(&split, capture_split, &got);
        // newlines inside either part are text and stay
        assert(!strcmp(got.reason, "Paris is the capital.\n\nOne sentence."));
        assert(!strcmp(got.content, "The capital of France is Paris.\nDone."));
        think_free(&split);
    }
    // only newlines after the close: no content, not a stray blank line
    think_split split;
    split_capture got = {0};
    think_init_reasoning(&split, "<think>", "</think>");
    think_trim_newlines(&split, true);
    const char *empty = "r\n</think>\n\n";
    think_feed(&split, empty, strlen(empty), capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "r") && got.nc == 0);
    think_free(&split);
    // without trim_nl (every other family) the bytes pass as they came
    split_capture raw = {0};
    think_init_reasoning(&split, "<think>", "</think>");
    think_feed(&split, generated, strlen(generated), capture_split, &raw);
    think_finish(&split, capture_split, &raw);
    assert(!strcmp(raw.reason, "Paris is the capital.\n\nOne sentence.\n"));
    assert(!strcmp(raw.content, "\n\nThe capital of France is Paris.\nDone."));
    think_free(&split);
    // an unclosed reasoning keeps its trailing newline: no close, no framing
    split_capture open = {0};
    think_init_reasoning(&split, "<think>", "</think>");
    think_trim_newlines(&split, true);
    think_feed(&split, "cut off\n", 8, capture_split, &open);
    think_finish(&split, capture_split, &open);
    assert(!strcmp(open.reason, "cut off\n") && open.nc == 0);
    think_free(&split);
}

// Constrained flow: reasoning bytes arrive freely, the <|eom|> control that
// really ends the turn decodes to no bytes, so engine.c's
// constraint_finish_think feeds the literal close to the splitter itself.
// The splitter only has to flip on that synthetic feed; the payload machine
// owns everything after it.
static void test_muse_split_closes_on_fed_reasoning_boundary(void) {
    think_split split;
    split_capture got = {0};
    think_init_reasoning(&split, " to=self", "assistant to=user");
    const char *reasoning = "compute 17*23";
    for (size_t i = 0; i < strlen(reasoning); i++)
        think_feed(&split, reasoning + i, 1, capture_split, &got);
    const char *fed_close = "assistant to=user"; // constraint_finish_think
    think_feed(&split, fed_close, strlen(fed_close), capture_split, &got);
    const char *payload = "record_conclusion<|message|><atem:invoke>";
    for (size_t i = 0; i < strlen(payload); i++)
        think_feed(&split, payload + i, 1, capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "compute 17*23"));
    assert(!strcmp(got.content,
                   "record_conclusion<|message|><atem:invoke>"));
    think_free(&split);
}

// Unconstrained plain chat, the shape the real model emits at temp 0:
// ` to=self` THINKING `<|eom|><|start|>` decode to nothing around the
// literal `assistant to=user`, then the answer. The full close string must
// be consumed so no recipient residue reaches content and no `assistant`
// tail sticks to reasoning (both leaked when the close was narrowed to
// ` to=`; measured live 2026-08-11, content came back as "user391").
static void test_muse_plain_thinking_close_leaves_no_recipient_residue(void) {
    think_split split;
    split_capture got = {0};
    think_init(&split, " to=self", "assistant to=user");
    const char *generated = " to=selfSeventeen times 23 is 391."
                            "assistant to=user391";
    for (size_t i = 0; i < strlen(generated); i++)
        think_feed(&split, generated + i, 1, capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "Seventeen times 23 is 391."));
    assert(!strcmp(got.content, "391"));
    think_free(&split);
}


// ---------------------------------------------------------------- Harmony
//
// gpt-oss. Before 2026-08-14 this fell through template_detect's terminal
// fallback to llama2 and was fed [INST]/<<SYS>> markup that appears nowhere
// in its own GGUF; chat ran away and hallucinated [/INST]. These pin the
// rendering, the detection, and the analysis-channel split.

static void test_detect_harmony(tokenizer *t) {
    // <|channel|> + <|return|> is the pair no other family has. muse claims
    // <|start|> + <|eot|>, which Harmony lacks, so the branches cannot collide.
    const char *harmony =
        "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}"
        "<|end|>{%- endfor %}<|start|>assistant<|channel|>analysis<|message|>"
        "...<|return|>";
    assert(template_detect(harmony, t) == TMPL_HARMONY);
    // and the families it must not steal
    const char *muse = "<|start|>assistant to=user<|message|>x<|eot|>";
    assert(template_detect(muse, t) == TMPL_MUSE);
    const char *l3 = "<|start_header_id|>user<|end_header_id|>";
    assert(template_detect(l3, t) == TMPL_LLAMA3);
    const char *granite = "<|start_of_role|>user<|end_of_role|>";
    assert(template_detect(granite, t) == TMPL_GRANITE);
}

// Rendered with openai-harmony 0.0.8 (git abd677f7) through
//
//     Conversation.from_messages([
//         Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
//         Message.from_role_and_content(Role.DEVELOPER,
//             DeveloperContent.new().with_instructions("Be terse.")),
//         ... user / assistant(final) / user ...])
//
// then two documented Runner deltas applied by hand:
//   - the reference's "Current date: <today>" line is omitted, because it is a
//     live wall-clock value that would evict the prefix cache at midnight (see
//     the comment on the Harmony branch in template.c). The "Knowledge cutoff"
//     line beside it is NOT omitted: it is a frozen literal and costs nothing;
//   - the reference stops at the last turn; Runner appends its own primed
//     generation header, `<|channel|>analysis` for THINK_DEFAULT.
// Everything else below is the reference's bytes verbatim. Note in particular
// that `# Valid channels` lists commentary even with no tools declared: the
// reference's channel list is a constant (chat.rs, SystemContent::default),
// not a function of the tool set.
static void test_harmony_render_golden(void) {
    const chat_msg msgs[] = {
        { .role = "system",    .content = "Be terse." },
        { .role = "user",      .content = "What is 2+2?" },
        { .role = "assistant", .content = "4" },
        { .role = "user",      .content = "And 3+3?" },
    };
    char out[4096];
    render_messages(TMPL_HARMONY, msgs, 4, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: medium"
        "\n\n# Valid channels: "
        "analysis, commentary, final. Channel must be included for every "
        "message.<|end|>"
        "<|start|>developer<|message|># Instructions\n\nBe terse.<|end|>"
        "<|start|>user<|message|>What is 2+2?<|end|>"
        "<|start|>assistant<|channel|>final<|message|>4<|end|>"
        "<|start|>user<|message|>And 3+3?<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>") == 0);
}

// The knowledge cutoff is part of the system preamble, and Runner used to drop
// it along with the current date. Those two lines are not the same kind of
// thing. `Current date:` is strftime_now() — a live wall-clock value that would
// change the prompt prefix at midnight and evict the whole prefix cache, so
// Runner omits it (the same call llama3, apertus and muse make). The cutoff is
// a FROZEN string literal: identical on every render, no interpolation, no
// cache cost. Dropping it cost the model a fact it is trained to have and
// bought nothing.
//
// Both references agree on the bytes. openai-harmony 0.0.8 (git abd677f7)
// renders SystemContent.new() with no conversation_start_date as
//
//     ...trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: medium\n\n
//
// (verbatim in its own test-data/test_reasoning_system_message.txt), and the
// `chat_template` in models/gpt-oss-20b-MXFP4.gguf emits the same literal at
// its build_system_message() macro, between the identity line and the
// conditional `Current date:`. Note the separator: identity ends with a SINGLE
// \n now, because the blank line before `Reasoning:` comes from the end of the
// cutoff/date block, not from the identity line.
static void test_harmony_system_turn_carries_the_knowledge_cutoff(void) {
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char out[2048];
    render_messages(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strstr(out,
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\n\n"
        "Reasoning: medium\n\n") != NULL);
    // and the live date stays out: no `Current date:` line, in any year
    assert(strstr(out, "Current date") == NULL);
}

static void test_harmony_render_without_system(void) {
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char out[2048];
    render_messages(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    // no developer turn when the caller supplied no system message
    assert(strstr(out, "<|start|>developer") == NULL);
    assert(strstr(out, "<|start|>user<|message|>hi<|end|>") != NULL);
    assert(strstr(out, "<|start|>assistant") != NULL);
}

// Declaring function tools adds one line to the SYSTEM turn, immediately after
// the channel list. The reference gates it on the conversation containing a
// developer `functions` namespace with at least one tool
// (encoding.rs:175-194, :996-1001), so it is present exactly when Runner has
// tools to render and absent otherwise. Confirmed against openai-harmony
// 0.0.8 (git abd677f7) via DeveloperContent.new().with_function_tools([...]).
static void test_harmony_tools_add_the_commentary_routing_line(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"]}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char with[4096], without[4096];
    render_messages_with_tools(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                               tools, with, sizeof(with));
    render_messages_with_tools(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                               NULL, without, sizeof(without));
    assert(strstr(with,
        "# Valid channels: analysis, commentary, final. Channel must be "
        "included for every message.\nCalls to these tools must go to the "
        "commentary channel: 'functions'.<|end|>") != NULL);
    assert(strstr(without, "Calls to these tools") == NULL);
    jv_free(tools);
}

// Tool requests leave the assistant header bare so the model can choose
// analysis, commentary, or final.
//
// WHICH ORACLE CALL PRODUCED THIS, and why it matters. openai-harmony has TWO
// slots that render an identical `# Tools` namespace, and picking the wrong one
// changes only the POSITION of the block, never a byte inside it:
//
//   SystemContent.new().with_tools(ns)          -> namespace in the SYSTEM turn
//   DeveloperContent.new().with_function_tools  -> namespace in the DEVELOPER turn
//
// The SYSTEM slot is for the model's BUILT-IN tools (browser, python). OpenAI
// function tools — everything Runner ever renders — belong in the DEVELOPER
// slot. An earlier version of this golden was generated through
// SystemContent.with_tools, so it verified the namespace's CONTENTS while
// blessing the wrong POSITION for two releases. The bytes below came from
//
//     Conversation.from_messages([
//         Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
//         Message.from_role_and_content(Role.DEVELOPER,
//             DeveloperContent.new().with_instructions("Be terse.")
//                                   .with_function_tools([get_weather])),
//         Message.from_role_and_content(Role.USER, "Weather in Oslo?")])
//
// rendered by openai-harmony 0.0.8 (git abd677f7) and cross-checked against the
// `chat_template` embedded in models/gpt-oss-20b-MXFP4.gguf, which agrees.
// Two documented Runner deltas are applied by hand: the reference's live
// "Current date:" line is omitted (the frozen "Knowledge cutoff" beside it is
// kept), and Runner appends its own generation header (bare
// `<|start|>assistant` when tools are declared).
static void test_harmony_tool_definitions_golden(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"]}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = {
        { .role = "system", .content = "Be terse." },
        { .role = "user", .content = "Weather in Oslo?" },
    };
    char out[4096];
    render_messages_with_tools(TMPL_HARMONY, msgs, 2, true, THINK_DEFAULT,
                               tools, out, sizeof(out));
    assert(strcmp(out,
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: medium"
        "\n\n# Valid channels: "
        "analysis, commentary, final. Channel must be included for every "
        "message.\nCalls to these tools must go to the commentary channel: "
        "'functions'.<|end|>"
        "<|start|>developer<|message|># Instructions\n\nBe terse.\n\n"
        "# Tools\n\n## functions\n\n"
        "namespace functions {\n\n// Get weather\n"
        "type get_weather = (_: {\ncity: string,\n}) => any;\n\n"
        "} // namespace functions<|end|>"
        "<|start|>user<|message|>Weather in Oslo?<|end|>"
        "<|start|>assistant") == 0);
    jv_free(tools);
}

// The developer turn exists for EITHER half of its content. Runner used to emit
// one only for a caller system message, so tools with no system message had
// nowhere left to go once the namespace moved off the system turn. The
// reference emits `# Tools` alone, with no `# Instructions` heading and no
// leading blank line; the GGUF jinja agrees (`{%- if developer_message or
// tools %}`). Bytes from openai-harmony 0.0.8 (git abd677f7),
// DeveloperContent.new().with_function_tools([get_weather]) and no
// .with_instructions(), minus the live current-date line and plus Runner's
// generation header.
static void test_harmony_tools_without_instructions_still_get_a_developer_turn(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"]}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char out[4096];
    render_messages_with_tools(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                               tools, out, sizeof(out));
    assert(strcmp(out,
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: medium"
        "\n\n# Valid channels: "
        "analysis, commentary, final. Channel must be included for every "
        "message.\nCalls to these tools must go to the commentary channel: "
        "'functions'.<|end|>"
        "<|start|>developer<|message|># Tools\n\n## functions\n\n"
        "namespace functions {\n\n// Get weather\n"
        "type get_weather = (_: {\ncity: string,\n}) => any;\n\n"
        "} // namespace functions<|end|>"
        "<|start|>user<|message|>hi<|end|>"
        "<|start|>assistant") == 0);
    jv_free(tools);
}

// Every caller system message lands in ONE developer turn, in order, joined by
// a blank line — and that turn sits directly after the system preamble even
// when a system message arrived late in the list. Both the reference and the
// GGUF jinja put developer content in exactly one turn in exactly that
// position, and the tool namespace has to append to the same turn, so a second
// developer turn opened mid-history would leave the namespace with two possible
// homes. The instruction bytes match openai-harmony 0.0.8 (git abd677f7)
// rendered from DeveloperContent.new().with_instructions("Be terse.\n\nBe
// kind."), which is what folding two messages produces.
static void test_harmony_folds_every_system_message_into_one_developer_turn(void) {
    const chat_msg msgs[] = {
        { .role = "system", .content = "Be terse." },
        { .role = "user",   .content = "hi" },
        { .role = "system", .content = "Be kind." },
    };
    char out[4096];
    render_messages(TMPL_HARMONY, msgs, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strstr(out,
        "message.<|end|>"
        "<|start|>developer<|message|># Instructions\n\nBe terse.\n\n"
        "Be kind.<|end|>"
        "<|start|>user<|message|>hi<|end|>") != NULL);
    // exactly one developer turn, not one per system message
    const char *first = strstr(out, "<|start|>developer");
    assert(first != NULL);
    assert(strstr(first + 1, "<|start|>developer") == NULL);
}

// The TypeScript inside `namespace functions` is the tool-calling half of the
// prompt contract, so the schema renderer gets golden coverage per branch.
// Every expected block below was taken from the pinned protocol oracle
// (openai-harmony abd677f7, `Encoding::json_schema_to_typescript`) by
// rendering the same tool through the reference encoder, unless the test says
// otherwise in its own comment.
static void assert_harmony_tool_ts(const char *tools_json, const char *want) {
    jv *tools = json_parse(tools_json, strlen(tools_json));
    assert(tools != NULL);
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char out[8192];
    render_messages_with_tools(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT,
                               tools, out, sizeof(out));
    if (!strstr(out, want)) {
        fprintf(stderr, "harmony schema mismatch\n--- want ---\n%s\n"
                        "--- got ---\n%s\n", want, out);
        assert(!"harmony tool namespace mismatch");
    }
    jv_free(tools);
}

// Scalar types collapse to TypeScript's three: integer and number both become
// number, and every type name the reference does not spell — "null" and any
// unknown name alike — becomes any, not a literal null.
static void test_harmony_schema_scalar_branches(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"scalars\","
        "\"description\":\"Scalar kinds\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"i\":{\"type\":\"integer\"},\"n\":{\"type\":\"number\"},"
        "\"b\":{\"type\":\"boolean\"},\"z\":{\"type\":\"null\"},"
        "\"u\":{\"type\":\"widget\"}},"
        "\"required\":[\"i\",\"n\",\"b\",\"z\",\"u\"]}}}]",
        "namespace functions {\n\n// Scalar kinds\n"
        "type scalars = (_: {\n"
        "i: number,\n"
        "n: number,\n"
        "b: boolean,\n"
        "z: any,\n"
        "u: any,\n"
        "}) => any;\n\n} // namespace functions");
}

// Enums become string-literal unions; an array becomes `T[]` and, with no
// items schema to name, `Array<any>`. Element types nest, so an array of
// objects carries the object's own indentation into the `[]` suffix. Only the
// string alternatives of an enum are offered, and an enum with none left to
// offer degrades to plain string rather than to an empty type.
static void test_harmony_schema_enum_and_array_branches(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"arrs\","
        "\"description\":\"Enums and arrays\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{"
        "\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]},"
        "\"mixed\":{\"type\":\"string\",\"enum\":[\"a\",1]},"
        "\"nums\":{\"type\":\"string\",\"enum\":[1,2]},"
        "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},"
        "\"bag\":{\"type\":\"array\"},"
        "\"mat\":{\"type\":\"array\",\"items\":{\"type\":\"array\","
        "\"items\":{\"type\":\"integer\"}}},"
        "\"rows\":{\"type\":\"array\",\"items\":{\"type\":\"object\","
        "\"properties\":{\"id\":{\"type\":\"integer\"}},\"required\":[\"id\"]}}},"
        "\"required\":[\"unit\"]}}}]",
        "namespace functions {\n\n// Enums and arrays\n"
        "type arrs = (_: {\n"
        "unit: \"celsius\" | \"fahrenheit\",\n"
        "mixed?: \"a\",\n"
        "nums?: string,\n"
        "tags?: string[],\n"
        "bag?: Array<any>,\n"
        "mat?: number[][],\n"
        "rows?: {\n"
        "    id: number,\n"
        "    }[],\n"
        "}) => any;\n\n} // namespace functions");
}

// A type given as an array of names is a union of those names. `nullable` adds
// " | null", but only when the type does not already offer null, so "t" below
// stays a two-member union rather than repeating null. Non-string entries in a
// type list are dropped.
static void test_harmony_schema_type_array_and_nullable(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"tan\","
        "\"description\":\"Type arrays and nullable\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"x\":{\"type\":[\"number\",\"string\"]},"
        "\"y\":{\"type\":[\"integer\",\"null\"]},"
        "\"s\":{\"type\":\"string\",\"nullable\":true},"
        "\"t\":{\"type\":[\"string\",\"null\"],\"nullable\":true},"
        "\"e\":{\"type\":[\"string\",7]},"
        "\"z\":{\"type\":[]}},"
        "\"required\":[\"x\"]}}}]",
        "namespace functions {\n\n// Type arrays and nullable\n"
        "type tan = (_: {\n"
        "x: number | string,\n"
        "y?: number | null,\n"
        "s?: string | null,\n"
        "t?: string | null,\n"
        "e?: string,\n"
        "z?: any,\n"
        "}) => any;\n\n} // namespace functions");
}

// Titles, descriptions and examples become comment lines above the property;
// a title is followed by a bare `//` separator, and only string examples are
// listed. A default trails the property. The default of an enum property is
// printed bare because the enum alternatives above it are already quoted.
static void test_harmony_schema_comments_and_defaults(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"cmt\","
        "\"description\":\"Titles descriptions examples defaults\","
        "\"parameters\":{\"type\":\"object\","
        "\"description\":\"The outer object.\",\"properties\":{"
        "\"a\":{\"type\":\"string\",\"title\":\"The A\",\"description\":\"an a\","
        "\"examples\":[\"one\",2,\"two\"]},"
        "\"b\":{\"type\":\"string\",\"default\":\"hi\"},"
        "\"c\":{\"type\":\"integer\",\"default\":7},"
        "\"d\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"],\"default\":\"x\"},"
        "\"e\":{\"type\":\"boolean\",\"default\":false}},"
        "\"required\":[]}}}]",
        "namespace functions {\n\n// Titles descriptions examples defaults\n"
        "type cmt = (_: // The outer object.\n"
        "{\n"
        "// The A\n"
        "//\n"
        "// an a\n"
        "// Examples:\n"
        "// - \"one\"\n"
        "// - \"two\"\n"
        "a?: string,\n"
        "b?: string, // default: \"hi\"\n"
        "c?: number, // default: 7\n"
        "d?: \"x\" | \"y\", // default: x\n"
        "e?: boolean, // default: false\n"
        "}) => any;\n\n} // namespace functions");
}

// Nested objects indent their members by four spaces per level and close on an
// indented brace. An object's own description is emitted twice — once above
// the property name, once after it — because the reference prints it from both
// the property loop and the object branch.
static void test_harmony_schema_nested_objects(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"nest\","
        "\"description\":\"Nested\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"outer\":{\"type\":\"object\","
        "\"description\":\"inner obj\",\"properties\":{"
        "\"deep\":{\"type\":\"object\",\"properties\":{"
        "\"k\":{\"type\":\"string\"}},\"required\":[\"k\"]},"
        "\"flat\":{\"type\":\"string\"}},\"required\":[\"deep\"]}},"
        "\"required\":[\"outer\"]}}}]",
        "namespace functions {\n\n// Nested\n"
        "type nest = (_: {\n"
        "// inner obj\n"
        "outer:     // inner obj\n"
        "{\n"
        "    deep: {\n"
        "        k: string,\n"
        "        },\n"
        "    flat?: string,\n"
        "    },\n"
        "}) => any;\n\n} // namespace functions");
}

// DELIBERATELY MIRRORS A KNOWN UPSTREAM QUIRK — do not "fix" this back.
//
// THE RULE: the TOOL-level description splits into one comment per line.
// EVERY other description or title takes a single "// " prefix and is not
// split. openai-harmony abd677f7:
//     tool-level      for line in tool.description.lines()  encoding.rs:775-777
//     object-level    format!("{indent}// {desc_str}\n")    encoding.rs:486-488
//     property title  format!("{indent}// {t}\n{indent}//\n") encoding.rs:508-510
//     property desc   format!("{indent}// {desc_str}\n")    encoding.rs:518
//     oneOf property  format!("{indent}// {desc_str}\n")    encoding.rs:565
// so a multi-line value at any of the four non-tool sites drops its
// continuation into the type body as a bare, uncommented line — and the
// continuation carries no indent, because the newline is inside the formatted
// string rather than between two formatted lines. The official gpt-oss jinja
// chat template does the same, which is what llama.cpp and LM Studio drive the
// model with.
//
// That is invalid TypeScript, and it is nonetheless the contract: the owner's
// call is cross-engine portability, so the same tool schema must produce the
// same prompt bytes in runner as in llama.cpp. Commenting the continuation
// lines here would make runner the odd one out. Every expected block below was
// rendered through openai-harmony abd677f7 itself and copied byte-for-byte.
static void test_harmony_schema_multiline_property_text_mirrors_reference(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"md\","
        "\"description\":\"Multi-line description\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"f\":{\"type\":\"string\",\"title\":\"TITLE one\\nTITLE two\","
        "\"description\":\"multi\\nline desc\"}},"
        "\"required\":[\"f\"]}}}]",
        "namespace functions {\n\n// Multi-line description\n"
        "type md = (_: {\n"
        "// TITLE one\n"
        "TITLE two\n"
        "//\n"
        "// multi\n"
        "line desc\n"
        "f: string,\n"
        "}) => any;\n\n} // namespace functions");

    // the description a oneOf property lifts above its own name takes the
    // same single-prefix path in the reference (encoding.rs:565)
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"oo\","
        "\"description\":\"OneOf multi\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"val\":{\"description\":\"one-of\\nspanning two\",\"oneOf\":["
        "{\"type\":\"string\"},{\"type\":\"integer\"}]}},"
        "\"required\":[\"val\"]}}}]",
        "namespace functions {\n\n// OneOf multi\n"
        "type oo = (_: {\n"
        "// one-of\n"
        "spanning two\n"
        "val:\n"
        " | string\n"
        " | number\n"
        ",\n"
        "}) => any;\n\n} // namespace functions");

    // An object schema's OWN description is the fourth non-tool site
    // (encoding.rs:486-488). At the top level it lands between "(_: " and the
    // opening brace, so the continuation line separates the two.
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"ob\","
        "\"description\":\"Object level\","
        "\"parameters\":{\"type\":\"object\","
        "\"description\":\"OBJ one\\nOBJ two\",\"properties\":{"
        "\"g\":{\"type\":\"string\"}},\"required\":[\"g\"]}}}]",
        "namespace functions {\n\n// Object level\n"
        "type ob = (_: // OBJ one\n"
        "OBJ two\n"
        "{\n"
        "g: string,\n"
        "}) => any;\n\n} // namespace functions");

    // The same site at a non-empty indent, reached through a nested object.
    // The reference prints the text TWICE — once as the property description
    // and once as the nested object's own — and indents only the line that
    // carries the "// " marker, so the second copy's continuation stays flush
    // left both times.
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"nb\","
        "\"description\":\"Nested level\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"inner\":{\"type\":\"object\","
        "\"description\":\"INNER one\\nINNER two\",\"properties\":{"
        "\"k\":{\"type\":\"string\"}},\"required\":[\"k\"]}},"
        "\"required\":[\"inner\"]}}}]",
        "namespace functions {\n\n// Nested level\n"
        "type nb = (_: {\n"
        "// INNER one\n"
        "INNER two\n"
        "inner:     // INNER one\n"
        "INNER two\n"
        "{\n"
        "    k: string,\n"
        "    },\n"
        "}) => any;\n\n} // namespace functions");
}

// A top-level oneOf renders as a leading-pipe union. The leading pipe on the
// FIRST alternative is not a bug: the reference writes "\n<indent> | " on
// every iteration including the first, so the union legitimately opens with a
// pipe on its own line. Alternatives render at indent + 3 spaces and carry
// their description and default as one trailing comment.
static void test_harmony_schema_oneof_toplevel(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"ot\","
        "\"description\":\"Top-level oneOf\",\"parameters\":{\"oneOf\":["
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},"
        "\"required\":[\"a\"]},"
        "{\"type\":\"string\",\"description\":\"as text\"},"
        "{\"type\":\"integer\",\"default\":3},"
        "{\"type\":\"string\",\"enum\":[\"x\",\"y\"],\"default\":\"x\"},"
        "{\"type\":\"boolean\",\"nullable\":true}]}}}]",
        "namespace functions {\n\n// Top-level oneOf\n"
        "type ot = (_: \n"
        " | {\n"
        "   a: string,\n"
        "   }\n"
        " | string // as text\n"
        " | number // default: 3\n"
        " | \"x\" | \"y\" // default: \"x\"\n"
        " | boolean | null) => any;\n\n} // namespace functions");
}

// A property whose schema is a oneOf takes a different shape from a top-level
// oneOf: the property name ends the line with a bare colon, each alternative
// gets its own line, and the trailing comma sits alone on the closing line.
// The property description and default move above the property name, and the
// first alternative's description is suppressed when it duplicates the
// property description ("same" below), otherwise it stays a trailing comment.
static void test_harmony_schema_oneof_property(void) {
    assert_harmony_tool_ts(
        "[{\"type\":\"function\",\"function\":{\"name\":\"op\","
        "\"description\":\"Property oneOf\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{"
        "\"val\":{\"description\":\"the value\",\"default\":\"q\",\"oneOf\":["
        "{\"type\":\"string\",\"description\":\"as text\"},"
        "{\"type\":\"integer\",\"description\":\"as number\",\"default\":4},"
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},"
        "\"required\":[\"a\"]}]},"
        "\"same\":{\"description\":\"shared\",\"oneOf\":["
        "{\"type\":\"string\",\"description\":\"shared\"},"
        "{\"type\":\"boolean\",\"description\":\"other\"}]}},"
        "\"required\":[\"val\"]}}}]",
        "namespace functions {\n\n// Property oneOf\n"
        "type op = (_: {\n"
        "// the value\n"
        "// default: \"q\"\n"
        "val:\n"
        " | string\n"
        " | number // as number default: 4\n"
        " | {\n"
        "   a: string,\n"
        "   }\n"
        ",\n"
        "same?:\n"
        " | string\n"
        " | boolean // other\n"
        ",\n"
        "}) => any;\n\n} // namespace functions");
}

// A continued tool conversation must replay the native recipient-bearing
// assistant call and the named tool result. Generic <|tool_call> wrappers or a
// role:"tool" message are both off-protocol for Harmony.
//
// The result turn carries ` to=assistant`. That recipient is not decoration:
// openai-harmony resolves the author token BEFORE consuming the channel, and a
// namespaced author like "functions.get_weather" is no known Role — it is
// recognised as Role::Tool only through the recipient fallback branch
// (encoding.rs:1386-1398). Without it the reference rejects the whole prompt
// with `Unknown role: functions.get_weather`; with it the turn parses to
// author.role=TOOL, name="functions.get_weather", channel="commentary",
// recipient="assistant". The expected bytes below were produced by rendering
// this same exchange through openai-harmony abd677f7's own renderer.
static void test_harmony_tool_history_golden(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"]}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = {
        { .role = "user", .content = "Weather?" },
        { .role = "assistant", .content = "{\"city\":\"Oslo\"}",
          .name = "get_weather" },
        { .role = "tool", .content = "{\"temp\":4}",
          .name = "get_weather" },
    };
    char out[4096];
    render_messages_with_tools(TMPL_HARMONY, msgs, 3, true, THINK_DEFAULT,
                               tools, out, sizeof(out));
    assert(strstr(out,
        "<|start|>user<|message|>Weather?<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|constrain|>json<|message|>{\"city\":\"Oslo\"}<|call|>"
        "<|start|>functions.get_weather to=assistant<|channel|>commentary"
        "<|message|>{\"temp\":4}<|end|><|start|>assistant") != NULL);
    jv_free(tools);
}

// The analysis body may legally CONTAIN the handoff text. Inside a free-text
// region the constraint masks the control tokens, so the model types the
// handoff byte-by-byte as ordinary characters — that is the normal path, not an
// exotic one. schema_tools.c bounds the analysis region with the 36-byte
// "<|end|><|start|>assistant<|channel|>", so a bare "<|end|><|start|>assistant"
// NOT followed by "<|channel|>" is accepted as body text. The mapper must use
// the same 36-byte sentinel; with the shorter 25-byte one it stops at the first
// occurrence, the following final/call_prefix compares both miss, and a
// schema-legal document maps to -1.
static void test_harmony_analysis_body_may_contain_the_handoff_text(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"add\","
        "\"description\":\"Add\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"a\":{\"type\":\"integer\"},"
        "\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_HARMONY;
    e.tools = tools;

    sbuf reason = {0}, content = {0}, calls = {0};
    const char *doc =
        "<|channel|>analysis<|message|>quoting "
        "<|end|><|start|>assistantX"
        "<|end|><|start|>assistant<|channel|>commentary to=functions.add"
        "<|constrain|>json<|message|>{\"a\":1,\"b\":2}";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 1);
    assert(!strcmp(reason.s, "quoting <|end|><|start|>assistantX"));
    assert(content.n == 0);
    assert(strstr(calls.s, "\"name\":\"add\"") != NULL);
    assert(strstr(calls.s, "{\\\"a\\\":1,\\\"b\\\":2}") != NULL);
    free(reason.s); free(content.s); free(calls.s);

    // the ordinary handoff still maps, so the wider sentinel did not simply
    // move the failure to the common case
    reason = (sbuf){0}; content = (sbuf){0}; calls = (sbuf){0};
    doc = "<|channel|>analysis<|message|>Need arithmetic."
          "<|end|><|start|>assistant<|channel|>final<|message|>3<|return|>";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 0);
    assert(!strcmp(reason.s, "Need arithmetic."));
    assert(!strcmp(content.s, "3"));
    free(reason.s); free(content.s); free(calls.s);

    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_harmony_reasoning_preamble_and_parallel_history(void) {
    const chat_msg msgs[] = {
        { .role = "user", .content = "Check both." },
        { .role = "assistant", .content = "Need both records.",
          .channel = "analysis" },
        { .role = "assistant", .content = "I’ll check both sources.",
          .channel = "commentary" },
        { .role = "assistant", .content = "{\"id\":1}", .name = "lookup" },
        { .role = "assistant", .content = "{\"id\":2}", .name = "lookup" },
    };
    char out[4096];
    render_messages(TMPL_HARMONY, msgs, 5, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strstr(out,
        "<|start|>assistant<|channel|>analysis<|message|>Need both records."
        "<|end|><|start|>assistant<|channel|>commentary<|message|>"
        "I’ll check both sources.<|end|>"
        "<|start|>assistant to=functions.lookup<|channel|>commentary "
        "<|constrain|>json<|message|>{\"id\":1}<|call|>"
        "<|start|>assistant to=functions.lookup<|channel|>commentary "
        "<|constrain|>json<|message|>{\"id\":2}<|call|>") != NULL);
}

// THINK_ON primes the analysis channel in the prompt, THINK_OFF primes final
// — the same trick muse plays with ` to=self` / ` to=user`.
static void test_harmony_thinking_controls_the_primed_channel(void) {
    const chat_msg msgs[] = { { .role = "user", .content = "hi" } };
    char on[2048], off[2048], def[2048];
    render_messages(TMPL_HARMONY, msgs, 1, true, THINK_ON, on, sizeof(on));
    render_messages(TMPL_HARMONY, msgs, 1, true, THINK_OFF, off, sizeof(off));
    render_messages(TMPL_HARMONY, msgs, 1, true, THINK_DEFAULT, def, sizeof(def));
    assert(strstr(on,  "<|start|>assistant<|channel|>analysis<|message|>"));
    assert(strstr(off, "<|start|>assistant<|channel|>final<|message|>"));
    // DEFAULT primes analysis too: the decoded open marker is the bare word
    // "analysis", too common to hunt for in a free stream, so the splitter
    // starts already inside reasoning instead of searching for it
    assert(strstr(def, "<|start|>assistant<|channel|>analysis<|message|>"));
    assert(strstr(def, "<|channel|>final<|message|>") == NULL);
}

// The analysis channel rides the existing splitter: everything from the
// analysis header to the final header is reasoning, the rest is content.
static void test_harmony_split_hides_analysis_from_content(void) {
    think_split split;
    split_capture got = {0};
    think_init(&split, HARMONY_THINK_OPEN, HARMONY_THINK_CLOSE);
    // the DECODED stream: Harmony's control tokens detokenize to nothing, so
    // only the channel words survive (measured live on gpt-oss-20b)
    const char *generated =
        "analysisUser asks 2+2. Answer 4.assistantfinal4";
    for (size_t i = 0; i < strlen(generated); i++)
        think_feed(&split, generated + i, 1, capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "User asks 2+2. Answer 4."));
    assert(!strcmp(got.content, "4"));
    think_free(&split);
}

// With the prompt already inside the analysis channel (THINK_ON) the split
// starts in reasoning, exactly as muse's forced-think path does.
static void test_harmony_split_starts_inside_primed_analysis(void) {
    think_split split;
    split_capture got = {0};
    think_init_reasoning(&split, HARMONY_THINK_OPEN, HARMONY_THINK_CLOSE);
    const char *generated = "thinking out loudassistantfinaldone";
    for (size_t i = 0; i < strlen(generated); i++)
        think_feed(&split, generated + i, 1, capture_split, &got);
    think_finish(&split, capture_split, &got);
    assert(!strcmp(got.reason, "thinking out loud"));
    assert(!strcmp(got.content, "done"));
    think_free(&split);
}

static void test_ornith_groups_consecutive_tool_responses(void) {
    const chat_msg msgs[] = {
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "<think>\nPLAN\n</think>\n\n<tool_call>x</tool_call>"),
        CHAT_MSG("user", "<tool_response>\nONE\n</tool_response>"),
        CHAT_MSG("user", "<tool_response>\nTWO\n</tool_response>"),
    };
    char out[1024];
    render_messages(TMPL_ORNITH, msgs, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out,
        "<|im_start|>user\n"
        "<tool_response>\nONE\n</tool_response>\n"
        "<tool_response>\nTWO\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n"));
}

// The system prompt is folded into a user turn either way, and the framing
// differs -- but so does the TURN. This assertion used to read
// "[INST] SYS\n\nHI [/INST]" for mistral, which pinned two defects at once:
// the space before [/INST] that no Mistral template writes, and the fold into
// the first user turn, which only the v0.1/v0.2 form does. With one user turn
// first and last are the same turn, so what is left here is the spacing.
static void test_render_system_prompt(void) {
    const chat_msg msgs[] = { CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI") };
    char out[1024];

    render_messages(TMPL_MISTRAL, msgs, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "[INST] SYS\n\nHI[/INST]") == 0);

    render_messages(TMPL_LLAMA2, msgs, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "[INST] <<SYS>>\nSYS\n<</SYS>>\n\nHI [/INST]") == 0);
}

// This test used to assert `strcmp(mistral, llama2) == 0` under the heading
// "Without a system message the two are identical". That was a claim about the
// REFERENCES, and it was false against all four upstream Mistral templates:
// llama-2 writes ' [/INST]', v0.3 writes '[/INST]', and the two therefore
// cannot agree on any conversation at all. The invariant is now the opposite
// one, and it is the reason the families need separate renderers rather than a
// shared case with a system-block switch.
static void test_render_without_system(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char mistral[512], llama2[512];
    render_messages(TMPL_MISTRAL, msgs, 1, true, THINK_DEFAULT, mistral, sizeof(mistral));
    render_messages(TMPL_LLAMA2, msgs, 1, true, THINK_DEFAULT, llama2, sizeof(llama2));
    assert(strcmp(mistral, "[INST] HI[/INST]") == 0);
    assert(strcmp(llama2, "[INST] HI [/INST]") == 0);
    assert(strcmp(mistral, llama2) != 0);
}

static void test_name_roundtrip(void) {
    static const char *const names[] = {
        "chatml", "llama2", "llama3", "zephyr", "gemma", "gemma4", "mistral",
        "mistral-v1", "mistral-nemo",
        "phi3", "phi4", "apertus", "apertus15", "ornith", "qwen35", "qwen35-nothink",
        "nemotron", "nemotron35", "hermes4", "granite", "granite4", "granite42", "qwen38", "raw",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) {
        int id = template_from_name(names[i]);
        assert(id >= 0);
        assert(strcmp(template_name(id), names[i]) == 0);
    }
    assert(template_from_name("nope") == -1);
}

// gemma-4's generation prompt, from the MODEL'S OWN chat template rather than
// a summary of llama.cpp's: it is `<|turn>model\n` and nothing else, in either
// thinking mode. On 2026-08-08 an empty thought-block pre-seed was added here
// on the strength of a web summary; gemma-4-E2B's planning score fell
// 0.575 -> 0.300 and it emitted reasoning prose as its visible answer, because
// that construct only ever appears when re-rendering a prior assistant message
// that contained thinking text.
//
// So the assertion that matters most is the NEGATIVE one: no thought block is
// ever pre-seeded at generation time, whatever the caller asks for.
static void test_gemma4_generation_prompt(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    const char *base = "<|turn>user\nHI<turn|>\n<|turn>model\n";

    render_messages(TMPL_GEMMA4, msgs, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, base) == 0);
    render_messages(TMPL_GEMMA4, msgs, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, base) == 0);
    // THINK_ON injects <|think|> at the top of the first SYSTEM turn, which
    // is where the model's own template puts it (read from the GGUF's
    // tokenizer.chat_template on gemma-4-E2B, 2026-08-12, not from a summary
    // of it). With no system message the template still opens a system turn:
    // its condition is `enable_thinking or tools or messages[0] is system`.
    // There is still no pre-seeded thought block at the generation prompt.
    render_messages(TMPL_GEMMA4, msgs, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, "<|turn>system\n<|think|>\n<turn|>\n"
                       "<|turn>user\nHI<turn|>\n<|turn>model\n") == 0);
    assert(strstr(out, "channel>thought") == NULL);

    // What the template does after a tool RESPONSE -- no generation prompt at
    // all when thinking is off, an OPEN thought tag when it is on -- is
    // asserted in test_gemma4_tool_turns, on a conversation that actually
    // reaches that state. It used to be asserted here on `{user, tool}`, a
    // conversation whose tool message the reference drops without ever setting
    // ns.prev_message_type, so the expectation was runner's own behaviour
    // rather than the template's.

    render_messages(TMPL_GEMMA4, msgs, 1, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n") == 0);

    // A system message already opens that turn: the marker goes INSIDE it,
    // above the system text, rather than creating a second system turn.
    const chat_msg with_sys[] = { CHAT_MSG("system", "BE BRIEF"), CHAT_MSG("user", "HI") };
    render_messages(TMPL_GEMMA4, with_sys, 2, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, "<|turn>system\n<|think|>\nBE BRIEF<turn|>\n"
                       "<|turn>user\nHI<turn|>\n<|turn>model\n") == 0);
    // ...and thinking off renders the same system turn without the marker
    render_messages(TMPL_GEMMA4, with_sys, 2, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|turn>system\nBE BRIEF<turn|>\n"
                       "<|turn>user\nHI<turn|>\n<|turn>model\n") == 0);
}

// gemma-4 ships THREE chat-template revisions and they are NOT one renderer:
// the mainline (12B/26B-A4B/31B) pre-seeds an empty CLOSED thought block on
// its thinking-OFF generation prompt, the E-series (E2B/E4B) does not. This
// pins BOTH halves of the split: the discriminator (template text -> which
// id) and the one render divergence (mainline emits the block, E-series never
// does). The template snippets below carry only what the discriminator reads
// -- a `<|turn>` marker so the gemma4 branch fires, and, for mainline, the
// closed-thought literal exactly as the jinja source spells it (a literal
// backslash-n). The E-series snippet deliberately includes the OPEN thought
// form and the `Published: 2026-07-09` header (which E2B really carries) to
// prove neither of the rejected markers trips the discriminator.
static void test_gemma4_mainline_variant(void) {
    const char *mainline =
        "{# Published: 2026-07-09 #}<|turn>model\n"
        "{%- if not enable_thinking -%}"
        "{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}";
    const char *eseries =
        "{# Published: 2026-07-09 #}<|turn>model\n"
        "{{- '<|channel>thought\\n' -}}";
    // A non-NULL meta_tmpl returns before template_detect reads the tokenizer,
    // so NULL is safe here.
    assert(template_detect(mainline, NULL) == TMPL_GEMMA4_MAINLINE);
    assert(template_detect(eseries, NULL) == TMPL_GEMMA4);

    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    const char *with_block =
        "<|turn>user\nHI<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    const char *without_block = "<|turn>user\nHI<turn|>\n<|turn>model\n";

    // Mainline: THINK_DEFAULT and THINK_OFF both pre-seed the closed block
    // (enable_thinking defaults false), THINK_ON does not.
    render_messages(TMPL_GEMMA4_MAINLINE, msgs, 1, true, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out, with_block) == 0);
    render_messages(TMPL_GEMMA4_MAINLINE, msgs, 1, true, THINK_OFF, out,
                    sizeof(out));
    assert(strcmp(out, with_block) == 0);
    render_messages(TMPL_GEMMA4_MAINLINE, msgs, 1, true, THINK_ON, out,
                    sizeof(out));
    // THINK_ON opens the first system turn with <|think|> and pre-seeds
    // NOTHING at the generation prompt -- identical to the E-series THINK_ON.
    assert(strcmp(out, "<|turn>system\n<|think|>\n<turn|>\n"
                       "<|turn>user\nHI<turn|>\n<|turn>model\n") == 0);

    // E-series: never the block, in any mode. This is the regression the split
    // exists to prevent (emitting it here cost E2B planning 0.650 -> 0.250).
    render_messages(TMPL_GEMMA4, msgs, 1, true, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out, without_block) == 0);
    render_messages(TMPL_GEMMA4, msgs, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, without_block) == 0);
}

static char *slurp_text(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    assert(s && fread(s, 1, (size_t)n, f) == (size_t)n);
    s[n] = 0;
    fclose(f);
    return s;
}

// R6.147.1.1: which gemma4 form a template selects, read from the template
// text alone (no file name, no vocabulary). Google's mainline template is read
// from the copy the repository already keeps byte for byte (sha256 ae53464b,
// pinned by tests/test_gemma4_template_fixtures.py). The others are SYNTHETIC
// templates written here, each carrying exactly the construct gemma4_variant
// keys on, or none of them. The real E-series and NVIDIA references are held to
// the same selection by scripts/template-conformance.py on its pinned copies
// (each pinned gemma4-family reference selects its own family).
static void test_gemma4_template_selection(void) {
    char *mainline = slurp_text("docs/golden-pass-evidence/embedded-templates/gemma-4-12B-it-Q4_K_M.jinja");
    assert(template_detect(mainline, NULL) == TMPL_GEMMA4_MAINLINE);
    free(mainline);
    // synthetic: Google's E-series shape, the open thought form and neither construct
    const char *eseries_synthetic =
        "{# Published: 2026-07-09 #}<|turn>model\n"
        "{%- if message.get('tool_calls') -%}{{- '<|tool_call>' -}}{%- endif -%}"
        "{{- captured_content -}}{{- '<|channel>thought\\n' -}}";
    // synthetic: NVIDIA's pre-fix form, the Bolt condition once (where the text goes)
    const char *bolt_prefix_synthetic =
        "<|turn>model\n"
        "{%- if role == 'model' and message.get('tool_calls') -%}{{- captured_content -}}{%- endif -%}"
        "{%- if not (role == 'model' and message.get('tool_calls')) -%}{{- captured_content -}}{%- endif -%}";
    // synthetic: NVIDIA's fixed form, the condition again in has_content
    const char *bolt_fixed_synthetic =
        "<|turn>model\n"
        "{%- if not (role == 'model' and message.get('tool_calls')) -%}{{- captured_content -}}{%- endif -%}"
        "{%- set has_content = (captured_content | trim | length > 0) and "
        "not (role == 'model' and message.get('tool_calls')) -%}";
    // synthetic: an unknown gemma-4 template whose header names the publisher
    const char *unknown_synthetic =
        "{# Nemotron updated Gemma4 chat template #}<|turn>model\n{{- message['content'] -}}";
    assert(template_detect(eseries_synthetic, NULL) == TMPL_GEMMA4);
    assert(template_detect(bolt_prefix_synthetic, NULL) == TMPL_GEMMA4_BOLT);
    assert(template_detect(bolt_fixed_synthetic, NULL) == TMPL_GEMMA4_BOLT);
    assert(template_detect(unknown_synthetic, NULL) == TMPL_GEMMA4);
    assert(template_from_name("gemma4-bolt") == TMPL_GEMMA4_BOLT);
    assert(is_gemma4(TMPL_GEMMA4_BOLT));
}

// R6.147.1.1: the one conversation shape gemma4-bolt renders differently from
// the E-series. An assistant turn with text and a tool call writes the text
// BEFORE the call, and after the tool response the model's turn stays open
// (the publisher's fix; its pre-fix template closed it with `<turn|>\n`). The
// expected bytes are the post-fix template's own render (jinja2, the same
// messages, add_generation_prompt, thinking off, BOS left to the tokenizer).
// Every other shape renders as gemma4: a later answer continues the same turn.
static void test_gemma4_bolt_text_before_calls(void) {
    const char *call_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\": \\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(call_src, strlen(call_src));
    assert(calls != NULL);
    // the unstripped builder output, marks and all, as the server hands it on
    sbuf bolt = {0}, google = {0};
    (assistant_calls_render)(TMPL_GEMMA4_BOLT, "Let me look that up.", calls, &bolt, NULL);
    (assistant_calls_render)(TMPL_GEMMA4, "Let me look that up.", calls, &google, NULL);
    assert(bolt.s && google.s);
    const chat_msg turn[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("assistant", bolt.s),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
    };
    chat_msg named[3];
    memcpy(named, turn, sizeof named);
    named[2].name = "get_weather";
    char out[2048];
    render_messages(TMPL_GEMMA4_BOLT, named, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nWeather in Oslo?<turn|>\n<|turn>model\n"
        "Let me look that up."
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>}<tool_call|>"
        "<|tool_response>response:get_weather{value:<|\"|>{\"temp_c\": -3}<|\"|>}"
        "<tool_response|>") == 0);

    // the E-series keeps Google's order: the call, its result, then the text
    named[1].content = google.s;
    render_messages(TMPL_GEMMA4, named, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nWeather in Oslo?<turn|>\n<|turn>model\n"
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>}<tool_call|>"
        "<|tool_response>response:get_weather{value:<|\"|>{\"temp_c\": -3}<|\"|>}"
        "<tool_response|>Let me look that up.<turn|>\n") == 0);

    // the answer that follows continues the open turn, then the turn closes
    chat_msg longer[5];
    memcpy(longer, named, sizeof named);
    longer[1].content = bolt.s;
    longer[3] = (chat_msg)CHAT_MSG("assistant", "It is -3 C in Oslo.");
    longer[4] = (chat_msg)CHAT_MSG("user", "Coat?");
    render_messages(TMPL_GEMMA4_BOLT, longer, 5, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nWeather in Oslo?<turn|>\n<|turn>model\n"
        "Let me look that up."
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>}<tool_call|>"
        "<|tool_response>response:get_weather{value:<|\"|>{\"temp_c\": -3}<|\"|>}"
        "<tool_response|>It is -3 C in Oslo.<turn|>\n"
        "<|turn>user\nCoat?<turn|>\n<|turn>model\n") == 0);

    // text the caller typed that spells the call syntax is not a call
    const chat_msg typed[] = {
        CHAT_MSG("user", "Hi"),
        CHAT_MSG("assistant", "see <|tool_call>call:x{}<tool_call|> here"),
    };
    render_messages(TMPL_GEMMA4_BOLT, typed, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|turn>user\nHi<turn|>\n<|turn>model\n"
                       "see <|tool_call>call:x{}<tool_call|> here<turn|>\n"
                       "<|turn>model\n") == 0);
    free(bolt.s);
    free(google.s);
    jv_free(calls);
}

// Two adjacent assistant messages are ONE model turn in this family, not two.
// The reference (gemma-4-E2B tokenizer.chat_template, read from the GGUF)
// suppresses BOTH ends of the framing:
//
//   {%- set continue_same_model_turn =
//         (role == 'model' and ns.prev_non_tool_role == 'assistant') -%}
//   {%- if not continue_same_model_turn -%}
//       {{- '<|turn>' + role + '\n' }}
//   {%- endif -%}
//   ...
//   {%- set continues_into_next = (
//       role == 'model' and next_nt.role == 'assistant' and ...) -%}
//
// so the contents are CONCATENATED with no separator. Only the MODEL role is
// continued this way -- `continue_same_model_turn` tests `role == 'model'`, so
// consecutive user turns still get one <|turn>user each.
//
// Expected bytes below are what that template renders through jinja2, minus
// the BOS token runner leaves to the tokenizer -- not what runner produced.
static void test_gemma4_consecutive_assistant(void) {
    char out[1024];

    const chat_msg mid[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO"), CHAT_MSG("assistant", "AND"),
        CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_GEMMA4, mid, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n"
                       "<|turn>model\nYOAND<turn|>\n"
                       "<|turn>user\nBYE<turn|>\n<|turn>model\n") == 0);

    // three in a row collapse just as two do
    const chat_msg three[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO"), CHAT_MSG("assistant", "AND"),
        CHAT_MSG("assistant", "ALSO"), CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_GEMMA4, three, 5, true, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n"
                       "<|turn>model\nYOANDALSO<turn|>\n"
                       "<|turn>user\nBYE<turn|>\n<|turn>model\n") == 0);

    // trailing: the merged turn still CLOSES (next_nt.role is None, so
    // continues_into_next is false) and the generation prompt opens a new one
    const chat_msg trail[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO"), CHAT_MSG("assistant", "AND"),
    };
    render_messages(TMPL_GEMMA4, trail, 3, true, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n"
                       "<|turn>model\nYOAND<turn|>\n<|turn>model\n") == 0);
    render_messages(TMPL_GEMMA4, trail, 3, false, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n"
                       "<|turn>model\nYOAND<turn|>\n") == 0);

    // the merge is independent of the thinking system turn, which is emitted
    // ahead of the loop and consumes messages[0]
    const chat_msg with_sys[] = {
        CHAT_MSG("system", "SYS"), CHAT_MSG("user", "HI"), CHAT_MSG("assistant", "YO"),
        CHAT_MSG("assistant", "AND"), CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_GEMMA4, with_sys, 5, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, "<|turn>system\n<|think|>\nSYS<turn|>\n"
                       "<|turn>user\nHI<turn|>\n"
                       "<|turn>model\nYOAND<turn|>\n"
                       "<|turn>user\nBYE<turn|>\n<|turn>model\n") == 0);

    // ...and consecutive USER turns are NOT merged: the reference continues
    // the MODEL role only.
    const chat_msg uu[] = { CHAT_MSG("user", "HI"), CHAT_MSG("user", "AGAIN") };
    render_messages(TMPL_GEMMA4, uu, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n"
                       "<|turn>user\nAGAIN<turn|>\n<|turn>model\n") == 0);
}

// The gemma-4 TOOL turn. Every expected string below is what the family's own
// tokenizer.chat_template (read from models/e2b-q40.gguf) renders through
// jinja for the same conversation, minus the BOS runner leaves to the
// tokenizer -- NOT what runner produced. Until 2026-08-14 the conformance
// matrix declared this family without `tool_family`, so no tool row was ever
// generated and none of this had been compared to anything.
//
// The reference does NOT give a tool result a turn of its own. It skips
// `role: tool` in its message loop entirely and instead forward-scans the
// consecutive tool messages from INSIDE the assistant turn that made the
// calls, emitting one <|tool_response> block per result into that still-open
// turn:
//
//   {%- elif message.get('tool_calls') -%}
//       {%- for k in range(loop.index0 + 1, loop_messages | length) -%}
//           ... {{- format_tool_response_block(ns_tname.name, tool_body) -}}
//
// so the turn framing runner used to emit -- <turn|>\n<|turn>tool\n42<turn|>\n
// -- is a boundary the model's own template never produces.
static void test_gemma4_tool_turns(void) {
    char out[1024];
    const char *call = "<|tool_call>call:t{a:1}<tool_call|>";

    // A call and its result: ONE model turn, left OPEN. The reference's
    // closing branch is `not (ns_tr_out.flag and not has_content and not
    // next_nt.found)`, all three of which hold here, so nothing is emitted --
    // and the generation prompt is suppressed too, because
    // ns.prev_message_type is 'tool_response'.
    const chat_msg call_result[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", call), NAMED_CHAT_MSG("tool", "42", "t"),
    };
    render_messages(TMPL_GEMMA4, call_result, 3, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nHI<turn|>\n"
        "<|turn>model\n<|tool_call>call:t{a:1}<tool_call|>"
        "<|tool_response>response:t{value:<|\"|>42<|\"|>}<tool_response|>")
        == 0);

    // Thinking ON adds the open thought channel after the result -- the one
    // generation prompt this family emits after a tool response.
    render_messages(TMPL_GEMMA4, call_result, 3, true, THINK_ON,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|turn>system\n<|think|>\n<turn|>\n"
        "<|turn>user\nHI<turn|>\n"
        "<|turn>model\n<|tool_call>call:t{a:1}<tool_call|>"
        "<|tool_response>response:t{value:<|\"|>42<|\"|>}<tool_response|>"
        "<|channel>thought\n") == 0);

    // A call with NO result yet closes with a BARE <|tool_response> -- an open
    // marker inviting the result, not a turn boundary:
    //   {%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}
    //       {{- '<|tool_response>' -}}
    const chat_msg call_only[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", call),
    };
    render_messages(TMPL_GEMMA4, call_only, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nHI<turn|>\n"
        "<|turn>model\n<|tool_call>call:t{a:1}<tool_call|>"
        "<|tool_response>") == 0);

    // Two calls, two results: all four blocks in the one model turn, calls
    // before results.
    const chat_msg two[] = {
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "<|tool_call>call:t{a:1}<tool_call|>"
                              "<|tool_call>call:t{a:2}<tool_call|>"),
        NAMED_CHAT_MSG("tool", "42", "t"), NAMED_CHAT_MSG("tool", "43", "t"),
    };
    render_messages(TMPL_GEMMA4, two, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nHI<turn|>\n"
        "<|turn>model\n<|tool_call>call:t{a:1}<tool_call|>"
        "<|tool_call>call:t{a:2}<tool_call|>"
        "<|tool_response>response:t{value:<|\"|>42<|\"|>}<tool_response|>"
        "<|tool_response>response:t{value:<|\"|>43<|\"|>}<tool_response|>")
        == 0);

    // The answer that follows a tool result CONTINUES the same model turn.
    // This is what the reference's `ns.prev_non_tool_role` is for: the merge
    // skips over the tool messages, where runner's used to look at msgs[i-1]
    // and see `tool`.
    const chat_msg after[] = {
        CHAT_MSG("user", "HI"), CHAT_MSG("assistant", call), NAMED_CHAT_MSG("tool", "42", "t"),
        CHAT_MSG("assistant", "DONE"), CHAT_MSG("user", "BYE"),
    };
    render_messages(TMPL_GEMMA4, after, 5, true, THINK_DEFAULT, out,
                    sizeof(out));
    assert(strcmp(out,
        "<|turn>user\nHI<turn|>\n"
        "<|turn>model\n<|tool_call>call:t{a:1}<tool_call|>"
        "<|tool_response>response:t{value:<|\"|>42<|\"|>}<tool_response|>"
        "DONE<turn|>\n"
        "<|turn>user\nBYE<turn|>\n<|turn>model\n") == 0);

    // A tool message that no assistant tool_calls turn claims renders as
    // NOTHING. The reference's loop opens with `{%- if message['role'] !=
    // 'tool' -%}`, so an unclaimed result is dropped and the generation prompt
    // is unaffected -- ns.prev_message_type is still whatever the last
    // non-tool message left. The golden here used to assert the opposite (that
    // '<|turn>model' was suppressed after ANY trailing tool message), which
    // generalised the reference's 'tool_response' branch to a state a bare
    // tool message never reaches.
    const chat_msg orphan[] = { CHAT_MSG("user", "HI"), NAMED_CHAT_MSG("tool", "42", "t") };
    render_messages(TMPL_GEMMA4, orphan, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, "<|turn>user\nHI<turn|>\n<|turn>model\n") == 0);
}

static void test_chatml_think_shape(void) {
    const chat_msg msgs[] = { CHAT_MSG("user", "HI") };
    char out[512];
    const char *base = "<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n";

    // detection comes from the model's own template, not a name list
    assert(template_detect("<|im_start|>system ... <think> ...", NULL)
           == TMPL_CHATML_THINK);
    assert(template_detect("<|im_start|>system", NULL) == TMPL_CHATML);
    assert(template_from_name("chatml-think") == TMPL_CHATML_THINK);
    assert(!strcmp(template_name(TMPL_CHATML_THINK), "chatml-think"));

    // DEFAULT and ON both mean "let the model think" for this family
    render_messages(TMPL_CHATML_THINK, msgs, 1, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, base) == 0);
    render_messages(TMPL_CHATML_THINK, msgs, 1, true, THINK_ON,
                    out, sizeof(out));
    assert(strcmp(out, base) == 0);

    // OFF appends the closed block, verbatim from the reference
    render_messages(TMPL_CHATML_THINK, msgs, 1, true, THINK_OFF,
                    out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);

    // plain ChatML never grows a thought block, whatever is asked of it
    render_messages(TMPL_CHATML, msgs, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, base) == 0);
}

// MiniCPM5 (openbmb/MiniCPM5-2B chat_template.jinja): Qwen3's ChatML with
// three rules of its own, each pinned here against the template's bytes.
//   - `enable_thinking is defined` gates BOTH branches of the generation
//     prompt: true pre-seeds '<think>\n', false closes an empty block, an
//     absent value leaves the header bare (Qwen3 never pre-seeds the open).
//   - EVERY historical assistant turn whose content carries neither <think>
//     nor </think> gets the empty block, with its leading newlines stripped
//     (Qwen3 writes it on the trailing turn only).
//   - tools are declared under the template's own guideline text and a call
//     replays as <function name="N"><param name="K">V</param></function>,
//     CDATA-wrapped where a string value holds '<', '&' or a newline.
// R4.50.2: OLMo 3 (allenai/Olmo-3-7B-Think chat_template.jinja, revision d97e442d). The anchor is
// scripts/template-conformance.py's olmo3 and olmo3-gguf families, which render the publisher's own template and
// compare every case byte for byte and token for token; these goldens hold the same branches offline:
//   - detection keys on the native fields, the environment role AND the publisher's default system turn;
//   - no system message: the default system turn, then each turn; the generation prompt opens the thought;
//   - a system turn's functions suffix, a user turn's functions line, an assistant's function_calls block;
//   - the LAST message, if an assistant turn, ends with the eos token, not <|im_end|>;
//   - an environment turn as written; no message at all: the default system turn and no generation prompt.
// R4.50.10: allenai/OLMo-2-0425-1B-Instruct's template (revision 48d788ec, byte-identical to its GGUF's): Tulu-style.
// BOS once; a system or user turn ends with a newline only; an assistant turn with the eos, and a newline unless it
// is the last message; the generation prompt is "<|assistant|>\n". Runner detected it as zephyr, whose turns all end
// with a literal </s>. Names, not the enum, so this compiles (and fails) before the family exists.
static void test_olmo2_shape(void) {
    static const char pub[] =
        "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\n' + "
        "message['content'] + '\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' "
        "}}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n'  + message['content'] "
        "+ eos_token + '\n' }}{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}{% endif %}{% endif "
        "%}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}";
    static const char zephyr[] =   // HuggingFaceH4/zephyr-7b-beta's: every turn ends with eos_token
        "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + "
        "eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n"
        "{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n"
        "{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}";
    const int t = template_detect(pub, NULL);
    assert(!strcmp(template_name(t), "olmo2"));
    assert(template_from_name("olmo2") == t);
    assert(!strcmp(template_name(template_detect(zephyr, NULL)), "zephyr"));
    char out[1024];
    // system, user, assistant, user, then the generation prompt: BOS once, a newline after system and user, the
    // eos and a newline after an assistant turn that is not the last
    const chat_msg hist[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "Q"), CHAT_MSG("assistant", "A"),
                              CHAT_MSG("user", "Q2") };
    render_messages(t, hist, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|endoftext|><|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|endoftext|>\n<|user|>\nQ2\n"
                        "<|assistant|>\n"));
    render_messages(t, hist, 2, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|endoftext|><|system|>\nS\n<|user|>\nQ\n"));
    // the last message an assistant turn: its eos and no newline; with the generation prompt, the prompt right after
    render_messages(t, hist, 3, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|endoftext|><|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|endoftext|>"));
    render_messages(t, hist, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|endoftext|><|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|endoftext|><|assistant|>\n"));
    // no messages: the BOS alone (the publisher's generation prompt sits inside the loop, so none follows)
    render_messages(t, hist, 0, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|endoftext|>"));
    printf("ok: olmo2 (OLMo 2 Instruct) template detected and rendered as the publisher's\n");
}

// Tulu 3's template (R4.50.11): allenai/Llama-3.1-Tulu-3-8B's (revision 66694379; 70B, 405B and
// OLMo-2-0325-32B-Instruct ship the same bytes). OLMo 2 Instruct's turns with no bos_token written and the FILE'S
// OWN eos after an assistant turn, so one runner name per vocabulary: tulu3 (<|end_of_text|>) and tulu3-olmo2
// (<|endoftext|>). With no vocabulary at hand detection reads tulu3; the eos choice is tests/test_tulu3_template.py's.
static void test_tulu3_shape(void) {
    static const char pub[] =
        "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\n' + message['content'] + "
        "'\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}{% elif "
        "message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n'  + message['content'] + "
        "eos_token + '\n' }}{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}{% endif %}{% endif "
        "%}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}";
    const int t = template_detect(pub, NULL), to = template_from_name("tulu3-olmo2");
    assert(t >= 0 && !strcmp(template_name(t), "tulu3") && template_from_name("tulu3") == t);
    assert(to >= 0 && to != t && !strcmp(template_name(to), "tulu3-olmo2"));
    char out[1024];
    const chat_msg hist[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "Q"), CHAT_MSG("assistant", "A"),
                              CHAT_MSG("user", "Q2") };
    // no BOS written (the tokenizer's, where it adds one); a newline after system and user; the file's eos and a
    // newline after an assistant turn that is not the last
    render_messages(t, hist, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|end_of_text|>\n<|user|>\nQ2\n<|assistant|>\n"));
    render_messages(to, hist, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|endoftext|>\n<|user|>\nQ2\n<|assistant|>\n"));
    render_messages(t, hist, 2, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>\nS\n<|user|>\nQ\n"));
    // the last message an assistant turn: its eos and no newline; the generation prompt right after it
    render_messages(t, hist, 3, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|end_of_text|>"));
    render_messages(to, hist, 3, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>\nS\n<|user|>\nQ\n<|assistant|>\nA<|endoftext|><|assistant|>\n"));
    // no messages: nothing (the generation prompt sits inside the publisher's loop)
    render_messages(t, hist, 0, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, ""));
    // OLMo 2 Instruct's own (with {{ bos_token }}) is still olmo2
    static const char olmo2[] =
        "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|user|>\n' + "
        "message['content'] + '\n' }}{% endif %}{% endfor %}";
    assert(!strcmp(template_name(template_detect(olmo2, NULL)), "olmo2"));
    printf("ok: tulu3 / tulu3-olmo2 (Tulu 3's template) detected and rendered as the publisher's\n");
}

static void test_olmo3_shape(void) {
    char out[4096];
    const char *def = "You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is "
                      "November 2024, and your model weights are available at https://huggingface.co/allenai. You do "
                      "not currently have access to any functions. <functions></functions>";
    char tmpl[1024];
    snprintf(tmpl, sizeof tmpl, "<|im_start|>system\n%s ... <function_calls> ... 'environment' ... <think>", def);
    assert(template_detect(tmpl, NULL) == TMPL_OLMO3);
    // a derivative that rewrote the default turn is not this template (its renderer writes the publisher's)
    assert(template_detect("<|im_start|>system\nYou are a bot. <function_calls> 'environment' <think>", NULL) ==
           TMPL_CHATML_THINK);
    assert(template_from_name("olmo3") == TMPL_OLMO3);
    assert(!strcmp(template_name(TMPL_OLMO3), "olmo3"));
    const char *to = NULL, *tc = NULL;
    assert(template_think_tags(TMPL_OLMO3, &to, &tc) && !strcmp(to, "<think>") && !strcmp(tc, "</think>"));

    char want[2048];
    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    render_messages(TMPL_OLMO3, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof want, "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\nHI<|im_end|>\n"
             "<|im_start|>assistant\n<think>", def);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_OLMO3, one, 0, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof want, "<|im_start|>system\n%s<|im_end|>\n", def);
    assert(strcmp(out, want) == 0);

    // a system turn without functions, a trailing assistant turn: its eos, and no generation prompt without one
    const chat_msg hist[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "Q"), CHAT_MSG("assistant", "A"),
                              CHAT_MSG("user", "Q2"), CHAT_MSG("assistant", "A2") };
    render_messages(TMPL_OLMO3, hist, 5, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>system\nS You do not currently have access to any functions. "
                       "<functions></functions><|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nA"
                       "<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\nA2<|endoftext|>") == 0);

    // the native fields, read off each message
    const char *sj = "{\"role\":\"system\",\"content\":\"S\",\"functions\":\"[F]\"}";
    const char *uj = "{\"role\":\"user\",\"content\":\"Q\",\"functions\":\"[G]\"}";
    const char *aj = "{\"role\":\"assistant\",\"content\":null,\"function_calls\":\"[C]\"}";
    jv *sv = json_parse(sj, strlen(sj)), *uv = json_parse(uj, strlen(uj)), *av = json_parse(aj, strlen(aj));
    assert(sv && uv && av);
    const chat_msg nat[] = { { .role = "system", .content = "S", .source = sv },
                             { .role = "user", .content = "Q", .source = uv },
                             { .role = "assistant", .content = "", .source = av },
                             CHAT_MSG("environment", "{\"t\":20}") };
    render_messages(TMPL_OLMO3, nat, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>system\nS <functions>[F]</functions><|im_end|>\n<|im_start|>user\nQ\n"
                       "<functions>[G]</functions><|im_end|>\n<|im_start|>assistant\n<function_calls>[C]"
                       "</function_calls><|im_end|>\n<|im_start|>environment\n{\"t\":20}<|im_end|>\n"
                       "<|im_start|>assistant\n<think>") == 0);
    jv_free(sv); jv_free(uv); jv_free(av);
}

static void test_minicpm5_shape(void) {
    char out[4096];
    assert(template_detect("<|im_start|>system ... <think> ... <function name=\"function-name\">"
                           "<param name=\"param-name\">param-value</param></function>",
                           NULL) == TMPL_MINICPM5);
    assert(template_from_name("minicpm5") == TMPL_MINICPM5);
    assert(!strcmp(template_name(TMPL_MINICPM5), "minicpm5"));
    const char *to = NULL, *tc = NULL;
    assert(template_think_tags(TMPL_MINICPM5, &to, &tc) && !strcmp(to, "<think>"));

    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    const char *base = "<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n";
    render_messages(TMPL_MINICPM5, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, base) == 0);
    render_messages(TMPL_MINICPM5, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n<think>\n") == 0);
    render_messages(TMPL_MINICPM5, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n"
                       "<think>\n\n</think>\n\n") == 0);

    // every historical assistant turn, not only the trailing one; leading
    // newlines of the content go behind the block
    const chat_msg hist[] = {
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "A."),
        CHAT_MSG("user", "More?"),
        CHAT_MSG("assistant", "\n\nB."),
    };
    render_messages(TMPL_MINICPM5, hist, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\nA.<|im_end|>\n"
                       "<|im_start|>user\nMore?<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\nB.<|im_end|>\n"
                       "<|im_start|>assistant\n") == 0);
    // a turn that carries its own block is written as it stands
    const chat_msg own[] = {
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "<think>\nwhy\n</think>\n\nC."),
    };
    render_messages(TMPL_MINICPM5, own, 2, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\nwhy\n</think>\n\nC.<|im_end|>\n") == 0);
    // Qwen3's renderer is untouched by the new rule
    render_messages(TMPL_CHATML_THINK, hist, 4, false, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out, "<think>\n\n</think>\n\nA.") == NULL);

    // the XML call replay, newline rule and CDATA
    const char *calls_src =
        "[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"save\","
        "\"arguments\":\"{\\\"text\\\":\\\"a<b\\\\nc\\\",\\\"n\\\":2,\\\"ok\\\":true}\"}},"
        "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(calls_src, strlen(calls_src));
    assert(calls && calls->n == 2);
    sbuf b = {0};
    tool_history_render_for(TMPL_MINICPM5, calls, false, &b);
    assert(!strcmp(b.s, "<function name=\"save\"><param name=\"text\"><![CDATA[a<b\nc]]></param>"
                        "<param name=\"n\">2</param><param name=\"ok\">True</param></function>\n"
                        "<function name=\"get_weather\"><param name=\"city\">Oslo</param></function>"));
    free(b.s); b = (sbuf){0};
    tool_history_render_for(TMPL_MINICPM5, calls, true, &b);
    assert(b.s[0] == '\n' && !strncmp(b.s + 1, "<function name=\"save\">", 22));
    free(b.s);
    jv_free(calls);

    // the declaration: after the system text, or where <tool_def_sep> puts it
    const char *tools_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Weather.\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";
    jv *tools = json_parse(tools_src, strlen(tools_src));
    const chat_msg sys[] = { CHAT_MSG("system", "Sys."), CHAT_MSG("user", "Q") };
    render_messages_with_tools(TMPL_MINICPM5, sys, 2, true, THINK_DEFAULT, tools,
                               out, sizeof(out));
    assert(!strncmp(out, "<|im_start|>system\nSys.\n\n# Tools\n\nYou are provided with "
                         "function signatures within <tools></tools> XML tags:\n<tools>\n"
                         "{\"type\": \"function\"", 130));
    assert(strstr(out, "- param-value may be multi-line. If it contains <, & or newline "
                       "characters, wrap it in a CDATA block: <param name=\"param-name\">"
                       "<![CDATA[...multi-line value...]]></param><|im_end|>\n<|im_start|>user\nQ"));
    assert(strstr(out, "<tool_call>") == NULL);
    const chat_msg sep[] = { CHAT_MSG("system", "Pre <tool_def_sep> post"), CHAT_MSG("user", "Q") };
    render_messages_with_tools(TMPL_MINICPM5, sep, 2, true, THINK_DEFAULT, tools,
                               out, sizeof(out));
    assert(!strncmp(out, "<|im_start|>system\nPre # Tools\n\n", 32));
    assert(strstr(out, "]]></param> post<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"));
    jv_free(tools);
}

// MiMo (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B chat_template.jinja), pinned
// against the template's bytes: no newline after <|im_end|>, `<think></think>`
// opening every assistant turn that carries no block of its own, a `tool`
// role kept, tools as a system turn of their own ahead of the caller's, the
// compact XML call replay, and only OFF touching the generation prompt.
static void test_mimo_shape(void) {
    char out[4096];
    assert(template_detect("<|im_start|>{{- '<tool_call><function=' ~ tool_call.name ~ '>' -}}"
                           "<parameter=", NULL) == TMPL_MIMO);
    // Qwen3-Coder's newline-framed opener still detects as Qwen3-Coder
    assert(template_detect("<|im_start|><tool_call>\n<function=x>\n<parameter=y>", NULL)
           == TMPL_QWEN3_CODER);
    assert(template_from_name("mimo") == TMPL_MIMO);
    assert(!strcmp(template_name(TMPL_MIMO), "mimo"));
    const char *to = NULL, *tc = NULL;
    assert(template_think_tags(TMPL_MIMO, &to, &tc) && !strcmp(tc, "</think>"));

    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    render_messages(TMPL_MIMO, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|><|im_start|>assistant\n") == 0);
    render_messages(TMPL_MIMO, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|><|im_start|>assistant\n") == 0);
    render_messages(TMPL_MIMO, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|><|im_start|>assistant\n<think></think>") == 0);

    const chat_msg hist[] = {
        CHAT_MSG("system", "Sys."),
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "A."),
        CHAT_MSG("tool", "{\"t\": 1}"),
        CHAT_MSG("assistant", "<think>why</think>B."),
    };
    render_messages(TMPL_MIMO, hist, 5, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>system\nSys.<|im_end|>"
                       "<|im_start|>user\nHI<|im_end|>"
                       "<|im_start|>assistant\n<think></think>A.<|im_end|>"
                       "<|im_start|>tool\n{\"t\": 1}<|im_end|>"
                       "<|im_start|>assistant\n<think>why</think>B.<|im_end|>") == 0);

    const char *calls_src =
        "[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":2}\"}},"
        "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Bergen\\\"}\"}}]";
    jv *calls = json_parse(calls_src, strlen(calls_src));
    assert(calls && calls->n == 2);
    sbuf b = {0};
    tool_history_render_for(TMPL_MIMO, calls, true, &b);
    assert(!strcmp(b.s, "<tool_call><function=get_weather><parameter=city>Oslo</parameter>"
                        "<parameter=days>2</parameter></function></tool_call>"
                        "<tool_call><function=get_weather><parameter=city>Bergen</parameter>"
                        "</function></tool_call>"));
    free(b.s);
    jv_free(calls);

    const char *tools_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
    jv *tools = json_parse(tools_src, strlen(tools_src));
    const chat_msg sys[] = { CHAT_MSG("system", "Sys."), CHAT_MSG("user", "Q") };
    render_messages_with_tools(TMPL_MIMO, sys, 2, true, THINK_DEFAULT, tools, out, sizeof(out));
    assert(!strncmp(out, "<|im_start|>system\nYou are provided with the following tools:\n\n<tools>\n"
                         "{\"type\": \"function\"", 90));
    assert(strstr(out, "\n</tools><|im_end|><|im_start|>system\nSys.<|im_end|>"
                       "<|im_start|>user\nQ<|im_end|><|im_start|>assistant\n"));
    jv_free(tools);
}

// K2-Horizon (the template in IFM's K2-Horizon GGUFs): detection, the
// generation prompt's two shapes, the effort the build serves, and the
// assistant body the template writes when the history carries no reasoning
// field (an empty think block, or the block the content holds, split out).
static void test_k2h_shape(void) {
    char out[8192];
    assert(template_detect("{{- bos_token }}<|ifm|im_start|>", NULL) == TMPL_K2H);
    assert(template_from_name("k2-horizon") == TMPL_K2H);
    assert(!strcmp(template_name(TMPL_K2H), "k2-horizon"));
    const char *o = NULL, *c = NULL;
    assert(template_think_tags(TMPL_K2H, &o, &c) && !strcmp(o, "<ifm|think>") &&
           !strcmp(c, "</ifm|think>"));
    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    render_messages(TMPL_K2H, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|ifm|im_start|>user\nHI<|ifm|im_end|>"
                        "<|ifm|im_start|>assistant\n<ifm|think>\n"));
    render_messages(TMPL_K2H, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(!strcmp(out, "<|ifm|im_start|>user\nHI<|ifm|im_end|>"
                        "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n"));
    // history: a plain answer gets the empty block; a block in the content
    // is split out of it (the template's own `</ifm|think>` split); system
    // turns after the first and tool turns are turns of their own
    const chat_msg hist[] = {
        CHAT_MSG("system", "S"), CHAT_MSG("user", "Q1"),
        CHAT_MSG("assistant", "\nA1"),
        CHAT_MSG("user", "Q2"),
        CHAT_MSG("assistant", "<ifm|think_fast>\nshort\n\n</ifm|think_fast>\n\nA2"),
        CHAT_MSG("system", "S2"), CHAT_MSG("tool", "r1"), CHAT_MSG("tool", "r2"),
    };
    render_messages(TMPL_K2H, hist, 8, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out,
        "<|ifm|im_start|>system\nS<|ifm|im_end|>"
        "<|ifm|im_start|>user\nQ1<|ifm|im_end|>"
        "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\nA1<|ifm|im_end|>"
        "<|ifm|im_start|>user\nQ2<|ifm|im_end|>"
        "<|ifm|im_start|>assistant\n<ifm|think_fast>\nshort\n</ifm|think_fast>\nA2<|ifm|im_end|>"
        "<|ifm|im_start|>system\nS2<|ifm|im_end|>"
        "<|ifm|im_start|>tool\nr1<|ifm|im_end|><|ifm|im_start|>tool\nr2<|ifm|im_end|>"));
    // a reasoning field wins over a block in the content, which then stays
    sbuf b = {0};
    k2h_assistant_body("R", NULL, "x</ifm|think>y", NULL, &b);
    tok_strip_marks(b.s);
    assert(!strcmp(b.s, "<ifm|think>\nR\n</ifm|think>\nx</ifm|think>y"));
    free(b.s);
    // effort: high (and absent) served; medium and low refused by name;
    // anything else is the template's own refusal
    const char *why = NULL;
    jv *r = json_parse("{}", 2);
    assert(req_k2h_effort(r, &why) == 0 && !why);
    jv_free(r);
    r = json_parse("{\"reasoning_effort\":\"high\"}", 27);
    assert(req_k2h_effort(r, &why) == 0);
    jv_free(r);
    const char *med = "{\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"}}";
    r = json_parse(med, strlen(med));
    assert(req_k2h_effort(r, &why) < 0 && strstr(why, "<ifm|think_fast>"));
    jv_free(r);
    r = json_parse("{\"reasoning_effort\":\"xhigh\"}", 28);
    assert(req_k2h_effort(r, &why) < 0 && strstr(why, "must be one of high, medium, low"));
    jv_free(r);
}

// K2-Horizon's tool-schema torture set (tests/fixtures/k2-horizon-tool-
// schemas.json, the publisher template's own renders, recorded by
// scripts/k2h-tool-schema-fixture.py): each case renders byte for byte
// what the template renders, or is refused where the template raises, or
// (`runner_refuses`) is refused by the envelope's JSON Schema check, as for
// every family, before any template sees it. The server runs the same two
// checks in the same order.
static void test_k2h_tool_schema_fixture(void) {
    const char *path = "tests/fixtures/k2-horizon-tool-schemas.json";
    FILE *f = fopen(path, "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *src = malloc((size_t)n + 1);
    assert(src && fread(src, 1, (size_t)n, f) == (size_t)n);
    src[n] = 0;
    fclose(f);
    jv *doc = json_parse(src, (size_t)n);
    assert(doc);
    jv *cases = jv_get(doc, "cases");
    assert(cases && cases->type == J_ARR && cases->n >= 40);
    static char out[1 << 17];
    const chat_msg user[] = { CHAT_MSG("user", "Hi") };
    int renders = 0, raises = 0, refused = 0;
    for (int i = 0; i < cases->n; i++) {
        jv *c = cases->items[i];
        const char *id = jv_str(jv_get(c, "id"), "?");
        jv *tools = jv_get(c, "tools");
        const char *want = jv_str(jv_get(c, "render"), NULL);
        const char *raise = jv_str(jv_get(c, "raises"), NULL);
        const char *ref = jv_str(jv_get(c, "runner_refuses"), NULL);
        char err[512] = "";
        tool_envelope env;
        int rc = tool_envelope_build_ex(tools, NULL, NULL, true, &env, err, sizeof err);
        tool_envelope_free(&env);
        bool env_refused = rc < 0;
        bool tmpl_refused = !env_refused &&
                            !template_tools_check(TMPL_K2H, tools, err, sizeof err);
        if (ref) {
            if (!env_refused || !strstr(err, ref))
                fprintf(stderr, "k2h fixture %s: expected the schema check to refuse (%s), got: %s\n",
                        id, ref, err[0] ? err : "a render");
            assert(env_refused && strstr(err, ref));
            refused++;
        } else if (raise) {
            const char *msg = strstr(raise, ": ");
            bool named = !strncmp(raise, "TypeError", 9) || env_refused ||
                         (msg && strstr(err, msg + 2));
            if (!(env_refused || tmpl_refused) || !named)
                fprintf(stderr, "k2h fixture %s: the template raises (%s), Runner: %s\n",
                        id, raise, err[0] ? err : "rendered");
            assert((env_refused || tmpl_refused) && named);
            raises++;
        } else {
            assert(want);
            if (env_refused || tmpl_refused)
                fprintf(stderr, "k2h fixture %s: refused (%s), the template renders it\n", id, err);
            assert(!env_refused && !tmpl_refused);
            size_t k = render_messages_with_tools(TMPL_K2H, user, 1, true, THINK_DEFAULT,
                                                  tools, out, sizeof out);
            assert(k < sizeof out);
            if (strcmp(out, want)) {
                size_t d = 0;
                while (out[d] && out[d] == want[d]) d++;
                fprintf(stderr, "k2h fixture %s differs at byte %zu:\n runner: %.120s\n oracle: %.120s\n",
                        id, d, out + (d > 40 ? d - 40 : 0), want + (d > 40 ? d - 40 : 0));
            }
            assert(!strcmp(out, want));
            renders++;
        }
    }
    assert(renders >= 25 && raises >= 12 && refused >= 6);
    jv_free(doc);
    free(src);
}

// flint (RecursiveSI/flint): role tokens with nothing between turns, the
// caller's text through the template's flint_text (think tags dropped, role
// tokens escaped, one pass per replace in its order), the tool preamble as a
// system turn of its own ahead of the first non-system message, and the
// generation prompt <|assistant|> alone.
static void test_flint_shape(void) {
    char out[8192];
    assert(template_detect("{%- macro flint_text(t) -%}<|user|>", NULL) == TMPL_FLINT);
    assert(template_from_name("flint") == TMPL_FLINT && !strcmp(template_name(TMPL_FLINT), "flint"));
    const chat_msg hist[] = {
        CHAT_MSG("system", "S"), CHAT_MSG("user", "a<think>b</think>c <|user|> <th<think>ink>"),
        CHAT_MSG("assistant", "A1"), CHAT_MSG("tool", "r <|observation|>"),
    };
    render_messages(TMPL_FLINT, hist, 4, true, THINK_DEFAULT, out, sizeof(out));
    // `<th<think>ink>` loses the inner tag and keeps the one it spells: the
    // template's replace runs once over the string
    assert(!strcmp(out, "<|system|>S<|user|>abc &lt;|user|&gt; <think>"
                        "<|assistant|>A1<|observation|><tool_response>r &lt;|observation|&gt;"
                        "</tool_response><|assistant|>"));
    jv *tools = json_parse("[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]", 45);
    assert(tools);
    const chat_msg sys_only[] = { CHAT_MSG("system", "S") };
    render_messages_with_tools(TMPL_FLINT, sys_only, 1, true, THINK_DEFAULT, tools, out, sizeof(out));
    // no non-system message: the preamble follows every system turn
    assert(!strncmp(out, "<|system|>S<|system|>\n# Tools\n", 29));
    assert(strstr(out, "<tools>{\"name\": \"f\"}</tools>\n\n"));
    const chat_msg u[] = { CHAT_MSG("user", "Hi") };
    render_messages_with_tools(TMPL_FLINT, u, 1, true, THINK_DEFAULT, tools, out, sizeof(out));
    assert(!strncmp(out, "<|system|>\n# Tools\n", 18));
    assert(strstr(out, "</tool_call>\n<|user|>Hi<|assistant|>"));
    jv_free(tools);
    const char *o = NULL, *c = NULL;
    assert(template_think_tags(TMPL_FLINT, &o, &c) && !strcmp(o, "<think>"));
}

// Spark X2.6 and X2.5 (XHToken chat_template.jinja), pinned against the
// templates' bytes: the system block written whatever the conversation, the
// effort text (X2.6 only), `<think>` pre-seeded by default and `</think>` when
// off, a bare `</think>` on a history turn without reasoning, consecutive tool
// results under one <|Tool|> turn, the GLM-style call replay, and the two
// declaration spellings.
static void test_spark_shape(void) {
    char out[8192];
    assert(template_detect("<|System|> <|Bot|> thinking_effort", NULL) == TMPL_SPARK);
    assert(template_detect("<|System|> <|Bot|>", NULL) == TMPL_SPARK25);
    assert(template_from_name("spark") == TMPL_SPARK && template_from_name("spark25") == TMPL_SPARK25);
    const char *sys26 = "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.\n`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low` and `high`.\nNow the system is invoked with `thinking_effort=high`.<｜end▁of▁sentence｜>";
    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    char want[8192];
    render_messages(TMPL_SPARK, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof want, "%s""<｜start▁of▁sentence｜><|User|>HI" "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>", sys26);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_SPARK, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_SPARK, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant." "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>HI" "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>") == 0);
    render_messages(TMPL_SPARK, one, 1, true, THINK_ON | THINK_EFFORT_LOW, out, sizeof(out));
    assert(strstr(out, "Now the system is invoked with `thinking_effort=low`.<｜end▁of▁sentence｜>"));
    render_messages(TMPL_SPARK25, one, 1, true, THINK_ON | THINK_EFFORT_LOW, out, sizeof(out));
    assert(strcmp(out, "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant." "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>HI" "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>") == 0);

    const chat_msg hist[] = {
        CHAT_MSG("system", "Sys."),
        CHAT_MSG("user", "HI"),
        CHAT_MSG("assistant", "A."),
        CHAT_MSG("tool", "1"),
        CHAT_MSG("tool", "2"),
        CHAT_MSG("assistant", "<think>why</think>B."),
        CHAT_MSG("system", "Later."),
    };
    render_messages(TMPL_SPARK25, hist, 7, false, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.\n\nSys.<｜end▁of▁sentence｜>"
                       "<｜start▁of▁sentence｜><|User|>HI" "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>A.<｜end▁of▁sentence｜>"
                       "<｜start▁of▁sentence｜><|Tool|><tool_response>1</tool_response><tool_response>2</tool_response><｜end▁of▁sentence｜>"
                       "<｜start▁of▁sentence｜><|Bot|><think>why</think>B.<｜end▁of▁sentence｜>"
                       "<｜start▁of▁sentence｜><|System|>\nLater.<｜end▁of▁sentence｜>") == 0);

    const char *calls_src =
        "[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":[1,2]}\"}},"
        "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Bergen\\\"}\"}}]";
    jv *calls = json_parse(calls_src, strlen(calls_src));
    sbuf b = {0};
    tool_history_render_for(TMPL_SPARK, calls, true, &b);
    assert(!strcmp(b.s, "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Oslo</arg_value>"
                        "<arg_key>days</arg_key><arg_value>[1, 2]</arg_value></tool_call>"
                        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Bergen</arg_value></tool_call>"));
    free(b.s); jv_free(calls);

    const char *tools_src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
    jv *tools = json_parse(tools_src, strlen(tools_src));
    render_messages_with_tools(TMPL_SPARK, one, 1, true, THINK_OFF, tools, out, sizeof(out));
    assert(strstr(out, "you are a helpful assistant.\n\n## Tools\nYou have access to the following functions:\n<tools>\n"
                       "{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}\n</tools><｜end▁of▁sentence｜>"));
    render_messages_with_tools(TMPL_SPARK25, one, 1, true, THINK_OFF, tools, out, sizeof(out));
    assert(strstr(out, "you are a helpful assistant.## Tools\nYou have access to the following functions:\n<tools>\n"
                       "{\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}\n</tools><｜end▁of▁sentence｜>"));
    jv_free(tools);
}

// LFM2.5-8B-A1B's GGUF template against the 1.2B's: one framing, told apart
// by the line that writes a string argument (raw against escaped), each name
// round-tripping, and the same think tags.
static void test_lfm2_8b_shape(void) {
    char a[256], b[256];
    const char *head = "{{- bos_token -}}<|im_start|>List of tools: [<|tool_call_start|>";
    snprintf(a, sizeof a, "%s{{- \"'\" + arg_value + \"'\" -}}", head);
    snprintf(b, sizeof b, "%s{{- \"'\" + (arg_value | replace(\"\\\\\", \"\\\\\\\\\")) + \"'\" -}}", head);
    assert(template_detect(a, NULL) == TMPL_LFM2_8B);
    assert(template_detect(b, NULL) == TMPL_LFM2);
    // the 24B's revision: the 1.2B's escaped line, and a generation prompt
    // that opens the thought
    char c24[384];
    snprintf(c24, sizeof c24, "%s{%%- if add_generation_prompt -%%}{{- \"<|im_start|>assistant\\n<think>\" -}}", b);
    assert(template_detect(c24, NULL) == TMPL_LFM2_24B);
    assert(template_from_name("lfm2-24b") == TMPL_LFM2_24B);
    assert(!strcmp(template_name(TMPL_LFM2_24B), "lfm2-24b"));
    const chat_msg hi[] = { CHAT_MSG("user", "HI") };
    char g[256];
    render_state st24 = {0};
    render_messages_state(TMPL_LFM2_24B, hi, 1, true, THINK_DEFAULT, NULL, g, sizeof g, &st24);
    assert(st24.reasoning_open && !strcmp(st24.opener, "<think>"));
    assert(template_from_name("lfm2-8b") == TMPL_LFM2_8B);
    assert(!strcmp(template_name(TMPL_LFM2_8B), "lfm2-8b"));
    const char *o = NULL, *c = NULL;
    assert(template_think_tags(TMPL_LFM2_8B, &o, &c) && !strcmp(o, "<think>") && !strcmp(c, "</think>"));
    char x[1024], y[1024];
    const chat_msg conv[] = { CHAT_MSG("system", "Sys."), CHAT_MSG("user", "HI"),
                              CHAT_MSG("assistant", "Yo."), CHAT_MSG("tool", "{}") };
    render_messages(TMPL_LFM2_8B, conv, 4, true, THINK_DEFAULT, x, sizeof x);
    render_messages(TMPL_LFM2, conv, 4, true, THINK_DEFAULT, y, sizeof y);
    assert(!strcmp(x, y));
    assert(!strcmp(x, "<|im_start|>system\nSys.<|im_end|>\n<|im_start|>user\nHI<|im_end|>\n"
                      "<|im_start|>assistant\nYo.<|im_end|>\n<|im_start|>tool\n{}<|im_end|>\n"
                      "<|im_start|>assistant\n"));
}

// Qwen3 strips absent reasoning from the last historical assistant turn but
// still emits the empty thought wrapper. That framing is part of the training
// prompt whether or not another generation prompt follows it.
static void test_chatml_think_trailing_history_keeps_empty_thought(void) {
    const chat_msg msgs[] = {
        CHAT_MSG("user", "Why is the sky blue?"),
        CHAT_MSG("assistant", "Blue, because of Rayleigh scattering."),
    };
    char out[1024];
    const char *history =
        "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        "Blue, because of Rayleigh scattering.<|im_end|>\n";

    render_messages(TMPL_CHATML_THINK, msgs, 2, false, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, history) == 0);
    render_messages(TMPL_CHATML_THINK, msgs, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    char want[1200];
    snprintf(want, sizeof(want), "%s<|im_start|>assistant\n", history);
    assert(strcmp(out, want) == 0);

    // Qwen2.5 does not carry Qwen3's historical thinking convention.
    render_messages(TMPL_CHATML, msgs, 2, false, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strstr(out, "<think>") == NULL);
}

// A tool result is NOT a `tool` turn on ChatML. Every reference in the family
// converts it into a USER turn wrapping the payload in <tool_response>, and
// groups consecutive results under one turn:
//
//   {%- elif message.role == "tool" %}
//       {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
//           {{- '<|im_start|>user' }}
//       {%- endif %}
//       {{- '\n<tool_response>\n' }}{{- content }}{{- '\n</tool_response>' }}
//       {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
//           {{- '<|im_end|>\n' }}
//       {%- endif %}
//
// -- Qwen/Qwen3-4B tokenizer_config.json; Qwen/Qwen2.5-7B-Instruct's is the
// same block keyed on `loop.index0 == 0`, and ornith-ai/Ornith-1.0-9B's on
// `loop.previtem`. Three independent references, one shape.
//
// Runner used to emit `<|im_start|>tool\n{...}<|im_end|>` -- a role header no
// ChatML checkpoint is trained on -- while already doing this conversion on
// its own ORNITH path. The goldens are the reference renders of these exact
// conversations, not runner's prior output.
static void test_chatml_tool_result_renders_as_a_user_tool_response(void) {
    char out[1024];

    const chat_msg one[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
    };
    const char *want_one =
        "<|im_start|>user\nWeather in Oslo?<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"temp_c\": -3}\n"
        "</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n";
    render_messages(TMPL_CHATML, one, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out, want_one) == 0);
    // the branch is shared: chatml-think must get it too, and its own
    // thinking control must still work on top of the rewritten turn
    render_messages(TMPL_CHATML_THINK, one, 2, true, THINK_DEFAULT,
                    out, sizeof(out));
    assert(strcmp(out, want_one) == 0);
    render_messages(TMPL_CHATML_THINK, one, 2, true, THINK_OFF,
                    out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nWeather in Oslo?<|im_end|>\n"
                       "<|im_start|>user\n<tool_response>\n{\"temp_c\": -3}\n"
                       "</tool_response><|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);

    // consecutive results share ONE user turn, separated by a bare newline
    const chat_msg two[] = {
        CHAT_MSG("user", "Weather in Oslo?"),
        CHAT_MSG("tool", "{\"temp_c\": -3}"),
        CHAT_MSG("tool", "{\"temp_c\": 1}"),
        CHAT_MSG("user", "thanks"),
    };
    render_messages(TMPL_CHATML, two, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|im_start|>user\nWeather in Oslo?<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"temp_c\": -3}\n</tool_response>"
        "\n<tool_response>\n{\"temp_c\": 1}\n</tool_response><|im_end|>\n"
        "<|im_start|>user\nthanks<|im_end|>\n"
        "<|im_start|>assistant\n") == 0);

    // and no `tool` header survives anywhere
    assert(strstr(out, "<|im_start|>tool") == NULL);
}

// Muse's own template places tool metadata after the reasoning-strength line,
// derives valid recipient namespaces from dotted function names, and renders
// tool results as named tool turns.  Keep the whole turn byte-exact: moving
// any of these fragments changes the prompt the real model sees.
// The `parameters` object is SPACED (`, ` / `: `), not compact: muse.jinja:73
// renders it through jinja's `tojson`, whose default separators are those.
// This golden previously pinned runner's own compact output -- it was written
// from the implementation rather than the oracle, which is the exact
// circularity that let a family drift. Expected bytes here come from the
// reference render, not from jv_dump.
static void test_muse_tools_and_result_golden(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}}}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"math.add\","
        "\"description\":\"Add values\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"a\":{\"type\":\"integer\"}}}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = {
        { .role = "user", .content = "Weather?" },
        { .role = "tool", .content = "sunny", .name = "weather.get" },
    };
    char out[8192];
    render_messages_with_tools(TMPL_MUSE, msgs, 2, true, THINK_DEFAULT,
                               tools, out, sizeof(out));
    assert(strcmp(out,
        "<|start|>system<|message|>You are a helpful AI assistant.\n"
        "Knowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n"
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n// Tool metadata\n"
        "{\"name\": \"weather\", \"description\": \"\"}\n"
        "{\"name\": \"math\", \"description\": \"\"}\n"
        "// Function schemas\n"
        "{\"name\": \"weather.get\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}\n"
        "{\"name\": \"math.add\", \"description\": \"Add values\", \"parameters\": {\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}}}}\n\n"
        "Here's an example of how to call a function in the tool set:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
        "to=example_tool_name.example_function_name\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "# Valid recipients: \"self\", \"weather.*\", \"math.*\", \"user\".<|eot|>"
        "<|start|>user<|message|>Weather?<|eot|>"
        "<|start|>tool weather.get<|message|><tool_output name=\"weather.get\">\n"
        "sunny\n</tool_output><|eot|>"
        "<|start|>assistant") == 0);
    jv_free(tools);
}

// Meta's own template replays an assistant message's reasoning_content as its
// own turn, `<|start|>assistant to=self<|message|>` REASONING `<|eom|>`, before
// the answer; the chat surface hands it over on the `analysis` channel, as it
// does for Harmony. A to=self turn that was never replayed could not be
// byte-checked through the chat endpoint (the lab, 2026-09-16).
static void test_muse_replays_reasoning(void) {
    const chat_msg msgs[] = {
        { .role = "user", .content = "Convert 12 EUR to CHF" },
        { .role = "assistant", .content = "I need the rate first.", .channel = "analysis" },
        { .role = "assistant", .content = "About 11.2 CHF." },
        { .role = "user", .content = "Thanks" },
    };
    char out[4096];
    render_messages_with_tools(TMPL_MUSE, msgs, 4, true, THINK_DEFAULT,
                               NULL, out, sizeof(out));
    assert(strstr(out,
        "<|start|>user<|message|>Convert 12 EUR to CHF<|eot|>"
        "<|start|>assistant to=self<|message|>I need the rate first.<|eom|>"
        "<|start|>assistant to=user<|message|>About 11.2 CHF.<|eot|>"
        "<|start|>user<|message|>Thanks<|eot|>") != NULL);
    assert(strstr(out, "to=user<|message|>I need the rate first.") == NULL);
}

static void test_muse_reasoning_strength(void) {
    // the reference's `reasoning_strength` kwarg: the word verbatim, "high"
    // when absent; a caller's own directive is normalised ("Reasoning
    // effort" -> "Reasoning strength") and the kwarg line is then skipped
    const chat_msg one[] = { { .role = "user", .content = "HI" } };
    char out[4096];
    render_messages(TMPL_MUSE, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out, "Knowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients") != NULL);
    render_messages(TMPL_MUSE, one, 1, true, THINK_DEFAULT | THINK_EFFORT_LOW, out, sizeof(out));
    assert(strstr(out, "\n\nReasoning strength: low.\n\n# Valid recipients") != NULL);
    assert(strstr(out, "high") == NULL);
    render_messages(TMPL_MUSE, one, 1, true, THINK_ON | THINK_EFFORT_MEDIUM, out, sizeof(out));
    assert(strstr(out, "\n\nReasoning strength: medium.\n\n# Valid recipients") != NULL);
    assert(strstr(out, "<|start|>assistant to=self<|message|>") != NULL);

    const chat_msg own[] = {
        { .role = "system", .content = "Be terse. Reasoning effort: low." },
        { .role = "user", .content = "HI" },
    };
    render_messages(TMPL_MUSE, own, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out, "<|start|>system<|message|>Be terse. Reasoning strength: low.\n\n# Valid recipients") != NULL);
    assert(strstr(out, "Reasoning strength: high") == NULL);
    assert(strstr(out, "Reasoning effort") == NULL);

    const chat_msg own2[] = {
        { .role = "system", .content = "Be terse." },
        { .role = "user", .content = "HI" },
    };
    render_messages(TMPL_MUSE, own2, 2, true, THINK_DEFAULT | THINK_EFFORT_LOW, out, sizeof(out));
    assert(strstr(out, "<|start|>system<|message|>Be terse.\n\nReasoning strength: low.\n\n# Valid recipients") != NULL);

    const chat_msg own3[] = {
        { .role = "system", .content = "REASONING EFFORT high please, and reasoning Effort is not a casing the reference rewrites" },
        { .role = "user", .content = "HI" },
    };
    render_messages(TMPL_MUSE, own3, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(strstr(out, "REASONING STRENGTH high please, and reasoning Effort is not") != NULL);
    assert(strstr(out, "\n\nReasoning strength: high.") == NULL);
}

static void test_muse_response_format(void) {
    // R6.110: meta-models/Muse-Glimmer-30B (1297fd7d) appends
    // render_response_format() to both system-message paths after
    // render_reasoning() when response_format.type is json_schema.
    const char *sch_src =
        "{\"type\":\"object\",\"properties\":{"
        "\"zeta\":{\"type\":\"string\",\"description\":\"caf\\u00e9 <tag & attr='x'>\"},"
        "\"alpha\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"examples\":[[1,2],[3,4]]}"
        "},\"required\":[\"zeta\",\"alpha\"],\"additionalProperties\":false}";
    jv *sch = json_parse(sch_src, strlen(sch_src));
    assert(sch != NULL);

    const char *want_sentence =
        "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: "
        "{\"type\": \"object\", \"properties\": {\"zeta\": {\"type\": \"string\", \"description\": \"café <tag & attr='x'>\"}, "
        "\"alpha\": {\"type\": \"array\", \"items\": {\"type\": \"integer\"}, \"examples\": [[1, 2], [3, 4]]}}, "
        "\"required\": [\"zeta\", \"alpha\"], \"additionalProperties\": false}\n\n# Valid recipients:";

    char out[4096];
    render_state st;
    const chat_msg no_sys[] = { { .role = "user", .content = "HI" } };
    size_t n = render_messages_state_rf(TMPL_MUSE, no_sys, 1, true, THINK_DEFAULT,
                                        NULL, sch, out, sizeof(out), &st);
    assert(n < sizeof(out));
    tok_strip_marks(out);
    assert(strstr(out, want_sentence) != NULL);

    const chat_msg with_sys[] = {
        { .role = "system", .content = "Be brief. Reasoning effort: low." },
        { .role = "user", .content = "HI" },
    };
    n = render_messages_state_rf(TMPL_MUSE, with_sys, 2, true, THINK_DEFAULT,
                                 NULL, sch, out, sizeof(out), &st);
    assert(n < sizeof(out));
    tok_strip_marks(out);
    assert(strstr(out, "<|start|>system<|message|>Be brief. Reasoning strength: low.") != NULL);
    assert(strstr(out, want_sentence) != NULL);

    n = render_messages_state_rf(TMPL_MUSE, no_sys, 1, true, THINK_DEFAULT,
                                 NULL, NULL, out, sizeof(out), &st);
    assert(n < sizeof(out));
    tok_strip_marks(out);
    assert(strstr(out, "must adhere") == NULL);

    n = render_messages_state_rf(TMPL_CHATML, no_sys, 1, true, THINK_DEFAULT,
                                 NULL, sch, out, sizeof(out), &st);
    assert(n < sizeof(out));
    tok_strip_marks(out);
    assert(strstr(out, "must adhere") == NULL);
    jv_free(sch);
}

// R4.12.20: a bare tool name in the valid-recipients line. The reference
// renders every name as a namespace pattern; discussion #60's patch renders a
// bare name verbatim and keeps the pattern for a dotted one. The reference
// rendering is the default; the request bits and the server default select
// the patched one.
static void test_muse_bare_recipients(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"weather.get\",\"parameters\":{}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"weather.forecast\",\"parameters\":{}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"read.file\",\"parameters\":{}}}]";
    jv *tools = json_parse(src, strlen(src));
    assert(tools != NULL);
    const chat_msg msgs[] = { { .role = "user", .content = "Go." } };
    char out[8192];
    // default: the reference rendering, one pattern per namespace prefix
    assert(!template_bare_recipients());
    render_messages_with_tools(TMPL_MUSE, msgs, 1, true, THINK_DEFAULT, tools, out, sizeof(out));
    assert(strstr(out, "# Valid recipients: \"self\", \"read.*\", \"weather.*\", \"bash.*\", \"user\".<|eot|>") != NULL);
    // the request asks for the patched rendering: bare names verbatim, once
    // each; dotted names keep one pattern per namespace, so read and
    // read.file yield both "read" and "read.*"
    render_messages_with_tools(TMPL_MUSE, msgs, 1, true, THINK_DEFAULT | THINK_BARE_RECIPIENTS, tools, out, sizeof(out));
    assert(strstr(out, "# Valid recipients: \"self\", \"read\", \"weather.*\", \"bash\", \"read.*\", \"user\".<|eot|>") != NULL);
    // the server default flips it; a request saying false gets the reference back
    template_set_bare_recipients(true);
    render_messages_with_tools(TMPL_MUSE, msgs, 1, true, THINK_DEFAULT, tools, out, sizeof(out));
    assert(strstr(out, "\"self\", \"read\", \"weather.*\", \"bash\", \"read.*\", \"user\"") != NULL);
    render_messages_with_tools(TMPL_MUSE, msgs, 1, true, THINK_DEFAULT | THINK_NS_RECIPIENTS, tools, out, sizeof(out));
    assert(strstr(out, "\"self\", \"read.*\", \"weather.*\", \"bash.*\", \"user\"") != NULL);
    template_set_bare_recipients(false);
    // the effort bits and the recipients bits do not collide
    render_messages_with_tools(TMPL_MUSE, msgs, 1, true, THINK_EFFORT_LOW | THINK_BARE_RECIPIENTS, tools, out, sizeof(out));
    assert(strstr(out, "Reasoning strength: low.") != NULL);
    assert(strstr(out, "\"self\", \"read\", \"weather.*\"") != NULL);
    // the tool metadata block is untouched by the switch (one entry per prefix)
    assert(strstr(out, "// Tool metadata\n{\"name\": \"read\", \"description\": \"\"}\n{\"name\": \"weather\", \"description\": \"\"}\n{\"name\": \"bash\", \"description\": \"\"}\n// Function schemas") != NULL);
    jv_free(tools);
    // the request reader: absent means the server default, a non-boolean is refused
    const char *r1 = "{\"bare_recipients\": true}";
    const char *r2 = "{\"chat_template_kwargs\": {\"bare_recipients\": false}}";
    const char *r3 = "{\"bare_recipients\": \"yes\"}";
    const char *r4 = "{}";
    jv *q1 = json_parse(r1, strlen(r1)); jv *q2 = json_parse(r2, strlen(r2));
    jv *q3 = json_parse(r3, strlen(r3)); jv *q4 = json_parse(r4, strlen(r4));
    assert(req_bare_recipients(q1) == THINK_BARE_RECIPIENTS);
    assert(req_bare_recipients(q2) == THINK_NS_RECIPIENTS);
    assert(req_bare_recipients(q3) == -1);
    assert(req_bare_recipients(q4) == 0);
    jv_free(q1); jv_free(q2); jv_free(q3); jv_free(q4);
}

static void test_muse_tool_result_id_resolves_prior_name(void) {
    const char *src =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_7\","
        "\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_7\",\"content\":\"sunny\"}]";
    jv *messages = json_parse(src, strlen(src));
    assert(messages != NULL);
    assert(!strcmp(tool_result_name(messages, 1), "weather.get"));
    jv_free(messages);
}

static void test_tool_result_id_survives_a_nameless_matching_call(void) {
    // The matched call carries an id but no function name -- a shape a client
    // can send and a translated Anthropic history can produce. Before the fix
    // this returned NULL, i.e. finding the call was WORSE than not finding
    // it: with no match at all the id is handed back and at least identifies
    // the turn. Both cases must now reach the id.
    const char *src =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_7\","
        "\"type\":\"function\",\"function\":{\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_7\",\"content\":\"sunny\"}]";
    jv *messages = json_parse(src, strlen(src));
    assert(messages != NULL);
    const char *got = tool_result_name(messages, 1);
    assert(got != NULL && !strcmp(got, "call_7"));
    jv_free(messages);

    // and an EMPTY name is the same case as an absent one
    const char *empty =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_8\","
        "\"type\":\"function\",\"function\":{\"name\":\"\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_8\",\"content\":\"x\"}]";
    messages = json_parse(empty, strlen(empty));
    assert(messages != NULL);
    got = tool_result_name(messages, 1);
    assert(got != NULL && !strcmp(got, "call_8"));
    jv_free(messages);

    // a LATER call with the same id and a real name wins over the nameless
    // one, which is what "keep looking" buys beyond the id fallback
    const char *later =
        "[{\"role\":\"assistant\",\"tool_calls\":["
        "{\"id\":\"call_9\",\"type\":\"function\",\"function\":{}},"
        "{\"id\":\"call_9\",\"type\":\"function\","
        "\"function\":{\"name\":\"weather.get\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_9\",\"content\":\"x\"}]";
    messages = json_parse(later, strlen(later));
    assert(messages != NULL);
    got = tool_result_name(messages, 1);
    assert(got != NULL && !strcmp(got, "weather.get"));
    jv_free(messages);
}

static void test_gemma4_unconstrained_call_still_yields_json_arguments(void) {
    // The path taken when NO envelope was built -- gemma4 with tools and
    // tool_choice:"none". The generic parser recognises this marker and would
    // copy `{city:<|"|>Oslo<|"|>}` into `arguments` verbatim, which no OpenAI
    // client can json.loads(). Content around the call must survive, and the
    // call itself must come back as JSON.
    sbuf content = {0}, tc = {0};
    const char *doc = "Sure.<|tool_call>call:get_weather"
                      "{city:<|\"|>Oslo<|\"|>,n:2}<tool_call|>";
    sb_put(&content, doc, strlen(doc));
    assert(tool_calls_parse_for(TMPL_GEMMA4, &content, &tc) == 1);
    assert(content.n == 5 && !strncmp(content.s, "Sure.", 5));
    assert(tc.s != NULL);
    assert(strstr(tc.s, "\"name\":\"get_weather\""));
    assert(strstr(tc.s, "{\\\"city\\\":\\\"Oslo\\\",\\\"n\\\":2}"));
    assert(!strstr(tc.s, "<|"));
    free(content.s); free(tc.s);

    // a bare marker in ordinary prose is not a call and must stay content
    content = (sbuf){0}; tc = (sbuf){0};
    const char *prose = "write <|tool_call> to call a tool";
    sb_put(&content, prose, strlen(prose));
    assert(tool_calls_parse_for(TMPL_GEMMA4, &content, &tc) == 0);
    assert(content.n == strlen(prose));
    free(content.s); free(tc.s);
}

// The gemma4 native-argument reader is a recursive descent over MODEL OUTPUT,
// and on the unconstrained path (tools declared, tool_choice "none") that
// output is not grammar-bounded at all: a generation that opens one bracket
// per token nests as deep as the token budget allows, and each level was
// another C stack frame. json.c caps its own parser at 128 levels for exactly
// this reason. This one had no cap.
static void test_gemma4_argument_nesting_is_bounded(void) {
    for (int n = 100; n <= 200; n += 100) {
        sbuf doc = {0}, content = {0}, tc = {0};
        sb_lit(&doc, "<|tool_call>call:x{a:");
        for (int i = 0; i < n; i++) sb_lit(&doc, "[");
        for (int i = 0; i < n; i++) sb_lit(&doc, "]");
        sb_lit(&doc, "}<tool_call|>");
        assert(doc.s != NULL);
        sb_put(&content, doc.s, doc.n);
        int calls = tool_calls_parse_for(TMPL_GEMMA4, &content, &tc);
        if (n == 100) {
            assert(calls == 1);          // inside the limit: an ordinary call
        } else {
            // past it: not a call, and the bytes stay content untouched
            assert(calls == 0);
            assert(content.n == doc.n && !memcmp(content.s, doc.s, doc.n));
        }
        free(doc.s); free(content.s); free(tc.s);
    }
}

// A marker the generic parser decides is NOT a call must leave the answer
// exactly as it was. It did not: the scan compacts `content` in place as it
// goes and publishes the new length only when it found at least one call, so
// the two "not a call" exits -- a marker in prose, and a call whose arguments
// were cut off by the token budget -- moved the read cursor past the 17-byte
// marker without copying it. Every byte after that was written 17 to the left
// while content->n stayed put, so the reply came back with 17 bytes of its own
// tail repeated at the end. The truncated case is the realistic one, and the
// code comment there says "leave as content", which is precisely what it did
// not do.
static void test_a_marker_that_is_not_a_call_leaves_content_intact(void) {
    static const char *const docs[] = {
        // truncated arguments: no closing brace before the end
        "before <|tool_call>call:get_weather{\"city\": \"Oslo\" "
        "and the answer continues past it",
        // the marker spelled out in prose, with no argument object after it
        "reply with <|tool_call>call:NAME and the arguments to call a tool, "
        "which is what the syntax looks like",
    };
    for (size_t i = 0; i < sizeof(docs) / sizeof(*docs); i++) {
        sbuf content = {0}, tc = {0};
        sb_put(&content, docs[i], strlen(docs[i]));
        int n = tool_calls_parse(&content, &tc);
        if (n != 0 || content.n != strlen(docs[i]) ||
            memcmp(content.s, docs[i], content.n)) {
            fprintf(stderr, "tool_calls_parse(\"%s\") = %d, content now "
                    "\"%.*s\"\n", docs[i], n, (int)content.n, content.s);
            abort();
        }
        free(content.s); free(tc.s);
    }
}

static void test_ornith_first_call_is_framed_by_whether_the_turn_spoke(void) {
    // ornith.jinja:106-114 — the FIRST call opens with "\n\n" when the turn
    // carried visible text and with nothing when it did not; every later call
    // opens with "\n". Runner emitted no separator at all, so two calls came
    // out as `</tool_call><tool_call>`, a shape the reference never writes.
    //
    // `turn_has_text` is a parameter and not a test on the buffer, because at
    // this point the buffer already holds ornith's <think> wrapper.
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"a\","
        "\"arguments\":\"{\\\"x\\\":1}\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"b\","
        "\"arguments\":\"{\\\"y\\\":2}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);

    sbuf quiet = {0};
    tool_history_render_for(TMPL_ORNITH, calls, false, &quiet);
    assert(quiet.s && !strncmp(quiet.s, "<tool_call>", 11));
    assert(strstr(quiet.s, "</tool_call>\n<tool_call>"));   // "\n" between
    assert(!strstr(quiet.s, "</tool_call><tool_call>"));     // never bare

    sbuf spoke = {0};
    tool_history_render_for(TMPL_ORNITH, calls, true, &spoke);
    assert(spoke.s && !strncmp(spoke.s, "\n\n<tool_call>", 13));
    assert(strstr(spoke.s, "</tool_call>\n<tool_call>"));

    free(quiet.s); free(spoke.s);
    jv_free(calls);
}

// ibm-granite/granite-4.2-3b chat_template.jinja (2026-09-06), rendered
// through jinja2: the granite42 rows of the conformance gate. The family
// shares ornith's declaration text and call syntax, so detection keys on the
// closed `<think></think>` only granite 4.2 writes.
static void test_detect_and_render_granite42(tokenizer *t) {
    const char *g42 =
        "{%- set content = \"<think></think>\" ~ content -%}"
        "<tool_call>\\n<function=example_function_name>"
        "{{- '<|im_start|>assistant\\n<think>\\n' }}";
    assert(template_detect(g42, t) == TMPL_GRANITE42);
    // Nemotron 3.5 Lightning carries the same two markers (its template is
    // granite 4.2's with Qwen3-Coder's nested-XML declarations), so it is told
    // apart by the `<parameters>` block granite 4.2's JSON declarations never
    // write (lab report 2026-10-09: it was served as granite42).
    const char *n35 =
        "{%- set content = \"<think></think>\" ~ content -%}"
        "{{- '\\n<parameters>' }}"
        "<tool_call>\\n<function=example_function_name>"
        "{{- '<|im_start|>assistant\\n<think>\\n' }}";
    assert(template_detect(n35, t) == TMPL_NEMOTRON35);

    // No system turn given: the reference still opens with an EMPTY one
    // (system_message is "" and therefore defined). Thinking on/default
    // opens the block; off seeds the closed one; no generation prompt, none.
    const chat_msg one[] = { CHAT_MSG("user", "HI") };
    char out[2048];
    const char *head = "<|im_start|>system\n<|im_end|>\n"
                       "<|im_start|>user\nHI<|im_end|>\n";
    char want[512];
    render_messages(TMPL_GRANITE42, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof(want), "%s<|im_start|>assistant\n<think>\n", head);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_GRANITE42, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_GRANITE42, one, 1, true, THINK_OFF, out, sizeof(out));
    snprintf(want, sizeof(want), "%s<|im_start|>assistant\n<think></think>", head);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_GRANITE42, one, 1, false, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, head) == 0);

    // History: a complete thought block BEFORE the last user turn is reduced
    // to the closed block plus what followed it (leading whitespace kept,
    // the whole trimmed); a turn without a block is seeded; the latest turn
    // is verbatim; a system turn is representable mid-conversation.
    const chat_msg msgs[] = {
        CHAT_MSG("system", "SYS"),
        CHAT_MSG("user", "Q1"),
        CHAT_MSG("assistant", "<think>\nPLAN\n</think>\n\nA1"),
        CHAT_MSG("user", "Q2"),
        CHAT_MSG("assistant", "A2 \n"),
        CHAT_MSG("system", "MID"),
        CHAT_MSG("user", "Q3"),
        CHAT_MSG("assistant", "<think>\nPLAN3\n</think>\n\nA3"),
    };
    render_messages(TMPL_GRANITE42, msgs, 8, true, THINK_DEFAULT, out, sizeof(out));
    assert(strcmp(out,
        "<|im_start|>system\nSYS<|im_end|>\n"
        "<|im_start|>user\nQ1<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>\n\nA1<|im_end|>\n"
        "<|im_start|>user\nQ2<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>A2<|im_end|>\n"
        "<|im_start|>system\nMID<|im_end|>\n"
        "<|im_start|>user\nQ3<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nPLAN3\n</think>\n\nA3<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n") == 0);
    char err[128];
    const char *const roles[] = { "system", "user", "assistant", "system" };
    assert(template_roles_valid(TMPL_GRANITE42, roles, 4, false, err, sizeof(err)));
}

// Qwen/Qwen3.8-27B chat_template.jinja (2026-09-06), rendered through
// jinja2: the qwen38 rows of the conformance gate.
static void test_detect_and_render_qwen38(tokenizer *t) {
    const char *q38 =
        "{%- set reasoning_instructions = 'Reasoning effort is set to xhigh.' %}"
        "<tool_call>\\n<function=example_function_name>"
        "{{- '<|im_start|>assistant\\n<think>\\n' }}";
    assert(template_detect(q38, t) == TMPL_QWEN38);

    const char *xhigh =
        "Reasoning effort is set to xhigh. Please think carefully through the "
        "task, validate key assumptions, consider plausible alternatives, and "
        "prioritize correctness, consistency, and clarity in the final answer.";
    const char *low =
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration.";
    char out[4096], want[2048];

    // no system turn: the preamble alone is the system turn while thinking
    // is on (default or explicit); thinking off drops it and closes the
    // generation block; medium effort means no preamble at all
    const chat_msg one[] = { CHAT_MSG("user", " HI ") };
    render_messages(TMPL_QWEN38, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof(want),
             "<|im_start|>system\n%s<|im_end|>\n"
             "<|im_start|>user\nHI<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n", xhigh);
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_QWEN38, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strcmp(out, want) == 0);
    render_messages(TMPL_QWEN38, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);
    render_messages(TMPL_QWEN38, one, 1, true,
                    THINK_DEFAULT | THINK_EFFORT_MEDIUM, out, sizeof(out));
    assert(strcmp(out, "<|im_start|>user\nHI<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n") == 0);
    render_messages(TMPL_QWEN38, one, 1, true,
                    THINK_ON | THINK_EFFORT_LOW, out, sizeof(out));
    snprintf(want, sizeof(want),
             "<|im_start|>system\n%s<|im_end|>\n"
             "<|im_start|>user\nHI<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n", low);
    assert(strcmp(out, want) == 0);

    // a system turn follows the preamble after a blank line; every
    // historical assistant turn keeps its block (an empty one when none was
    // composed), contents are trimmed
    const chat_msg msgs[] = {
        CHAT_MSG("system", "SYS "),
        CHAT_MSG("user", "Q1"),
        CHAT_MSG("assistant", "<think>\n PLAN \n</think>\n\n A1 "),
        CHAT_MSG("user", "Q2"),
        CHAT_MSG("assistant", "A2"),
    };
    render_messages(TMPL_QWEN38, msgs, 5, true, THINK_DEFAULT, out, sizeof(out));
    snprintf(want, sizeof(want),
             "<|im_start|>system\n%s\n\nSYS<|im_end|>\n"
             "<|im_start|>user\nQ1<|im_end|>\n"
             "<|im_start|>assistant\n<think>\nPLAN\n</think>\n\nA1<|im_end|>\n"
             "<|im_start|>user\nQ2<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\nA2<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n", xhigh);
    assert(strcmp(out, want) == 0);
    char err[128];
    const char *const roles[] = { "system", "user", "assistant", "system" };
    assert(!template_roles_valid(TMPL_QWEN38, roles, 4, false, err, sizeof(err)));
}

static void test_qwen38_tool_turns(void) {
    // chat_template.jinja:139-158: a call turn is the block, the trimmed
    // content, a blank line when it spoke, then each call; results share one
    // user turn of <tool_response> blocks. Declarations sit between the
    // preamble and the caller's system text.
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    const char *xml = "<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                      "Oslo\n</parameter>\n</function>\n</tool_call>";
    sbuf quiet = {0};
    assistant_calls_render(TMPL_QWEN38, "", calls, &quiet, NULL);
    assert(quiet.s && !strcmp(quiet.s, xml));
    sbuf spoke = {0};
    assistant_calls_render(TMPL_QWEN38, "Sure.", calls, &spoke, NULL);
    assert(spoke.s && !strncmp(spoke.s, "Sure.\n\n<tool_call>", 18));

    chat_msg msgs[] = {
        CHAT_MSG("user", "W?"),
        { .role = "assistant", .content = spoke.s },
        CHAT_MSG("tool", "R1"),
        CHAT_MSG("tool", "R2"),
    };
    char out[4096], want[2048];
    render_messages(TMPL_QWEN38, msgs, 4, true, THINK_OFF, out, sizeof(out));
    snprintf(want, sizeof(want),
        "<|im_start|>user\nW?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nSure.\n\n%s<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nR1\n</tool_response>"
        "\n<tool_response>\nR2\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n", xml);
    assert(strcmp(out, want) == 0);

    sbuf w = {0};
    assert(!strcmp(tool_result_wrap(TMPL_QWEN38, "R", &w), "tool"));
    free(w.s); free(quiet.s); free(spoke.s);
    jv_free(calls);
}

static void test_granite42_tool_turns(void) {
    // chat_template.jinja:95-118 and 137-149: a call turn is the trimmed
    // content (the seeded block when the turn said nothing), one newline,
    // each call ending in its own newline; results share one user turn and
    // every <tool_response> block ends in a newline of its own.
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    const char *xml = "<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                      "Oslo\n</parameter>\n</function>\n</tool_call>";

    sbuf quiet = {0};
    assistant_calls_render(TMPL_GRANITE42, "", calls, &quiet, NULL);
    assert(quiet.s && quiet.s[0] == '\n' && !strcmp(quiet.s + 1, xml));
    sbuf spoke = {0};
    assistant_calls_render(TMPL_GRANITE42, "Sure. \n", calls, &spoke, NULL);
    assert(spoke.s && !strncmp(spoke.s, "Sure.\n<tool_call>", 17));

    chat_msg msgs[] = {
        CHAT_MSG("user", "W?"),
        { .role = "assistant", .content = quiet.s },
        CHAT_MSG("tool", "R1"),
        CHAT_MSG("tool", "R2"),
    };
    char out[2048];
    render_messages(TMPL_GRANITE42, msgs, 4, true, THINK_DEFAULT, out, sizeof(out));
    char want[1024];
    snprintf(want, sizeof(want),
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\nW?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>\n%s\n<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nR1\n</tool_response>\n"
        "<tool_response>\nR2\n</tool_response>\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n", xml);
    assert(strcmp(out, want) == 0);

    // a result is filed under role "tool" and carried plain: the renderer
    // frames it, unlike ornith's caller-side wrap
    sbuf w = {0};
    assert(!strcmp(tool_result_wrap(TMPL_GRANITE42, "R", &w), "tool"));
    assert(w.s && !strcmp(w.s, "R"));
    free(w.s); free(quiet.s); free(spoke.s);
    jv_free(calls);
}

static void test_llama2_bos_per_turn_and_the_fallback_that_must_not_get_it(void) {
    // Reference: bos_token + '[INST] ' + content.strip() + ' [/INST]' on EVERY
    // user turn. The leading BOS comes from the tokenizer, so only turns 2+
    // carry the literal here.
    chat_msg m[] = {
        { .role = "user",      .content = "one" },
        { .role = "assistant", .content = "  spaced  " },
        { .role = "user",      .content = "two" },
    };
    char buf[512];

    render_messages(TMPL_LLAMA2, m, 3, false, THINK_DEFAULT, buf, sizeof buf);
    // turn 1 has no literal (the tokenizer supplies it), turn 2 does
    assert(!strncmp(buf, "[INST] one [/INST]", 18));
    assert(strstr(buf, "</s><s>[INST] two [/INST]"));
    // and content is stripped, as the reference does
    assert(strstr(buf, " spaced </s>"));
    assert(!strstr(buf, "  spaced  "));

    // The SAME conversation through the id every UNRECOGNISED model lands on:
    // identical markup, no <s> literal. In a vocabulary without <s> as a
    // special it would tokenize as three characters, which is worse than the
    // token being absent -- and until 2026-08-15 this id did not exist, so
    // there was no way to have one without the other.
    char fb[512];
    render_messages(TMPL_LLAMA2_FALLBACK, m, 3, false, THINK_DEFAULT,
                    fb, sizeof fb);
    assert(!strstr(fb, "<s>"));
    assert(strstr(fb, "</s>[INST] two [/INST]"));
    assert(strstr(fb, " spaced </s>"));   // the strip still applies

    // detection: a template nothing recognises is the FALLBACK, not llama-2
    assert(template_detect("{{ some completely unknown framing }}", NULL)
           == TMPL_LLAMA2_FALLBACK);
    // and it cannot be asked for by name -- only detection produces it
    assert(template_from_name("llama2-fallback") == -1);
    // it reports its own name, not "raw": receipts and --caps name the
    // framing the prompt actually had, and "raw" is the unframed template
    assert(strcmp(template_name(TMPL_LLAMA2_FALLBACK), "llama2-fallback") == 0);
    assert(strcmp(template_name(TMPL_RAW), "raw") == 0);
    assert(template_from_name("llama2") == TMPL_LLAMA2);
}

// gemma-4 writes a call's arguments through its own `format_argument` macro
// with escape_keys=False, NOT as JSON: bare object keys, strings delimited by
// the <|"|> token and not escaped inside it, and `| dictsort` order, which
// jinja defaults to case-INSENSITIVE. Every expectation below was read off the
// reference template (models/e2b-q40.gguf tokenizer.chat_template) rendered
// through jinja, not off runner.
static void test_gemma4_tool_history_uses_the_reference_argument_syntax(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"t\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    sbuf out = {0};
    tool_history_render_for(TMPL_GEMMA4, calls, false, &out);
    assert(out.s != NULL);
    assert(strcmp(out.s,
                  "<|tool_call>call:t{city:<|\"|>Oslo<|\"|>}<tool_call|>") == 0);
    free(out.s);
    jv_free(calls);

    // dictsort is case-insensitive and stable: a, B, b, C.
    const char *mixed =
        "[{\"type\":\"function\",\"function\":{\"name\":\"t\",\"arguments\":"
        "\"{\\\"B\\\":1,\\\"a\\\":true,\\\"C\\\":null,\\\"b\\\":[1,\\\"x\\\"]}\""
        "}}]";
    calls = json_parse(mixed, strlen(mixed));
    assert(calls != NULL);
    sbuf m = {0};
    tool_history_render_for(TMPL_GEMMA4, calls, false, &m);
    assert(m.s != NULL);
    assert(strcmp(m.s, "<|tool_call>call:t{a:true,B:1,b:[1,<|\"|>x<|\"|>],"
                       "C:null}<tool_call|>") == 0);
    free(m.s);
    jv_free(calls);

    // a quote and a backslash pass through UNESCAPED: the <|"|> delimiter is a
    // reserved token, so the value needs no escaping and the reference applies
    // none.
    const char *quoted =
        "[{\"type\":\"function\",\"function\":{\"name\":\"t\",\"arguments\":"
        "\"{\\\"s\\\":\\\"he said \\\\\\\"hi\\\\\\\"\\\"}\"}}]";
    calls = json_parse(quoted, strlen(quoted));
    assert(calls != NULL);
    sbuf q = {0};
    tool_history_render_for(TMPL_GEMMA4, calls, false, &q);
    assert(q.s != NULL);
    assert(strcmp(q.s, "<|tool_call>call:t{s:<|\"|>he said \"hi\"<|\"|>}"
                       "<tool_call|>") == 0);
    free(q.s);
    jv_free(calls);
}

static void test_muse_parallel_tool_history_has_native_turn_boundaries(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"arguments\":\"{\\\"city\\\":\\\"Bergen\\\"}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    sbuf out = {0};
    tool_history_render_for(TMPL_MUSE, calls, false, &out);
    assert(out.s != NULL);
    assert(strstr(out.s,
        "</atem:function_calls><|eom|><|start|>assistant to=weather.get"
        "<|message|><atem:function_calls>") != NULL);
    free(out.s);
    jv_free(calls);
}

static void test_muse_tool_history_skips_bad_calls_without_leading_boundary(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"arguments\":\"{}\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"ping\","
        "\"arguments\":\"{}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    sbuf out = {0};
    tool_history_render_for(TMPL_MUSE, calls, false, &out);
    assert(out.s != NULL);
    assert(!strncmp(out.s, "<atem:function_calls>", 21));
    assert(strstr(out.s, "<|eom|><|start|>") == NULL);
    free(out.s);
    jv_free(calls);
}

static void test_muse_user_payload_strip_removes_only_recipient_header(void) {
    sbuf payload = {0};
    sb_lit(&payload, " to=user<|message|>{\"summary\":\"ok\"}");
    assert(muse_user_payload_strip(&payload));
    assert(payload.s && !strcmp(payload.s, "{\"summary\":\"ok\"}"));
    free(payload.s);
}

// R6.68.19: the reply is model output held by length; a NUL before the
// recipient header must not hide it (strstr stopped at the NUL and the
// payload went out with its header).
static void test_muse_user_payload_strip_finds_the_header_behind_a_nul(void) {
    sbuf payload = {0};
    sb_put(&payload, "a\0b to=user<|message|>ok", 24);
    assert(muse_user_payload_strip(&payload));
    assert(payload.n == 2 && !memcmp(payload.s, "ok", 2));
    free(payload.s);
}

// Qwen/Qwen3-Coder-30B-A3B-Instruct tokenizer_config.json: function XML,
// ChatML framing, and no thinking branch. Detection must not use the arch.
// The three families the golden pass of 2026-09-07 found rendered through a
// neighbour's template. Expected strings are the publishers' own renders
// (scripts/template-conformance.py rows qwen35-4b, qwen35-0.8b, phi4mini and
// nemotron-nano), written out here so the unit suite holds them without jinja.
static void test_qwen35_is_not_ornith(tokenizer *t) {
    const char *q35 =
        "<function=example_function_name>{%- if loop.index0 > ns.last_query_index %}"
        "<think>{%- if enable_thinking is defined and enable_thinking is false %}";
    const char *q35s =
        "<function=example_function_name>{%- if loop.index0 > ns.last_query_index %}"
        "<think>{%- if enable_thinking is defined and enable_thinking is true %}";
    // Qwen 3.6 (Qwen/Qwen3.6-35B-A3B chat_template.jinja:100)
    const char *q36 =
        "<function=example_function_name>{%- if (preserve_thinking is defined and "
        "preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}"
        "<think>{%- if enable_thinking is defined and enable_thinking is false %}";
    const char *orn = "<function=example_function_name><think>";
    assert(template_detect(q35, t) == TMPL_QWEN35);
    assert(template_detect(q35s, t) == TMPL_QWEN35_NOTHINK);
    assert(template_detect(q36, t) == TMPL_QWEN36);
    assert(template_detect(orn, t) == TMPL_ORNITH);
    assert(tmpl_ornith_like(TMPL_QWEN35) && tmpl_ornith_like(TMPL_QWEN35_NOTHINK));
    assert(tmpl_ornith_like(TMPL_QWEN36) && tmpl_qwen35(TMPL_QWEN36));
    assert(template_from_name("qwen36") == TMPL_QWEN36);
    assert(!strcmp(template_name(TMPL_QWEN36), "qwen36"));

    char out[1024];
    const chat_msg one[] = { CHAT_MSG("user", "hi") };
    // the 4B opens the block unless told not to
    render_messages(TMPL_QWEN35, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    render_messages(TMPL_QWEN35, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                        "<think>\n\n</think>\n\n"));
    // the 0.8B closes it unless told to think
    render_messages(TMPL_QWEN35_NOTHINK, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                        "<think>\n\n</think>\n\n"));
    render_messages(TMPL_QWEN35_NOTHINK, one, 1, true, THINK_ON, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"));
}

// MiniCPM-V 4.7 (openbmb): Qwen 3.5-0.8B's template with a thought block on
// every assistant turn and its parts joined with '\n', told apart before the
// 3.5 tests it also carries; the GGUF repository's root files replace the
// generation prompt's thinking test with a comment and always close the block.
// Fragments of the publisher's chat_template.jinja (98e79ba9) and of the root
// Q4_K_M's embedded template (cf943fbe). The history rule lives in
// server.c's message_text; template-conformance.py's minicpmv47 families
// hold it against the jinja.
static void test_minicpmv_templates(tokenizer *t) {
    const char *mv =
        "<function=example_function_name>{{- ns.parts | join('\\n') -}}"
        "{%- if loop.index0 > ns.last_query_index and reasoning_content %}"
        "{{- '<|im_start|>' + message.role + '\\n<think>\\n\\n</think>\\n\\n' + content }}"
        "<think>{%- if enable_thinking is defined and enable_thinking is true %}";
    const char *mvf =
        "<function=example_function_name>{{- ns.parts | join('\\n') -}}"
        "{%- if loop.index0 > ns.last_query_index and reasoning_content %}"
        "{{- '<|im_start|>' + message.role + '\\n<think>\\n\\n</think>\\n\\n' + content }}"
        "<think>{#- thinking hard-disabled for llama.cpp GGUF xxxx -#}";
    assert(template_detect(mv, t) == TMPL_MINICPMV);
    assert(template_detect(mvf, t) == TMPL_MINICPMV_FIXED);
    assert(tmpl_qwen35(TMPL_MINICPMV) && tmpl_ornith_like(TMPL_MINICPMV_FIXED));
    assert(tmpl_minicpmv(TMPL_MINICPMV) && !tmpl_minicpmv(TMPL_QWEN35_NOTHINK));
    assert(template_from_name("minicpmv") == TMPL_MINICPMV);
    assert(template_from_name("minicpmv-fixed") == TMPL_MINICPMV_FIXED);
    assert(!strcmp(template_name(TMPL_MINICPMV_FIXED), "minicpmv-fixed"));

    char out[1024];
    const chat_msg one[] = { CHAT_MSG("user", "hi") };
    // the repository's template closes the block unless told to think
    render_messages(TMPL_MINICPMV, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                        "<think>\n\n</think>\n\n"));
    render_messages(TMPL_MINICPMV, one, 1, true, THINK_ON, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    // the root files' closes it even when told to think
    render_messages(TMPL_MINICPMV_FIXED, one, 1, true, THINK_ON, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                        "<think>\n\n</think>\n\n"));
}

// A tool-call argument that is not a string, as the publishers' templates
// write it (template-conformance.py's tool-call-args-hostile case): Qwen 3.5
// and ornith a boolean or null through Python's str(), Qwen 3.6 and 3.8 as
// JSON, all of them a list or mapping through tojson with its spaced
// separators. Runner wrote compact JSON for all four until 2026-10-30.
static void test_qwen_xml_argument_values(void) {
    const char *src =
        "[{\"type\":\"function\",\"function\":{\"name\":\"save\","
        "\"arguments\":\"{\\\"items\\\":[\\\"a\\\",1,true],"
        "\\\"meta\\\":{\\\"k\\\":null},\\\"ok\\\":false,\\\"none\\\":null,"
        "\\\"text\\\":\\\"x\\\"}\"}}]";
    jv *calls = json_parse(src, strlen(src));
    assert(calls != NULL);
    static const char py[] =
        "<tool_call>\n<function=save>\n<parameter=items>\n[\"a\", 1, true]\n</parameter>\n"
        "<parameter=meta>\n{\"k\": null}\n</parameter>\n<parameter=ok>\nFalse\n</parameter>\n"
        "<parameter=none>\nNone\n</parameter>\n<parameter=text>\nx\n</parameter>\n"
        "</function>\n</tool_call>";
    static const char js[] =
        "<tool_call>\n<function=save>\n<parameter=items>\n[\"a\", 1, true]\n</parameter>\n"
        "<parameter=meta>\n{\"k\": null}\n</parameter>\n<parameter=ok>\nfalse\n</parameter>\n"
        "<parameter=none>\nnull\n</parameter>\n<parameter=text>\nx\n</parameter>\n"
        "</function>\n</tool_call>";
    const struct { int tmpl; const char *want; } cases[] = {
        { TMPL_QWEN35, py }, { TMPL_ORNITH, py }, { TMPL_QWEN36, js }, { TMPL_QWEN38, js },
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        sbuf b = {0};
        assistant_calls_render(cases[i].tmpl, "", calls, &b, NULL);
        if (!b.s || strcmp(b.s, cases[i].want)) {
            fprintf(stderr, "%s:\n%s\n", template_name(cases[i].tmpl), b.s ? b.s : "(null)");
            assert(0);
        }
        free(b.s);
    }
    jv_free(calls);
}

static void test_phi4_has_no_newlines(tokenizer *t) {
    const char *p4 =
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + "
        "message['tools'] + '<|/tool|>' + '<|end|>' }}";
    assert(template_detect(p4, t) == TMPL_PHI4);
    char out[512];
    const chat_msg msgs[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "U"),
                              CHAT_MSG("assistant", "A"), CHAT_MSG("user", "V") };
    render_messages(TMPL_PHI4, msgs, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>S<|end|><|user|>U<|end|><|assistant|>A<|end|>"
                        "<|user|>V<|end|><|assistant|>"));
    render_messages(TMPL_PHI4, msgs, 2, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|system|>S<|end|><|user|>U<|end|><|endoftext|>"));
}

static void test_nemotron_nano_framing(tokenizer *t) {
    assert(template_detect("{{- '<SPECIAL_10>System\n' -}}", t) == TMPL_NEMOTRON);
    char out[1024];
    const chat_msg one[] = { CHAT_MSG("user", " hi ") };
    // no system turn still writes the header; thinking is on by default
    render_messages(TMPL_NEMOTRON, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<SPECIAL_10>System\n\n<SPECIAL_11>User\nhi\n"
                        "<SPECIAL_11>Assistant\n<think>\n"));
    // the control string is read, removed, and closes the block
    const chat_msg off[] = { CHAT_MSG("system", "Be brief. /no_think"),
                             CHAT_MSG("user", "hi"),
                             CHAT_MSG("assistant", "<think>x</think> yo "),
                             CHAT_MSG("user", "again") };
    render_messages(TMPL_NEMOTRON, off, 4, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<SPECIAL_10>System\nBe brief.\n<SPECIAL_11>User\nhi\n"
                        "<SPECIAL_11>Assistant\nyo\n<SPECIAL_12>\n"
                        "<SPECIAL_11>User\nagain\n"
                        "<SPECIAL_11>Assistant\n<think></think>"));
    // an explicit request setting outranks the text
    render_messages(TMPL_NEMOTRON, off, 2, true, THINK_ON, out, sizeof(out));
    assert(strstr(out, "<SPECIAL_11>Assistant\n<think>\n"));
    // a trailing assistant turn is the prefill, after the thought tag
    const chat_msg pre[] = { CHAT_MSG("user", "hi"), CHAT_MSG("assistant", "Sure") };
    render_messages(TMPL_NEMOTRON, pre, 2, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<SPECIAL_10>System\n\n<SPECIAL_11>User\nhi\n"
                        "<SPECIAL_11>Assistant\n<think>\nSure"));
    const char *o, *c;
    assert(template_think_tags(TMPL_NEMOTRON, &o, &c) && !strcmp(o, "<think>"));
}

// A publisher's fixed default system turn is the template's own text, taken
// only from the template that carries it and only under its own family.
// Whether it survives declared tools is each template's own decision too:
// Qwen2.5 writes it ahead of "# Tools", Granite 4.0-H replaces it with the
// declarations, and SmolLM2 has no tools branch at all.
static void test_default_system_is_read_from_the_models_own_template(void) {
    const char *smol =
        "{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
        "trained by Hugging Face<|im_end|>\n' }}";
    const char *q25 =
        "{%- if tools %}{{- '<|im_start|>system\\n' }}"
        "{%- if messages[0]['role'] == 'system' %}{{- messages[0]['content'] }}"
        "{%- else %}{{- 'You are Qwen, created by Alibaba Cloud. You are a "
        "helpful assistant.' }}{%- endif %}";
    const char *g40 =
        "{%- set g4_default_system_message = 'You are a helpful assistant. "
        "Please ensure responses are professional, accurate, and safe.' %}"
        "<|start_of_role|>";
    const char *plain = "<|im_start|>{{ message.role }}";
    assert(!strcmp(template_default_system(TMPL_CHATML, smol, false),
                   "You are a helpful AI assistant named SmolLM, trained by Hugging Face"));
    assert(!strcmp(template_default_system(TMPL_CHATML, q25, false),
                   "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."));
    assert(!strcmp(template_default_system(TMPL_GRANITE4, g40, false),
                   "You are a helpful assistant. Please ensure responses are "
                   "professional, accurate, and safe."));
    // with tools declared: kept by Qwen2.5 (and SmolLM2, which ignores
    // tools), replaced by Granite 4.0-H's tools system message
    assert(!strcmp(template_default_system(TMPL_CHATML, q25, true),
                   "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."));
    assert(template_default_system(TMPL_CHATML, smol, true) != NULL);
    assert(template_default_system(TMPL_GRANITE4, g40, true) == NULL);
    // another ChatML model, a forced template, or no template text: nothing
    assert(template_default_system(TMPL_CHATML, plain, false) == NULL);
    assert(template_default_system(TMPL_CHATML_THINK, smol, false) == NULL);
    assert(template_default_system(TMPL_CHATML_THINK, q25, false) == NULL);
    assert(template_default_system(TMPL_CHATML, g40, false) == NULL);
    assert(template_default_system(TMPL_CHATML, NULL, false) == NULL);
    // StableLM 2 sets its default as a jinja literal, written on every
    // system-less conversation (its template has no tools branch). Keyed on
    // that literal: a ChatML template that only holds the sentence elsewhere
    // gets nothing.
    const char *slm2 =
        "{% else %}{% set loop_messages = messages %}"
        "{% set system_message = 'You are a helpful assistant.' %}{% endif %}";
    const char *elsewhere =
        "{%- if tools %}{{- '<|im_start|>system\\nYou are a helpful assistant. "
        "Use the tools below.' }}{%- endif %}<|im_start|>{{ message.role }}";
    const char *d = template_default_system(TMPL_CHATML, slm2, false);
    assert(d && !strcmp(d, "You are a helpful assistant."));
    d = template_default_system(TMPL_CHATML, slm2, true);
    assert(d && !strcmp(d, "You are a helpful assistant."));
    assert(template_default_system(TMPL_CHATML, elsewhere, false) == NULL);
    assert(template_default_system(TMPL_CHATML_THINK, slm2, false) == NULL);

    // R6.68.75: the [SYSTEM_PROMPT] form's default is read out of the file's
    // template and kept, and it was kept by the template's ADDRESS. A model
    // swap frees one model's metadata and loads the next, which can put the
    // new template where the old one was: the second model then answered
    // under the first one's system text. The same buffer, two templates.
    char buf[160];
    snprintf(buf, sizeof buf, "{%%- set default_system_message = 'You are Small 3.1, it\\'s\\n2025.' %%}[SYSTEM_PROMPT]");
    const char *first = template_default_system(TMPL_MISTRAL_SYS, buf, false);
    assert(first && !strcmp(first, "You are Small 3.1, it's\n2025."));
    assert(template_default_system(TMPL_MISTRAL_SYS, buf, true) == first);   // kept, not re-read
    snprintf(buf, sizeof buf, "{%%- set default_system_message = 'You are Small 3.2.' %%}[SYSTEM_PROMPT]");
    const char *second = template_default_system(TMPL_MISTRAL_SYS, buf, false);
    assert(second && !strcmp(second, "You are Small 3.2."));
    snprintf(buf, sizeof buf, "[SYSTEM_PROMPT] no default here");
    assert(template_default_system(TMPL_MISTRAL_SYS, buf, false) == NULL);
    snprintf(buf, sizeof buf, "{%%- set default_system_message = 'never closed");
    assert(template_default_system(TMPL_MISTRAL_SYS, buf, false) == NULL);
}

// Hermes 4: always a system turn (the caller's, the standard prompt, or the
// thinking prompt), the tools preamble inside it, and a generation prompt
// with no thought block. Expected strings are the publisher's renders
// (template-conformance row hermes4).
static void test_hermes4_system_turn_and_calls(tokenizer *t) {
    const char *h4 = "<|im_start|>{%- set standard_prompt = 'You are Hermes, "
                     "created by Nous Research.' %}<think>";
    assert(template_detect(h4, t) == TMPL_HERMES4);
    assert(tmpl_hermes_json(TMPL_HERMES4) && tmpl_hermes_json(TMPL_CHATML));
    char out[4096];
    const chat_msg one[] = { CHAT_MSG("user", "hi") };
    render_messages(TMPL_HERMES4, one, 1, true, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>system\nYou are Hermes, created by Nous Research."
                        "<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                        "<|im_start|>assistant\n"));
    render_messages(TMPL_HERMES4, one, 1, true, THINK_OFF, out, sizeof(out));
    assert(strstr(out, "You are Hermes, created by Nous Research.<|im_end|>"));
    render_messages(TMPL_HERMES4, one, 1, true, THINK_ON, out, sizeof(out));
    assert(strstr(out, "<|im_start|>system\nYou are a deep thinking AI"));
    assert(!strstr(out, "You are Hermes"));
    // the caller's system turn replaces both, and is not repeated in the loop
    const chat_msg sys[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "U"),
                             CHAT_MSG("assistant", "A"), CHAT_MSG("assistant", "") };
    render_messages(TMPL_HERMES4, sys, 4, false, THINK_DEFAULT, out, sizeof(out));
    assert(!strcmp(out, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
                        "<|im_start|>assistant\nA<|im_end|>\n<|im_start|>assistant"));
    // a call is led by its newline even when the turn said nothing
    static const char cj[] =
        "[{\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}}]";
    jv *calls = json_parse(cj, sizeof cj - 1);
    assert(calls);
    sbuf quiet = {0};
    assistant_calls_render(TMPL_HERMES4, "", calls, &quiet, NULL);
    strip_sb_(&quiet);
    assert(!strncmp(quiet.s, "\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>", quiet.n));
    free(quiet.s);
    jv_free(calls);
    const char *o, *c;
    assert(template_think_tags(TMPL_HERMES4, &o, &c));
}

// Granite 4.0-H / 4.1: the framing is granite's, the tool protocol is the
// template's own. A template without <tool_call> (Granite 3.x) stays on the
// plain family. Expected strings are the publisher's renders (conformance
// row granite40h).
static void test_granite4_native_tools(tokenizer *t) {
    assert(template_detect("<|start_of_role|><tool_call><tool_response>", t) == TMPL_GRANITE4);
    assert(template_detect("<|start_of_role|><|tool_call|>", t) == TMPL_GRANITE);
    assert(tmpl_hermes_json(TMPL_GRANITE4) && !tmpl_hermes_json(TMPL_GRANITE));
    static const char tj[] =
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}]";
    jv *tools = json_parse(tj, sizeof tj - 1);
    assert(tools);
    char out[4096];
    const chat_msg msgs[] = { CHAT_MSG("system", "S"), CHAT_MSG("user", "U"),
                              CHAT_MSG("assistant", "<tool_call>\n{}\n</tool_call>"),
                              CHAT_MSG("tool", "R1"), CHAT_MSG("tool", "R2") };
    size_t n = render_messages_with_tools(TMPL_GRANITE4, msgs, 5, true, THINK_DEFAULT,
                                          tools, out, sizeof(out));
    assert(n < sizeof(out));
    tok_strip_marks(out);
    assert(!strncmp(out, "<|start_of_role|>system<|end_of_role|>S\n\n"
                         "You are a helpful assistant with access to the following tools.", 100));
    assert(strstr(out, "<tools>\n{\"type\": \"function\""));
    assert(strstr(out, "fulfill the request.<|end_of_text|>\n"
                       "<|start_of_role|>user<|end_of_role|>U<|end_of_text|>\n"));
    assert(strstr(out, "<|start_of_role|>user<|end_of_role|>\n<tool_response>\nR1\n</tool_response>"
                       "\n<tool_response>\nR2\n</tool_response><|end_of_text|>\n"
                       "<|start_of_role|>assistant<|end_of_role|>"));
    // without tools it is granite's render, byte for byte
    char a[512], b[512];
    render_messages(TMPL_GRANITE4, msgs, 2, true, THINK_DEFAULT, a, sizeof(a));
    render_messages(TMPL_GRANITE, msgs, 2, true, THINK_DEFAULT, b, sizeof(b));
    assert(!strcmp(a, b));
    jv_free(tools);
}

// The generic tool envelope's teaching turn comes in front of the caller's
// own system message. The framings that fold one system text into a user turn
// kept only the later one until 2026-10-09, so a caller who sent a system
// prompt had the tool declarations dropped from the prompt. Both now reach it,
// in order, a blank line apart; a single system message renders as before.
static void test_leading_system_messages_are_joined(void) {
    static const int tmpls[] = { TMPL_LLAMA2, TMPL_LLAMA2_FALLBACK, TMPL_GEMMA,
                                 TMPL_MISTRAL, TMPL_MISTRAL_V1, TMPL_MISTRAL_NEMO };
    chat_msg two[] = { { .role = "system", .content = "TOOLS-TURN" },
                       { .role = "system", .content = "CALLER-SYSTEM" },
                       { .role = "user", .content = "hi" } };
    for (size_t i = 0; i < sizeof tmpls / sizeof *tmpls; i++) {
        char out[2048];
        render_messages(tmpls[i], two, 3, true, THINK_DEFAULT, out, sizeof out);
        const char *a = strstr(out, "TOOLS-TURN"), *b = strstr(out, "CALLER-SYSTEM");
        assert(a && b && a < b);
        assert(!strncmp(a + strlen("TOOLS-TURN"), "\n\nCALLER-SYSTEM", 15));
        char one[2048];
        render_messages(tmpls[i], two + 1, 2, true, THINK_DEFAULT, one, sizeof one);
        assert(strstr(one, "CALLER-SYSTEM") && !strstr(one, "TOOLS-TURN"));
    }
}

static void test_detect_qwen3_coder(void) {
    const char *native = "<|im_start|> <function=example_function_name> <parameter=example_parameter_1>";
    assert(!strcmp(template_name(template_detect(native, NULL)), "qwen3-coder"));
}

// R2.15: the control-token think pair is read by the split, and spelled by
// the engine, on a chat turn with no constraint, and nowhere else. Under a
// JSON schema or JSON mode the tokens are not spelled, so an armed split
// could only match a payload string that contains the tags' spelling and
// would cut the caller's text out of a document the validator accepted
// (found in review before the merge). A family with a text pair never takes
// this path.
static void test_the_control_token_split_is_for_unconstrained_chat_alone(void) {
    const char *pair = "<|inner_prefix|>";
    assert(think_split_is_control(NULL, pair, true, false));
    assert(!think_split_is_control(NULL, pair, true, true));    // schema or JSON mode
    assert(!think_split_is_control(NULL, pair, false, false));  // a raw completion
    assert(!think_split_is_control("<think>", pair, true, false));
    assert(!think_split_is_control(NULL, NULL, true, false));
}

// R10.27: a recurrent slot marks its fold where the generation prompt
// begins, and that boundary is found by rendering the messages without the
// generation prompt and requiring those bytes to be what the prompt starts
// with (server.c, generation_prompt_at). This holds the property per family:
// each one either has the boundary on every history and thinking mode tried,
// or is listed below as having none, where a slot keeps the mark one token
// short of its prompt end. A family that moves from one group to the other
// changes what an agent loop on it re-feeds, and fails here.
static void test_the_generation_prompt_is_a_suffix_or_the_family_is_listed(void) {
    static const chat_msg one[] = { { .role = "user", .content = "List the files." } };
    static const chat_msg sys[] = { { .role = "system", .content = "Be brief." },
                                    { .role = "user", .content = "List the files." } };
    static const chat_msg turn[] = { { .role = "user", .content = "List the files." },
                                     { .role = "assistant", .content = "a.txt and b.txt" },
                                     { .role = "user", .content = "Which is bigger?" } };
    static const struct { const chat_msg *m; int n; } hist[] = { { one, 1 }, { sys, 2 }, { turn, 3 } };
    static const int modes[] = { THINK_DEFAULT, THINK_ON, THINK_OFF };
    for (int t = 0; t < TMPL_COUNT; t++) {
        int with = 0, without = 0;
        for (size_t h = 0; h < sizeof hist / sizeof *hist; h++)
            for (size_t k = 0; k < sizeof modes / sizeof *modes; k++) {
                static char full[8192], head[8192];
                // As the server's boundary finder does it (generation_prompt_at):
                // both renders with their ownership marks in place, and what a
                // template writes only because no reply follows dropped from
                // the head (R6.81). close_len counts marked bytes, so the
                // marks stay until after the subtraction.
                render_state fs, hs;
                size_t fn = render_messages_state(t, hist[h].m, hist[h].n, true, modes[k], NULL,
                                                  full, sizeof full, &fs);
                size_t hn = render_messages_state(t, hist[h].m, hist[h].n, false, modes[k], NULL,
                                                  head, sizeof head, &hs);
                assert(fn < sizeof full && hn < sizeof head);
                assert(fs.close_len == 0);   // a render that asks for a reply closes nothing
                size_t hl = strlen(head);
                assert(hs.close_len <= hl);
                hl -= hs.close_len;
                if (hl && hl < strlen(full) && !memcmp(head, full, hl)) with++;
                else without++;
            }
        // No boundary: the [INST] families, whose last message and generation
        // prompt are one piece of text, and raw, which has no turns.
        // Inkling also has no generation suffix: its publisher ignores
        // add_generation_prompt. Phi-3 and Phi-4 have a boundary: they
        // close a render without a reply with their end-of-text token, which
        // the renderer reports and the finder drops.
        bool listed = t == TMPL_LLAMA2 || t == TMPL_LLAMA2_FALLBACK || t == TMPL_MISTRAL ||
                      t == TMPL_MISTRAL_V1 || t == TMPL_MISTRAL_NEMO || t == TMPL_MISTRAL_SYS ||
                      t == TMPL_MISTRAL_V15 || t == TMPL_RAW || t == TMPL_INKLING2;
        if ((listed ? with : without) != 0) {
            fprintf(stderr, "%s: the generation prompt is a suffix on %d of %d renders, and the "
                    "family is %s as having no message boundary\n", template_name(t), with,
                    with + without, listed ? "listed" : "not listed");
            assert(0);
        }
    }
}

// ---- Muse-Glimmer-1.5 (TMPL_MUSE15). The expected texts are the publisher's chat_template.jinja
// (meta-models/Muse-Glimmer-1.5-30B@4bc2b405) rendered by jinja with bos_token "" and a pinned or absent
// current_date; scripts/template-conformance.py holds the whole matrix against it, these pin the parts a
// renderer edit is likeliest to move.
static size_t m15_render(const chat_msg *m, int n, bool gen, int thinking, const jv *tools, char *out, size_t cap) {
    size_t r = render_messages_state_rf(TMPL_MUSE15, m, n, gen, thinking, tools, NULL, out, cap, NULL);
    if (r != SIZE_MAX && r < cap) tok_strip_marks(out);
    return r;
}

static const char M15_GUIDE[] =
    "Use the appropriate recipient for each message:\n\n"
    "- \"self\": private reasoning and tool planning.\n"
    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
    "messages sent to the user before or between tool calls.\n"
    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
    "waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
    "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";

static void test_muse15_detection(void) {
    // the 1.5 rewrite is the template with a reasoning_effort map and a commentary recipient; the 30B's has neither
    const char *v15 = "{%- set reasoning_effort_map = {'low': 8} -%}<|start|>assistant to=commentary<|message|>"
                      "<atem:function_calls><|eot|>";
    const char *v30 = "<|start|>assistant to=user<|message|><atem:function_calls><|eot|>";
    const char *map_only = "{%- set reasoning_effort_map = {} -%}<atem:function_calls><|eot|>";
    assert(template_detect(v15, NULL) == TMPL_MUSE15);
    assert(template_detect(v30, NULL) == TMPL_MUSE);
    assert(template_detect(map_only, NULL) == TMPL_MUSE);
    assert(template_from_name("muse15") == TMPL_MUSE15 && !strcmp(template_name(TMPL_MUSE15), "muse15"));
    assert(is_muse(TMPL_MUSE15) && is_muse(TMPL_MUSE) && !is_muse(TMPL_HARMONY));
    assert(tmpl_renders_developer(TMPL_MUSE15) && !tmpl_renders_developer(TMPL_MUSE));
}

static int m15_effort(const char *body, const char **why) {
    jv *req = json_parse(body, strlen(body));
    assert(req);
    *why = NULL;
    int e = req_template_effort(TMPL_MUSE15, req, why);
    jv_free(req);
    return e;
}

static void test_muse15_reasoning_effort_admission(void) {
    const char *why;
    // the template's four, in every spelling a surface uses: the kwarg, the top-level field, Responses'
    // reasoning.effort, Messages' output_config.effort
    assert(m15_effort("{\"reasoning_effort\":\"low\"}", &why) == THINK_EFFORT_LOW);
    assert(m15_effort("{\"reasoning_effort\":\"medium\"}", &why) == THINK_EFFORT_MEDIUM);
    assert(m15_effort("{\"reasoning_effort\":\"high\"}", &why) == MUSE15_EFFORT_HIGH);
    assert(m15_effort("{\"reasoning_effort\":\"xhigh\"}", &why) == THINK_EFFORT_XHIGH);
    assert(m15_effort("{\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"}}", &why) == THINK_EFFORT_MEDIUM);
    assert(m15_effort("{\"reasoning\":{\"effort\":\"high\"}}", &why) == MUSE15_EFFORT_HIGH);
    assert(m15_effort("{\"output_config\":{\"effort\":\"medium\"}}", &why) == THINK_EFFORT_MEDIUM);
    assert(m15_effort("{\"reasoning\":{\"effort\":\"low\"},\"reasoning_effort\":\"low\"}", &why) == THINK_EFFORT_LOW);
    // two spellings that disagree are refused, not one of them picked
    static const char *const conflicts[] = {
        "{\"reasoning_effort\":\"low\",\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"}}",
        "{\"reasoning\":{\"effort\":\"low\"},\"reasoning_effort\":\"high\"}",
        "{\"output_config\":{\"effort\":\"low\"},\"reasoning_effort\":\"medium\"}",
        "{\"reasoning\":{\"effort\":\"high\"},\"chat_template_kwargs\":{\"reasoning_effort\":\"\"}}" };
    for (size_t i = 0; i < sizeof conflicts / sizeof *conflicts; i++) {
        assert(m15_effort(conflicts[i], &why) < 0);
        assert(why && strstr(why, "ask for different reasoning efforts"));
    }
    // the API fields name a level: no falsy default there, and nothing outside the template's four
    static const char *const api_refused[] = {
        "{\"reasoning\":{\"effort\":\"minimal\"}}", "{\"reasoning\":{\"effort\":\"\"}}",
        "{\"output_config\":{\"effort\":\"max\"}}", "{\"output_config\":{\"effort\":7}}" };
    for (size_t i = 0; i < sizeof api_refused / sizeof *api_refused; i++) {
        assert(m15_effort(api_refused[i], &why) < 0);
        assert(why && strstr(why, "Expected one of: low, medium, high, xhigh") &&
               (strstr(why, "reasoning.effort") || strstr(why, "output_config.effort")));
    }
    // default('xhigh', true): absent and every falsy value
    static const char *const falsy[] = { "{}", "{\"reasoning_effort\":null}", "{\"reasoning_effort\":\"\"}",
                                         "{\"reasoning_effort\":false}", "{\"reasoning_effort\":0}",
                                         "{\"reasoning_effort\":[]}" };
    for (size_t i = 0; i < sizeof falsy / sizeof *falsy; i++)
        assert(m15_effort(falsy[i], &why) == THINK_EFFORT_XHIGH);
    // what the template raises on is refused with its own wording; 30B's reader took none of high and refused it
    static const char *const refused[] = { "{\"reasoning_effort\":\"max\"}", "{\"reasoning_effort\":\"minimal\"}",
                                           "{\"reasoning_effort\":\"High\"}", "{\"reasoning_effort\":1}" };
    for (size_t i = 0; i < sizeof refused / sizeof *refused; i++) {
        assert(m15_effort(refused[i], &why) < 0);
        assert(why && strstr(why, "Expected one of: low, medium, high, xhigh"));
    }
    jv *high = json_parse("{\"reasoning_effort\":\"high\"}", strlen("{\"reasoning_effort\":\"high\"}"));
    assert(high && req_reasoning_effort(high) < 0);
    jv_free(high);
    // the kwargs the renderer prints are strings; the deferral mode is one of the template's two
    assert(m15_effort("{\"chat_template_kwargs\":{\"current_date\":20260314}}", &why) < 0 &&
           strstr(why, "current_date"));
    assert(m15_effort("{\"chat_template_kwargs\":{\"cutoff_date\":true}}", &why) < 0 && strstr(why, "cutoff_date"));
    assert(m15_effort("{\"chat_template_kwargs\":{\"deferred_render_mode\":\"all\"}}", &why) < 0 &&
           strstr(why, "deferred_render_mode"));
    assert(m15_effort("{\"chat_template_kwargs\":{\"current_date\":\"2026-03-14\",\"cutoff_date\":null,"
                      "\"deferred_render_mode\":\"tool_name_only\"}}", &why) == THINK_EFFORT_XHIGH);
}

static void test_muse15_system_turn(void) {
    static char out[16384];
    const chat_msg one[] = { { .role = "user", .content = "HI" } };
    // the default: cutoff 2026-02-28, no date line (the live date is the reference's alone), strength 512
    m15_render(one, 1, true, THINK_DEFAULT, NULL, out, sizeof out);
    char want[4096];
    snprintf(want, sizeof want,
             "<|start|>system<|message|>You are an open source large language model trained by Meta "
             "Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 512.\n\n%s"
             "<|start|>user<|message|>HI<|eot|><|start|>assistant", M15_GUIDE);
    assert(!strcmp(out, want));
    // the strength is the map's number, never the word (30B's renderer writes "high")
    static const struct { int bits; const char *line; } eff[] = {
        { THINK_EFFORT_LOW, "\n\nReasoning strength: 8.\n\n" },
        { THINK_EFFORT_MEDIUM, "\n\nReasoning strength: 32.\n\n" },
        { MUSE15_EFFORT_HIGH, "\n\nReasoning strength: 256.\n\n" },
        { THINK_EFFORT_XHIGH, "\n\nReasoning strength: 512.\n\n" } };
    for (size_t i = 0; i < sizeof eff / sizeof *eff; i++) {
        m15_render(one, 1, true, THINK_DEFAULT | eff[i].bits, NULL, out, sizeof out);
        assert(strstr(out, eff[i].line) && !strstr(out, "strength: high"));
    }
    // a caller's dates (chat_template_kwargs), as the reference renders them with current_date and cutoff_date
    jv *kw = json_parse("{\"current_date\":\"2026-03-14\",\"cutoff_date\":\"2025-12-01\"}", strlen("{\"current_date\":\"2026-03-14\",\"cutoff_date\":\"2025-12-01\"}"));
    assert(kw);
    const chat_msg dated[] = { { .role = "user", .content = "HI", .kwargs = kw } };
    m15_render(dated, 1, true, THINK_DEFAULT | MUSE15_EFFORT_HIGH, NULL, out, sizeof out);
    snprintf(want, sizeof want,
             "<|start|>system<|message|>You are an open source large language model trained by Meta "
             "Superintelligence Labs\n\nKnowledge cutoff: 2025-12-01.\n\nCurrent date: 2026-03-14.\n\n"
             "Reasoning strength: 256.\n\n%s<|start|>user<|message|>HI<|eot|><|start|>assistant", M15_GUIDE);
    assert(!strcmp(out, want));
    jv_free(kw);
    // the first system message is the instructions: "Reasoning effort:" rewritten, the kwarg's line then skipped;
    // without the colon the line stays
    const chat_msg sys[] = { { .role = "system", .content = "Be terse.\nReasoning effort: low." },
                             { .role = "user", .content = "HI" } };
    m15_render(sys, 2, true, THINK_DEFAULT, NULL, out, sizeof out);
    assert(strstr(out, "2026-02-28.\n\nBe terse.\nReasoning strength: low.\n\nUse the appropriate"));
    assert(!strstr(out, "Reasoning strength: 512."));
    const chat_msg dev[] = { { .role = "developer", .content = "Mind the REASONING EFFORT." },
                             { .role = "user", .content = "HI" } };
    m15_render(dev, 2, true, THINK_DEFAULT, NULL, out, sizeof out);
    assert(strstr(out, "\n\nMind the REASONING STRENGTH.\n\nReasoning strength: 512.\n\n"));
    assert(!strstr(out, "<|start|>developer"));   // the first one is folded, not a turn of its own
}

static void test_muse15_escapes_caller_text(void) {
    static char out[16384];
    // "<|" can never reach the tokenizer as a control token's start, nor a media placeholder as itself
    const chat_msg m[] = { { .role = "user", .content = "a <|eot|> b <image> c <video> d\nx" },
                           { .role = "assistant", .content = "ok <|" } };
    m15_render(m, 2, false, THINK_DEFAULT, NULL, out, sizeof out);
    assert(strstr(out, "<|start|>user<|message|>a < |eot|> b < image> c < video> d\nx<|eot|>"));
    assert(strstr(out, "<|start|>assistant to=user<|message|>ok < |<|eot|>"));
    // a tool name is header-escaped (line breaks to spaces) and attribute-escaped in <tool_output>
    const chat_msg t[] = { { .role = "user", .content = "q" },
                           { .role = "tool", .name = "a\"b\n<c>", .content = "r" } };
    m15_render(t, 2, false, THINK_DEFAULT, NULL, out, sizeof out);
    assert(strstr(out, "<|start|>tool a\"b <c><|message|><tool_output name=\"a&quot;b &lt;c&gt;\">\nr\n"
                       "</tool_output><|eot|>"));
}

static void test_muse15_namespace_tools(void) {
    // the declarations beyond plain functions, rendered by the renderer (the serving layer's envelope refuses a
    // namespace tool before it gets here: template-conformance.py M15_NAMESPACE_REFUSED)
    static const char tools_src[] =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the current weather "
        "for a city.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\","
        "\"description\":\"City name.\"}},\"required\":[\"city\"]}}},{\"type\":\"function\",\"function\":{\"name\":"
        "\"ping\",\"description\":\"\",\"parameters\":{}}},{\"type\":\"function\",\"function\":{\"name\":\"lookup\","
        "\"description\":\"Look <|a|> term up.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":"
        "\"string\"}},\"additionalProperties\":false}}},{\"type\":\"function\",\"function\":{\"name\":\"later\","
        "\"description\":\"Loaded later.\",\"defer_loading\":true,\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"x\":{\"type\":\"integer\"}}}}},{\"type\":\"namespace\",\"name\":\"files\",\"description\":\"File tools.\","
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read a file.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]"
        "}}}]},{\"type\":\"namespace\",\"name\":\"Mail\",\"description\":\"Mail tools.\",\"defer_loading\":true,"
        "\"tools\":[{\"name\":\"send\",\"description\":\"Send mail.\",\"defer_loading\":false,\"parameters\":"
        "{\"type\":\"object\",\"properties\":{\"to\":{\"type\":\"string\"}}}},{\"name\":\"list\",\"description\":"
        "\"List mail.\"}]}]";
    static const char defs[] =
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n{\"name\": \"files\", \"description\": "
        "\"File tools.\"}\n{\"name\": \"Mail\", \"description\": \"Mail tools. [deferred: use tool_search to "
        "discover functions]\", \"has_deferred_functions\": true}\n// Function schemas\n{\"name\": \"get_weather\", "
        "\"description\": \"Get the current weather for a city.\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name.\"}}, \"required\": "
        "[\"city\"], \"additionalProperties\": false}}\n{\"name\": \"ping\", \"description\": \"\", \"parameters\": "
        "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}}\n{\"name\": \"lookup\", "
        "\"description\": \"Look < |a|> term up.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": "
        "{\"type\": \"string\"}}, \"additionalProperties\": false}}\n{\"name\": \"later\", \"description\": \"Loaded "
        "later. [deferred: use tool_search to load full schema]\", \"defer_loading\": true}\n{\"name\": "
        "\"files.read\", \"description\": \"Read a file.\", \"parameters\": {\"type\": \"object\", \"properties\": "
        "{\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"], \"additionalProperties\": false}}\n"
        "{\"name\": \"Mail.send\", \"description\": \"Send mail.\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"to\": {\"type\": \"string\"}}, \"additionalProperties\": false}}\n\nHere are examples";
    static const char name_only_tail[] =
        "{\"name\": \"Mail\", \"description\": \"[deferred: use tool_search to load descriptions and schemas]\", "
        "\"has_deferred_functions\": true}";
    static const char name_only_list[] =
        "\n{\"name\": \"Mail.list\", \"description\": \"[deferred: use tool_search to load full schema]\", "
        "\"defer_loading\": true}\n\nHere are examples";
    static const char recipients[] =
        "# Valid recipients: \"self\", \"commentary\", \"Mail.*\", \"[func_name] (e.g., get_weather)\", "
        "\"files.*\", \"user\".<|eot|>";
    jv *tools = json_parse(tools_src, strlen(tools_src));
    assert(tools);
    static char out[32768];
    const chat_msg one[] = { { .role = "user", .content = "HI" } };
    m15_render(one, 1, true, THINK_DEFAULT, tools, out, sizeof out);
    assert(strstr(out, defs) && strstr(out, recipients));
    assert(strstr(out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"));
    jv *kw = json_parse("{\"deferred_render_mode\":\"tool_name_only\"}", strlen("{\"deferred_render_mode\":\"tool_name_only\"}"));
    assert(kw);
    const chat_msg named[] = { { .role = "user", .content = "HI", .kwargs = kw } };
    m15_render(named, 1, true, THINK_DEFAULT, tools, out, sizeof out);
    assert(strstr(out, name_only_tail) && strstr(out, name_only_list) && !strstr(out, defs));
    jv_free(kw);
    jv_free(tools);
}

// The chat surface hands the renderer each message itself (chat_msg.source); the typed surfaces hand it flattened
// turns, a call turn built by assistant_calls_render and its reasoning a separate analysis message. Both must reach
// the same prompt for a conversation either can express.
static void test_muse15_history_surfaces_agree(void) {
    static const char conv[] =
        "[{\"role\":\"system\",\"content\":\"Be brief.\"},"
        "{\"role\":\"user\",\"content\":\"Weather in Oslo and Bergen?\"},"
        "{\"role\":\"assistant\",\"content\":\"Checking <|both|>.\",\"reasoning_content\":\"two calls\","
        "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":2,\\\"exact\\\":true,\\\"opts\\\":{\\\"u\\\":"
        "\\\"C\\\"},\\\"tags\\\":[\\\"a\\\",null]}\"}},{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":"
        "\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Bergen\\\",\\\"n\\\":null}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"-3\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"1\"},"
        "{\"role\":\"assistant\",\"content\":\"Cold.\"}]";
    jv *msgs = json_parse(conv, strlen(conv));
    assert(msgs && msgs->type == J_ARR && msgs->n == 6);
    static const char *const roles[] = { "system", "user", "assistant", "tool", "tool", "assistant" };
    chat_msg src[6];
    for (int i = 0; i < 6; i++)
        src[i] = (chat_msg){ .role = roles[i], .content = "", .source = msgs->items[i] };
    // flattened, as /v1/responses and /v1/messages build it
    sbuf calls = {0};
    const char *turn_name = NULL;
    jv *a = msgs->items[2];
    // unwrapped: the content keeps its ownership marks, as the server hands it to the renderer
    (assistant_calls_render)(TMPL_MUSE15, jv_str(jv_get(a, "content"), ""), jv_get(a, "tool_calls"), &calls,
                             &turn_name);
    assert(turn_name && !strcmp(turn_name, "commentary") && !calls.failed);
    chat_msg flat[] = {
        { .role = "system", .content = "Be brief." },
        { .role = "user", .content = "Weather in Oslo and Bergen?" },
        { .role = "assistant", .content = "two calls", .channel = "analysis" },
        { .role = "assistant", .content = calls.s, .name = turn_name },
        { .role = "tool", .content = "-3", .name = "get_weather" },
        { .role = "tool", .content = "1", .name = "get_weather" },
        { .role = "assistant", .content = "Cold." } };
    static char a1[16384], a2[16384];
    size_t n1 = m15_render(src, 6, true, THINK_DEFAULT, NULL, a1, sizeof a1);
    size_t n2 = m15_render(flat, 7, true, THINK_DEFAULT, NULL, a2, sizeof a2);
    assert(n1 != SIZE_MAX && n2 != SIZE_MAX);
    assert(!strcmp(a1, a2));
    // the reference's call turns: reasoning to=self, the text to=commentary, each call its own message, the last
    // ending <|eot|> because a tool message follows; values by type
    assert(strstr(a1, "<|start|>assistant to=self<|message|>two calls<|eom|>"
                      "<|start|>assistant to=commentary<|message|>Checking < |both|>.<|eom|>"
                      "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                      "<atem:invoke name=\"get_weather\">\n"
                      "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
                      "<atem:parameter name=\"days\">2</atem:parameter>\n"
                      "<atem:parameter name=\"exact\">true</atem:parameter>\n"
                      "<atem:parameter name=\"opts\">{\"u\": \"C\"}</atem:parameter>\n"
                      "<atem:parameter name=\"tags\">[\"a\", null]</atem:parameter>\n"
                      "</atem:invoke>\n</atem:function_calls><|eom|>"
                      "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                      "<atem:invoke name=\"get_weather\">\n"
                      "<atem:parameter name=\"city\">Bergen</atem:parameter>\n"
                      "<atem:parameter name=\"n\">null</atem:parameter>\n"
                      "</atem:invoke>\n</atem:function_calls><|eot|>"
                      "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n-3\n</tool_output>"));
    free(calls.s);
    jv_free(msgs);
}

static void test_muse15_refuses_what_it_cannot_write(void) {
    // a media part (a text-only file has no encoder), arguments that are not an object, and a reasoning value that
    // is not a string: the render fails rather than write a placeholder or Python's repr
    static const char *const bad[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]",
        ("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":"
         "\"c\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"[1]\"}}]}]"),
        "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning\":[\"x\"]}]",
        "[{\"role\":\"user\",\"content\":7}]",
    };
    static char out[8192];
    for (size_t k = 0; k < sizeof bad / sizeof *bad; k++) {
        jv *msgs = json_parse(bad[k], strlen(bad[k]));
        assert(msgs && msgs->n <= 2);
        chat_msg m[2];
        for (int i = 0; i < msgs->n; i++)
            m[i] = (chat_msg){ .role = jv_str(jv_get(msgs->items[i], "role"), ""), .content = "",
                               .source = msgs->items[i] };
        assert(m15_render(m, msgs->n, true, THINK_DEFAULT, NULL, out, sizeof out) == SIZE_MAX);
        jv_free(msgs);
    }
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_the_generation_prompt_is_a_suffix_or_the_family_is_listed();
    test_the_control_token_split_is_for_unconstrained_chat_alone();
    test_detect_qwen3_coder();
    test_leading_system_messages_are_joined();
    test_default_system_is_read_from_the_models_own_template();
    gguf_file g;
    if (!gguf_open(&g, FIXTURE)) {
        fprintf(stderr, "cannot open %s (run from the repo root)\n", FIXTURE);
        return 1;
    }
    tokenizer t;
    if (!tokenizer_init(&t, &g)) {
        fprintf(stderr, "tokenizer_init failed\n");
        return 1;
    }

    test_detect_llama2_vs_mistral(&t);
    test_detect_mistral_variants(&t);
    test_render_mistral_v1();
    test_render_mistral_v3();
    test_render_mistral_nemo();
    test_render_mistral_keeps_system_on_a_prefill();
    test_detect_zephyr_vs_phi3(&t);
    test_every_family_name_round_trips();
    test_trinity_blank_lines();
    test_phi3_without_generation_prompt_ends_with_eos();
    test_detect_by_marker(&t);
    test_detect_and_render_ornith(&t);
    test_ornith_groups_consecutive_tool_responses();
    test_ornith_thinking_off_closes_the_thought_block();
    test_ornith_split_starts_inside_prompted_think();
    test_think_close_newlines_are_framing();
    test_detect_and_render_granite42(&t);
    test_granite42_tool_turns();
    test_detect_and_render_qwen38(&t);
    test_qwen35_is_not_ornith(&t);
    test_minicpmv_templates(&t);
    test_qwen_xml_argument_values();
    test_phi4_has_no_newlines(&t);
    test_nemotron_nano_framing(&t);
    test_hermes4_system_turn_and_calls(&t);
    test_granite4_native_tools(&t);
    test_qwen38_tool_turns();
    test_muse_split_closes_on_fed_reasoning_boundary();
    test_muse_plain_thinking_close_leaves_no_recipient_residue();
    test_muse_reasoning_strength();
    test_muse_response_format();
    test_detect_and_render_apertus(&t);
    test_render_apertus_without_system();
    test_apertus_consecutive_assistant();
    test_apertus_tool_turns();
    test_apertus15_tool_outputs(&t);
    test_render_system_prompt();
    test_render_without_system();
    test_name_roundtrip();
    test_gemma4_generation_prompt();
    test_gemma4_mainline_variant();
    test_gemma4_template_selection();
    test_gemma4_bolt_text_before_calls();
    test_gemma4_consecutive_assistant();
    test_gemma4_tool_turns();
    test_chatml_think_shape();
    test_olmo3_shape();
    test_olmo2_shape();
    test_tulu3_shape();
    test_minicpm5_shape();
    test_mimo_shape();
    test_spark_shape();
    test_k2h_shape();
    test_k2h_tool_schema_fixture();
    test_flint_shape();
    test_lfm2_8b_shape();
    test_chatml_think_trailing_history_keeps_empty_thought();
    test_chatml_tool_result_renders_as_a_user_tool_response();
    test_muse_tools_and_result_golden();
    test_muse_replays_reasoning();
    test_muse_tool_result_id_resolves_prior_name();
    test_muse_bare_recipients();
    test_muse15_detection();
    test_muse15_reasoning_effort_admission();
    test_muse15_system_turn();
    test_muse15_escapes_caller_text();
    test_muse15_namespace_tools();
    test_muse15_history_surfaces_agree();
    test_muse15_refuses_what_it_cannot_write();
    test_tool_result_id_survives_a_nameless_matching_call();
    test_ornith_first_call_is_framed_by_whether_the_turn_spoke();
    test_llama2_bos_per_turn_and_the_fallback_that_must_not_get_it();
    test_gemma4_unconstrained_call_still_yields_json_arguments();
    test_a_marker_that_is_not_a_call_leaves_content_intact();
    test_gemma4_argument_nesting_is_bounded();
    test_gemma4_tool_history_uses_the_reference_argument_syntax();
    test_muse_parallel_tool_history_has_native_turn_boundaries();
    test_muse_tool_history_skips_bad_calls_without_leading_boundary();
    test_muse_user_payload_strip_removes_only_recipient_header();
    test_muse_user_payload_strip_finds_the_header_behind_a_nul();
    test_detect_harmony(&t);
    test_harmony_render_golden();
    test_harmony_system_turn_carries_the_knowledge_cutoff();
    test_harmony_render_without_system();
    test_harmony_tools_add_the_commentary_routing_line();
    test_harmony_tool_definitions_golden();
    test_harmony_tools_without_instructions_still_get_a_developer_turn();
    test_harmony_folds_every_system_message_into_one_developer_turn();
    test_harmony_schema_scalar_branches();
    test_harmony_schema_enum_and_array_branches();
    test_harmony_schema_type_array_and_nullable();
    test_harmony_schema_comments_and_defaults();
    test_harmony_schema_nested_objects();
    test_harmony_schema_multiline_property_text_mirrors_reference();
    test_harmony_schema_oneof_toplevel();
    test_harmony_schema_oneof_property();
    test_harmony_tool_history_golden();
    test_harmony_analysis_body_may_contain_the_handoff_text();
    test_harmony_reasoning_preamble_and_parallel_history();
    test_harmony_thinking_controls_the_primed_channel();
    test_harmony_split_hides_analysis_from_content();
    test_harmony_split_starts_inside_primed_analysis();

    tokenizer_free(&t);
    gguf_close(&g);
    puts("template tests ok");
    return 0;
}
