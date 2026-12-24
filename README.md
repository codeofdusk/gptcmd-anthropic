# Gptcmd-anthropic
Gptcmd-anthropic adds support for [Anthropic](https://anthropic.com)'s Claude models to [Gptcmd](https://github.com/codeofdusk/gptcmd).

[Python](https://python.org) 3.9 or later, Gptcmd 2.5.0 or later, and an [Anthropic API key](https://console.anthropic.com/account/keys) are required to use this package. Gptcmd-anthropic is available on PyPI, and can, for instance, be installed with `pip install gptcmd-anthropic` at a command line shell.

## Configuration
To use Gptcmd-anthropic, you'll need to add a new account to your Gptcmd configuration or modify your default account. If no `api_key` is specified in your configuration, Gptcmd-anthropic uses the API key in the `ANTHROPIC_API_KEY` environment variable. An example configuration follows:

``` toml
[accounts.claude]
provider = "anthropic"
api_key = "sk-ant-xxxxx"  # Replace with your API key
# Though not required, specifying a model in your configuration, similar to
# openai and azure accounts, will use that model by default
model = "claude-sonnet-5-5"
# Optional: choose "auto" (default), "explicit", or "manual" prompt caching.
prompt_caching_strategy = "auto"
# Any additional options are passed directly to the Python Anthropic client's
# constructor for this account.
```

## Usage
If you've configured multiple accounts, the `account` command in Gptcmd can be used to switch between them:

```
(gpt-4o) account claude
Switched to account 'claude'
(claude-sonnet-5-5) account default
Switched to account 'default'
(gpt-4o)
```

Consult Gptcmd's readme for additional usage instructions.

## Prompt caching
To save costs, Gptcmd-anthropic uses Anthropic's automatic cache breakpoint for the moving final turn of a conversation and uses any remaining explicit cache breakpoints on the system message (if present), the end of the previous request (if Claude's reply to it was long), and wherever they would save the most if you edited an earlier message, such as right after a message that's much larger than the others. Anthropic cache lookups examine up to 20 earlier cacheable blocks per breakpoint, so a reply with many blocks, such as one with several web searches, would otherwise put what was cached before it out of reach.

You may override this dynamic strategy on a per-message basis by setting the `anthropic_cache_breakpoint` metadata field:

* If set to `True`, the message will always be cached.
* If set to `False`, the message will never be cached.
* If a span of consecutive messages of the same role contains conflicting breakpoint metadata (one message set to always cache, the next set to never cache), the entire span will be cached.

For instance:

```
(claude-opus-5-5) user Cache me!
'Cache me!' added as user
(claude-opus-5-5) meta anthropic_cache_breakpoint True
anthropic_cache_breakpoint set to True on 'Cache me!'
```

You may also override any field in the `cache-control` object passed to Anthropic with the `cache_control` API parameter. For example, this changes cache breakpoints (implicit and explicit) to a one-hour TTL:

```
(claude-opus-5-5) set cache_control {"ttl": "1h"}
cache_control set to {'ttl': '1h'}
```

The `prompt_caching_strategy` configuration option controls how breakpoints are selected:

* `auto` is the default behaviour described above, which is recommended for most situations.
* `explicit` disables the implicit request-level breakpoint and uses all available slots on explicit message or system breakpoints. This is useful for Anthropic-like providers that do not support the automatic breakpoint.
* `manual` disables automatic breakpoint selection entirely. Only messages with an `anthropic_cache_breakpoint` metadata field set to `True` are set as cache breakpoints.

## Extended thinking
You may enable extended thinking with a command like `set thinking {"type": "enabled", "budget_tokens": 1024}`. When extended thinking mode is enabled, a summary of the thinking process can be found at the `anthropic_thinking_text` metadata field on the generated assistant message.

```
(claude-haiku-4-5-20251001) set thinking {"type": "enabled", "budget_tokens": 1024}
thinking set to {'type': 'enabled', 'budget_tokens': 1024}
(claude-haiku-4-5-20251001) say The quick brown fox jumps over the lazy dog.
...
That's the famous pangram! It's a sentence that contains every letter of the English alphabet at least once. It's commonly used for:

- Testing typewriters and keyboards
- Displaying font samples
- Practicing typing
- Testing telecommunication equipment

It uses exactly 35 letters total and has been popular since at least the late 1800s. Is there something specific you'd like to know about this sentence, or were you perhaps testing something?
(claude-haiku-4-5-20251001) meta anthropic_thinking_text
'The user has sent me the famous pangram "The quick brown fox jumps over the lazy dog." This sentence contains all 26 letters of the English alphabet at least once. They haven\'t asked me to do anything specific with it, so I should acknowledge it and perhaps share something interesting about it.'
```

Newer models support an "adaptive" thinking mode with graduated levels rather than a strict thinking budget:

```
(claude-opus-4-6) set thinking {"type": "adaptive"}
thinking set to {'type': 'adaptive'}
(claude-opus-4-6) set output_config {"effort": "max"}
output_config set to {'effort': 'max'}
```

If you use this feature frequently, you might find a macro like this to be helpful (add it to the `[macros]` section of your Gptcmd configuration, adding the section if it doesn't exist). Replace `claude` below with the name of your Gptcmd-anthropic account:

``` toml
[macros]
ct = """
account claude
set thinking {{"type": "adaptive"}}
set output_config {{"effort": "{1?max}"}}
"""
```

Then, the `ct` command will enable thinking with the "max" reasoning level (by default, or specify the level to use as an argument to the macro).

## Tools

Gptcmd-anthropic supports Gptcmd's Python tools, as well as web search and web fetch, which run on Anthropic's servers. Search results, fetched pages, and citations are preserved in saved conversations; citations are not currently displayed directly in the Gptcmd interface.

To search the web with Claude, you might wish to add a macro like this (the first argument specifies the maximum number of searches allowed, default 5) to the `[macros]` section of your Gptcmd configuration (if you also added the thinking macro, you might replace `account claude` in this macro to an invocation of that one, or add this `tool` line to that macro):

``` toml
[macros]
cw="""
account claude
tool web_search always {{"max_uses": {1?5}}}
"""
```

Web fetch lets Claude read a web page or PDF whose URL appears in the
conversation, such as one you mention or one that a search finds. To enable
it, run `tool web_fetch always`. Like web search, it accepts
[options](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool#tool-definition):
for example, `tool web_fetch always {"max_content_tokens": 20000}` limits how
much of each page Claude reads.

With both tools, Claude filters what it finds by running code on Anthropic's
servers before reading it. Models older than Claude 4.6 don't support this.
With those models, or to keep requests eligible for zero data retention, set
the `allowed_callers` option to `["direct"]`: for example,
`tool web_search always {"allowed_callers": ["direct"]}`.
