# llm-ls

> [!IMPORTANT]
> This is currently a work in progress, expect things to be broken!

**llm-ls** is a LSP server leveraging LLMs to make your development experience smoother and more efficient.

The goal of llm-ls is to provide a common platform for IDE extensions to be build on. llm-ls takes care of the heavy lifting with regards to interacting with LLMs so that extension code can be as lightweight as possible.

## Local completion with Mellum

Version 0.5.4 defaults to [JetBrains/Mellum-4b-base](https://huggingface.co/JetBrains/Mellum-4b-base) when a client omits the model. An explicit model always takes precedence.

Start llama.cpp with a local Mellum base GGUF and a matching model alias.

```sh
llama-server -m /path/to/mellum.gguf --alias JetBrains/Mellum-4b-base --port 8080
```

Configure [llm.nvim](https://github.com/huggingface/llm.nvim) to use the local completions endpoint.

```lua
require("llm").setup({
  backend = "llamacpp",
  url = "http://127.0.0.1:8080",
  model = "JetBrains/Mellum-4b-base",
  tokenizer = { repository = "JetBrains/Mellum-4b-base" },
  fim = { enabled = true, prefix = "<fim_prefix>", suffix = "<fim_suffix>", middle = "<fim_middle>" },
  request_body = { max_tokens = 32, temperature = 0 },
})
```

The first completion downloads the tokenizer from the Hub and caches it under `~/.cache/llm_ls/`. For offline use, set `tokenizer = { path = "/path/to/tokenizer.json" }` instead. If loading fails, the server warns the editor and counts UTF-8 bytes until it retries on a request after one minute.

## Features

### Prompt

Uses the current file as context to generate the prompt. Can use "fill in the middle" or not depending on your needs.

It estimates the prompt budget by tokenizing lines around the cursor. Without a configured tokenizer, it counts UTF-8 bytes.

### Telemetry

Gathers information about requests and completions that can enable retraining.

Note that **llm-ls** does not export any data anywhere (other than setting a user agent when querying the model API), everything is stored in a log file (`~/.cache/llm_ls/llm-ls.log`) if you set the log level to `info`.

### Completion

**llm-ls** parses the AST of the code to determine if completions should be multi line, single line or empty (no completion).

### Multiple backends

**llm-ls** is compatible with Hugging Face's [Inference API](https://huggingface.co/docs/api-inference/en/index), Hugging Face's [text-generation-inference](https://github.com/huggingface/text-generation-inference), [ollama](https://github.com/ollama/ollama) and OpenAI compatible APIs, like the [python llama.cpp server bindings](https://github.com/abetlen/llama-cpp-python?tab=readme-ov-file#openai-compatible-web-server).

## Compatible extensions

- [x] [llm.nvim](https://github.com/huggingface/llm.nvim)
- [x] [llm-vscode](https://github.com/huggingface/llm-vscode)
- [x] [llm-intellij](https://github.com/huggingface/llm-intellij)
- [ ] [jupytercoder](https://github.com/bigcode-project/jupytercoder)

## Roadmap

- support getting context from multiple files in the workspace
- add `suffix_percent` setting that determines the ratio of # of tokens for the prefix vs the suffix in the prompt
- add context window fill percent or change context_window to `max_tokens`
- filter bad suggestions (repetitive, same as below, etc)
- oltp traces ?
