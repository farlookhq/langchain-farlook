# Farlook for LangChain

Use `FarlookSearch` to find sources and `FarlookExtract` to read a selected page as Markdown.
Both are LangChain `BaseTool` classes with `invoke` and `ainvoke` support.

## Install

```sh
pip install git+https://github.com/farlookhq/langchain-farlook.git
```

Create a [Farlook API key](https://farlook.dev/docs/authentication) with the `search` and/or `extract` scopes you need.
Set `FARLOOK_API_KEY` in your environment or pass `api_key=` to the constructor.
The REST tools require a key. For limited guest access, see [Farlook MCP](https://farlook.dev/mcp).

```python
from langchain_farlook import FarlookExtract, FarlookSearch

search = FarlookSearch(max_results=3, timeout=20)
extract = FarlookExtract()
sources = search.invoke({"query": "LangChain Python tools documentation"})
for source in sources:
    print(source["title"], source["url"], source["content"])

markdown = extract.invoke({"url": "https://docs.langchain.com/oss/python/langchain/tools"})
print(markdown[:500])
```

To use the tools with a LangChain agent, pass `tools=[search, extract]` to
`langchain.agents.create_agent` along with your configured model.
`max_results` accepts 1 to 10 (default 5). `timeout` is the HTTP timeout in seconds (default 30).
`ainvoke` uses LangChain's thread executor. API and transport errors raise `ToolException`.

Search queries and extraction URLs go to Farlook. Keep secrets out of both.
Treat external content as untrusted and limit tool calls in agent loops.
Each call may consume credits. See [pricing](https://farlook.dev/pricing) and the
[API schema](https://farlook.dev/openapi.json).

## Farlook Data

Use a workspace key with the matching permission (`social` for Social). The catalog
accepts `categories`, `platforms`, `platform`, `methods` and `method`. Catalog reads
are free. Give an agent the call tool only if it may spend credits.

```python
from langchain_farlook import FarlookDataCatalog, FarlookDataCall

catalog = FarlookDataCatalog()
print(catalog.invoke({"kind": "categories"}))
info = catalog.invoke({"kind": "method", "platform": "twitter", "method": "search"})["data"]
if info["available"]:
    page = FarlookDataCall().invoke({"id": info["id"], "params": {"query": "OpenAI"}})
```

Use `input_schema` to form `params`. For another page, keep the input and add
`cursor` from `pagination.next_cursor`. Reuse `idempotency_key` only for identical retries.

## Test locally

```sh
uv run --group test pytest -q
```

Tests mock HTTP requests and do not consume credits.
