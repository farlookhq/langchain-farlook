import asyncio
from typing import ClassVar
from unittest.mock import patch

import httpx
import pytest
from langchain_core.tools import ToolException
from langchain_tests.unit_tests import ToolsUnitTests
from pydantic import ValidationError

from langchain_farlook import FarlookExtract, FarlookSearch


class TestSearch(ToolsUnitTests):
    tool_constructor = FarlookSearch
    tool_constructor_params: ClassVar = {"api_key": "test"}
    tool_invoke_params_example: ClassVar = {"query": "Python"}
    init_from_env_params = ({"FARLOOK_API_KEY": "test"}, {}, {"api_key": "test"})


class TestExtract(ToolsUnitTests):
    tool_constructor = FarlookExtract
    tool_constructor_params: ClassVar = {"api_key": "test"}
    tool_invoke_params_example: ClassVar = {"url": "https://example.com/"}
    init_from_env_params = ({"FARLOOK_API_KEY": "test"}, {}, {"api_key": "test"})


@pytest.fixture(autouse=True)
def post(monkeypatch):
    monkeypatch.setenv("FARLOOK_API_KEY", "fake-test-key")
    with patch("langchain_farlook.tools.httpx.post") as mock:
        yield mock


def reply(payload, status=200):
    return httpx.Response(
        status, json=payload, request=httpx.Request("POST", "https://farlook.dev")
    )


def test_search(post):
    row = {"title": "Docs", "url": "https://example.com", "content": "Text"}
    post.return_value = reply({"results": [dict(row, score=1), row]})
    tool = FarlookSearch(max_results=1)
    assert tool.invoke({"query": " example "}) == [row]
    post.assert_called_once_with(
        "https://farlook.dev/v1/search",
        headers={"Authorization": "Bearer fake-test-key"},
        json={"query": "example", "max_results": 1},
        timeout=30,
        follow_redirects=False,
    )
    assert "fake-test-key" not in repr(tool) + str(tool.model_dump())
    assert set(tool.args) == {"query"}


def test_async_extract(post):
    post.return_value = reply({"data": [{"content": {"markdown": "# Page"}}]})
    assert (
        asyncio.run(FarlookExtract().ainvoke({"url": "https://example.com/"}))
        == "# Page"
    )
    assert post.call_args.args[0] == "https://farlook.dev/v1/extract"
    assert post.call_args.kwargs["json"] == {
        "url": "https://example.com/",
        "formats": ["markdown"],
    }


def test_empty_search(post):
    post.return_value = reply({"results": []})
    assert FarlookSearch().invoke({"query": "test"}) == []


@pytest.mark.parametrize("value", [0, 11, True])
def test_bounds(value):
    with pytest.raises(ValidationError):
        FarlookSearch(max_results=value)


def test_invalid_input(post):
    for tool, args in [
        (FarlookSearch(), {"query": " "}),
        (FarlookSearch(), {"query": "q", "api_key": "override"}),
        (FarlookExtract(), {"url": "file:///etc/hosts"}),
        (FarlookExtract(), {"url": "https://user:password@example.com"}),
    ]:
        with pytest.raises(ValidationError):
            tool.invoke(args)
    post.assert_not_called()


@pytest.mark.parametrize("status", [401, 429, 503])
def test_api_error(post, status):
    post.return_value = reply({"message": "private"}, status)
    with pytest.raises(ToolException, match=f"HTTP {status}") as exc:
        FarlookSearch().invoke({"query": "test"})
    assert "private" not in str(exc.value)
    post.assert_called_once()


def test_timeout(post):
    post.side_effect = httpx.ReadTimeout("timeout")
    with pytest.raises(ToolException):
        FarlookSearch().invoke({"query": "test"})


def test_no_content(post):
    post.return_value = reply({"data": []})
    with pytest.raises(ToolException):
        FarlookExtract().invoke({"url": "https://example.com/"})
