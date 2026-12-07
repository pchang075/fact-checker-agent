"""Unit tests for tools.py."""

import json
import socket
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from fact_checker_mini import tools


ARTICLE_URL = "https://example.com/article"
REAL_HTTPX_CLIENT = httpx.Client


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Block real HTTP, DNS, and socket connections."""

    def deny_network(*args, **kwargs):
        raise AssertionError("Real network access is forbidden.")

    def offline_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(deny_network)
        return REAL_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", offline_client)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


@pytest.fixture
def mock_http(monkeypatch):
    """Install an in-memory HTTP handler."""

    def install(handler):
        def client_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_HTTPX_CLIENT(*args, **kwargs)

        monkeypatch.setattr(tools.httpx, "Client", client_factory)

    return install


def dns_address(address):
    """Build a getaddrinfo-style result for an IP address."""
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    return (
        family,
        socket.SOCK_STREAM,
        socket.IPPROTO_TCP,
        "",
        (address, 443),
    )


@pytest.fixture
def public_dns(monkeypatch):
    """Resolve every hostname to a fixed public address."""
    resolver = Mock(return_value=[dns_address("8.8.8.8")])
    monkeypatch.setattr(tools.socket, "getaddrinfo", resolver)
    return resolver


@pytest.fixture
def search_key(monkeypatch):
    """Provide a fake key without reading environment files."""
    monkeypatch.setenv("TAVILY_API_KEY", "unit-test-placeholder")


class ChunkStream(httpx.SyncByteStream):
    """Yield fixed byte chunks without network access."""

    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


def test_clean_text_preserves_factual_content():
    text = "  Cafe\u0301\t reported  12.5%.\r\n\r\n\r\nNext\x01 line.  "

    assert tools.clean_text(text) == "Café reported 12.5%.\n\nNext line."


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (123, None),
        ("  ", None),
        (" Example  author ", "Example author"),
    ],
)
def test_clean_optional_text(value, expected):
    assert tools.clean_optional_text(value) == expected


@pytest.mark.parametrize("text", ["", " \t\r\n", "\x00\x01"])
def test_make_text_content_rejects_empty_text(text):
    with pytest.raises(tools.ToolError, match="No readable text"):
        tools.make_text_content(text, source=ARTICLE_URL)


@pytest.mark.parametrize(
    ("length", "truncated"),
    [(5, False), (6, True)],
)
def test_make_text_content_reports_truncation(
    monkeypatch, length, truncated
):
    monkeypatch.setattr(tools, "MAX_TEXT_CHARACTERS", 5)

    result = tools.make_text_content(
        "x" * length,
        source=ARTICLE_URL,
        title=" Example ",
        author=" Author ",
        publication_date=" 2026-12-01 ",
        site_name=" Example News ",
    )

    assert result.text == "xxxxx"
    assert result.truncated is truncated
    assert result.original_characters == length
    assert result.source == ARTICLE_URL
    assert result.title == "Example"
    assert result.author == "Author"
    assert result.publication_date == "2026-12-01"
    assert result.site_name == "Example News"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://example.com/article", ("example.com", 80)),
        ("https://example.com/article", ("example.com", 443)),
        ("https://example.com:443/article", ("example.com", 443)),
    ],
)
def test_parse_http_url_accepts_standard_urls(url, expected):
    assert tools.parse_http_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "not-a-url",
        "file:///etc/passwd",
        "ftp://example.com/article",
        "https://",
        "https://user:password@example.com/article",
        "https://example.com:8080/article",
        "https://example.com:invalid/article",
        "https://[invalid",
        "https://example.com/a b",
        "https://example.com/a\nb",
        "https://example.com/a\x00b",
        "https://example.com\\private",
    ],
)
def test_parse_http_url_rejects_invalid_urls(url):
    with pytest.raises(tools.ToolError):
        tools.parse_http_url(url)


def test_validate_public_url_accepts_public_address(public_dns):
    assert tools.validate_public_url(ARTICLE_URL) == ARTICLE_URL

    public_dns.assert_called_once_with(
        "example.com",
        443,
        type=socket.SOCK_STREAM,
    )


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
    ],
)
def test_validate_public_url_rejects_nonpublic_addresses(
    public_dns, address
):
    public_dns.return_value = [dns_address(address)]

    with pytest.raises(tools.ToolError, match="public internet"):
        tools.validate_public_url(ARTICLE_URL)


def test_validate_public_url_rejects_mixed_addresses(public_dns):
    public_dns.return_value = [
        dns_address("8.8.8.8"),
        dns_address("127.0.0.1"),
    ]

    with pytest.raises(tools.ToolError, match="public internet"):
        tools.validate_public_url(ARTICLE_URL)


@pytest.mark.parametrize("failure", ["empty", "unresolved"])
def test_validate_public_url_handles_dns_failure(public_dns, failure):
    if failure == "empty":
        public_dns.return_value = []
    else:
        public_dns.side_effect = socket.gaierror("Mock DNS failure")

    with pytest.raises(tools.ToolError):
        tools.validate_public_url(ARTICLE_URL)


def test_read_response_bytes_accepts_exact_limit():
    response = httpx.Response(
        200, stream=ChunkStream([b"12", b"345"])
    )
    try:
        assert tools.read_response_bytes(response, limit=5) == b"12345"
    finally:
        response.close()


def test_read_response_bytes_rejects_oversized_stream():
    response = httpx.Response(
        200, stream=ChunkStream([b"123", b"456"])
    )
    try:
        with pytest.raises(tools.ToolError, match="allowed size"):
            tools.read_response_bytes(response, limit=5)
    finally:
        response.close()


@pytest.mark.parametrize("status", [200, 201, 204])
def test_raise_for_remote_error_accepts_success(status):
    tools.raise_for_remote_error(httpx.Response(status))


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "authentication failed"),
        (429, "rate limit"),
        (432, "usage allowance"),
        (433, "usage allowance"),
        (500, "HTTP 500"),
    ],
)
def test_raise_for_remote_error_hides_response_body(status, message):
    response = httpx.Response(status, text="sensitive remote detail")

    with pytest.raises(tools.ToolError, match=message) as caught:
        tools.raise_for_remote_error(response, is_search=True)

    assert "sensitive remote detail" not in str(caught.value)


def test_download_article_follows_relative_redirect(mock_http, public_dns):
    requested_urls = []

    def handler(request):
        requested_urls.append(str(request.url))
        if request.url.path == "/article":
            return httpx.Response(302, headers={"Location": "/final"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=b"<article>Example text</article>",
        )

    mock_http(handler)

    body, final_url = tools.download_article(ARTICLE_URL)

    assert body == b"<article>Example text</article>"
    assert final_url == "https://example.com/final"
    assert requested_urls == [ARTICLE_URL, final_url]
    assert public_dns.call_count == 2


def test_download_article_blocks_private_redirect(mock_http, public_dns):
    public_dns.side_effect = [
        [dns_address("8.8.8.8")],
        [dns_address("127.0.0.1")],
    ]
    handler = Mock(
        return_value=httpx.Response(
            302, headers={"Location": "http://127.0.0.1/private"}
        )
    )
    mock_http(handler)

    with pytest.raises(tools.ToolError, match="public internet"):
        tools.download_article(ARTICLE_URL)

    assert handler.call_count == 1


@pytest.mark.parametrize(
    ("status", "headers", "body", "message"),
    [
        (302, {}, b"", "invalid redirect"),
        (200, {"Content-Type": "application/pdf"}, b"PDF", "HTML article"),
        (200, {"Content-Type": "text/html"}, b"", "empty response"),
        (503, {}, b"private response detail", "HTTP 503"),
    ],
)
def test_download_article_rejects_unusable_responses(
    mock_http, public_dns, status, headers, body, message
):
    mock_http(
        lambda request: httpx.Response(
            status, headers=headers, content=body
        )
    )

    with pytest.raises(tools.ToolError, match=message):
        tools.download_article(ARTICLE_URL)


def test_download_article_limits_redirects(
    monkeypatch, mock_http, public_dns
):
    monkeypatch.setattr(tools, "MAX_REDIRECTS", 1)
    handler = Mock(
        return_value=httpx.Response(
            302, headers={"Location": "/another"}
        )
    )
    mock_http(handler)

    with pytest.raises(tools.ToolError, match="too many times"):
        tools.download_article(ARTICLE_URL)

    assert handler.call_count == 2


def test_download_article_rejects_oversized_stream(
    monkeypatch, mock_http, public_dns
):
    monkeypatch.setattr(tools, "MAX_DOWNLOAD_BYTES", 5)
    mock_http(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            stream=ChunkStream([b"123", b"456"]),
        )
    )

    with pytest.raises(tools.ToolError, match="allowed size"):
        tools.download_article(ARTICLE_URL)


@pytest.mark.parametrize(
    ("operation", "failure", "message"),
    [
        (
            "download",
            httpx.ReadTimeout("private detail"),
            "article request timed out",
        ),
        (
            "download",
            httpx.ConnectError("private detail"),
            "article request failed",
        ),
        (
            "search",
            httpx.ReadTimeout("private detail"),
            "search request timed out",
        ),
        (
            "search",
            httpx.ConnectError("private detail"),
            "search request failed",
        ),
    ],
)
def test_network_errors_become_safe_tool_errors(
    mock_http, public_dns, search_key, operation, failure, message
):
    def handler(request):
        raise failure

    mock_http(handler)

    with pytest.raises(tools.ToolError, match=message) as caught:
        if operation == "download":
            tools.download_article(ARTICLE_URL)
        else:
            tools.search_web("Example claim")

    assert "private detail" not in str(caught.value)


def test_extract_article_text_preserves_metadata_and_source(monkeypatch):
    extractor = Mock(
        return_value=json.dumps(
            {
                "title": " Example ",
                "author": " Reporter ",
                "date": "2026-12-01",
                "sitename": "Example News",
                "source": "https://untrusted.example/canonical",
                "text": "  An article  statement. ",
            }
        )
    )
    monkeypatch.setattr(tools.trafilatura, "extract", extractor)

    result = tools.extract_article_text("<html>Example</html>", ARTICLE_URL)

    assert result.text == "An article statement."
    assert result.title == "Example"
    assert result.author == "Reporter"
    assert result.publication_date == "2026-12-01"
    assert result.site_name == "Example News"
    assert result.source == ARTICLE_URL
    assert extractor.call_args.kwargs["include_comments"] is False


def test_extract_article_text_leaves_missing_metadata_unknown(monkeypatch):
    monkeypatch.setattr(
        tools.trafilatura,
        "extract",
        Mock(return_value='{"text": "Article body"}'),
    )

    result = tools.extract_article_text("<html></html>", ARTICLE_URL)

    assert result.title is None
    assert result.author is None
    assert result.publication_date is None
    assert result.site_name is None


@pytest.mark.parametrize(
    "extracted",
    [
        None,
        "",
        "{invalid",
        "[]",
        "{}",
        '{"text": 123}',
        '{"text": "   "}',
    ],
)
def test_extract_article_text_rejects_unusable_output(
    monkeypatch, extracted
):
    monkeypatch.setattr(
        tools.trafilatura, "extract", Mock(return_value=extracted)
    )

    with pytest.raises(tools.ToolError):
        tools.extract_article_text("<html></html>", ARTICLE_URL)


@pytest.mark.parametrize("content", ["", b""])
def test_extract_article_text_rejects_empty_input(monkeypatch, content):
    extractor = Mock()
    monkeypatch.setattr(tools.trafilatura, "extract", extractor)

    with pytest.raises(tools.ToolError, match="No HTML"):
        tools.extract_article_text(content, ARTICLE_URL)

    extractor.assert_not_called()


@pytest.mark.parametrize("content", [b"123456", "ééé"])
def test_extract_article_text_limits_input_bytes(monkeypatch, content):
    monkeypatch.setattr(tools, "MAX_DOWNLOAD_BYTES", 5)
    extractor = Mock()
    monkeypatch.setattr(tools.trafilatura, "extract", extractor)

    with pytest.raises(tools.ToolError, match="allowed size"):
        tools.extract_article_text(content, ARTICLE_URL)

    extractor.assert_not_called()


def test_extract_article_text_with_real_trafilatura():
    """Exercise the real parser using local HTML, without downloading."""
    paragraphs = [
        (
            "The city council approved a new public library on Tuesday. "
            "The approved budget allocates twelve million dollars to "
            "construction, equipment, and accessible public entrances."
        ),
        (
            "Construction is scheduled to begin in March. The project "
            "includes reading rooms, a children's section, and meeting "
            "spaces that local community groups will be able to reserve."
        ),
        (
            "Council records state that the library will replace the "
            "existing branch. The current branch will remain open until "
            "the new building is ready to receive visitors."
        ),
    ]
    html = (
        "<html><head><title>Library project approved</title></head>"
        "<body><main><article><h1>Library project approved</h1>"
        + "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
        + "</article></main></body></html>"
    )

    result = tools.extract_article_text(html, ARTICLE_URL)

    assert "twelve million dollars" in result.text
    assert "current branch will remain open" in result.text
    assert result.source == ARTICLE_URL
    assert result.truncated is False


def test_retrieve_article_preserves_final_url(monkeypatch):
    final_url = "https://example.com/final"
    monkeypatch.setattr(
        tools,
        "download_article",
        Mock(return_value=(b"<html>Example</html>", final_url)),
    )
    monkeypatch.setattr(
        tools.trafilatura,
        "extract",
        Mock(return_value='{"text": "Article body"}'),
    )

    result = tools.retrieve_article(ARTICLE_URL)

    assert result.source == final_url
    assert result.text == "Article body"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_search_web_requires_api_configuration(monkeypatch, key):
    if key is not None:
        monkeypatch.setenv("TAVILY_API_KEY", key)

    with pytest.raises(tools.ToolError, match="not configured"):
        tools.search_web("Example claim")


@pytest.mark.parametrize("requested,expected", [(None, 3), (1, 1), (3, 3)])
def test_search_web_respects_default_and_explicit_result_limits(
    mock_http, search_key, requested, expected,
):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"results": [
            {"url": f"https://example.com/{index}", "content": "Evidence."}
            for index in range(5)
        ]})

    mock_http(handler)
    results = (
        tools.search_web("budget") if requested is None
        else tools.search_web("budget", max_results=requested)
    )

    assert len(results) == expected
    assert requests[0]["max_results"] == expected


def test_search_web_builds_request_and_filters_results(
    monkeypatch, mock_http, search_key
):
    monkeypatch.setattr(tools, "MAX_SNIPPET_CHARACTERS", 5)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    None,
                    {"url": "file:///private"},
                    {"url": "https://user:password@example.com"},
                    {"url": "https://[invalid"},
                    {
                        "url": ARTICLE_URL,
                        "title": " Example ",
                        "content": " Fact ",
                    },
                    {"url": ARTICLE_URL, "content": "Duplicate"},
                    {
                        "url": "https://example.org/other",
                        "content": "Long evidence",
                    },
                    {"url": "https://example.net/unused"},
                ]
            },
        )

    mock_http(handler)

    results = tools.search_web(" Example claim ", max_results=2)

    assert len(results) == 2
    assert results[0].title == "Example"
    assert results[0].snippet == "Fact"
    assert results[0].snippet_truncated is False
    assert results[1].snippet == "Long "
    assert results[1].snippet_truncated is True

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == tools.SEARCH_ENDPOINT
    assert request.headers["Authorization"] == "Bearer unit-test-placeholder"

    payload = json.loads(request.content)
    assert payload["query"] == "Example claim"
    assert payload["max_results"] == 2
    assert payload["search_depth"] == "basic"
    assert payload["auto_parameters"] is False
    assert payload["include_answer"] is False
    assert payload["include_raw_content"] is False


@pytest.mark.parametrize(
    ("payload", "valid"),
    [
        ({"results": []}, True),
        ([], False),
        ({}, False),
        ({"results": None}, False),
        ({"results": {}}, False),
    ],
)
def test_search_web_handles_empty_or_invalid_results(
    mock_http, search_key, payload, valid
):
    mock_http(lambda request: httpx.Response(200, json=payload))

    if valid:
        assert tools.search_web("Example claim") == []
    else:
        with pytest.raises(tools.ToolError):
            tools.search_web("Example claim")


def test_search_web_rejects_malformed_json(mock_http, search_key):
    mock_http(lambda request: httpx.Response(200, content=b"{invalid"))

    with pytest.raises(tools.ToolError, match="invalid JSON"):
        tools.search_web("Example claim")


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "authentication failed"),
        (429, "rate limit"),
        (432, "usage allowance"),
        (433, "usage allowance"),
        (503, "HTTP 503"),
    ],
)
def test_search_web_handles_api_errors(
    mock_http, search_key, status, message
):
    mock_http(lambda request: httpx.Response(status))

    with pytest.raises(tools.ToolError, match=message):
        tools.search_web("Example claim")


def test_search_web_rejects_oversized_response(
    monkeypatch, mock_http, search_key
):
    monkeypatch.setattr(tools, "MAX_DOWNLOAD_BYTES", 5)
    mock_http(
        lambda request: httpx.Response(
            200, stream=ChunkStream([b"123", b"456"])
        )
    )

    with pytest.raises(tools.ToolError, match="allowed size"):
        tools.search_web("Example claim")


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252"])
def test_extract_text_file_decodes_supported_encodings(encoding):
    result = tools.extract_text_file(
        "Café reported 12.5%.".encode(encoding),
        file_id="article_1",
        encoding=encoding,
    )

    assert result.text == "Café reported 12.5%."
    assert result.source == "upload:article_1"
    assert result.publication_date is None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "No readable text"),
        (b" \n\t ", "No readable text"),
        (b"\xff", "could not be decoded"),
        (b"binary\x00data", "plain text"),
    ],
)
def test_extract_text_file_rejects_invalid_content(content, message):
    with pytest.raises(tools.ToolError, match=message):
        tools.extract_text_file(content, file_id="article_1")


def test_extract_text_file_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(tools, "MAX_FILE_BYTES", 4)

    with pytest.raises(tools.ToolError, match="size limit"):
        tools.extract_text_file(b"12345", file_id="article_1")


@pytest.mark.parametrize(
    ("model", "arguments"),
    [
        (tools.SearchArguments, {}),
        (tools.SearchArguments, {"query": "   "}),
        (tools.SearchArguments, {"query": "x" * 501}),
        (tools.SearchArguments, {"query": "claim", "max_results": "5"}),
        (tools.SearchArguments, {"query": "claim", "max_results": True}),
        (tools.SearchArguments, {"query": "claim", "max_results": 0}),
        (tools.SearchArguments, {"query": "claim", "max_results": 11}),
        (tools.SearchArguments, {"query": "claim", "unexpected": True}),
        (tools.ArticleArguments, {"url": ""}),
        (tools.FileArguments, {"file_id": "   "}),
        (
            tools.FileArguments,
            {"file_id": "one", "encoding": "invalid"},
        ),
    ],
)
def test_argument_models_reject_invalid_inputs(model, arguments):
    with pytest.raises(ValidationError):
        model.model_validate(arguments)


def test_extract_text_file_validates_encoding():
    with pytest.raises(ValidationError):
        tools.extract_text_file(
            b"Example",
            file_id="article_1",
            encoding="invalid", # type: ignore[arg-type]
        )


def test_search_web_validates_arguments_before_request():
    with pytest.raises(ValidationError):
        tools.search_web("claim", max_results=0)


def test_tool_schemas_match_registered_argument_models():
    definitions = {
        tool["function"]["name"]: tool
        for tool in tools.TOOLS
    }

    assert len(definitions) == len(tools.TOOLS)
    assert set(definitions) == {
        "search_web",
        "retrieve_article",
        "extract_text_file",
    }
    assert set(definitions) == set(tools.TOOL_ARGUMENT_MODELS)

    for name, model in tools.TOOL_ARGUMENT_MODELS.items():
        definition = definitions[name]

        assert definition["type"] == "function"
        assert definition["function"]["description"]
        assert (
            definition["function"]["parameters"]
            == model.model_json_schema()
        )
