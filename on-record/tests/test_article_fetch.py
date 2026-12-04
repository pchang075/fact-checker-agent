import gzip
import io
import socket
import time
import unittest
from email.message import Message
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import article_fetch as reader


class Response(io.BytesIO):
    def __init__(self, body=b"", status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key] = value

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def connection(response):
    conn = Mock()
    conn.getresponse.return_value = response
    return conn


class ArticleFetchTests(unittest.TestCase):
    def test_redirect_extracts_article_title_and_body_only(self):
        redirect = connection(Response(status=302, Location="/report#reading"))
        content = """<html><head><title>Publisher</title><meta property="og:title" content="A report"></head>
            <body><nav>Navigation</nav><main><div>Latest news</div>
            <article><h1>A report</h1><p>4 min read</p><div>Share</div>
            <p>First <em>reported</em> paragraph about the launch.</p>
            <p>Second paragraph about the resulting investigation.</p>
            <aside><p>More stories and advertisements.</p></aside>
            <script>irrelevant</script></article></main><footer>Terms</footer></body></html>"""
        article = connection(Response(content.encode(), **{"Content-Type": "text/html; charset=utf-8"}))
        with patch.object(reader, "_connect", side_effect=[redirect, article]) as connect:
            result = reader.fetch_article("https://www.example.com/start")
        self.assertEqual(result["url"], "https://www.example.com/report")
        self.assertEqual(result["title"], "A report")
        self.assertEqual(result["text"], "First reported paragraph about the launch.\n\n"
                                          "Second paragraph about the resulting investigation.")
        self.assertEqual(connect.call_count, 2)
        redirect.close.assert_called_once()
        article.close.assert_called_once()

    def test_unicode_article_in_a_declared_legacy_charset_and_gzip(self):
        body = "The reporter visited Montréal’s downtown cafés to interview local residents."
        html = f"<meta charset='windows-1252'><h1>Montréal report</h1><p>{body}</p>".encode("cp1252")
        response = Response(gzip.compress(html), **{"Content-Type": "text/html", "Content-Encoding": "gzip"})
        with patch.object(reader, "_connect", return_value=connection(response)):
            result = reader.fetch_article("https://example.com/Montréal")
        self.assertEqual(result["text"], body)
        self.assertEqual(result["title"], "Montréal report")
        self.assertIn("Montr%C3%A9al", result["url"])

    def test_plain_text(self):
        body = "A plain text report describing a publicly observed event."
        with patch.object(reader, "_connect", return_value=connection(
                Response(body.encode(), **{"Content-Type": "text/plain"}))):
            result = reader.fetch_article("https://example.com/news.txt")
        self.assertEqual(result["text"], body)

    def test_div_based_article_keeps_full_report(self):
        content = "The local council released the results of its review on Thursday."
        parser = reader._ArticleParser()
        parser.feed(f"<main><article><h1>Public review</h1><div>{content}</div></article></main>")
        parser.close()
        self.assertEqual(parser.article(), ("Public review", content))

    def test_rejects_private_resolution_before_opening_socket(self):
        results = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                   (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with patch("article_fetch.socket.getaddrinfo", return_value=results), patch("article_fetch.socket.socket") as sock:
            with self.assertRaises(reader.ArticleError):
                reader.fetch_article("https://example.com")
            sock.assert_not_called()

    def test_uses_validated_address_and_original_http_host(self):
        peer = ("93.184.216.34", 80)
        result = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", peer)]
        with patch("article_fetch.socket.getaddrinfo", return_value=result) as dns, patch("article_fetch.socket.socket") as sock:
            conn = reader._connect(urlsplit("http://example.com"), time.monotonic() + 3)
            self.assertEqual(conn.host, "example.com")
            sock.return_value.connect.assert_called_once_with(peer)
            dns.assert_called_once()
            conn.close()

    def test_rechecks_redirect_target(self):
        initial = connection(Response(status=301, Location="http://127.0.0.1/internal"))
        resolve = reader._connect
        def choose_connection(parts, deadline):
            return initial if parts.hostname == "example.com" else resolve(parts, deadline)
        local = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        with patch.object(reader, "_connect", side_effect=choose_connection), patch(
                "article_fetch.socket.getaddrinfo", return_value=local), patch("article_fetch.socket.socket") as sock:
            with self.assertRaises(reader.ArticleError):
                reader.fetch_article("https://example.com")
            sock.assert_not_called()

    def test_unusable_pages(self):
        for body, content_type, status in (
                (b"<script>document.write('render')</script>", "text/html", 200),
                (b"<nav><p>menu item menu item menu item menu item</p></nav>", "text/html", 200),
                (b"image", "image/jpeg", 200),
                (b"not found", "text/html", 404)):
            with self.subTest(content_type=content_type, status=status, body=body):
                response = Response(body, status, **{"Content-Type": content_type})
                with patch.object(reader, "_connect", return_value=connection(response)), self.assertRaises(reader.ArticleError):
                    reader.fetch_article("https://example.com/")

    def test_compressed_and_uncompressed_limits(self):
        for encoding in ["identity", "gzip"]:
            body = b"x" * 1024
            if encoding == "gzip":
                body = gzip.compress(body)
            response = Response(body, **{"Content-Type": "text/plain", "Content-Encoding": encoding})
            with self.subTest(encoding=encoding), patch.object(reader, "MAX_BYTES", 100), patch.object(
                    reader, "_connect", return_value=connection(response)), self.assertRaises(reader.ArticleError):
                reader.fetch_article("https://example.com/")

    def test_invalid_urls_do_not_connect(self):
        for url in ("file:///tmp/news", "http://me:secret@host.example", "https://[::1",
                    "https://example.com/\r\nfield", "https://host:98765", ""):
            with self.subTest(url=url), patch.object(reader, "_connect") as connect, self.assertRaises(reader.ArticleError):
                reader.fetch_article(url)
            connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
