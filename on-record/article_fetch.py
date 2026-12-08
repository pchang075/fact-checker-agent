"""Fetch a public news page and extract the text that will be checked."""

import gzip
import http.client
import io
import ipaddress
import re
import socket
import ssl
import time
import zlib
from contextlib import closing
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote, urljoin, urlsplit, urlunsplit


MAX_BYTES = 2_000_000
TIMEOUT_SECONDS = 12
MAX_REDIRECTS = 5
MIN_TEXT = 25


class ArticleError(ValueError):
    """A URL could not supply readable public article text."""


def _normalize_url(url):
    if not isinstance(url, str):
        raise ArticleError("Enter a complete HTTP or HTTPS article URL.")
    url = url.strip()
    if len(url) > 8192 or re.search(r"[\x00-\x20\x7f\\]", url):
        raise ArticleError("Check the URL and try again.")
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"https", "http"} or not parts.hostname:
            raise ArticleError("Enter an article URL that starts with https:// or http://.")
        hostname = parts.hostname.encode("idna").decode("ascii").lower()
        port = parts.port
        if parts.username is not None or parts.password is not None or "%" in hostname:
            raise ArticleError("Enter a public article URL without sign-in details.")
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, ArticleError):
            raise
        raise ArticleError("The URL has an invalid hostname or port.") from exc
    host = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        host = f"{host}:{port}"
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="=&?/:@!$'()*+,;%-._~")
    return urlunsplit((parts.scheme, host, path, query, ""))


def _public_address(value):
    address = ipaddress.ip_address(value)
    if not address.is_global or address.is_multicast:
        return False
    if address.version == 6:
        # Embedded IPv4 and local translation mechanisms complicate routing.
        return not (
            address.ipv4_mapped or address.sixtofour or address.teredo
            or address in ipaddress.ip_network("64:ff9b::/96")
            or address in ipaddress.ip_network("64:ff9b:1::/48")
        )
    return True


def _time_left(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ArticleError("The website timed out. Try again or paste the article text.")
    return remaining


def _connect(parts, deadline):
    host = parts.hostname
    secure = parts.scheme == "https"
    port = parts.port if parts.port is not None else (443 if secure else 80)
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not addresses or any(not _public_address(item[4][0]) for item in addresses):
        raise ArticleError("The article reader accepts only public websites.")
    # Connect to the validated address, while preserving the original HTTP host
    # and TLS hostname. Each redirect goes through the same procedure.
    context = ssl.create_default_context() if secure else None
    last_error = None
    for family, socktype, proto, _, sockaddr in addresses:
        remaining = _time_left(deadline)
        sock = socket.socket(family, socktype, proto)
        try:
            sock.settimeout(remaining)
            sock.connect(sockaddr)
            if secure:
                sock = context.wrap_socket(sock, server_hostname=host)
            connection_class = http.client.HTTPSConnection if secure else http.client.HTTPConnection
            connection = connection_class(host, port, timeout=remaining)
            connection.sock = sock
            return connection
        except ssl.SSLCertVerificationError:
            sock.close()
            raise
        except OSError as exc:
            sock.close()
            last_error = exc
    raise ArticleError("Could not connect to the website. Check the URL or paste the article text.") from last_error


def _decode(body, declared):
    meta = re.search(br"""<meta\b[^>]{0,512}?charset\s*=\s*["']?\s*([a-zA-Z0-9._-]+)""",
                     body[:8192], re.I)
    encodings = [declared, meta.group(1).decode("ascii") if meta else None, "utf-8", "gb18030", "cp1252"]
    if body.startswith(b"\xef\xbb\xbf"):
        encodings.insert(0, "utf-8-sig")
    for encoding in encodings:
        if encoding:
            try:
                return body.decode(encoding)
            except (LookupError, UnicodeError, ValueError):
                continue
    return body.decode("utf-8", errors="replace")


_VOID = set("area base br col embed hr img input link meta param source track wbr".split())
_SKIP = set("script style nav footer aside form button noscript svg iframe template dialog head figcaption".split())
_BLOCK = set("address article blockquote body br dd div dl dt figcaption figure h1 h2 h3 h4 h5 h6 header hr li main ol p pre section table td th tr ul".split())
_NOISE = re.compile(r"(?:^|[\s_-])(?:advertisement|cookie|newsletter|related|share-buttons|comments|social-links|subscribe-banner)(?:$|[\s_-])", re.I)
_READ_TIME = re.compile(r"\d+\s*(?:min(?:ute)?s?|hours?)\s+read", re.I)


@dataclass
class _Frame:
    tag: str = ""
    hidden: bool = False
    region: int = 0
    paragraph: bool = False
    anchor: bool = False
    capture: str = ""


class _ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = [_Frame()]
        self.regions = [(0, [])]
        self.buffer = []
        self.link_chars = 0
        self.titles = {"h1": [], "title": []}
        self.og_title = ""

    def _flush(self):
        frame = self.stack[-1]
        raw = "".join(self.buffer)
        line = " ".join(raw.split())
        if line and self.link_chars < 0.8 * len(raw):
            self.regions[frame.region][1].append((frame.paragraph, line))
        self.buffer.clear()
        self.link_chars = 0

    def handle_starttag(self, tag, attrs):
        attr = {k: (v or "") for k, v in attrs}
        if tag == "meta" and attr.get("property", "").lower() == "og:title":
            self.og_title = attr.get("content", "").strip()
        parent = self.stack[-1]
        if tag in _BLOCK:
            self._flush()
        if tag in _VOID:
            return
        if len(self.stack) > 512:
            raise ArticleError("The page is too deeply nested to read. Paste the article text.")
        hidden = (parent.hidden or tag in _SKIP or "hidden" in attr
                  or attr.get("role") in {"navigation", "complementary", "contentinfo"}
                  or attr.get("aria-hidden", "").lower() == "true"
                  or bool(_NOISE.search(attr.get("class", "") + " " + attr.get("id", ""))))
        region = parent.region
        priority = 2 if tag == "article" else int(tag == "main" or attr.get("role") == "main")
        if not hidden and priority > self.regions[region][0]:
            region = len(self.regions)
            self.regions.append((priority, []))
        capture = parent.capture
        if tag == "title" or (tag == "h1" and not hidden and not self.titles["h1"]):
            capture = tag
        paragraph = parent.paragraph or tag in {"p", "blockquote"} or (region > 0 and tag in {"li", "dd", "td", "pre"})
        self.stack.append(_Frame(tag, hidden, region, paragraph,
                                 parent.anchor or tag == "a", capture))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                if tag in _BLOCK:
                    self._flush()
                del self.stack[i:]
                return

    def handle_data(self, data):
        frame = self.stack[-1]
        if frame.capture:
            self.titles[frame.capture].append(data)
        if not frame.hidden and not frame.capture:
            self.buffer.append(data)
            if frame.anchor:
                self.link_chars += len(data)

    def article(self):
        self._flush()
        candidates = []
        for priority, blocks in self.regions:
            # Publishers often place reading times, photo credits and sharing
            # controls in divs alongside the actual paragraphs. Some publishers
            # also put their entire story in divs, so retain a text fallback.
            paragraphs = [line for paragraph, line in blocks if paragraph]
            paragraph_size = sum(map(len, paragraphs))
            total_size = sum(len(line) for _, line in blocks)
            if priority and (paragraph_size < MIN_TEXT or paragraph_size * 2 < total_size):
                lines = [line for _, line in blocks]
            else:
                lines = paragraphs
            body = "\n\n".join(line for line in lines if not _READ_TIME.fullmatch(line))
            if len(body) >= MIN_TEXT:
                candidates.append((priority, len(body), body))
        title = self.og_title or "".join(self.titles["h1"]) or "".join(self.titles["title"])
        return " ".join(title.split())[:500], max(candidates)[2] if candidates else ""


def _read_body(response, deadline):
    chunks = bytearray()
    while len(chunks) <= MAX_BYTES:
        _time_left(deadline)
        chunk = response.read1(min(64 * 1024, MAX_BYTES + 1 - len(chunks)))
        if not chunk:
            break
        chunks.extend(chunk)
    if len(chunks) > MAX_BYTES:
        raise ArticleError("The page is too large. Paste the passages you want to check.")
    encoding = response.getheader("Content-Encoding", "identity").strip().lower()
    if encoding in {"gzip", "x-gzip"}:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(chunks)) as stream:
                body = stream.read(MAX_BYTES + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ArticleError("The website returned damaged compressed data. Paste the article text.") from exc
        if len(body) > MAX_BYTES:
            raise ArticleError("The page is too large. Paste the passages you want to check.")
        return body
    if encoding not in {"", "identity"}:
        raise ArticleError("The website uses an unsupported compression format. Paste the article text.")
    return bytes(chunks)


def fetch_article(url):
    """Return title, extracted text, and the final URL after HTTP redirects."""
    url = _normalize_url(url)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    try:
        for _ in range(MAX_REDIRECTS + 1):
            parts = urlsplit(url)
            with closing(_connect(parts, deadline)) as connection:
                target = urlunsplit(("", "", parts.path, parts.query, ""))
                connection.request("GET", target, headers={
                    "User-Agent": "NewsDetector/1.0 (article reader)",
                    "Accept": "text/html, application/xhtml+xml, text/plain",
                    "Accept-Encoding": "identity",
                })
                with connection.getresponse() as response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.getheader("Location")
                        if not location:
                            raise ArticleError("The website redirected without providing a destination. Paste the article text.")
                        url = _normalize_url(urljoin(url, location))
                        continue
                    if response.status in {401, 403, 451}:
                        raise ArticleError(f"The publisher restricted access (HTTP {response.status}). Open it in your browser and paste any text you can read.")
                    if response.status in {404, 410}:
                        raise ArticleError(f"The article could not be found (HTTP {response.status}). Check the link or paste the article text.")
                    if not 200 <= response.status < 300:
                        raise ArticleError(f"The website returned HTTP {response.status}. Check the URL or paste the article text.")
                    media_type = response.headers.get_content_type()
                    if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        raise ArticleError("This URL does not point to an HTML or plain-text article. Paste the article text.")
                    raw = _decode(_read_body(response, deadline), response.headers.get_content_charset())
            if media_type == "text/plain":
                title, body = "", raw.strip()
            else:
                parser = _ArticleParser()
                try:
                    parser.feed(raw)
                    parser.close()
                except (AssertionError, ValueError) as exc:
                    if isinstance(exc, ArticleError):
                        raise
                    raise ArticleError("The page could not be parsed. Paste the article text.") from exc
                title, body = parser.article()
            if len(body) < MIN_TEXT:
                raise ArticleError("Too little readable text was found. The page may require sign-in or JavaScript. Paste the article text.")
            return {"title": title, "text": body, "url": url}
    except TimeoutError as exc:
        raise ArticleError("The website timed out. Try again or paste the article text.") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise ArticleError("Could not read the page. Check the URL or paste the article text.") from exc
    raise ArticleError("The website redirected too many times. Paste the article text.")
