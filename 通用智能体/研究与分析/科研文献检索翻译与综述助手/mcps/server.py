"""Read-only MCP search across Crossref and Europe PMC."""

from datetime import date
from html.parser import HTMLParser
import json
import unicodedata
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from fastmcp import FastMCP

mcp = FastMCP("research-literature-workbench")


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, text):
        self.parts.append(text)


def plain(value):
    parser = PlainText()
    parser.feed(value or "")
    return " ".join(" ".join(parser.parts).split())


def get_json(base, params):
    request = Request(base + "?" + urlencode(params), headers={
        "Accept": "application/json", "User-Agent": "Nexent-Research-Workbench/1.0",
    })
    with urlopen(request, timeout=12) as response:
        return json.load(response)


def normalized_title(value):
    text = unicodedata.normalize("NFKC", plain(value)).casefold()
    return "".join(character for character in text if character.isalnum())


def crossref(query, start_year, limit):
    filters = "from-pub-date:" + str(start_year) if start_year else None
    params = {"query.bibliographic": query, "rows": max(12, limit),
              "select": "DOI,title,author,issued,container-title,type"}
    if filters:
        params["filter"] = filters
    data = get_json("https://api.crossref.org/works", params)
    results = []
    for record in data["message"]["items"]:
        doi = record.get("DOI")
        if not doi or not record.get("title"):
            continue
        date_parts = (record.get("issued", {}).get("date-parts") or [[]])[0]
        results.append({
            "id": doi.lower(), "doi": doi, "title": plain(record["title"][0]),
            "authors": [" ".join(filter(None, [a.get("given"), a.get("family"), a.get("name")]))
                        for a in record.get("author", [])[:6]],
            "year": next(iter(date_parts), None),
            "venue": next(iter(record.get("container-title", [])), ""),
            "record_type": record.get("type"),
            "url": "https://doi.org/" + quote(doi, safe="/"),
            "source": "Crossref", "evidence": "bibliographic_metadata",
        })
    exact_title = normalized_title(query)
    results.sort(key=lambda record: normalized_title(record["title"]) != exact_title)
    return results


def europe_pmc(query, start_year, limit):
    expression = f"({query}) AND FIRST_PDATE:[{start_year}-01-01 TO {date.today().year}-12-31]" if start_year else query
    data = get_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search", {
        "query": expression, "pageSize": limit, "resultType": "core", "format": "json",
    })
    results = []
    for record in data["resultList"]["result"]:
        doi = record.get("doi")
        source, identifier = record["source"], record["id"]
        abstract = plain(record.get("abstractText")) if record.get("isOpenAccess") == "Y" else ""
        results.append({
            "id": doi.lower() if doi else f"{source}:{identifier}", "doi": doi,
            "title": plain(record.get("title")), "authors": record.get("authorString"),
            "year": record.get("pubYear"), "venue": record.get("journalTitle"),
            "url": f"https://europepmc.org/article/{quote(source, safe='')}/{quote(identifier, safe='')}",
            "source": "Europe PMC", "evidence": "open_access_abstract" if abstract else "bibliographic_metadata",
            "abstract": abstract[:2600], "abstract_truncated": len(abstract) > 2600,
        })
    return results


@mcp.tool
def search_research_papers(query: str, source: str = "crossref",
                           start_year: int = 0, limit: int = 3) -> dict:
    """Find real research papers. source is crossref or europe_pmc. Crossref is
    multidisciplinary metadata. Europe PMC covers life sciences and may return
    open-access abstracts. Use English keywords or a paper title. limit is 1-5.
    Set start_year to 0 for any year. Preserve source URLs and evidence labels.
    """
    providers = {"crossref": crossref, "europe_pmc": europe_pmc}
    query = query.strip()
    if not query or len(query) > 350:
        raise ValueError("query must contain 1 to 350 characters")
    if source not in providers or not 1 <= limit <= 5:
        raise ValueError("Choose crossref or europe_pmc and a limit of 1 to 5")
    if start_year and not 1500 <= start_year <= date.today().year:
        raise ValueError("start_year must be 0 or a valid publication year")
    try:
        records = providers[source](query, start_year, limit)
    except (URLError, TimeoutError, ValueError, KeyError):
        return {"query": query, "provider": source, "status": "unavailable", "papers": []}
    unique = {}
    for paper in records:
        if paper["title"]:
            unique.setdefault(paper["id"], paper)
    return {"query": query, "provider": source, "status": "ok", "papers": list(unique.values())[:limit]}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8080)
