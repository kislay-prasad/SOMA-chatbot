"""PubMed via NCBI E-utilities (esearch + efetch XML)."""
import xml.etree.ElementTree as ET

from .base import Connector

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _text(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_pubmed_stream(fileobj):
    """Memory-flat parser for huge PubMed baseline/update files (gz handled by the caller)."""
    for _, el in ET.iterparse(fileobj, events=("end",)):
        if el.tag == "PubmedArticle":
            yield from _articles(el)
            el.clear()


def parse_pubmed_xml(xml_text):
    yield from _articles(ET.fromstring(xml_text))


def _articles(root):
    for art in ([root] if root.tag == "PubmedArticle" else root.iter("PubmedArticle")):
        pmid = _text(art.find(".//MedlineCitation/PMID"))
        title = _text(art.find(".//ArticleTitle"))
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            parts.append(f"{label}: {_text(ab)}" if label else _text(ab))
        abstract = " ".join(p for p in parts if p)
        years = []
        for path in (".//ArticleDate/Year", ".//JournalIssue/PubDate/Year", ".//PubDate/MedlineDate"):
            y = _text(art.find(path))[:4]
            if y.isdigit():
                years.append(int(y))
        # Latest of e-pub / issue year: a paper e-published in Dec 2017 and issued in Jan 2018 is a 2018 paper.
        year = max(years) if years else None
        pubtypes = [_text(t) for t in art.findall(".//PublicationType")]
        corr = [c.get("RefType", "") for c in art.findall(".//CommentsCorrections")]
        mesh = [_text(m) for m in art.findall(".//MeshHeadingList/MeshHeading/DescriptorName")]
        yield {
            "source": "pubmed", "external_id": pmid, "title": title, "text": abstract,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "year": year, "domain": "clinical",
            "meta": {"journal": _text(art.find(".//Journal/Title")), "pub_types": pubtypes,
                     "has_correction": any(c in ("ErratumIn", "CorrectionIn", "ExpressionOfConcernIn") for c in corr),
                     "mesh": mesh[:30], "human_subjects": "Humans" in mesh,
                     "retracted": any(c in ("RetractionIn",) for c in corr),
                     "doi": _text(art.find(".//ArticleId[@IdType='doi']"))},
        }


class PubMedConnector(Connector):
    name = "pubmed"

    def __init__(self, *a, api_key=None, email=None, **kw):
        super().__init__(*a, **kw)
        self.extra = {k: v for k, v in (("api_key", api_key), ("email", email), ("tool", "soma1")) if v}

    def window_ids(self, query, start, end, retmax=9000):
        """(total_count, ids) for records published in [start, end] (ISO dates)."""
        params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax, "datetype": "pdat",
                  "mindate": start.replace("-", "/"), "maxdate": end.replace("-", "/"), **self.extra}
        r = self._get(BASE + "esearch.fcgi", params=params).json()["esearchresult"]
        return int(r["count"]), r["idlist"]

    def fetch_ids(self, ids):
        for i in range(0, len(ids), 100):
            xml = self._get(BASE + "efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids[i:i + 100]),
                                                          "retmode": "xml", **self.extra}).text
            yield from parse_pubmed_xml(xml)

    def fetch(self, query, since=None, limit=50):
        params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": limit,
                  "sort": "pub_date", **self.extra}
        if since:
            params.update(datetype="edat", mindate=since.replace("-", "/"), maxdate="3000")
        ids = self._get(BASE + "esearch.fcgi", params=params).json()["esearchresult"]["idlist"]
        for i in range(0, len(ids), 100):
            xml = self._get(BASE + "efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids[i:i + 100]),
                                                          "retmode": "xml", **self.extra}).text
            yield from parse_pubmed_xml(xml)
