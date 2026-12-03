import requests

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def search_clinvar(query: str):
    """Retrieve structured variant records from NCBI ClinVar."""

    try:
        search = requests.get(
            BASE_URL + "esearch.fcgi",
            params={"db": "clinvar", "term": query, "retmode": "json", "retmax": 5},
            timeout=20
        )
        search.raise_for_status()
        ids = search.json()["esearchresult"]["idlist"]

        if not ids:
            return {"query": query, "source": "NCBI ClinVar", "results": [], "message": "No records found."}

        response = requests.get(
            BASE_URL + "esummary.fcgi",
            params={"db": "clinvar", "id": ",".join(ids), "retmode": "json"},
            timeout=20
        )
        response.raise_for_status()
        data = response.json()["result"]
        results = []

        for uid in ids:
            record = data.get(uid, {})
            germline = record.get("germline_classification", {})
            results.append({
                "uid": uid,
                "accession": record.get("accession"),
                "title": record.get("title"),
                "gene": [gene.get("symbol") for gene in record.get("genes", [])],
                "protein_change": record.get("protein_change"),
                "molecular_consequences": record.get("molecular_consequence_list", []),
                "germline_classification": {
                    "description": germline.get("description"),
                    "review_status": germline.get("review_status"),
                    "last_evaluated": germline.get("last_evaluated")
                },
                "clinical_impact": record.get("clinical_impact_classification", {}).get("description"),
                "oncogenicity": record.get("oncogenicity_classification", {}).get("description"),
                "supporting_submissions": record.get("supporting_submissions", {})
            })

        return {"query": query, "source": "NCBI ClinVar", "results": results}

    except (requests.RequestException, ValueError, KeyError) as error:
        return {"query": query, "source": "NCBI ClinVar", "error": str(error)}


if __name__ == "__main__":
    import json
    print(json.dumps(search_clinvar("rs6025"), indent=2))
