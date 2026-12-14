"""Link MovieLens movies to Wikidata (Linked Open Data) through the Wikidata
property P4947 (MovieLens movie ID) and download a small set of semantic
properties for each film. Output: data_lod/ml1m_wikidata.csv with columns
item, qid, prop, value_qid, value_label.

Properties: P57 director, P161 cast member, P136 genre, P58 screenwriter,
P86 composer, P272 production company, P495 country of origin, P921 main
subject, P144 based on.
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

ENDPOINT = "https://query.wikidata.org/sparql"
UA = "rsbench-research-script/0.1 (academic recommender-systems study)"
PROPS = {"P57": "director", "P161": "cast", "P136": "genre", "P58": "screenwriter",
         "P86": "composer", "P272": "company", "P495": "country", "P921": "subject",
         "P144": "based_on"}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_lod")


def sparql(q):
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": q, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    for attempt in range(12):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())["results"]["bindings"]
        except Exception as ex:
            print("retry", attempt, ex, flush=True)
            time.sleep(75 * (1 + attempt // 3))
    raise RuntimeError("SPARQL failed")


def main(batch=100, pause=70):
    """One query per batch of MovieLens ids (all properties at once); the
    public endpoint is rate-limited, so batches are spaced by `pause` s."""
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    data = os.environ.get("RSBENCH_DATA", os.path.join(os.path.dirname(OUT), "data", "processed"))
    ids = sorted(pd.read_csv(os.path.join(data, "ml1m_items.csv")).item.astype(str).unique(), key=int)
    path = os.path.join(OUT, "ml_wikidata.csv")
    have = set()
    if os.path.exists(path):
        have = set(pd.read_csv(path, dtype=str).batch_ids.dropna().unique()) if "batch_ids" in open(path).readline() else set()
    done_batches = set()
    rows_file = open(path, "a", newline="", encoding="utf-8")
    w = csv.writer(rows_file)
    if os.path.getsize(path) == 0:
        w.writerow(["ml_id", "qid", "prop", "value_qid", "value_label", "batch_ids"])
    pvals = " ".join(f"wdt:{p}" for p in PROPS)
    for s in range(0, len(ids), batch):
        chunk = ids[s:s + batch]
        bkey = f"{chunk[0]}-{chunk[-1]}"
        if bkey in have:
            continue
        vals = " ".join(f'"{x}"' for x in chunk)
        q = f"""SELECT ?ml ?film ?p ?v ?vLabel WHERE {{
  VALUES ?ml {{ {vals} }}
  VALUES ?p {{ {pvals} }}
  ?film wdt:P4947 ?ml .
  OPTIONAL {{ ?film ?p ?v . ?v rdfs:label ?vLabel . FILTER(LANG(?vLabel) = "en") }} }}"""
        res = sparql(q)
        n = 0
        for b in res:
            if "v" not in b:
                continue
            pid = b["p"]["value"].rsplit("/", 1)[1]
            w.writerow([b["ml"]["value"], b["film"]["value"].rsplit("/", 1)[1], PROPS.get(pid, pid),
                        b["v"]["value"].rsplit("/", 1)[1], b["vLabel"]["value"], bkey])
            n += 1
        # marker row so a restart skips this batch even if it had no triples
        w.writerow(["", "", "_batch_done", "", "", bkey])
        rows_file.flush()
        print("batch", bkey, "triples", n, flush=True)
        time.sleep(pause)
    rows_file.close()


if __name__ == "__main__":
    main()
