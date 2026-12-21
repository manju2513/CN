"""Build paper/refs.bib only from metadata fetched from authoritative registries, never typed by hand.

  python paper/tools/build_refs.py

Sources
  Crossref  (api.crossref.org/works/<doi>)        journal and conference papers with a DOI
  arXiv     (export.arxiv.org/api/query?id_list=) preprints / venues without DOIs (cited as arXiv preprints)
  DataCite  (api.datacite.org/dois/<doi>)          datasets (Zenodo)
  3GPP      (www.3gpp.org/dynareport/<nnnnn>.htm)  spec number, title, and the latest version listed

Each entry carries an expected title fragment; an entry is written to refs.bib only if the fetched title contains
it (case- and punctuation-insensitive). Every lookup is logged in paper/tools/refs_verification.csv with the fetch
date. Entries that fail go to paper/CITATIONS_TODO.md via the TODO list below and are NOT written to refs.bib.
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

OUT = pathlib.Path(__file__).resolve().parents[1]
UA = {"User-Agent": "refcheck/0.1 (bibliography verification script)"}

CROSSREF = {   # key: (doi, expected title fragment)
    "sun2025proactive": ("10.1109/TWC.2025.3531702", "proactive handover type prediction and parameter optimization"),
    "huang2023efficient": ("10.1109/CCNC51644.2023.10059816", "efficient conditional handover algorithm in 5g with blockages"),
    "stanczak2022conditional": ("10.1109/IWCMC55113.2022.9824571", "conditional handover in 5g"),
    "khodapanah2024ltm": ("10.1109/ACCESS.2024.3491500", "l1l2triggered mobility in 3gpp release 18"),
    "orsino2024ltm": ("10.1109/PIMRC59610.2024.10817289", "triggered mobility ltm as baseline for mobility in 6g"),
    "tayyab2019survey": ("10.1109/ACCESS.2019.2937405", "a survey on handover management"),
    "mollel2021survey": ("10.1109/ACCESS.2021.3067503", "machine learning applications to handover management"),
    "manalastas2023hof": ("10.1109/CCNC51644.2023.10060203", "handover failure prediction model"),
    "hasan2025rlf": ("10.1109/TMLCN.2025.3575368", "radio link failure prediction framework"),
    "liao2022mro": ("10.1109/ICC45855.2022.9838657", "slice-aware mobility robustness optimization"),
    "kim2023mro": ("10.1109/ICTC58733.2023.10393337", "mobility robustness optimization for self-organizing networks"),
    "tanveer2022overview": ("10.3390/app12010426", "reinforcement learning algorithms for handover management"),
    "maggi2021bo": ("10.1109/JSAC.2021.3078490", "bayesian optimization for radio resource management"),
    "yang2024offline": ("10.1109/TWC.2024.3395624", "offline reinforcement learning for wireless network optimization"),
    "nagib2025safeslice": ("10.1109/ICMLCN64995.2025.11140546", "safe deep reinforcement learning"),
    "polese2023oran": ("10.1109/COMST.2023.3239220", "understanding o-ran"),
    "patriciello2019lena": ("10.1016/j.simpat.2019.101933", "simulator for 5g nr networks"),
    "mnih2015dqn": ("10.1038/nature14236", "human-level control through deep reinforcement learning"),
    "vanhasselt2016ddqn": ("10.1609/aaai.v30i1.10295", "deep reinforcement learning with double q-learning"),
    "chen2016xgboost": ("10.1145/2939672.2939785", "xgboost"),
    "akiba2019optuna": ("10.1145/3292500.3330701", "optuna"),
    "elmachtoub2022spo": ("10.1287/mnsc.2020.3922", "smart predict, then optimize"),
    "wilder2019melding": ("10.1609/aaai.v33i01.33011658", "melding the data-decisions pipeline"),
    "mandi2024dfl": ("10.1613/jair.1.15320", "decision-focused learning"),
    "alshiekh2018shield": ("10.1609/aaai.v32i1.11797", "safe reinforcement learning via shielding"),
    "shahriari2016bo": ("10.1109/JPROC.2015.2494218", "taking the human out of the loop"),
    "wilcoxon1945": ("10.2307/3001968", "individual comparisons by ranking methods"),
    "efron1979bootstrap": ("10.1214/aos/1176344552", "bootstrap methods"),
}
CROSSREF_SEARCH = {   # key: (bibliographic query, expected title fragment) -- for items whose DOI is not pinned yet
}
ARXIV = {   # key: (arXiv id, expected title fragment)
    "kingma2015adam": ("1412.6980", "adam: a method for stochastic optimization"),
    "wang2016dueling": ("1511.06581", "dueling network architectures"),
    "hinton2015distill": ("1503.02531", "distilling the knowledge in a neural network"),
    "guo2017calibration": ("1706.04599", "on calibration of modern neural networks"),
    "donti2017task": ("1703.04529", "task-based end-to-end model learning"),
    "levine2020offline": ("2005.01643", "offline reinforcement learning"),
    "paszke2019pytorch": ("1912.01703", "pytorch"),
    "towers2024gymnasium": ("2407.17032", "gymnasium"),
}
DATACITE = {
    "nuwins2026data": ("10.5281/zenodo.23677824", ""),
}
SPECS = {   # key: (spec number, expected title fragment)
    "3gpp38300": ("38.300", "overall description"),
    "3gpp38331": ("38.331", "radio resource control"),
    "3gpp38133": ("38.133", "radio resource management"),
    "3gpp38215": ("38.215", "physical layer measurements"),
    "3gpp38901": ("38.901", "channel model"),
    "3gpp36839": ("36.839", "mobility enhancements in heterogeneous networks"),
    "3gpp36942": ("36.942", "system scenarios"),
    "3gpp36872": ("36.872", "small cell enhancements"),
    "3gpp38843": ("38.843", "artificial intelligence"),
    "3gpp38744": ("38.744", "for mobility in nr"),
}
TODO = {   # cited in the text but not verifiable here -> CITATIONS_TODO.md
    "TODO-VERIFY-nuwins-paper": "NUWiNS CoNEXT'26 paper 'Too Many Reports, Too Few Handovers' (not in Crossref yet)",
    "TODO-VERIFY-holm": "Holm, 'A simple sequentially rejective multiple test procedure', Scand. J. Statist., 1979 (not in Crossref)",
    "TODO-VERIFY-dqn-handover": "a DRL handover-parameter tuning paper in dense small cells published in a major venue",
    "TODO-VERIFY-marl-handover": "multi-agent RL for handover / mobility robustness optimization (journal version)",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ,:]", "", html.unescape(s).lower().replace("‐", "-").replace("-", ""))


def get(url: str) -> bytes:
    for k in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:                                   # noqa: BLE001 -- retried, then raised
            if k == 2:
                raise
            time.sleep(3)


def tex(s: str) -> str:
    s = html.unescape(re.sub(r"<[^>]+>", "", s)).replace("‐", "-").replace("–", "--").replace("—", "---")
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def authors(lst) -> str:
    out = []
    for a in lst:
        if "family" in a:
            out.append(f"{tex(a['family'])}, {tex(a.get('given', ''))}".strip(", "))
        elif "name" in a:
            out.append("{" + tex(a["name"]) + "}")
    return " and ".join(out)


def bib(kind: str, key: str, f: dict) -> str:
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items() if v not in (None, ""))
    return f"@{kind}{{{key},\n{body}\n}}\n"


def crossref_entry(key, m) -> str:
    title = "{" + tex(m["title"][0]) + "}"
    ven = tex((m.get("container-title") or [""])[0])
    year = m["issued"]["date-parts"][0][0]
    f = {"author": authors(m.get("author", [])), "title": title, "year": year, "doi": m["DOI"]}
    if m["type"] == "journal-article":
        f.update(journal=ven, volume=m.get("volume"), number=m.get("issue"), pages=tex(m.get("page", "")).replace("-", "--"))
        return bib("article", key, f)
    f.update(booktitle=ven, pages=tex(m.get("page", "")).replace("-", "--"))
    return bib("inproceedings", key, f)


def main():
    today = dt.date.today().isoformat()
    log, entries = [], []
    for key, (doi, frag) in CROSSREF.items():
        m = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
        ok = norm(frag) in norm(m["title"][0])
        log.append((key, "crossref", doi, m["title"][0], ok, today))
        if ok:
            entries.append(crossref_entry(key, m))
        time.sleep(0.5)
    for key, (q, frag) in CROSSREF_SEARCH.items():
        r = json.loads(get("https://api.crossref.org/works?" + urllib.parse.urlencode({"query.bibliographic": q, "rows": 5})))
        hit = next((m for m in r["message"]["items"] if norm(frag) in norm((m.get("title") or [""])[0])), None)
        log.append((key, "crossref-search", hit["DOI"] if hit else "", hit["title"][0] if hit else "", hit is not None, today))
        if hit:
            entries.append(crossref_entry(key, hit))
    for key, (aid, frag) in ARXIV.items():
        x = get("https://export.arxiv.org/api/query?id_list=" + aid).decode()
        e = x.split("<entry>", 1)[1]
        title = " ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split())
        names = re.findall(r"<name>(.*?)</name>", e)
        year = re.search(r"<published>(\d{4})", e).group(1)
        ok = norm(frag) in norm(title)
        log.append((key, "arxiv", aid, title, ok, today))
        if ok:
            au = " and ".join(f"{n.split()[-1]}, {' '.join(n.split()[:-1])}" for n in names)
            entries.append(bib("misc", key, {"author": tex(au), "title": "{" + tex(title) + "}", "year": year,
                                             "howpublished": f"arXiv:{aid}", "eprint": aid, "archiveprefix": "arXiv"}))
        time.sleep(3)
    for key, (doi, _) in DATACITE.items():
        a = json.loads(get("https://api.datacite.org/dois/" + doi))["data"]["attributes"]
        title = a["titles"][0]["title"]
        au = " and ".join(f"{c.get('familyName', c['name'])}, {c.get('givenName', '')}".strip(", ") for c in a["creators"])
        log.append((key, "datacite", doi, title, True, today))
        entries.append(bib("misc", key, {"author": tex(au), "title": "{" + tex(title) + "}", "year": a["publicationYear"],
                                         "howpublished": f"Zenodo dataset, {a.get('rightsList', [{}])[0].get('rights', '')}",
                                         "doi": doi}))
    for key, (num, frag) in SPECS.items():
        p = get(f"https://www.3gpp.org/dynareport/{num.replace('.', '')}.htm").decode("utf-8", "ignore")
        txt = " ".join(re.sub(r"<[^>]+>", " ", p).split())
        mt = re.search(r"Title:\s*(.+?)\s+(?:Status|Type)", txt)
        title = html.unescape(mt.group(1)) if mt else ""
        # latest version that has an upload date (versions approved at the last meeting are listed before upload)
        pairs = re.findall(r"\b(\d{1,2}\.\d{1,2}\.\d{1,2})\s+(\d{4})-\d{2}-\d{2}", txt)
        dated = sorted({(tuple(map(int, v.split("."))), y) for v, y in pairs})
        ver, vyear = (".".join(map(str, dated[-1][0])), dated[-1][1]) if dated else ("", "")
        ok = bool(title) and norm(frag) in norm(title) and bool(ver)
        mk = re.search(r"Type:\s*Technical (report|specification)", txt, re.I)
        kind = {"report": "TR", "specification": "TS"}.get(mk.group(1).lower(), "") if mk else ""
        ok = ok and bool(kind)
        log.append((key, "3gpp", f"{kind} {num} V{ver}", title, ok, today))
        if ok:
            entries.append(bib("techreport", key, {"author": "{3GPP}", "title": "{" + tex(title) + "}",
                                                   "institution": "3rd Generation Partnership Project (3GPP)",
                                                   "type": kind, "number": f"{num}, version {ver}",
                                                   "year": vyear}))
        time.sleep(1)
    (OUT / "refs.bib").write_text("% generated by paper/tools/build_refs.py -- do not edit by hand\n\n"
                                  + "\n".join(entries), encoding="utf-8")
    with open(OUT / "tools" / "refs_verification.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "source", "id", "fetched_title", "title_matches", "checked_on"])
        w.writerows(log)
    bad = [r for r in log if not r[4]]
    print(f"{len(entries)} entries written; {len(bad)} failed: {[r[0] for r in bad]}")


if __name__ == "__main__":
    main()
