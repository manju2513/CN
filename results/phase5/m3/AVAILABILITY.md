# Phase 5 M3: real-data availability check (20 Dec 2026)

Dataset paper: M. V. Narayana, R. Singh, Deepa M.R., R. K. Ganti (IIT Madras),
"Enabling AI-Native Mobility in 6G: A Real-World Dataset for Handover, Beam Management,
and Timing Advance", arXiv:2605.12453, v1 12 May 2026 (only version listed).
https://arxiv.org/abs/2605.12453

| Question | Finding |
|---|---|
| Public download? | **No.** The paper gives no dataset or code URL. Its data-resources section says the data will be released upon acceptance of the article. |
| Dataset licence | Not stated (the arXiv paper itself is CC BY 4.0). |
| Access route | None given (no form, repository or request process). |
| Later release found? | None found by web search on 20 Dec 2026. |

Per the Phase 5 spec, M3 stops here: no scraping, no substitute data without the user's
approval.

Notes for when it becomes available (from the paper's text):
- Commercial 5G SA n78 network, Chennai, Nov 2025 – Mar 2026; Samsung A53 + QXDM logs.
- Walk 4.5, bus 20, bike 30, car 45, train 65 km/h (average speeds).
- Per sample: timestamp, pseudonymised serving/neighbour PCI, GPS, SSB index/beams, RSRP,
  RSRQ, L3-filtered RSRP/RSRQ, timing advance, RACH reason.
- About 117k samples, 1,546 A3 handovers, 3,196 RACH triggers.
- No RLF / failure-type labels (too-late, too-early, wrong-cell, ping-pong) are described;
  only A3 handovers. Failure-type labels would have to be derived, which needs a labelling
  decision from the user.
