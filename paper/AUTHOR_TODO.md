# Author to-do before submission

Everything here needs the authors; the draft cannot complete it. Ordered roughly by urgency.

- [ ] **Contact the original authors** of Sun et al., IEEE TWC 2025 (doi 10.1109/TWC.2025.3531702).
  - Share the reproduction results:
    - 64.1 % accuracy and macro-F1 0.381 with the released code and partial data (random split);
    - 56.8 % / 0.275 with a contiguous split;
    - the reported 94.83 % was not reproduced.
  - Ask whether the full dataset or a different configuration explains the gap.
  - Do this **before submission**, and update the appendix with their answer.
  - The contact address is in the authors' README. Use your own judgment and channel.
- [ ] **Verify the TODO citations** in `paper/CITATIONS_TODO.md`, and confirm the 3GPP versions and clause numbers.
- [ ] **Check the journal's current page limit and template version.**
  - IEEE TVT is the default; TWC and TNSM are the alternatives.
  - The draft uses a 14-page placeholder and the IEEEtran journal class.
- [ ] **Write the AI-assistance disclosure.** There is a placeholder in the acknowledgment. IEEE asks authors to
  disclose AI-generated content and where it was used.
- [ ] **Add author names, affiliations, ORCIDs and funding.** There are placeholders in `main.tex`.
- [ ] **Check the related-work text and Table `tab:related`** against the full papers. They were written from
  each paper's title and abstract (fetched from OpenAlex / Semantic Scholar), not from the full text.
- [x] Decide on the revised claim and story (`paper/CLAIMS.md` §1). This is needed before milestone 3.
- [ ] Choose a data and code archive DOI (the Zenodo layout is in README "Reproducing the paper"). Fill it into
  the availability statement.
- [ ] **Suggested reviewers** in `COVER_LETTER.md` (left blank; optional for TVT).
- [ ] **Fill the cover-letter placeholders**: date, declarations, conflicts of interest, corresponding author.
- [ ] **Decide on the page budget.** The draft is 15 pages: the body and references end on page 14, and the
  four Appendix B tables (hypotheses, sensitivity, real data, complexity) fill page 15. Each repeats a figure
  or numbers in the main text. Options: keep them; move them to a supplementary file; or drop the failure-case
  figure (Fig. 9) instead. Tables IX and XII are shrunk to one column and are small.
- [ ] **Title.** The working title ends with "a Corrected Benchmark"; consider whether "corrected" reads as a
  judgment of prior work and pick a neutral alternative if so.
- [ ] **Read the whole paper once for tone,** especially Appendix A and the introduction paragraph on the base
  paper, before contacting the original authors.
- [ ] **Review `REVIEWER_RISKS.md`** and decide whether to run any of the optional extra analyses before
  submission (alternative cost weights need re-analysis only; extra seeds need about 2 days of compute).
