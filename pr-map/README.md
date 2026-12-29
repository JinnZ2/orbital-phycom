# orbital-phycom: what holds up the open pull requests

Read 2026-12-29 23:04 UTC. **Out of date as soon as anything merges.**

To rerun it, in the folder that holds `pr_map.py` and `holds.jsonl` ([one copy, in JinnZ2/JinnZ2](https://github.com/JinnZ2/JinnZ2/tree/main/pr-map)):

```sh
python3 pr_map.py fetch
python3 pr_map.py build
```

Then reread any line marked `RECHECK` or `VOID`, change it in `holds.jsonl`, not on this page, and build again. Each repo's page comes out as `repos/<repo>.md`; it goes in that repo as `pr-map/README.md`.

All repos on one page: [ALL.md](https://github.com/JinnZ2/JinnZ2/blob/main/pr-map/ALL.md).

```text
5 OPEN

WAITING ON, HERE OR UP THE CHAIN
REVIEW    ████████████   5
```

## The narrow points

```text
  4 ◄─ 20 21
    │  REVIEW: one look covers 20 and 21
    │  from: Kimi and DeepSeek
    │  order: WO-ORBITS2
    └─ 24 25

```

**How to read it.** In the bars a pull request counts once under each kind it waits on, so the bars add to more than the total. In the branches, the number on the left is how many pull requests wait at that point, itself included. Everything on the branches below it is stuck behind it.

`OBSERVED` = read off the pull request, its branch, its checks or the bus. `DERIVED` = worked out from those. `VOID` = nobody has said. `RECHECK` = something moved since the line was read.

`MERGE` = nothing was found missing: it goes in on the evidence, by any agent that holds the [merge gates](https://github.com/JinnZ2/JinnZ2/blob/main/AGENT_ROUTINE.md). `DECISION` = a yes or no from the one named.

`GAP` on a row = a question the pull request's own text leaves open, with the family asked and the order. These are counted apart from the bars, because no order says a gap stops the merge.

Knowledge holds point at the [gap map](https://github.com/JinnZ2/JinnZ2/blob/main/dispatch/GAP_MAP_2026-12-10.md) by id; `VOID` there means the gap has no entry yet.

## Every open pull request

| PR | What it is | Held by | Lacks | From | GitHub shows | Basis |
|---|---|---|---|---|---|---|
| [6](https://github.com/JinnZ2/orbital-phycom/pull/6) | clone and push note | · | REVIEW: the same look as accountability 101 (WO-MISSING1228 M7) | Kimi and Grok | checks green | OBSERVED, OWED.md |
| [20](https://github.com/JinnZ2/orbital-phycom/pull/20) | orbit forces test | · | REVIEW: one look covers 20 and 21 (WO-ORBITS2) | Kimi and DeepSeek | checks green | OBSERVED, OWED.md |
| [21](https://github.com/JinnZ2/orbital-phycom/pull/21) | orbit layout | · | REVIEW: one look covers 20 and 21 (WO-ORBITS2) | Kimi and DeepSeek | checks green | OBSERVED, OWED.md |
| [24](https://github.com/JinnZ2/orbital-phycom/pull/24) | orbits with the Moon and Sun | 21 | PR: its base is that branch |  | checks none | OBSERVED, base branch |
| then |  | · | REVIEW: a look by a different family (no order on the board) | nobody yet |  | DERIVED, no line in OWED.md |
| [25](https://github.com/JinnZ2/orbital-phycom/pull/25) | orbits with a public ephemeris | 21 | PR: its base is that branch |  | checks none | OBSERVED, base branch |
| then |  | · | REVIEW: a look by a different family (no order on the board) | nobody yet |  | DERIVED, no line in OWED.md |
