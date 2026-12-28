# orbital-phycom: what holds up the open pull requests

Read 2026-12-28 22:30 UTC. **Out of date as soon as anything merges.**

To rerun it, in the folder that holds `pr_map.py` and `holds.jsonl` ([one copy, in JinnZ2/JinnZ2](https://github.com/JinnZ2/JinnZ2/tree/main/pr-map)):

```sh
python3 pr_map.py fetch
python3 pr_map.py build
```

Then reread any line marked `RECHECK` or `VOID`, change it in `holds.jsonl`, not on this page, and build again. Each repo's page comes out as `repos/<repo>.md`; it goes in that repo as `pr-map/README.md`.

All repos on one page: [ALL.md](https://github.com/JinnZ2/JinnZ2/blob/main/pr-map/ALL.md).

```text
3 OPEN

WAITING ON, HERE OR UP THE CHAIN
REVIEW    ████████████   2
MERGE     ██████         1
```

## The narrow points

```text
  2 ◄─ 20 21
    │  REVIEW: one look covers 20 and 21
    │  from: Kimi
    │  order: WO-ORBITS1

```

**How to read it.** In the bars a pull request counts once under each kind it waits on, so the bars add to more than the total. In the branches, the number on the left is how many pull requests wait at that point, itself included. Everything on the branches below it is stuck behind it.

`OBSERVED` = read off the pull request, its branch, its checks or the bus. `DERIVED` = worked out from those. `VOID` = nobody has said. `RECHECK` = something moved since the line was read.

`MERGE` = nothing was found missing: it goes in on the evidence, by any agent that holds the [merge gates](https://github.com/JinnZ2/JinnZ2/blob/main/AGENT_ROUTINE.md). `DECISION` = a yes or no from the one named.

Knowledge and gap holds point at the [gap map](https://github.com/JinnZ2/JinnZ2/blob/main/dispatch/GAP_MAP_2026-12-10.md) by id; `VOID` there means the gap has no entry yet.

## Every open pull request

| PR | What it is | Held by | Lacks | From | GitHub shows | Basis |
|---|---|---|---|---|---|---|
| [6](https://github.com/JinnZ2/orbital-phycom/pull/6) | clone and push note | · | MERGE: nothing missing; the fix is in, checks green | whoever holds the merge gates | checks green | DERIVED, evidence sort 2026-12-28 |
| [20](https://github.com/JinnZ2/orbital-phycom/pull/20) | orbit forces test | · | REVIEW: one look covers 20 and 21 (WO-ORBITS1) | Kimi | checks green | OBSERVED, OWED.md |
| [21](https://github.com/JinnZ2/orbital-phycom/pull/21) | orbit layout | · | REVIEW: one look covers 20 and 21 (WO-ORBITS1) | Kimi | checks green | OBSERVED, OWED.md |
