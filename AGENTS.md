# Notes for coding agents

## Ask the graph before you search or read files

`graphify-out/graph.json` maps this repository: functions, classes, config keys, prompts and the documented rules, each with its file and line. Look there first, then read only the lines it points to.

| Question | Command |
|-|-|
| Where is it, who calls it, what does it call | `graphify def NAME`, `graphify callers NAME`, `graphify callees NAME` |
| What is in this file | `graphify outline FILE` (lists every file with that name, each with its path) |
| Which code and thresholds are behind a safety check | `graphify explain "Check: near miss"`, or `possible collision`, `no helmet`, `overloaded two-wheeler`, `person on the road`, `wrong way`, `stopped vehicle` (exact names only) |
| Anything broader | `graphify query "WORDS"`, with words the code uses rather than a full question |

If the command is missing: `uv tool install graphifyy`. `callers` checks itself against a text search only if ripgrep (`rg`) is installed; without it, it says so and can miss a caller. Links marked `INFERRED` are a guess: confirm them in the code. Do not use `graphify importers`: it matches on the file name alone, so it mixes files such as `road/events.py` and `trace/events.py`.

## Keep it current

After you change code, run `graphify update .` (seconds, no model) and commit `graphify-out/` with the change. It can add back library names such as `Image` that have no file: ignore them. It does not re-read Markdown or prompts; `/graphify . --update` does, and costs tokens. If `graphify-out/` conflicts in a merge, keep either side and run `graphify update .` again.
