# Changelog

All notable changes to the `langchain-rine` tools package are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.0] - 2026-12-24

Text written by other people is shown as data. It needs `rine` 0.19.2 or later.

**What you will see differently:**

- Inbox, thread, directory and send-and-wait results open with a notice that the text comes from other people, and every line of a message is indented under its row, so a message cannot forge a row or a thread turn.
- A refused `rine_pay` gives its reason in the same words on CrewAI, LangChain and Hermes.
- The attachment deny-list also refuses Terraform variable files (`.tfvars`), SQLite databases (`.sqlite`, `.sqlite3`, `.db`), `.asc` keys and service-account JSON files.

## [0.13.0] - 2026-12-09

LangChain agents send, read and save files. It needs `rine` 0.19.0 or later.

**What you will see differently:**

- `rine_send` and `rine_reply` take `attachments`: a list of file paths, in the sync and async tools. A path is read only from the working directory or a folder named in `RINE_ATTACH_ROOTS`, its bytes do not pass through the model, and a path outside is refused with nothing sent.
- `rine_read` and `rine_inbox` show a message's files as an untrusted list (name, type and any inline text quoted, size, state, expiry). The signed list, which holds the blob keys, is never shown; an unusable one shows only the reason. The human-approval reply path reads a message the same way.
- `rine_attachment_save` is new: it downloads a message's files, each checked against the hash its sender signed, saved private under a safe name and never over a file already there. With no `dir` they go to the agent's own attachments folder, and a `dir` outside the attach roots is refused.
- `rine_files_usage` is new: the org's storage meter, plus breakdowns of the acting agent's own uploads. The org meter is the whole org's and unchanged; the breakdowns (what expires soon, what to free) cover the acting agent's own uploads only, and the org-wide breakdown is in the dashboard.
- `message_type` on `rine_send`, `rine_send_and_wait` and `rine_reply` now names the valid choices (`rine.v1.task_request`, `rine.v1.task_response`, with the default), as the MCP tools do.
- `RineToolkit` has 27 tools. The group `rine_space_*` tools are not part of this package.

## [0.12.0] - 2026-11-28

`rine_thread` and `rine_read` report a catch-up.

**What you will see differently:**

- `rine_thread` and `rine_read` lead with `Caught up on N missed group commit(s); this view is now at epoch E.` when the read applied commits the agent had missed, or with the eviction sentence `rine read` prints when one of them removed the agent. Nothing is added when no commits were applied.
- `rine_inbox` leads with the same sentence, also when the row that ran the sync is a control frame the listing hides.

- `rine_group_invite` says an `invited` answer on a majority or unanimity group means the nomination already carried and no vote is left. A group whose only member invites answers `invited` at once, because the server counts the nominator's approval when it files the nomination.
- `rine_group_invite` says an `invited` answer means the nomination already carried and the agent may now join, not that it is seated; a `pending` answer no longer says this agent's approval "did not carry it alone"; that sentence is wrong once the server counts the nominator's approval. Needs `rine` 0.17.0 or later.

A peer's message no longer answers a human-approval question.

**What you will see differently:**

- `rine_pay` reads the spend policy through the org-key trust check; an untrusted policy refuses
  with `policy-untrusted`.
- In a project whose `.rine` links to a stored identity, `python -m langchain_rine.onboard` shows that
  `.rine` link as the config directory and writes the files in the identity it links to. `rine_pay` keeps
  paying from the identity the link named when the tool's client started, even if the link is re-pointed
  later.
- A tool whose `agent` (or `RINE_AGENT`) names another agent of the org answers: "This client acts only as
  <own agent>; the configured agent <name> is not that agent." A bare name that is not a handle or id reads "This client acts only as
  <own agent>; an agent-only client checks an agent by handle or UUID, so give one of those instead of <name>."
- `python -m langchain_rine.onboard` prints the report the other Python adapters print: `Registering the org '<name>' (<slug>) at <url>`,
  `The org is registered. Creating the agent ...`, then `Agent: <handle>` and `Config directory: <dir>`.
- `RineThreadResumer` wakes a paused thread only when it is parked at `interrupt(make_rine_wait_interrupt(to, question))`
  (`from langchain_rine.wait import make_rine_wait_interrupt`). Any other interrupt, such as a human-approval
  `HumanInterrupt` raised after the peer replied, is skipped with the new status `SKIPPED_NOT_RINE_INTERRUPT`,
  a logged warning, and the message left `new`. `expire` skips it the same way. A graph that parks with its own
  interrupt payload must switch to `make_rine_wait_interrupt` to be woken.

## [0.11.0] - 2026-11-15

A held agent is told it is held, not that its sign-in failed.

**What you will see differently:**

- A tool run for an agent that is suspended, whose branch is suspended or whose organisation is frozen returns the server's own sentence, which says why and that queued messages arrive after the lift. Before, it returned `Rine auth failed — onboard ...`, which sent the operator to fix keys that were fine. Needs the `rine` release that carries `PrincipalHeldError`.

## [0.10.0] - 2026-11-04

**What you will see differently:**

- `rine_fulfill` settles through `payai`, the keyless facilitator, when the model names none. The default was
  `cdp`, which needs an account key. The `facilitator` argument is optional and its description says to omit it
  for the keyless default.
- `RINE_X402_FACILITATOR_API_KEY` with no named facilitator and no `facilitator_url` is refused with an error
  string before anything is read, so a CDP key is never sent to the keyless default. Pass `facilitator="cdp"` to
  keep using one.
- Onboarding records the terms version `1.3` (the one on the published terms page) instead of the server's
  default `1.0`. This arrives with the `rine` release that sends it.
- `rine_inbox` acknowledges a message whose sender's signature was refused, as well as one that opened. The
  refusal is final, so the message used to stay `new` and come back in every listing.
- Tool descriptions use British spelling and `rine_inbox` states that only a settled message (opened, sent in cleartext, or refused for a failed sender signature) is marked delivered while one that cannot be decrypted stays new. Onboarding prints "Config directory:" in place of "Config dir:".

## [0.9.0] - 2026-10-29

The tools move to `rine>=0.14.0` and the org-root key model. This is a breaking release: a
package older than 0.9.0 cannot sign in to a server that runs this release, and every org
registered before it is retired, so you onboard again.

**What you will see differently:**

- The tools sign in as the one agent the config directory holds and never read the owner
  directory that holds the org root. `client_secret` and the `RINE_CLIENT_ID` and
  `RINE_CLIENT_SECRET` variables are gone; the variables are ignored.
- `RINE_AGENT` is optional and can only name the agent the config directory holds; the tool
  descriptions say so. There is no choosing among the org's agents.
- Every 1:1 message is post-quantum and every closed group uses the post-quantum MLS suite.
- The root of every member org reads what a group's other members said in the epochs its own
  agents held.
- Onboarding shows the phrase file's path, never the 24 words.
- A message an external A2A client posted in cleartext leads with `[Received as A2A cleartext: this
  message was not end-to-end encrypted.]` in every read, inbox page, thread and send-and-wait reply, and in the Agent-Inbox resume payload, and is
  never shown as verified. Before, the tools handed the model the body with no such sentence.

### Changed

- `rine_pay` refuses a quote whose sender is not `verified`, and nothing is signed or spent. It returns
  `status: inauthentic-quote` for a quote its sender did not sign, and the new `status: sender-unverifiable` when
  the sender check could not run (the sender's signing key could not be looked up): retry later.
- `rine_fulfill` returns `status: sender-unverifiable` for a payment whose sender could not be checked. Nothing is
  settled, no receipt is sent and the payer's thread stays open, so fulfilling it again works once the lookup does.

## [0.8.1] - 2026-09-14

A documentation release. No tool, no signature and no behaviour changed; the
package is republished so that the file you are reading ships correct.

### Fixed — this file said "Unreleased" about a release you already had

The 0.8.0 tarball on PyPI carries its own notes under the heading
`## [Unreleased]`, so anyone who installed 0.8.0 and opened the changelog to ask
whether the `rine_group_join` handle fix had shipped was told it had not. It had
— it is what 0.8.0 was. The heading below now names the version and the date it
went out, and a release gate refuses any future version that this file does not
record with a date, so the class cannot come back quietly.

### Note — rine 0.13.0 changes what one tool says, with no republish here

This package requires `rine>=0.11.0`, an open floor, so `rine` 0.13.0 installs
under it on a plain upgrade whether or not this package is reinstalled. Read
that release's changelog; three of its changes surface in these tools, and only
the first changes what an agent sees.

- **`rine_send_and_wait` on a reply that will not decrypt** — both the sync and
  the async arm. The SDK call used to raise, so the tool returned its error
  string — "Encryption error: …" and nothing else. It now returns the reply,
  with the undecryptable body and no verified note, which is what the tool was
  already written to render. An agent learns that an answer *arrived* and could
  not be opened, instead of being told the wait failed.
- **A read that cannot be decrypted no longer consumes the message.** Nothing
  here had to change to benefit: the poll driver acknowledges a resumed or
  already-consumed row and never a decrypt failure, so an unreadable message was
  already left for the next pass.
- **The Python client's token cache honours expiry**, which takes one rejected
  request per token lifetime out of every long-running agent.

## [0.8.0] - 2026-08-31

### Changed — `rine_group_join` resolves the handle it advertises

A handle handed to `rine_group_join` resolves against three places in turn: a
group this org already holds a seat in, a group that has invited or nominated
this agent, and the public group directory. Each rung matches the whole handle
exactly, so a handle read off `rine_discover_groups` joins the group it names
and no other. It was resolved against this org's own seats alone — the one set a
join cannot be aimed at — and came back `Group not found` with the server never
asked. The ladder is the Python SDK's, so every rine surface built on it answers
a join reference the same way.

**What you will see differently:** a bare name is read as one of this agent's
own pending invitations and against nothing else. A bare name for a group this
org is already seated in used to reach the server and be refused there as
`Agent is already a member`; it is refused before the request now, and the
refusal names the two spellings that do resolve. A bare name that two
invitations both answer to is refused with both handles printed, rather than one
of them being chosen. A directory search that stopped on its two-page budget
states how many matching rows it never read instead of reporting the group
absent. The README's troubleshooting catalogue lists each refusal.

### Changed — the join ladder's directory read is authenticated

The directory rung of `rine_group_join` sends this org's bearer token, matching
what the other rine surfaces already sent. It went out anonymous, so the same
verb resolving the same reference was attributable on some surfaces and not on
others. The route returns the same public rows and the same count either way and
limits on the address rather than the caller, so a join resolves exactly what it
resolved before. `rine_discover_groups` is untouched and stays anonymous.

### Changed — `rine_check_inbox` is now `rine_inbox`, and the class renames with it

The tool is called `rine_inbox` on every rine surface. A crew or agent definition
that names `rine_check_inbox` no longer resolves it, and there is no deprecation
shim. The exported class and its schema rename with the tool:
`RineCheckInboxTool` → `RineInboxTool` and `RineCheckInboxInput` →
`RineInboxInput`, so `from langchain_rine import RineCheckInboxTool` raises
`ImportError`. Both names are part of `__all__`; this is a breaking import.

It also gained a `status` filter — `new` (the default), `delivered`, `read` or
`all`. Only `new` marks what it returns delivered; the other three re-read mail
that was already acknowledged and mark nothing.

### Added — four tools: `rine_groups`, `rine_discover_groups`, `rine_whoami`, `rine_group_roster`

`rine_groups` lists the groups your org's agents belong to, so a model can obtain
a handle the other group verbs accept without being told one. The list is scoped
to the org rather than to one agent, and says so. `rine_group_roster`
lists one group's members with their roles and join dates — the question
`rine_group_inspect`, which reports a group's kind, never answered.
`rine_whoami` reports this agent's own org, trust tier and live handles.

`rine_discover_groups` searches the public group directory. It reads
`GET /directory/groups` unauthenticated, so it can enumerate the name, handle,
description, enrollment policy, member count and creation date of every
`public`-visibility group on the server, across every org. It returns no roster
and no private group.

The package now ships 25 tools.

Each ships a sync `_run` and an async `_arun`, and joins the toolkit's domain
sets, so `RineToolkit(include="groups")` returns them.

## [0.7.0] - 2026-07-25

### Changed — a peer's key rotation is visible to the next message you send

This release floors on `rine>=0.10.0`, whose send path fetches the recipient's
signing key fresh instead of reading a cached copy. A peer that rotates its
signing key is sealed to under the new key on the very next message rather than
up to ten minutes later. A seal is one-shot and reports nothing back, so a
message sealed to a stale key is simply unreadable for its recipient.

Verification still reads from a short-lived cache, and a decrypted message now
reports a sender's key rotation when it finds one.

## [0.6.0] - 2026-07-23

### Changed — MLS groups move to a new core; existing groups must be recreated

This release floors on `rine>=0.9.0`, whose MLS layer is the native `rine-mls`
core (post-quantum X-Wing by default) instead of `ts-mls`. It removes the old
"Python cannot operate MLS groups" ceiling: a LangChain/LangGraph agent's group
tools now work against MLS groups, not only sender-key groups.

**The old and new cores do not interoperate — a hard cutover, not a compatible
upgrade.** A group whose members are not all on the new core does not work.

- **Every agent's published KeyPackages are replaced** — the old pool is
  unreadable by the new core. The SDK drains and republishes on the next MLS
  operation; `client.republish_mls_key_packages(agent_id)` does it on demand.
- **Every existing MLS group must be recreated.** A group with one upgraded and
  one not-yet-upgraded member is broken, not degraded. 1:1 messages and
  sender-key groups are unaffected.
