"""Attaching local files to a send, and saving the files of a received message.

All the rules live in the SDK: which paths may be attached and read (``rine.local_files``), who
may choose the folder a file is saved into, and how the bytes are checked against the signed
manifest (``attachment_bytes``). This module only joins them for a tool call, once for the sync
and async bodies of a tool. A path is named by the model but its bytes never pass through it,
and a message's text never chooses where a file is saved.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from rine import AttachmentInput
from rine.local_files import (
    SaveDirChooser,
    SaveDirPolicy,
    SaveSlot,
    attach_roots,
    default_save_dir,
    message_short,
    read_attach_file,
    resolve_attach_path,
    save_attachment_file,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rine import Attachment, DecryptedMessage, RineClient, SyncRineClient, WhoAmI


def load_attachments(paths: Sequence[str] | None) -> list[AttachmentInput]:
    """The files ``paths`` name, read for sending; none when no path is given.

    Every path goes through the SDK's check (inside the working directory or a root in
    ``RINE_ATTACH_ROOTS``, no symlink escape, no credential folders) and is read from the file
    the check approved. A refused path raises ``AttachPathRefusedError`` before any file is read
    or anything is sent.
    """
    inputs: list[AttachmentInput] = []
    for path in paths or ():
        resolved = resolve_attach_path(path, attach_roots())
        inputs.append(
            AttachmentInput(name=os.path.basename(resolved.path), data=read_attach_file(resolved))
        )
    return inputs


def _handle_of(me: WhoAmI, agent_id: str) -> str:
    """The handle of agent ``agent_id`` among the agents ``me`` lists; its id when none matches."""
    return next((a.handle for a in me.agents if str(a.id) == agent_id), None) or agent_id


def acting_handle(client: SyncRineClient, agent: str | None) -> str:
    """The handle of the agent this client acts as; its id when the org lists no such agent."""
    return _handle_of(client.whoami(), client.resolve_actor(agent).agent_id)


async def aacting_handle(client: RineClient, agent: str | None) -> str:
    """:func:`acting_handle` for the async client."""
    return _handle_of(await client.whoami(), (await client.resolve_actor(agent)).agent_id)


def savable(msg: DecryptedMessage, index: int | None) -> list[Attachment] | str:
    """The attachments to save, or the sentence saying why there is nothing to save."""
    if msg.decrypt_error is not None or msg.plaintext is None:
        return "This message could not be opened, so its files cannot be saved."
    if not msg.attachments:
        malformed = msg.attachments_malformed
        why = "" if malformed is None else f" (its manifest is unusable: {malformed.reason.value})"
        return f"This message carries no files{why}."
    wanted = [a for a in msg.attachments if index is None or a.index == index]
    return wanted or f"The message has no file {index}."


class SaveTarget:
    """Where one call saves to: the agent's own folder unless the call names another."""

    def __init__(self, handle: str, directory: str | None) -> None:
        default = default_save_dir(handle)
        self.directory = default if directory is None else directory
        # An agent chose the folder, never a user: the SDK confines it to the attach roots.
        self.policy = SaveDirPolicy(chosen_by=SaveDirChooser.AGENT, default_dir=default)


def save_file(
    msg: DecryptedMessage, attachment: Attachment, data: bytes, target: SaveTarget
) -> str:
    """Save one downloaded file; the line a model reads for it."""
    slot = SaveSlot(message_short(str(msg.id)), attachment.index)
    saved = save_attachment_file(
        target.directory, slot, attachment.name, data, policy=target.policy
    )
    note = "" if saved.created else " (already saved)"
    return f"Saved file {attachment.index} to {saved.path}{note}"
