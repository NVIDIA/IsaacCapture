# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The upload access key: handed to the operating system's keychain, held nowhere else.

A key arrives once, in a request typed at the station computer, and goes straight into the keychain of this
login through the ``keyring`` library. On a computer with no keychain that can be used, it is held in this
process's memory until the process ends and is never written to a file. Nothing here returns a key to a caller
that would show it: the one reader is the storage client, which signs requests with it.

Only the operating system's own keychains are used, by name. ``keyring`` would otherwise let a configuration
file or an environment variable choose its store, and some stores it can be pointed at are plain files.

A keychain protects the key from being copied with this computer's folders and from other users of the
computer. It does not protect it from a program run under the same login.

The item carries, beside the key, whose it is: the digest of the server it was entered for and the id of the
station's record of it. The record lives in a folder that can be copied and put back; the keychain cannot. A
key whose item names another server or another record than the station's is not the station's key, and is
never handed out.
"""

from __future__ import annotations

import hmac
import importlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("isaaccapture.egocap.upload_keychain")

#: Where the key is kept, as the page is told.
KEYCHAIN, MEMORY = "keychain", "memory"

#: The one keychain item: found again under these two names, which say nothing about the storage.
_SERVICE = "egocap-upload"
#: The item's name as it was before each configuration directory had a name of its own for its item. An item
#: under it is nobody's key: it is not used, and it is taken out when it is found.
OLD_ITEM = "access-key"

#: The operating systems' own keychains, as ``keyring`` names them. Nothing else is ever used.
_SYSTEM_KEYCHAINS = (
    ("keyring.backends.macOS", "Keyring"),
    ("keyring.backends.SecretService", "Keyring"),
    ("keyring.backends.libsecret", "Keyring"),
    ("keyring.backends.kwallet", "DBusKeyring"),
    ("keyring.backends.Windows", "WinVaultKeyring"),
)

#: Longer than any key a storage issues; an expiring key's third part is the long one.
MAX_KEY_PART_CHARS = 8192

_REDACTED = "<redacted>"


class Secret:
    """A value that never shows itself: printing, formatting and ``repr`` give a fixed word, and it can be
    neither pickled nor turned into JSON. :meth:`reveal` is the one way to the value."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        """Wrap ``value``."""
        self._value = value

    def reveal(self) -> str:
        """The value itself, for the code that signs a request or hands the key to the keychain."""
        return self._value

    def __repr__(self) -> str:
        """The fixed word, so a secret in a log line, an error or a list of local variables says nothing."""
        return _REDACTED

    __str__ = __repr__

    def __format__(self, _spec: str) -> str:
        """The fixed word, whatever format was asked for."""
        return _REDACTED

    def __reduce__(self) -> Any:
        """Refuse to be pickled: a pickle is a file or a message, and the value belongs in neither."""
        raise TypeError("a secret cannot be stored")


@dataclass(frozen=True, repr=False)
class AccessKey:
    """An access key's parts as they are handed out: the ID, the secret, and the third part of a key that
    runs out."""

    key_id: Secret
    secret: Secret
    token: Secret | None = None

    def __repr__(self) -> str:
        """Nothing of the key."""
        return f"AccessKey({_REDACTED})"


class KeyRefused(ValueError):
    """A submitted key part that is not usable text. ``part`` names which; the text itself is never kept."""

    def __init__(self, part: str) -> None:
        """Keep the part's name only."""
        super().__init__(part)
        self.part = part


class KeychainFailed(Exception):
    """The keychain did not answer a read. Carries nothing: what the keychain said stays unlogged, since a
    store's error text is not ours to vouch for."""


class KeyOfAnother(Exception):
    """A key is kept under upload's name, and it is not the one the station's record was made for: it was
    entered for another server, or under another record (a configuration folder put back from another day,
    an item written before items said whose they are). Carries nothing."""


#: Whose a key is: the digest of the server it was entered for, and the id of the station's record of it.
Owner = tuple[str, str]
NO_OWNER: Owner = ("", "")


def _part(value: object, name: str, required: bool) -> str | None:
    """One submitted part of a key, trimmed: whole text with no space or control character inside."""
    if value is None or value == "":
        if required:
            raise KeyRefused(name)
        return None
    if not isinstance(value, str) or len(value) > MAX_KEY_PART_CHARS:
        raise KeyRefused(name)
    text = value.strip()
    # A key is pasted whole; a gap or a line end inside it is a paste that went wrong.
    if not text or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in text):
        raise KeyRefused(name)
    return text


def key_from_request(body: dict[str, Any]) -> AccessKey:
    """The key a request carries, taken out of the request's body so the body no longer holds it.

    The key's form is not checked against any one storage's: it is opaque text.
    """
    parts = {name: body.pop(name, None) for name in ("access_key_id", "secret_key", "session_token")}
    token = _part(parts["session_token"], "session_token", required=False)
    return AccessKey(
        key_id=Secret(_part(parts["access_key_id"], "access_key_id", required=True)),
        secret=Secret(_part(parts["secret_key"], "secret_key", required=True)),
        token=Secret(token) if token is not None else None,
    )


def system_keychains() -> list[Any]:
    """The operating system's keychains that can be used on this computer now, best first."""
    usable = []
    for module, name in _SYSTEM_KEYCHAINS:
        try:
            keychain = getattr(importlib.import_module(module), name)
            # Asking for the priority is how ``keyring`` says whether a store can be used here at all.
            usable.append((keychain.priority, keychain))
        except Exception:  # noqa: BLE001, S112 - a keychain of another system, or one that is not running
            continue
    return [keychain() for _priority, keychain in sorted(usable, key=lambda found: -found[0])]


def _encoded(key: AccessKey, owner: Owner) -> str:
    """The key as the one text the keychain item holds, with whose it is."""
    token = key.token.reveal() if key.token is not None else None
    parts = {"id": key.key_id.reveal(), "secret": key.secret.reveal(), "token": token}
    return json.dumps({**parts, "server": owner[0], "record": owner[1]})


def _decoded(text: str) -> tuple[AccessKey, Owner]:
    """The key a keychain item holds and whose it says it is; raises ``ValueError`` for an item that is not
    ours. An item that does not say whose it is belongs to nobody."""
    parts = json.loads(text)
    key_id, secret, token = parts["id"], parts["secret"], parts.get("token")
    if not isinstance(key_id, str) or not isinstance(secret, str) or not isinstance(token, (str, type(None))):
        raise ValueError("not a key item")
    key = AccessKey(Secret(key_id), Secret(secret), Secret(token) if token is not None else None)
    return key, (str(parts.get("server", "")), str(parts.get("record", "")))


class KeyStore:
    """Keeps the station's one access key: in the keychain when there is one, else in memory."""

    def __init__(self, keychains: Callable[[], Sequence[Any]] | None = None) -> None:
        """``keychains`` lists the usable keychains, best first; by default the operating system's own."""
        self._keychains = keychains if keychains is not None else system_keychains
        self._in_memory: tuple[AccessKey, Owner] | None = None

    @property
    def in_memory(self) -> bool:
        """Whether the key is held in this process's memory, which is where it is without a keychain."""
        return self._in_memory is not None

    def _keychain(self) -> Any | None:
        """The keychain to use, or None on a computer that has none."""
        found = self._keychains()
        return found[0] if found else None

    def save(self, key: AccessKey, owner: Owner = NO_OWNER, item: str = OLD_ITEM) -> str:
        """Keep ``key`` as the station's key, with whose it is, and say where it is kept: ``KEYCHAIN`` or
        ``MEMORY``. ``item`` is the name of the keychain item, which is the configuration directory's own: two
        directories of one login neither share an item nor remove each other's.

        The keychain is asked to give the key back before it is trusted with it; one that cannot, or that
        fails, leaves the key in memory. Why it failed is logged by kind only.
        """
        keychain, encoded = self._keychain(), _encoded(key, owner)
        if keychain is not None:
            try:
                keychain.set_password(_SERVICE, item, encoded)
                stored = keychain.get_password(_SERVICE, item)
                # Compared in constant time: both sides are the key.
                if isinstance(stored, str) and hmac.compare_digest(stored.encode(), encoded.encode()):
                    self._in_memory = None
                    return KEYCHAIN
                logger.warning("the keychain did not give the access key back; holding it in memory")
            except Exception as error:  # noqa: BLE001 - whatever a keychain raises, the key must still be usable
                logger.warning(
                    "the keychain refused the access key (%s); holding it in memory", type(error).__name__
                )
        self._in_memory = (key, owner)
        return MEMORY

    def load(self, in_keychain: bool = False, owner: Owner = NO_OWNER, item: str = OLD_ITEM) -> AccessKey | None:
        """The station's key from where the station's record says it is kept, or None when it is not there.

        ``in_keychain`` is whether the record says it was put in a keychain; otherwise it is the one held in
        memory, and the keychain is not asked: an item an earlier key left there is never taken for the
        station's key. ``owner`` is whose the record says the key is. Raises :class:`KeyOfAnother` when a key
        is there and is somebody else's, and :class:`KeychainFailed` when the keychain that should hold it
        cannot be reached (a session without the login's keychain must not read as "there is no key"), does
        not answer, or holds something else under the key's name.
        """
        if in_keychain:
            keychain = self._keychain()
            if keychain is None:
                logger.warning("the keychain that holds the access key cannot be reached")
                raise KeychainFailed
            try:
                stored = keychain.get_password(_SERVICE, item)
                found = _decoded(stored) if stored is not None else None
            except Exception as error:  # noqa: BLE001 - a locked keychain, a lost session bus, a damaged item
                logger.warning("the keychain could not be read (%s)", type(error).__name__)
                raise KeychainFailed from None
        else:
            found = self._in_memory
        if found is None:
            return None
        key, whose = found
        # Compared in constant time, like everything read back from where the key is.
        if not hmac.compare_digest(json.dumps(whose).encode(), json.dumps(owner).encode()):
            raise KeyOfAnother
        return key

    def remove_item(self, item: str = OLD_ITEM) -> bool | None:
        """Remove the item of that name from the keychain and say what is known of it afterwards: True when a
        keychain was asked and holds no item of ours now, False when it could not be asked or would not
        remove it (the item may still be there), None when no keychain can be reached at all."""
        keychain = self._keychain()
        if keychain is None:
            return None
        try:
            if keychain.get_password(_SERVICE, item) is not None:
                keychain.delete_password(_SERVICE, item)
            return True
        except Exception as error:  # noqa: BLE001 - see load()
            logger.warning("the keychain could not remove the access key (%s)", type(error).__name__)
            return False

    def drop_from_memory(self) -> None:
        """Let go of the key held in this process's memory."""
        self._in_memory = None
