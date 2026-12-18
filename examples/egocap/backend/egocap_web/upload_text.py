# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every sentence upload shows an operator, in one place.

The page shows these as sent. Each is fixed text around counts, sizes and times: none holds the storage's
address, the bucket, a folder's name or any part of a key, and the storage is only ever "the remote storage".
A folder is named by what goes into it. What the storage or the client library said is never quoted; a failure
is worded by its kind (upload_client.py) alone.
"""

from __future__ import annotations

import datetime
from typing import Any

from . import upload_kinds as client
from . import upload_settings as settings

#: A folder, named by what goes into it.
FOLDER_NAMES = {
    settings.KEPT: "the folder for kept takes",
    settings.ALIGNED: "the folder for time-aligned copies",
    settings.FLAGGED: "the folder for flagged and quarantined takes",
}

#: What upload never sends, said under the list of batches.
NEVER_UPLOADED = (
    "Never uploaded: pending, rejected and discarded takes, calibration takes, takes of a practice batch, takes "
    "recorded with mock capture, and the day's report and notes. Time-aligned copies go to their own folder, "
    "and so do flagged and quarantined takes."
)
#: What the day's report says in its upload column, by state. A take recorded with mock capture has a word of
#: its own: it does not wait, and nothing about it is stuck.
UPLOAD_WORDS = {
    "uploaded": "Uploaded",
    "waiting": "Waiting",
    "never": "Never",
    "mock": "Mock capture: never uploaded",
    "practice": "Practice: never uploaded",
    "odd": "Held: a file in it cannot be sent as it is",
    "aside": "Set aside: a file in it could not be read or sent whole; it is tried again",
    "held_back": "Held back: not uploaded until its batch is released",
}
#: While the uploader waits for the storage to answer a request of an earlier run, before it sends anything new.
SETTLING = {
    "headline": "Waiting for the storage to answer an earlier request.",
    "detail": (
        "Nothing new is sent until it has answered or the request has been given up, so that an earlier request "
        "cannot land after a newer one. Uploading then carries on by itself. There is nothing you need to press."
    ),
}
#: How a stop begins whose cause does not pass by itself: someone has to put it right, then press Retry now.
STOPPED_UNTIL_FIXED = "Uploading stopped until this is fixed"
#: Said under a stop that is tried again by itself.
COMES_BACK = (
    "The station tries again by itself every few minutes for as long as takes wait, and carries on when the "
    "storage answers. There is nothing you need to do."
)
#: Said under a stop that stays: nothing is tried until someone presses.
STAYS_STOPPED = "It is not tried again by itself: follow the steps, then press Retry now."
#: Said under a stop whose cause passes by itself, on a station that does not send by itself now.
NOT_BY_ITSELF_OFF = "Upload automatically is off, so it is not tried again by itself: press Retry now."
NOT_BY_ITSELF_PAUSED = "Uploading is paused, so it is not tried again by itself: press Retry now."
#: The last step of a stop that is tried again by itself.
RETRY_AT_ONCE = "Press Retry now to try at once, or leave it: the station tries again by itself."
#: Said in the line about the key when a key may be in the keychain that the station has no record of.
KEY_UNRECORDED = (
    "None that this station has a record of. A key may be in this computer's keychain under upload's name; it "
    "is not used, and it is taken out as soon as the keychain lets it go."
)
#: Said on the tab while the station records from mock capture.
MOCK_NOTICE = {
    "headline": "This station is recording from mock capture.",
    "detail": (
        "Takes recorded now stay on this computer and are never uploaded. Nothing is stuck. Takes recorded from "
        "the real devices are uploaded as usual."
    ),
}
MOCK_BATCH_OPEN = "It is being recorded with mock capture, so it is not uploaded."
#: Said of an open batch that was started as a practice batch.
PRACTICE_BATCH_OPEN = "It is a practice batch: its takes stay on this station and are never uploaded."
#: The notice's line under its count, while practice takes are listed.
PRACTICE_DETAIL = (
    "A take recorded in a practice batch is marked as practice in its own record and is never uploaded, "
    "whatever the checks made of it. Nothing is stuck, and the mark cannot be taken off afterwards. Takes of "
    "every other batch are uploaded as usual."
)
#: Said of an open batch that an operator holds back.
HELD_BACK_OPEN = "It is held back: it is not uploaded when it ends, until it is released."
#: The same of the batch this station's recorder has open, of which takes may be at the storage already.
HELD_BACK_OPEN_HERE = "It is held back: no more of its takes are uploaded until it is released."
#: Said of the batch this station's recorder has open, by whether its takes go by themselves.
OPEN_TAKES_GO = "Each take is uploaded once it is saved and checked, between takes."
OPEN_TAKES_CAN_GO = "Each take can be uploaded once it is saved and checked."
OPEN_TAKE_RECORDING = "A take is being recorded: uploading carries on after it."
OPEN_WAITS_FOR_KEY = "Its takes wait here for a key."
#: What stands under the list of batches.
BATCHES_NOTE = (
    "A take can be uploaded once it is saved and checked. Its batch is recorded as complete at the storage "
    "once it has ended."
)
#: How the sentence under the Upload automatically switch begins while it is on.
AUTO_ON = (
    "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch "
    "so that the rest of it is uploaded too."
)
#: Added to what is said of a finished batch that an operator holds back.
HELD_BACK_ROW = "Held back: no more takes of it are uploaded until it is released."
#: Said under the count of batches held back: what a hold does, and how it ends.
HELD_BACK_DETAIL = (
    "No more takes of a batch that is held back are uploaded, by Upload automatically, Upload now or a retry. "
    "What was uploaded of it before stays uploaded, and the batch's own files still go with those takes. "
    "Press Release on the batch when it may be uploaded."
)
#: Said in its place while takes of a held batch are at the storage without the batch's own files beside them.
HELD_BACK_FILES_OWED = (
    "Takes of a batch that is held back were uploaded before its own files, which describe them, were sent. "
    "Those files are still to send; no other take of the batch goes with them."
)
HELD_BACK_FILES_BY_THEMSELVES = "They are sent by themselves."
HELD_BACK_FILES_PRESS = "Press Upload now to send them."
#: The state line while only such files are being sent.
SENDING_OWN_FILES = (
    "No take is being sent: these files describe takes that are already uploaded. Recording can carry on."
)
#: Said while the folder that keeps the holds cannot be looked into: what reads as held back is the disk's doing.
HOLDS_UNREADABLE_NOTICE = {
    "headline": "This station cannot read which batches are held back.",
    "detail": (
        "The folder on its recordings disk that keeps the holds cannot be looked into, so every batch whose hold "
        "cannot be read counts as held back, whether or not anyone held it: no more takes of it are uploaded. "
        "Uploading carries on once the folder can be read again. This station's log says why."
    ),
}
#: Said before it when the state line is about nothing but the batches held back.
HELD_BACK_NOTHING_ELSE = "Nothing else is waiting to be uploaded."
#: Added to what is said of an open batch that holds real takes and takes recorded with mock capture.
MOCK_TAKES_NEVER = "Its takes recorded with mock capture are never uploaded."
#: Said of a batch that is not open on this station and not yet known to have ended: one that ended a moment
#: ago, or one just found. The uploader looks twice, a few seconds apart, before it takes a batch for ended.
BATCH_JUST_ENDED = (
    "It is not open on this station. It is looked at once more, to be sure that no recorder is still writing "
    "it, before what is left of it is uploaded."
)
#: Said while an item of an earlier key may still be in a keychain that could not be asked to remove it.
KEY_LEFT_NOTICE = {
    "headline": "An earlier access key may still be in this computer's keychain.",
    "detail": (
        "The keychain could not be reached when that key was replaced or forgotten, so it could not be taken "
        "out of it. It is not used for anything. It is taken out by itself as soon as the keychain can be "
        "reached: unlocking the keychain, or logging out and in again, lets that happen."
    ),
}
#: The same, in the line about the key.
KEY_LEFT = (
    "It may still be in this computer's keychain, which could not be reached to take it out. It is not used, "
    "and it is taken out as soon as the keychain can be reached."
)
#: The rule for every kind of take, as (a take that is, is uploaded to).
WHAT_GOES_WHERE = (
    ("Kept", "The folder for kept takes"),
    ("Its time-aligned copy", "The folder for time-aligned copies"),
    ("Flagged", "The folder for flagged and quarantined takes"),
    ("Quarantined", "The folder for flagged and quarantined takes"),
    ("Pending", "Nowhere until it is recovered or discarded"),
    ("Rejected", "Nowhere"),
    ("Discarded", "Nowhere"),
    ("A calibration take", "Nowhere"),
    ("Recorded in a practice batch", "Nowhere"),
    ("Recorded with mock capture", "Nowhere"),
)
WHAT_GOES_WHERE_NOTE = (
    "Flagged and quarantined takes are not time-aligned, so they have no aligned copy. Uploading moves nothing "
    "on this station. The day's report and notes are never uploaded. A take that was uploaded is not sent again "
    "when the destination is changed: it stays where it went."
)
NO_ALIGNED_COPIES = "This station has no folder for time-aligned copies, so none are uploaded."

# --- Numbers, sizes and times --------------------------------------------------------------------------------


def count(number: int, one: str, many: str | None = None) -> str:
    """A number with its noun: "1 take", "3 takes"."""
    return f"{number} {one if number == 1 else (many or one + 's')}"


def size(byte_count: float) -> str:
    """A size as an operator reads it: gigabytes with one decimal, else megabytes or kilobytes."""
    if byte_count >= 1e9:
        return f"{byte_count / 1e9:.1f} GB"
    if byte_count >= 1e6:
        return f"{byte_count / 1e6:.0f} MB"
    return f"{byte_count / 1e3:.0f} KB"


def _parsed(stamp: str | None) -> datetime.datetime | None:
    """A stored time, or None for one that is missing or unreadable."""
    try:
        return datetime.datetime.fromisoformat(stamp) if stamp else None
    except ValueError:
        return None


def instant(stamp: str | None) -> datetime.datetime | None:
    """A stored time as a moment that can be compared with now, or None for one that is missing, unreadable
    or stored without its offset."""
    parsed = _parsed(stamp)
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def clock(stamp: str | None) -> str:
    """The time of day of a stored time, as HH:MM; empty for none."""
    parsed = _parsed(stamp)
    return parsed.strftime("%H:%M") if parsed is not None else ""


def day_word(day: datetime.date, today: datetime.date) -> str:
    """A day as it is said: today, yesterday, or its date."""
    if day == today:
        return "today"
    if day == today - datetime.timedelta(days=1):
        return "yesterday"
    return f"{day.day} {day.strftime('%B')}"


def when(stamp: str | None, today: datetime.date) -> str:
    """A stored time as "today at 08:52", "yesterday at 17:02" or "25 November at 08:52"; empty for none."""
    parsed = _parsed(stamp)
    return f"{day_word(parsed.date(), today)} at {parsed.strftime('%H:%M')}" if parsed is not None else ""


def clock_difference(ahead_s: float | None) -> str:
    """How far this computer's clock is from the storage's, in the largest unit that fits."""
    if ahead_s is None:
        return "an unknown time"
    apart = abs(ahead_s)
    return count(round(apart / 60), "minute") if apart >= 90 else count(round(apart), "second")


def batch_name(
    day: datetime.date | None, number: int | None, today: datetime.date, possessive: bool = False
) -> str:
    """A batch as it is called: "Today, batch 2" in a list, "today's batch 2" in a sentence."""
    if day is None or number is None:
        return "an earlier batch" if possessive else "Earlier batch"
    word = day_word(day, today)
    if possessive:
        return f"{word}'s batch {number}" if word in ("today", "yesterday") else f"batch {number} of {word}"
    return f"{word[0].upper()}{word[1:]}, batch {number}"


# --- The connection test -------------------------------------------------------------------------------------

TEST_GROUPS = (
    ("reaching", "Reaching the storage", ""),
    ("writing", "Writing to the storage", "Only test files. No recording is touched."),
)

#: Each check: its id, the group it is in and its title, in the order they are made.
CHECKS = (
    ("settings", "reaching", "Storage settings"),
    ("address", "reaching", "Storage address"),
    ("secure", "reaching", "Secure connection"),
    ("clock", "reaching", "This computer's clock"),
    ("key", "reaching", "Access key"),
    ("folder_kept", "writing", "Folder for kept takes"),
    ("folder_aligned", "writing", "Folder for time-aligned copies"),
    ("folder_flagged", "writing", "Folder for flagged and quarantined takes"),
    ("parts", "writing", "A large file, sent in parts"),
    ("damage", "writing", "Damage on the way"),
    ("stopping", "writing", "Stopping part-way"),
    ("rights", "writing", "What this key may do"),
    ("speed", "writing", "Speed"),
)
FOLDER_CHECKS = {
    settings.KEPT: "folder_kept",
    settings.ALIGNED: "folder_aligned",
    settings.FLAGGED: "folder_flagged",
}

#: What a check says while it waits its turn, while it runs, and when it was not reached.
NOT_TESTED = ("waiting", "Not tested", "")
TESTING = ("running", "Testing", "")
TESTING_SENTENCES = {
    "address": "Asking the storage address for an answer.",
    "key": "Asking the storage one question with the key.",
    "folder_kept": "Writing a small test file.",
    "folder_aligned": "Writing a small test file.",
    "folder_flagged": "Writing a small test file.",
    "parts": "Writing a test file in two parts.",
    "damage": "Sending a test file with a wrong checksum.",
    "stopping": "Starting a test file and stopping it.",
    "rights": "Trying to list and to remove the test files.",
}

PASSED_SETTINGS = ("In place", "Saved where they belong, readable by this station's login only.")
PASSED_KEY = ("Accepted", "Accepted by the storage.")
PASSED_FOLDER = ("Can be written to", "A small test file was written and confirmed.")
PASSED_FOLDER_UNCONFIRMED = ("Can be written to", "A small test file was written.")
PASSED_PARTS = ("Works", "Two parts were written, joined and confirmed.")
PASSED_PARTS_UNCONFIRMED = ("Works", "Two parts were written and joined.")
PASSED_DAMAGE = ("Checked on arrival", "The storage checks every file it receives and refuses a damaged one.")
WARNED_DAMAGE = (
    "Checked after arrival",
    "The storage does not refuse a damaged file itself. It confirms each file by its checksum, which this station "
    "compares, so a damaged file is still found and sent again.",
)
PASSED_STOPPING = ("Clean", "An upload that is stopped leaves nothing behind on the storage.")
WARNED_STOPPING = (
    "May leave parts",
    "This key may not remove a file that was stopped part-way, so unfinished parts can stay on the storage until "
    "whoever runs it clears them. Uploading works all the same.",
)
RIGHTS_UPLOAD_ONLY = (
    "Upload only",
    "Upload only: it cannot list or delete. That is the safest kind. The test files stay in the storage's check "
    "folder.",
)
RIGHTS_MORE = (
    "More than upload",
    "This key can also {what}. Uploading works. A key that can only upload is safer: ask your team for one.",
)
LOCAL_ADDRESS = ("Local", "The storage address is on this computer, so nothing crosses a network.")


def passed_address(seconds: float) -> tuple[str, str]:
    """The storage address answered."""
    return "Reachable", f"Answered in {seconds:.1f} seconds."


def passed_secure(days_left: int | None) -> tuple[str, str]:
    """The storage's certificate was verified; its remaining days are said when they are known."""
    runs_out = f" It runs out in {count(days_left, 'day')}." if days_left is not None else ""
    return "Trusted", f"The storage's certificate is trusted.{runs_out}"


def passed_clock(ahead_s: float | None) -> tuple[str, str]:
    """The clock is near enough for the storage."""
    if ahead_s is None:
        return "Accepted", "The storage did not say its time; it accepted this computer's."
    return (
        "Right",
        f"{clock_difference(ahead_s)[0].upper()}{clock_difference(ahead_s)[1:]} from the storage's clock.",
    )


def rights_more(may_list: bool, may_delete: bool) -> tuple[str, str]:
    """A key that may do more than upload, saying what."""
    what = " and ".join(word for word, may in (("list", may_list), ("delete", may_delete)) if may)
    removed = " The test files were removed." if may_delete else ""
    return RIGHTS_MORE[0], RIGHTS_MORE[1].format(what=what) + removed


def passed_speed(bytes_per_second: float) -> tuple[str, str]:
    """The measured speed, and what it means for a batch of ordinary size."""
    megabytes = max(bytes_per_second / 1e6, 0.1)
    minutes = max(1, round(4e9 / (megabytes * 1e6) / 60))
    word = f"{megabytes:.0f} MB a second" if megabytes >= 1 else f"{megabytes:.1f} MB a second"
    return word, f"A batch of 4 GB takes about {count(minutes, 'minute')}."


#: Why the test or an upload failed, by kind: the state line's sentence, the line under it, the check's own
#: sentence and word, what to check in order, and the buttons the state line offers.
FAILURES: dict[str, dict[str, Any]] = {
    settings.IN_SOURCE: {
        "headline": "The folder for this station's storage settings is inside a source code folder.",
        "detail": (
            "Upload keeps nothing there, so the settings can never be published with the code by mistake. "
            "Nothing was sent."
        ),
        "found": "Found inside a folder that holds source code.",
        "word": "Wrong place",
        "steps": (
            "This station's log names the folder. Whoever installed this station moves this login's "
            "configuration folder out of the source code.",
            "Then press Enter them again, and import the settings file or type the settings.",
            "Test again.",
        ),
        "actions": ("enter_settings",),
    },
    settings.IN_RECORDINGS: {
        "headline": "The folder for this station's storage settings is among the recordings.",
        "detail": "Recordings are copied and shared, so upload keeps nothing among them. Nothing was sent.",
        "found": "Found inside the folder that holds recordings or calibration.",
        "word": "Wrong place",
        "steps": (
            "This station's log names the folder. Whoever installed this station moves this login's "
            "configuration folder out of the recordings.",
            "Then press Enter them again, and import the settings file or type the settings.",
            "Test again.",
        ),
        "actions": ("enter_settings",),
    },
    settings.NOT_PRIVATE: {
        "headline": "Other users of this computer could read or change the storage settings.",
        "detail": "Upload reads them only as this login's own private file. Nothing was sent.",
        "found": "The file is not this login's own, or others may read it.",
        "word": "Not private",
        "steps": (
            "Press Enter them again, then import the settings file or type the settings. This page saves them "
            "for this login only.",
            "Test again.",
        ),
        "actions": ("enter_settings",),
    },
    settings.UNREADABLE: {
        "headline": "The storage settings on this computer cannot be read.",
        "detail": "The file is damaged or was written by another version. Nothing was sent.",
        "found": "The file cannot be read.",
        "word": "Unreadable",
        "steps": (
            "Press Enter them again, then import the settings file or type the settings.",
            "Test again.",
        ),
        "actions": ("enter_settings",),
    },
    client.UNREACHABLE: {
        "headline": "The remote storage could not be reached.",
        "detail": "The storage address did not answer. Nothing was sent.",
        "found": "No answer.",
        "word": "No answer",
        "steps": (
            "Check that this computer is on the network: open a site you use every day.",
            "Check the storage address for a typing mistake: press Change settings and enter it again, or import "
            "the settings file.",
            "If this site reaches the storage through a proxy, set it under More settings. Whoever runs the "
            "network knows.",
        ),
        "actions": ("change_settings", "test"),
    },
    client.CERTIFICATE: {
        "headline": "The storage's certificate could not be verified.",
        "detail": (
            "The station sends no key and no recording to a storage it cannot verify. This check cannot be "
            "skipped."
        ),
        "found": "Not signed by an authority this computer trusts.",
        "word": "Not trusted",
        "steps": (
            "Check the storage address: a wrong address can lead to the wrong server.",
            "If your organisation signs its own certificates, ask for its certificate authority file and choose "
            "it under More settings.",
            "Test again.",
        ),
        "actions": ("change_settings", "test"),
    },
    client.TLS_FAILED: {
        "headline": "The secure connection to the storage failed.",
        "detail": (
            "The secure connection could not be set up, and not for a bad certificate. Nothing was sent, "
            "and it is not tried again by itself."
        ),
        "found": "The secure connection could not be set up.",
        "word": "Not secure",
        "steps": (
            "Check the storage address: it may be an address that does not speak a secure connection.",
            "Ask whoever runs the storage, or the network, whether the storage's secure connection settings "
            "or a device between this computer and the storage changed.",
            "Test again.",
        ),
        "actions": ("change_settings", "test"),
    },
    client.CLOCK: {
        "headline": "This computer's clock is {difference} off.",
        "detail": "That is more than the storage allows, so it refuses what this computer sends.",
        "found": "{difference} {side} the storage's clock.",
        "word": "{difference} off",
        "steps": (
            "In this computer's date and time settings, switch on setting the time automatically.",
            "Test again.",
        ),
        "actions": ("test",),
    },
    client.KEY_UNKNOWN: {
        "headline": "The storage does not know this access key.",
        "detail": (
            "It was tried once and is not tried again until a key is entered, so a wrong key cannot get the "
            "account locked."
        ),
        "found": "The storage does not know this access key ID.",
        "word": "Not known",
        "steps": (
            "Press Replace key and paste both parts again, whole, with no space before or after.",
            "If it is refused again, ask whoever gave you the key whether it has been replaced or has run out.",
        ),
        "actions": ("replace_key",),
    },
    client.KEY_EXPIRED: {
        "headline": "The access key has run out.",
        "detail": (
            "This key came with an end date, and the storage stopped accepting it. Nothing is lost: what was "
            "uploaded stays uploaded, and the rest waits on this station. Ask for a fresh key and enter it to "
            "carry on."
        ),
        "found": "The storage no longer accepts this key: it has run out.",
        "word": "Run out",
        "steps": ("Ask whoever gave you the key for a fresh one.", "Press Enter the key again and paste it."),
        "actions": ("replace_key",),
    },
    client.REQUEST_REFUSED: {
        "headline": "The storage knows this key, but refused the request.",
        "detail": "The secret key, or one of two settings, does not match what the storage expects.",
        "found": "The storage knows the access key ID, but the secret key or a setting does not match.",
        "word": "Refused",
        "steps": (
            "Press Replace key and paste the secret key again, whole.",
            "If it is refused again, press Change settings and import the settings file again. It sets Region "
            "and Address style, the two settings that must match the storage.",
        ),
        "actions": ("change_settings", "replace_key"),
    },
    client.FORBIDDEN: {
        "headline": "This key may not write to {folder}.",
        "detail": "Every folder that is set must be writable before anything is uploaded.",
        "found": "The storage refused the test file: this key is not allowed to write here.",
        "word": "Refused",
        "steps": (
            "Press Change settings and check that folder's name for a typing mistake.",
            "If it is right, ask whoever gave you the key to let it upload to that folder too.",
        ),
        "actions": ("change_settings", "test"),
    },
    client.NO_BUCKET: {
        "headline": "The storage has no bucket of the name that is set.",
        "detail": "Nothing was sent. The bucket's name is one of the storage settings.",
        "found": "The storage has no bucket of that name.",
        "word": "Not found",
        "steps": (
            "Press Change settings and enter the bucket's name again, or import the settings file.",
            "Test again.",
        ),
        "actions": ("change_settings", "test"),
    },
    "unverifiable": {
        "headline": "This storage does not confirm what it receives.",
        "detail": (
            "It neither refuses a damaged file nor returns a checksum this station can compare, so an upload to "
            "it could not be verified. Nothing is uploaded."
        ),
        "found": "A damaged test file was accepted, and the storage's answers carry no checksum.",
        "word": "Not verified",
        "steps": ("Tell whoever runs the storage what this test found: Copy the test report gives it as text.",),
        "actions": ("test",),
    },
    client.UNEXPECTED: {
        "headline": "The storage answered in a way this station does not understand.",
        "detail": "Nothing is lost. This station's log has the storage's short answer code.",
        "found": "An answer this station has no words for.",
        "word": "Unknown answer",
        "steps": (
            "Press Test again.",
            "If it fails the same way, tell whoever runs the storage: Copy the test report gives it as text.",
        ),
        "actions": ("test",),
    },
}
FAILURES["settings_unusable"] = {
    "headline": "The storage settings cannot be used to reach a storage.",
    "detail": "A value among them is one the station's storage client does not take. Nothing was sent.",
    "found": "The settings cannot be used as they are.",
    "word": "Not usable",
    "steps": (
        "Press Change settings and enter the storage address again, or import the settings file.",
        "Test again.",
    ),
    "actions": ("change_settings", "test"),
}
FAILURES["keychain"] = {
    "headline": "This computer's keychain did not give the access key back.",
    "detail": "The key is still there. Nothing was sent, and nothing is lost.",
    "found": "The keychain did not answer.",
    "word": "No answer",
    "steps": (
        "Unlock this computer's keychain: logging out and in again does it.",
        "Press Test again.",
        (
            "Only if the keychain cannot be unlocked: press Replace key and enter the key again. The new key is "
            "then held in memory until the station's services stop, and the key in the keychain is taken out "
            "by itself as soon as the keychain can be reached."
        ),
    ),
    "actions": ("test", "replace_key"),
}
#: A failure that trying again may cure is worded as "could not be reached" when it lasts: the operator checks
#: the same things, whichever of them it was.
for _kind in (client.BUSY, client.DAMAGED, client.BROKEN_PARTS):
    FAILURES[_kind] = FAILURES[client.UNREACHABLE]


def failure(kind: str, *, clock_ahead_s: float | None = None, folder: str | None = None) -> dict[str, Any]:
    """One kind of failure worded for the page: the state line, the check's own line and what to check."""
    words = FAILURES.get(kind, FAILURES[client.UNEXPECTED])
    side = "ahead of" if (clock_ahead_s or 0) >= 0 else "behind"
    difference = clock_difference(clock_ahead_s)
    fill = {"difference": difference, "side": side, "folder": FOLDER_NAMES.get(folder, "a folder that is set")}
    worded = {name: words[name].format(**fill) for name in ("headline", "detail", "found", "word")}
    # The sentence starts with the number; its first letter is a digit or is made a capital.
    worded["found"] = worded["found"][0].upper() + worded["found"][1:]
    return {**worded, "kind": kind, "steps": list(words["steps"]), "actions": list(words["actions"])}


def odd_takes(number: int) -> str:
    """What is said of the takes of a batch that are held for a file that is not sent as it is."""
    return (
        f"{count(number, 'take')} {'hold' if number > 1 else 'holds'} a file that cannot be sent as it is (a "
        "file that also has a name somewhere else, or a name with a control character in it): not uploaded "
        "until that is put right and the station's services are started again."
    )


def open_progress(uploaded: int, takes: int) -> str:
    """How far the batch this station's recorder has open is: "2 of 3 takes uploaded." Only takes that are
    saved and checked are counted: the one being recorded is none yet."""
    return f"{uploaded} of {count(takes, 'take')} uploaded."


def copies_awaited(number: int) -> str:
    """What is said of the open batch's kept takes whose time-aligned copy is still to be made."""
    return (
        f"{count(number, 'time-aligned copy', 'time-aligned copies')} still to be made: "
        f"{'each is' if number > 1 else 'it is'} uploaded once it is."
    )


def set_aside_takes(number: int) -> str:
    """What is said of the takes of a batch that are set aside because a file of theirs could not be sent."""
    return (
        f"{count(number, 'take')} {'are' if number > 1 else 'is'} set aside (a file that could not be read "
        "from this computer's disk, or that kept arriving damaged): tried again later, and at once by Upload "
        "now."
    )


def practice_takes(number: int) -> str:
    """How many practice takes are held back, for the notice and the answer's own line."""
    held = "practice take is" if number == 1 else "practice takes are"
    return f"{number} {held} held back on this station: never uploaded."


def unmarked_takes(number: int) -> str:
    """What the page says of takes still to send whose record does not say whether their capture was
    synthetic: they are sent, and as what."""
    if number == 1:
        return "1 take was recorded before this version marked mock-capture takes; it is sent as a real take."
    return (
        f"{number} takes were recorded before this version marked mock-capture takes; they are sent as real takes."
    )


def unaligned_takes(number: int) -> str:
    """What the page says of kept takes that have no time-aligned copy because their alignment failed or was
    refused: they are uploaded all the same, without one, and where to read which they are."""
    if number == 1:
        return (
            "1 kept take has no time-aligned copy, so it is uploaded without one. End of day says which and why."
        )
    return (
        f"{number} kept takes have no time-aligned copy, so they are uploaded without one. "
        "End of day says which and why."
    )


def unaligned_switched_off(number: int) -> str:
    """What the page says of kept takes that have no time-aligned copy while the station's switch for time
    alignment is off: no fault, a setting, and where it is changed."""
    takes = "1 kept take has" if number == 1 else f"{number} kept takes have"
    goes = "it is" if number == 1 else "they are"
    return (
        f"Time alignment is switched off in Settings: {takes} no time-aligned copy, and {goes} uploaded "
        "without one."
    )


def batches_held_back(number: int) -> str:
    """The state line, and the notice, while an operator holds batches back."""
    held, of = ("batch is", "it") if number == 1 else ("batches are", "them")
    return f"{number} {held} held back on this station: no more takes of {of} are uploaded until released."


def sending_own_files(name: str) -> str:
    """The state line while only the files beside a batch's uploaded takes are sent; ``name`` is the batch's."""
    return f"Sending the files beside the uploaded takes of {name}."


def takes_held(number: int) -> str:
    """The state line, and the notice, while takes are held for a file that is not sent as it is."""
    plural = number > 1
    return (
        f"{count(number, 'take')} {'are' if plural else 'is'} held: a file in {'them' if plural else 'it'} "
        "cannot be sent as it is."
    )


def takes_set_aside(number: int) -> str:
    """The state line, and the notice, while takes are set aside for a file of theirs that could not be sent."""
    plural = number > 1
    return (
        f"{count(number, 'take')} {'are' if plural else 'is'} set aside: a file in {'them' if plural else 'it'} "
        "could not be read or kept arriving damaged."
    )


def held_words(held: int, aside: int) -> str:
    """How the header counts the takes that are not sent: "2 takes held", "1 take set aside", or both."""
    words = [f"{count(held, 'take')} held"] if held else []
    return ", ".join([*words, f"{count(aside, 'take')} set aside"] if aside else words)


#: What is said under it: what a take set aside is, and that nothing waits for it.
TAKES_SET_ASIDE_DETAIL = (
    "The other takes and batches are uploaded as usual. A take is set aside when one of its files cannot be "
    "read from this computer's disk, changes while it is read, or keeps arriving damaged at the storage. The "
    "station tries it again by itself, after longer and longer waits, and its batch is not called complete "
    "until it has arrived. This station's log names each take set aside and why."
)
#: What to do about it, in order.
TAKES_SET_ASIDE_STEPS = (
    "Look in this station's log for \"a take is set aside\": each line names a take's folder and the reason.",
    "Check that take's files and this computer's recordings disk. A take whose file is lost stays on the "
    "station: tell your team.",
    "Press Upload now to try the takes again at once.",
)
#: The same in one line, for the notice beside a state that is about something else.
TAKES_SET_ASIDE_WHAT_TO_DO = "They are tried again by themselves; Upload now tries them at once."
#: Said of a stop that came from several takes being set aside one after the other, for whatever cause.
SEVERAL_IN_A_ROW = (
    "Several takes in a row could not be sent, with nothing sent between them, so the "
    "cause may be this computer's disk or the storage and not the takes. They are set aside: Retry now tries "
    "them again and carries on with the takes behind them."
)
#: What is said under it: what a held take is, what commonly causes it, and where each one is named.
TAKES_HELD_DETAIL = (
    "The other takes are uploaded as usual. A held take has a file that also has a name somewhere else (a hard "
    "link), or a file or folder with a control character in its name. A backup tool that makes hard links "
    "inside the recordings folder does this to every take. This station's log names each held take and why."
)
#: What to do about it, in order.
TAKES_HELD_STEPS = (
    "Look in this station's log for \"a take is held\": each line names a take's folder and which of the two "
    "it is.",
    "Put it right: have the backup tool copy instead of link, or keep its copies outside the recordings "
    "folder; or rename the file or folder that has the odd name.",
    "Restart the station's services. The takes are then uploaded.",
)
#: The same in one line, for the notice beside a state that is about something else.
TAKES_HELD_WHAT_TO_DO = "Put the file right, then restart the station's services: the takes are then uploaded."
#: Said when upload's own record could not be read at the start.
STATE_UNREADABLE_NOTICE = {
    "headline": "This station's record of upload could not be read.",
    "detail": (
        "Upload's own record (whether a key was entered, the last test, the switch) could not be read when the "
        "station's services started, so the station runs as if nothing had been recorded: the switch is off and "
        "no key is known. A key in this computer's keychain is left there untouched. Restart the station's "
        "services once the record can be read again; or enter the key again, which starts a new record."
    ),
}
#: The line about the key while the record that would say whether there is one could not be read.
KEY_NOT_KNOWN = (
    "Not known: this station's record of upload could not be read. A key in this computer's keychain is left "
    "untouched."
)
#: The key forgotten because the station's own value for its digests was lost: no setting changed.
VALUE_LOST = {
    "headline": "A file upload keeps beside its settings was lost, so the access key was forgotten.",
    "detail": (
        "Without that file this station cannot tell which storage the key was entered for, so the key is not "
        "used. No storage setting was changed and nothing was sent. Enter the key again and test the connection."
    ),
}


def may_write_elsewhere(writable: int) -> str:
    """What is said of the other folders when one may not be written to."""
    if writable == 0:
        return "It may not write to any folder that is set."
    return (
        f"It may write to the other {count(writable, 'folder')}."
        if writable > 1
        else "It may write to the other folder."
    )


TEST_REPORT_NOTE = "The report holds no address, folder name or key, so it is safe to send to whoever helps you."
TEST_HOLDS = "Upload now and Upload automatically are held until the test passes."


def report_text(checks: list[dict[str, Any]], at: str | None) -> str:
    """The connection test as text for "Copy the test report": each check's title, its word and its sentence."""
    lines = [f"Upload connection test, {at}" if at else "Upload connection test"]
    for check in checks:
        lines.append(f"- {check['title']}: {check['word']}. {check['sentence']}".rstrip())
        lines += [f"    {number}. {step}" for number, step in enumerate(check.get("steps", ()), start=1)]
    return "\n".join(lines)


# --- What a command is refused with ----------------------------------------------------------------------------

NOT_AT_STATION = (
    "Keys and storage settings are typed at the station computer, so they never travel over the network. Open "
    "this page on the station computer itself."
)
#: The page is open on the station computer, at an address that does not name it.
NOT_A_LOOPBACK_ADDRESS = (
    "This page is open at an address that does not name this computer. To enter a key or a setting, open it on "
    "the station computer at http://localhost with the same port, or at 127.0.0.1."
)
#: A request that did not come from the station's own page in a browser.
NOT_FROM_THE_PAGE = (
    "A key, a storage setting and switching Upload automatically on are taken only from this station's own page, "
    "open in a browser on the station computer."
)
AUTO_AT_STATION = (
    "Upload automatically is switched on at the station computer. From here it can be switched off, and "
    "uploads can be paused, started and tested."
)
NOT_AVAILABLE = "Upload is not available yet; the station is still starting."
#: Upload itself could not start with the station's services. Recording does not depend on it.
COULD_NOT_START = {
    "headline": "Upload could not start on this station.",
    "detail": (
        "Recording is not affected. This station's log says what failed; upload starts again with the "
        "station's services once that is put right."
    ),
}

#: How the form names each setting.
SETTING_LABELS = {
    "settings": "The settings",
    "endpoint": "The storage address",
    "bucket": "The bucket",
    "kept_folder": "The folder for kept takes",
    "aligned_folder": "The folder for time-aligned copies",
    "flagged_folder": "The folder for flagged and quarantined takes",
    "region": "The region",
    "addressing_style": "The address style",
    "ca_pem": "The certificate authority file",
    "proxy": "The proxy",
    "connect_timeout_s": "The time to wait for a connection",
    "read_timeout_s": "The time to wait for an answer",
    "part_size_mb": "The size of each part",
    "parts_at_once": "The number of parts sent at once",
    "speed_limit_mb_s": "The speed limit",
    "attempts": "The number of tries",
}
#: What is wrong with a submitted value, by the problem the settings module names. None quotes the value.
_SETTING_PROBLEMS = {
    settings.MISSING: "{label} is needed.",
    settings.NOT_TEXT: "{label} must be text.",
    settings.NOT_NUMBER: "{label} must be a number.",
    settings.OUT_OF_RANGE: "{label} is outside what can be set.",
    settings.NOT_A_CHOICE: "{label} is not one of the choices.",
    settings.NOT_HTTPS: "{label} must start with https://.",
    settings.BAD_ADDRESS: "{label} must be a web address: https://, a host name, and nothing after a ? or a #.",
    settings.HOLDS_LOGIN: "{label} must not hold a user name or a password. A key is entered in its own boxes.",
    settings.BAD_NAME: "{label} may hold letters, digits, dots, dashes and underscores only.",
    settings.BAD_FOLDER: "{label} must be a folder path such as incoming/station-a, with no empty or dotted part.",
    settings.FOLDERS_OVERLAP: "{label} must not be the same as another folder, or inside one.",
    settings.TOO_MUCH_AT_ONCE: (
        "{label} times the size of each part must not exceed "
        f"{settings.MAX_AT_ONCE_MB} MB: that much is held in memory while a large file is sent."
    ),
    settings.NOT_A_CERTIFICATE: "{label} must be a certificate in PEM form, and must not hold a private key.",
    settings.UNKNOWN_FIELD: (
        "{label} hold a value this station does not know. Import the file your team hands out."
    ),
    settings.HOLDS_KEY: (
        "{label} must not hold a key. Take the key out of the file; it is entered in its own boxes and kept in "
        "this computer's keychain."
    ),
}


def invalid_setting(field: str, problem: str) -> str:
    """Why a submitted setting was not accepted, naming the setting and never its value."""
    label = SETTING_LABELS.get(field, SETTING_LABELS["settings"])
    return _SETTING_PROBLEMS.get(problem, "{label} cannot be used.").format(label=label)


_KEY_PARTS = {
    "access_key_id": "The access key ID",
    "secret_key": "The secret key",
    "session_token": "The session token",
}


def key_refused(part: str) -> str:
    """Why a submitted key was not accepted, naming the part and never its text."""
    name = _KEY_PARTS.get(part, "The key")
    return f"{name} must be pasted whole: one piece of text with no space or line break in it."


#: Why a command cannot be carried out now, by the reason the service names.
REFUSALS = {
    "no_settings": "Say where recordings go first: a key is kept for one storage.",
    "no_key": "Cannot be tested without a key. Enter the access key first.",
    "not_ready": TEST_HOLDS,
    "key_not_accepted": (
        "The storage did not take this key. It is not sent again, so a wrong key cannot get the account locked. "
        "Enter a key first."
    ),
    "keychain_failed": (
        "This computer's keychain could not be reached or would not let go of the access key, so the key is "
        "still in it and nothing was changed. Unlock the keychain (logging out and in again does it) and try "
        "again."
    ),
    "unavailable": (
        "Upload could not start on this station, so nothing of it can be changed now. Recording is not "
        "affected; this station's log says what failed."
    ),
    "no_such_batch": "This batch is not one that can be held back. Nothing was changed.",
    "hold_not_noted": (
        "The batch could not be held back: the hold could not be written to this station's recordings disk. "
        "No hold was written for it. This station's log says why."
    ),
    "hold_not_cleared": (
        "The batch could not be released: its hold could not be removed from this station's recordings disk. "
        "Nothing was changed, and the batch is still held back. This station's log says why."
    ),
}
END_OF_DAY_BUSY = "The open batch cannot be ended while a take is being recorded or finished. Stop the take first."
#: What End of day says before its report is saved, while saving would end the open batch.
END_OF_DAY_WILL_END = (
    "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as "
    "complete at the storage. With Upload automatically off, saving ends nothing."
)
#: What End of day says, before and after its report is saved, of an open batch it leaves open for its hold.
END_OF_DAY_LEAVES_HELD = (
    "The open batch is held back, so End of day leaves it open: ending it would upload nothing. Takes recorded "
    "into it later are held back with it. To keep the hold to the takes it has now, start a new batch before "
    "recording more."
)
#: What End of day says once it has ended the open batch.
END_OF_DAY_ENDED = (
    "End of day ended the open batch, so that what is left of it is uploaded and it is recorded as complete. "
    "Uploading finishes by itself, also after this page is closed."
)
