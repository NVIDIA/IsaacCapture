<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Upload

A station can upload its finished recordings to a remote storage that speaks the S3 protocol. The page's
**Upload** tab (Settings, then Upload) sets it up and shows what has left the station, what waits and what to
do when it stops. Uploading runs in the backend, so it carries on while the station's services run, also after
the page is closed.

Three things were put first when this was built, in this order:

1. Nothing about the storage can leak: not its address, bucket or folders, and not the key. None of them is in
   this repository, in a log, in a report, in a recording, or on the page once it is saved.
2. It is easy for the operator: set up once, then one switch.
3. The mechanism is simple.

This guide is for the operator first, then for whoever brings upload up on a new station
([Station checklist](#station-checklist)), then for whoever maintains the code
([For maintainers](#for-maintainers)). What has not been tried against a real storage is listed under
[Not yet verified](#not-yet-verified). Every example here uses names reserved for documentation
(`storage.example.com`, `example-bucket`); the real ones belong to a station and to nobody who reads this
repository.

## For operators

### What you see

- **In the header of the page**, upload's one line: a shape and a few words. Press it to open the Upload tab.

  | The line | What it means |
  | --- | --- |
  | Upload not set up | Nothing leaves this station. Recording works as before. |
  | Upload off: 2 batches waiting | Set up, but "Upload automatically" is off. Press Upload now when you want them sent. |
  | Upload: 2 batches waiting | The switch is on and they are about to be sent. |
  | Uploading: 22 of 38 takes | A batch is being sent. You can keep recording. |
  | Upload paused while recording | A take is being recorded, so uploading waits. It carries on by itself. |
  | Upload paused | Someone pressed Pause uploading. |
  | Upload: trying again | The storage did not answer or was busy. Nothing to do. |
  | Upload stopped: trying again at 14:35 | The tries ran out because the network or the storage is down for now. The station tries again by itself at that time: the wait starts at about 5 minutes and grows with each stop in a row, up to 30. Nothing to do. |
  | Upload: waiting for the storage | An earlier request is still unanswered; nothing new is sent until it is. Nothing to do. |
  | Upload: testing the connection | A connection test is running. |
  | Upload waiting: no access key | There is no key on this station. Enter one. |
  | Upload waiting: access key run out | The key had an end date and it has passed. Enter a new one. |
  | Upload needs attention | Something has to be done. Open the tab: it says what, in order. |
  | Upload needs attention: 3 takes held | Everything else is uploaded, and three takes are held because a file in them cannot be sent as it is. Open the tab: it says what to do. |
  | Uploading: 22 of 38 takes; 2 takes held | The line of whatever is going on, ending with the takes that are held meanwhile. |
  | Upload needs attention: 1 take set aside | Everything else is uploaded, and one take is set aside because a file in it could not be read or kept arriving damaged. It is tried again by itself. Open the tab: it says what to do. |
  | Upload: 1 batch held back | Nothing else waits, and someone holds a batch back. It is not uploaded until it is released on the Upload tab. |
  | Upload off: 2 batches waiting; 1 batch held back | The line of whatever is going on, ending with the batches that are held back meanwhile. |
  | Upload up to date | Every finished batch, and every take of the open batch that is saved and checked, is uploaded, and none is held back. Takes of a practice batch are never uploaded and do not count as waiting. |

- **The Upload tab.** At the top, one sentence that says where upload stands, a line under it, the steps to
  take when something is wrong, and the buttons that apply. Under it: the last connection test, the "Upload
  automatically" switch, the batches, and the set-up (where recordings go, the access key, the connection).
- **End of day** has an Upload card with the same batches, and each take's row says whether it was uploaded.

The page never shows where recordings go or any part of the key. Once saved, it says only that they are set,
when, and by whom. To correct a value you type it again.

### Setting upload up

Once for each station, at the station computer itself: open the page in a browser **on the station computer, at
its own address** (`http://localhost:<port>` or `http://127.0.0.1:<port>`, with the port the launcher prints).
From another device, or through any other address, also one like `http://0.0.0.0:<port>` on the station
computer itself, the page shows upload but will not open the form, and says why: a key typed elsewhere would
cross the network.

You need two things from your team:

- **The storage settings file.** One file for all stations. It holds the storage's address, the bucket and three
  folders (for kept takes, for their time-aligned copies, for flagged and quarantined takes), and whatever else
  the storage needs. It holds no key. Its form is shown under [The settings file](#the-settings-file).
- **An access key.** Two parts, the Access key ID and the Secret key. A key that runs out after some hours or
  days comes with a third part, the Session token. Ask for a key that can only upload, and for one that runs
  out if your storage offers them.

Then, in Settings, Upload:

1. Press **Set up upload**. The buttons that open the form are held while a take is being recorded, and the tab
   says so: set upload up between takes. A form that is already open stays open when a take starts.
2. Press **Import settings file** and choose the file. **What the file sets is not shown.** Each box the file
   sets stays empty and says "Set by the settings file.", so the storage's address and folders are never on the
   screen, and a camera pointed at it films none of them. Type in a box only to use another value than the
   file's; what you type is shown while you type. You can also type everything by hand. If your organisation
   signs its own certificates and the file does not carry its certificate authority, open **More settings** and
   choose that file. A file that holds anything named like a key is refused by the page, and nothing of it is
   read in: take the key out of the file.
3. Paste the two parts of the key. They show as dots, and the page offers no way to show, copy or cut them. The
   browser should not offer to save or remember them; if it does, choose Never and tell your team.
4. Press **Save and test**. The settings are saved to this computer, the key is handed to the station, and the
   connection test runs. The station keeps the key in this computer's keychain, or in memory on a computer with
   no keychain it can use; the Access key row says which.

If the station refuses a setting, the form names the box and keeps what you typed for the settings. The key's
boxes are emptied each time that happens, and the form says so: paste the key again before you save. If the
station refuses the settings file itself, the form drops the file: import it again once it is corrected.

**What protects the key.** The station writes it to no file of its own, no log, report or recording, and never
sends it back to the page. In a keychain, other users of this computer cannot read it. **What does not.**
Anyone using this computer under this login can upload with the key, and a program run under this login could
read it. That is why an upload-only key is the right kind.

One station login has one destination and one key, used for every take recorded there.

**When the destination is corrected** (the storage, the bucket or a folder), what follows goes to the new place,
and what is finished stays where it went:

- A take that was uploaded whole is not sent again. It lies where the settings pointed when it was uploaded.
  The Upload tab says so under "what goes where"; it does not list which takes lie at an earlier destination:
  the record of what was uploaded says what left this station, not where it lies now. To send a batch again to the new place, stop the backend, remove that batch's
  record (`.egocap/uploads/<session>.json` under the recording output) and start it again: a batch with no
  record is one whose takes all wait.
- A take that was part-way is sent to the new place whole, from its first file. What it had sent is recorded for
  the destination it was sent to and counts for no other, so a take is never recorded as uploaded with only part
  of it at the new place. The files beside the takes (a batch's `config.yaml` and the like) go again in the same
  way, with the next take of their batch that is sent.
- Upload records written before progress named its destination are still read. A take they call uploaded stays
  uploaded; files they list as sent part-way, and files beside the takes, are sent once more, since nothing says
  where they lie.

### The connection test

Nothing is uploaded until the test has passed with the settings and the key that are in force. It makes the
checks below, in order (the folder for time-aligned copies is checked only where one is set), and sends only
test files: a file of about 6 MB in parts to the folder for kept takes, and one of 1 KB to each folder, in a new
`.upload-check/<random name>/` area every time. A key that may remove files takes them away at the end of a test,
whether it ran through or failed after it had written. An upload-only key cannot, so with such a key every test
leaves behind what it wrote, about 6 MB for one that ran through; so does a test that ended because the storage
stopped answering.

- **Reaching the storage:** the settings are where they belong; the address answers; the connection is secure;
  this computer's clock agrees with the storage's; the storage accepts the key.
- **Writing to the storage:** a test file to each folder; a large file sent in parts; a damaged file is refused;
  an upload stopped part-way leaves nothing behind; what the key may do; the speed.

When a check fails, the tab says what failed and what to check, in order. In short:

| The tab says | What to do |
| --- | --- |
| The remote storage could not be reached | Check this computer's network, then the address (Change settings), then whether a proxy is needed (More settings). |
| The storage's certificate could not be verified | Check the address. If your organisation signs its own certificates, choose its certificate authority file. This check cannot be skipped. |
| This computer's clock is ... off | Switch on setting the time automatically, then test again. |
| The storage does not know this access key | Press Replace key and paste both parts again. It was tried once and is not tried again until you do. |
| The storage knows this key, but refused the request | Paste the secret key again. If it is refused again, import the settings file again. |
| This key may not write to the folder for ... | Check that folder's name, or ask for the key to be allowed to upload there too. Every folder that is set must be writable. |
| The storage has no bucket of the name that is set | Enter the bucket's name again, or import the settings file. |
| The folder for this station's storage settings is ... | Whoever installed the station moves this login's configuration folder; see the [Station checklist](#station-checklist). |
| Upload could not start on this station | Recording is not affected. The station's log says what failed; once that is put right, upload starts again with the station's services. |

**Copy the test report** gives the whole result as text. It holds no address, folder name or key, so it is safe
to send to whoever helps you.

### Uploading

- **Upload automatically** is one switch for the station computer, off until someone switches it on. On, each
  take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the
  rest of it is uploaded too. Off, nothing leaves the station until you press **Upload now**. The switch is switched on at the station computer; it can be switched
  off from any device.
- **A take is uploaded once it is saved and checked**, while its batch is still open: in the gaps between
  takes, so a long batch reaches the storage take by take. Only a take whose outcome is final goes (kept,
  flagged or quarantined); the take being recorded, one whose checks still run and one waiting to be recovered
  or discarded do not. The open batch's row says how far it is ("Open since 10:55. 2 of 3 takes uploaded. ...").
  Only the batch this station's own recorder has open is sent so; one that another recorder has open waits for
  its end.
- **A batch is complete at the storage once it has ended**: when you press New batch, change the station, or
  save the day's report at End of day with the switch on. Then what is left of it is sent, and last its own
  record, which says it is whole. A batch that has just ended is listed as "not open on this station" for a
  few seconds, while the station makes sure no recorder is still writing it.
- **A take that was uploaded stays at the storage.** A saved take cannot be discarded afterwards, and its
  outcome does not change. A task corrected at End of day, which is possible only once the batch has ended,
  sends the take again under the new task; the copy under the old task stays, since the upload key may not
  delete, and the batch's record names it as superseded.
- **Everything not yet uploaded is sent, oldest batch first**, also batches of earlier days; the open batch
  comes last.
- **Uploading waits while a take is being recorded** and carries on by itself when the take ends. There is no
  setting for this. It waits from the moment Record is pressed, also through the seconds in which the station
  looks up the operator's glove calibration and starts capture again for it, and it carries on at once when
  the take is refused or held. A calibration tool's take holds it the same way.
- **Pause uploading** stops it at once, until you press **Carry on**, which takes up what was being sent. If
  nothing was being sent and the switch is off, Carry on only lifts the pause, and the tab says to press Upload
  now after it.
- **Upload now is for what waits when you press it.** If the station stops being ready before it is done (the
  key is forgotten or replaced, the settings change, a test fails), press Upload now again once it is ready.
  With the switch on, uploading carries on by itself.

What goes where:

| A take that is | Is uploaded to |
| --- | --- |
| Kept | The folder for kept takes |
| Kept, and time-aligned | Its aligned copy goes to the folder for time-aligned copies |
| Flagged, or quarantined | The folder for flagged and quarantined takes |
| Pending | Nowhere until it is recovered or discarded |
| Rejected, or discarded | Nowhere |
| A calibration take | Nowhere |
| Recorded in a practice batch | Nowhere |
| Recorded with mock capture | Nowhere |
| A corrected (rectified) copy of a take | Nowhere |

A kept take whose time alignment failed or was refused has no aligned copy, and is uploaded without one: its
batch still reads "Uploaded". While a listed batch holds such takes the tab says how many under its state
("2 kept takes have no time-aligned copy, so they are uploaded without one."), and End of day's Alignment
column says which and why, with **Align again** on each; see
[Time-aligned copies](README.md#time-aligned-copies). A copy made after its take was uploaded is uploaded then.
While the station has time alignment switched off (Settings, Devices), the tab says so instead of pointing at a
fault: "Time alignment is switched off in Settings: 3 kept takes have no time-aligned copy, and they are uploaded
without one."

A take recorded with mock capture stays on the station. While the station records from mock capture the tab
says so, and a batch of nothing but such takes is listed as "Mock capture".

### Holding a batch back

Upload sends every batch. To keep one back, for example a batch someone is to look at first, hold it:

- **Hold back** is a button on each batch's row in the Upload tab; on a batch that is held it reads **Release**.
  Any batch that has, or may come to have, takes to upload can be held, the open one too. A practice batch and
  a batch of mock capture have no button, also while they are open and before their first take: nothing of them
  is uploaded anyway, and the station refuses to hold one. The buttons work from any device.
- **A batch that is held back is uploaded by nothing**: not by "Upload automatically", Upload now or Retry now,
  not after the station's services were restarted, and not when a label of it is corrected. Its row reads
  "Held back", and End of day's Upload column reads "Held back: not uploaded until its batch is released" for
  each of its takes that is not uploaded.
- **What was uploaded before stays uploaded.** A hold stops what has not gone yet. If a take of the batch is
  being sent when you press Hold back, that take is finished, with the batch's own files beside it, and
  nothing after it is started. Its time-aligned copy is not sent until the batch is released. Takes that went
  before a pause, a stop or a restart are not left without the batch's own files either: when uploading
  carries on, those files are sent for them once, though the batch is held, and only to where those takes
  are. With "Upload automatically" off they wait for a press: the tab then says so and offers Upload now. A
  file of the batch that changes while it is held is not sent again until the release.
- **Release** makes it a batch like every other: it is uploaded with the next run, by the switch or by Upload
  now, and only what had not been uploaded is sent.
- **A hold is never left unsaid.** While other batches wait or are sent, the header's line ends with
  "; 1 batch held back" and the tab, and End of day's Upload card, show a notice ("1 batch is held back on
  this station: no more takes of it are uploaded until released."). When nothing else is left to send, the station does not say
  "up to date": the header says "Upload: 1 batch held back" and the tab's state line says the same. A batch of
  an earlier day stays on the list for as long as it is held back.
- **An open batch that is held back is not ended by End of day.** Saving the day's report ends the open batch
  so that the rest of it is uploaded; ending one that is held back would send nothing, so it is left as it is. It stays
  open, so the takes recorded the next day go into it and are held back with it. End of day says so before the
  report is saved and again after ("The open batch is held back, so End of day leaves it open: ..."). To keep
  the hold to the takes the batch has now, start a new batch before recording more, or release it first.
- **The hold is written to the recordings disk**, so it lasts through a restart. If the station cannot write
  it, it refuses to hold the batch and says so ("The batch could not be held back: ..."): no hold was written. If it cannot remove it, it refuses to release the batch and says so: the
  batch then stays held back. Either answer is given by what the disk holds after the attempt, so the page
  never says one thing while the disk says another. A hold the station cannot look at counts as one that is
  there: if the folder that keeps the holds cannot be looked into, every batch reads "Held back" and nothing is
  uploaded. The tab and End of day's Upload card then show a notice of their own ("This station cannot read
  which batches are held back."), which points at the recordings disk; uploading carries on once the folder
  can be read again.

### Practice batches

A practice batch is for takes that are not data: a new operator learning the station, a rehearsal of a task, a
trial of a new set-up. It is recorded with the real devices and is like any other batch in every way but one:
**nothing of it ever leaves the station.**

- **Start one** on the recording page with **New practice batch**, beside New batch. The batch that was open
  ends, as with New batch. What a batch is, is chosen as it starts and cannot be changed afterwards. If the
  station cannot note the practice batch on its recordings disk, it refuses to start one and says so: the
  batch is then still a real batch, and the page does not say practice.
- **While it lasts** the recording page shows a standing mark, "Practice batch", above the Record button and
  beside the recording state at the top, all the time, so that nobody records real data into it by mistake.
  The batch's count reads "Practice takes saved". **New batch** and the `r` key start another practice batch.
- **Every take recorded in it** is marked as practice in its own record when it starts. It is recorded,
  checked, kept, flagged or rejected like a real take, so that practice shows what a real take would have
  shown. It is not time-aligned: no aligned copy is made of a practice take, End of day's Alignment column
  reads "Not needed" for it, and it has no **Align again**; see
  [Time-aligned copies](README.md#time-aligned-copies). The mark cannot be taken off: a practice take never becomes data, and a take
  recorded in a real batch cannot be made a practice take afterwards.
- **Practice lasts until you end it on purpose.** Press **End practice** in the mark. The page asks "End
  practice? Takes recorded from now on are data: they are uploaded like every other take.", and only **End
  practice and record data** ends it; **Stay in practice** changes nothing. Nothing else ends practice: not
  New batch or the `r` key, not a batch the station ends by itself (a change of station, new glove
  calibration files), not End of day, not a restart of the station's services, and not a page that was open
  since before an update. A station left in practice in the evening is in practice the next morning, with
  its mark on the page. If the station cannot remove its note of practice from the recordings disk, it
  refuses to end practice and says so.
- **Upload.** A practice take is never uploaded, by Upload now, by "Upload automatically", by a retry or after
  the destination was changed. The Upload tab says how many practice takes are held back, lists the batch as
  "Practice", and the day's report says "Practice: never uploaded" for each. End of day leaves an open practice
  batch open, since nothing of it is to be sent.
- **The day's counts.** End of day lists practice takes in their batch, each with what became of it and the
  word "Practice", and counts them in a tile of their own. They are in none of the day's other counts, and
  their time is not in the hours of data the station's daily log records.

If real data was recorded into a practice batch by mistake, it stays on the station: copy it by hand, with
whoever receives the data, and record what is needed again in a real batch.

With a take go the files the recorder itself wrote beside it: its configuration, the batch's metadata and the
calibration files it kept with the batch. Those are the camera calibration files with their statement of how
they came to be, the wrist offsets, the record of how the cameras' pictures were corrected
(`rectification.json`) with the lens files it was built from, and the copy of the operator's glove calibration
the batch was recorded with. A note or any other file someone put in a recording's folder is never sent. The
day's report and notes are never uploaded, and neither is a session's failure log (`errors.jsonl`). Uploading moves and changes nothing on the station: the recordings
stay where they are.

**Corrected copies stay on the station.** A corrected (rectified) copy of a take, written from the Rectification
tool or by the `rectify` command into `<session>_rectified`, is made from a recording and can be made again from
it: it is never uploaded. The time-aligned copies are the only copies that are. A take and its time-aligned
copy are uploaded separately, each whole, so the videos of a kept and aligned take leave the station twice: once
in the folder for kept takes and once in the folder for the copies.

**Takes are filed by task, then by session.** An uploaded take is named `<folder>/<task>/<session>/<take>`, in
each of the three folders (kept, time-aligned copies, flagged). `<session>/<take>` is where the take lies under
the recording output, so for a take filed into a studio's group it is `<studio>/<group>/<take>`, and for a
quarantined one `_quarantine/<session>/<take>`. The task is the take's own, as the day's report shows it. A
session whose takes have several tasks appears under each of those tasks, holding only that task's takes there,
with the session's own files (its configuration, the calibration files) beside them under every one. Those
files go under a task only once a take of the session is uploaded there: a task whose takes are still held
back, held or set aside has nothing of the session until one of them arrives.

`<task>` is one folder name made from the task as it was typed:

- Letters, digits, `.`, `_` and `-` (ASCII) stay. Every run of anything else (a space, a slash, an accent, a
  control character) becomes one `_`. Dots, underscores and hyphens at either end are dropped, so the name never
  begins with a dot and cannot be `.upload-records` or `.upload-check`. What is left is cut to 80 characters.
- A task that is already exactly such a name is its own folder: `stack_blocks` is filed under `stack_blocks`.
- Any other task gets `-` and the first 8 digits of the SHA-256 of the task as typed: `Stack the blocks.` is
  filed under `Stack_the_blocks-` and 8 digits. So does a task that already ends in `-` and 8 such digits. Two
  tasks that differ at all (a capital, a space, a full stop) are therefore two folders. Two tasks would share
  one only if they clean to the same words and their digits agree as well; their takes would then lie side by
  side in that folder, each still under its own session and take name, and nothing would be written over.
- A task of which nothing is left after that (one written in another script, such as Chinese or Cyrillic, or
  of marks only) is filed under `task-` and the 8 digits of its own SHA-256, so each such task still has a
  folder of its own. The folder's name does not show the words: the take's own record does.
- Only a take with no task at all, or one of nothing but spaces, is filed under `_no_task`. No task can be
  filed there: a task's own folder never begins with an underscore.

**Takes uploaded before takes were filed by task stay where they are.** They lie at `<folder>/<session>/<take>`,
with no task in the name. They are not moved and not sent again, and the station's records of them read as
before: a batch uploaded then is still complete, and its record at the storage is not sent again. A take of such
a batch that is uploaded from now on (a new take, or one corrected at End of day) goes under its task, beside
the old ones. A take that was part-way then is sent whole under its task; the files of it that had arrived
stay under the old name, with no record that calls them a take. A build from before this change does not know
the new names: after a rollback it sends the files beside a batch's takes to the old place again, and the
batch's record in the old form. For a batch with takes filed by task that record then names places where
those takes do not lie, so do not go back to such a build on a station that has uploaded since. Nothing is
removed by it: the takes and each take's own record stay under their task, and those say what is there.

**Two stations may share a folder.** No station is in a take's name. A session's name holds the second it was
started and a random part, so two stations that upload into the same folder do not write to each other's names.

**A corrected label is sent again.** When a take's task or a session's studio is corrected at End of day, the
takes it changed are uploaded again with their time-aligned copies, whether they had been uploaded or were
being sent at that moment. A session is not uploaded while a correction is being written into it.

**A corrected task moves nothing at the storage.** The take is sent again under the folder of the task it was
corrected to, with the session's files beside it there. The copy that was uploaded before stays under the
earlier task, with its record: an upload-only key cannot remove it, and the station does not try. It is not
left unsaid: the batch's record lists the take under its new name and names the earlier copy under
`superseded` (see [The batch's record](#the-batchs-record)), and the station's own record keeps where it was
sent. Whoever reads the data goes by the batch's record, or removes the copies it names.

**A take that is held.** A take is held when one of its files cannot be sent as it is: a file that also has a
name somewhere else (a hard link), or a file or folder with a control character in its name. The recorder never
writes such files itself; the usual cause is a backup tool that works inside the recordings and makes its
snapshots with hard links. The second names upload knows are the station's own: when a kept take is
time-aligned, its videos are not copied into the aligned copy but linked, first where the copy is being
built and then in the copy, and such a take and its copy are uploaded like any other, also while the copy
is being made. The other takes are uploaded as usual, and a held take is never left unsaid:

- **While other takes wait or are being sent**, the header's line ends with "; 2 takes held", the tab shows a
  notice above the state line ("2 takes are held: a file in them cannot be sent as it is."), and so does End of
  day's Upload card.
- **When nothing else is left to send**, the station does not say "up to date": the header says "Upload needs
  attention: 2 takes held" and the tab's state line says the same, with the steps.
- The batch's row ends with "2 takes hold a file that cannot be sent as it is (...): not uploaded until that is
  put right and the station's services are started again.", and the day's report lists each such take as
  "Held: a file in it cannot be sent as it is".

What to do, as the tab lists it: look in this station's log for "a take is held" (each line names a take's
folder and which of the two reasons it is); put it right, by having the backup tool copy instead of link or
keep its copies outside the recordings folder, or by renaming the file or folder with the odd name; then
restart the station's services. The takes are then uploaded. Tell your team, and see the station checklist.

**A take that is set aside.** One take never stops the others. When a file of a take cannot be read from this
computer's disk, a folder inside it cannot be opened (the take is never sent without that folder's files),
a file changes while it is read (a file being cut short), or keeps arriving damaged at the storage
after every try, that take is set aside and uploading carries on with the next take and the next batch. The
same holds for a time-aligned copy, whose take still goes, and for a quarantined take. Nothing pauses and
nothing stops for it, and it is never left unsaid:

- It is said where a held take is: the header's line ends with "; 1 take set aside", or reads "Upload needs
  attention: 1 take set aside" when nothing else is left; the tab and End of day's Upload card say "1 take is
  set aside: a file in it could not be read or kept arriving damaged."; the batch's row says so; and the day's
  report lists the take as "Set aside: a file in it could not be read or sent whole; it is tried again". The
  station never says "up to date" while a take is set aside.
- This station's log names it: "a take is set aside and not uploaded", with the reason and the take's folder.
- **It is tried again by itself**: after five minutes, then after waits twice as long each time, up to half an
  hour, while "Upload automatically" is on. **Upload now** tries every take that is set aside at once. After
  the station's services were restarted each is tried again with the rest. Once its files can be read and
  arrive whole it is uploaded like any other take. Files of it that had arrived are not sent again, except
  when the storage's own listing of the take differed from what was sent: the whole take then goes again.
- **Its batch is not called complete** until it has arrived: the batch's record is not sent. Other batches are
  not affected, and get theirs. When it is the only take of its task in the session, the session's own files
  go under that task when the take does, not before.
- **Several in a row are a stop.** A broken disk or connection would fail every take the same way, and the
  station must not quietly set a whole day aside. So when three different takes, one after the other, are set
  aside with nothing sent between them, for either reason, uploading stops as described under
  [When it stops](#when-it-stops), and the tab says that several takes in a row failed. Those three stay set
  aside. A take and its time-aligned copy count as one take, and a take set aside more than half an hour
  before the next one is not part of the row. **Retry now** tries them again without counting them a second
  time and carries on with the takes behind them: if those go, it was the three takes; if the next three
  fail as well, it stops again.

What to do: look in the log for the take and the reason, check its files and the recordings disk, and press
Upload now. A take whose file is lost for good stays on the station, set aside: tell your team.

**"Waiting for the storage to answer an earlier request."** After a pause, a new key or a test, a request that
was already on its way may still be unanswered. Nothing new is sent until the storage has answered it or the
station has given it up, so that an earlier request cannot arrive after a newer one. Uploading then carries on
by itself; there is nothing to press. With a storage that has stopped answering this can last a few minutes.

### When it stops

- **"Trying again in ... seconds."** The storage was busy or did not answer. The station tries a few times,
  waiting longer each time. Nothing to do.
- **"Uploading stopped: ... Trying again at 14:35."** The tries ran out, and the cause is one that passes by
  itself: this computer has no network, the storage's name cannot be looked up, the storage does not answer in
  time, or it answers that it is busy or down for now. What was uploaded stays uploaded and is not sent again;
  recording is not affected. With "Upload automatically" on, the station tries again by itself: first after
  about five minutes, then after longer waits, up to half an hour, for as long as takes wait. It carries on as
  usual when a try gets through. **Retry now** tries at once. It waits for a take that is being recorded, and
  it does not try while uploading is paused. After the computer slept the try comes later than the time that
  was shown, never earlier, and the tab then says "Trying again shortly".
- **"Uploading stopped: ..."** with "Upload automatically" off. The same causes, on a station that sends only
  when someone presses: nothing is tried again until you press **Retry now**.
- **"Uploading stopped until this is fixed: ..."** Something on this computer or at the storage has to be put
  right first: the list of what was uploaded that cannot be written (a full disk does this), a proxy that
  refuses, an answer the station cannot tell to be passing, one of a session's own files beside its takes
  that cannot be read, or several takes in a row that could not be read from the disk or kept arriving
  damaged. It is never tried again by itself. Follow the steps the tab lists, then press **Retry now**.
- **One take's own files are not a stop.** A single take with a file that cannot be read, or that keeps
  arriving damaged, is set aside and the rest goes on: see "A take that is set aside" above.
- **A refusal** (the key, the signature, a folder that may not be written to, a bucket that is not there, the
  storage's certificate, this computer's clock, the keychain) is not a stop: the tab names it and what to do,
  nothing is tried again by itself, and Upload now is held until the connection test passes again.
- **After the station's services were restarted** a stop is gone: with "Upload automatically" on the station
  tries once more, and stops again if the cause is still there. A refusal is kept across a restart.

### The key

- **Forget key** asks the station to remove the key. The page asks first, and then shows the station's answer:
  the key is forgotten, or, while the keychain cannot be reached, it could not be removed and nothing was
  changed. Where recordings go, the recordings,
  and the list of what was uploaded all stay; the switch stays as it is and carries on once a key is entered.
  Forgetting does not cancel the key at the storage: if someone may have seen or copied it, ask whoever gave it
  to you to cancel it. Forget key works from any device.
- **A key that has run out.** The header says "Upload waiting: access key run out" and the tab says what
  happened. Nothing is lost: what was uploaded stays uploaded and the rest waits on the station. Ask for a fresh
  key, press **Enter the key again** and paste it. The test runs, and uploading carries on.
- **Replace key** enters another key over the one that is there.
- **Changing the storage's address, its certificate authority or the proxy forgets the key.** A key is kept only
  for the storage it was entered for, so it can never be sent to another. The page asks for the key again right
  after such a change.
- **A computer with no keychain.** The page says so: the key is then held in memory and is never written to a
  file. It lasts until the station's services are stopped or the computer is shut down, restarted or logged
  out; after that the page asks for it again.
- **A keychain that cannot be reached.** A keychain can be locked, for instance after the computer woke up or
  when the station's services were started without a desktop login. The tab then says "This computer's keychain
  did not give the access key back". The key is still there and nothing is lost. Unlock the keychain (logging
  out and in again does it) and press Test again. Only if it cannot be unlocked: press Replace key and enter the
  key again; it is then held in memory until the station's services stop. Forget key, and a change of the
  storage's address, are refused while the keychain cannot be reached, and the page says so: the key is never
  said to be removed while it may still be there.
- **"An earlier access key may still be in this computer's keychain."** The tab says this after a key was
  replaced while the keychain could not be reached. That earlier key is not used for anything, and the station
  takes it out by itself as soon as the keychain can be reached; unlocking the keychain lets that happen. Until
  then nothing on the page says that key was removed.
- **The page asks for a key the station already had.** A key belongs to one station record. When the station's
  configuration folder was put back from another day (a restored backup, a copy from another login), the key in
  the keychain is not the one that record was made for: it is not used, it is taken out, and the tab says "The
  key found in this computer's keychain ... was not the one this station had recorded". Enter the key and test
  again. The same happens after the small file `digest-salt` beside the settings was lost or replaced: the tab
  then says "A file upload keeps beside its settings was lost, so the access key was forgotten." No storage
  setting was changed and nothing was sent; enter the key again and test the connection. And once, after an
  update, to a key that was saved by an earlier version of upload. Nothing is lost in any of these.
- **"This station's record of upload could not be read."** Upload's own record (whether a key was entered, the
  last test, the switch) could not be read when the station's services started. The station then runs as if
  nothing had been recorded: the switch is off, and the Access key row says "Not known: this station's record of
  upload could not be read. A key in this computer's keychain is left untouched." The notice goes when the
  record can be read at a later start, or when a key is entered again.
- **A settings file replaced on the disk** by a tool, and not through the page, is noticed: when it names
  another storage the key is forgotten and the page asks for it; when it names the same storage with another
  bucket, region or folder the page asks for a new test.

### From another device

A tablet or another computer can watch uploads, pause them and carry on, press Upload now, hold a batch back
and release it, test the connection, forget the key and switch "Upload automatically" off. It cannot type a key or a storage setting and cannot
switch "Upload automatically" on: the controls stay in place, held, with the reason beside them.

### At the end of the day

Opening End of day changes nothing. **Save report** is what ends the day for upload: with "Upload automatically"
on, saving the report ends the open batch, so that what is left of it is uploaded and it is recorded as
complete at the storage. Before you save, the Upload card says that
saving will do so; afterwards it says that it did. Uploading finishes by itself, also after the page is closed,
for as long as the station's services run: leave the station running until the header says "Upload up to date".
With the switch off, saving ends nothing and sends nothing; press Upload now on the card when you want it sent.
While a take is being recorded the batch cannot be ended: the card says so and offers Try again.

The report's list of takes has an Upload column: "Uploaded" with the time, "Waiting", "Never", "Practice: never
uploaded", "Mock capture: never uploaded" or "Held back: not uploaded until its batch is released". The report says
whether each take was uploaded, never where to, and the report itself is never uploaded.

### The settings file

A JSON file. `egocap_upload_settings` marks it as one; the other names are the settings. Five have no default:
the address, the bucket, the region, and the folders for kept takes and for flagged and quarantined takes.

```json
{
  "egocap_upload_settings": 1,
  "endpoint": "https://storage.example.com",
  "bucket": "example-bucket",
  "region": "region-1",
  "kept_folder": "incoming/station-a",
  "aligned_folder": "aligned/station-a",
  "flagged_folder": "set-aside/station-a"
}
```

| Name | What it is | When left out |
| --- | --- | --- |
| `endpoint` | The storage's address, starting with `https://` | Required |
| `bucket` | The storage's name for where recordings are kept | Required |
| `region` | The region the storage expects in a request | Required |
| `kept_folder` | The folder for kept takes | Required |
| `flagged_folder` | The folder for flagged and quarantined takes. Not the same as another folder, nor inside one | Required |
| `aligned_folder` | The folder for time-aligned copies. Empty: none are uploaded | Empty |
| `addressing_style` | `path` (the bucket in the path) or `virtual` (the bucket in the host name) | `path` |
| `ca_pem` | The text of a certificate authority file, for a storage whose certificate this computer's own list does not vouch for | This computer's list |
| `proxy` | `none`, `system` (this computer's, with its list of hosts reached without a proxy, such as `NO_PROXY`), or a proxy's address | `none` |
| `connect_timeout_s`, `read_timeout_s` | How long to wait to connect, and for an answer, in seconds | 10, 120 |
| `part_size_mb`, `parts_at_once` | The size of each part of a large file in megabytes, and how many are sent at once | 16, 4 |
| `speed_limit_mb_s` | The most megabytes a second to send; 0 is no limit | 0 |
| `attempts` | How many times a failed request is tried before uploading stops | 5 |

A file that holds a key, or a name the station does not know, is refused. This file is handed to stations by
your team and is never put in a source tree: see the next section.

## Station checklist

For whoever brings upload up on a new station. The steps before the first day come first because one of them
can hold recording.

**Before the first day**

1. **The station file names no key and no storage.** Open the station file (`EGOCAP_STATION_CONFIG`). Recording
   is held, with the reason in the backend's log, while the file holds a key named `access_key`,
   `access_key_id`, `secret_key` or `secret_access_key` anywhere in it, or an `upload` section that holds
   anything but `true` or `false`. A station file can sit in a source tree, so neither belongs in it:
   remove the field. Where recordings go and the key are entered on the page.
2. **Takes recorded with mock capture stay on the station.** A take recorded while the capture side serves its
   mock, or replays a recording, is never uploaded. The backend writes that into the take's own record when the take starts, from
   what the capture side says of itself; nothing on the page sets or clears it. The Upload tab says so while the
   station records from mock capture, and lists such a batch as "Mock capture". A take whose record does not
   say where it came from (one recorded before this mark existed, or by a recorder that was not told) is
   treated as a real take and uploaded, so do not set a destination up on a computer that holds old
   demonstration recordings you do not want sent. While such takes are still to send, the Upload tab says how
   many there are and that they are sent as real takes, before it sends them. One case is not known to the
   station: camera pictures arrive from the video sender, which does not say whether it plays made-up frames.
   A mock video sender behind a live capture server gives takes that count as real and are uploaded; do not
   run one on a station that uploads. Takes recorded with the real devices that are not data are recorded in
   a practice batch: see [Practice batches](#practice-batches).
3. **One login for the station.** The destination and the key belong to the login the station's services run
   under. Another login of the same computer has neither, and can be given a key of its own.
4. **The login's configuration folder is in its usual place.** The settings are kept in
   `<XDG_CONFIG_HOME or ~/.config>/egocap/upload/`. Upload refuses that folder when it is inside a source code
   folder, inside the recordings or the calibration directory, reached through a link, or readable by other
   users. If `XDG_CONFIG_HOME` points into a checkout, point it elsewhere.
5. **Nothing makes hard links inside the recordings.** A backup or snapshot tool that works inside the recording
   output and links files instead of copying them (`rsync --link-dest` with its target inside the output, some
   snapshot tools) gives a take's file a second name. Upload holds every such take: it is not sent until the
   extra name is gone and the station's services were started again. Back the recordings up by copying, or to a
   place outside the recording output.
6. **The login's configuration folder is backed up and restored whole, or not at all.** It holds the settings,
   upload's state and the file `digest-salt`. Putting an older copy of it back, or losing `digest-salt`, makes
   the station forget the key: nothing is sent with a key that was entered for another record, and the page
   asks for the key and a new test.
7. **The computer has a keychain the station's login can use.** On a desktop login it usually has. Without one
   the page says so and holds the key in memory: uploading works, and the key is asked for again after every
   restart of the station's services.
8. **Nothing stands between the browser and the page on the station computer.** No reverse proxy or tunnel in
   front of the page unless it adds an `X-Forwarded-For` header to what it passes on. The backend tells the
   station computer from another device by the request itself, and the page checks the address it was opened
   under. What neither can tell apart is a forwarder on the station that hides the other device completely: a
   tunnel through which a far browser opens what it calls `localhost`, or a proxy that adds no forwarding
   header and rewrites the page's address. None may stand in front of the page. The key is typed in a browser
   on the station computer, opened at the loopback address (`http://localhost:<port>`).
9. **The clock is set automatically.** A storage refuses requests from a computer whose clock is off.
10. **You have the settings file and a key** from whoever runs the storage: a key that can only upload, with an
   end date if the storage offers one, and the certificate authority file if the storage's certificate is
   signed by your own organisation.

**Setting it up**

11. On the station computer, open the page at its loopback address, enter the operator name and the control
   token, and open Settings, Upload.
12. Set up upload: import the settings file, paste the key, Save and test. Nothing the file sets appears on
    the screen; each box says "Set by the settings file.".
13. **Check the browser once.** Paste a key once in the station's browser and check that it does not offer to
    save it; if it does, choose Never and report it. The key's boxes are built so that a browser has no reason
    to offer (see [The key's boxes](#the-keys-boxes)), but only the station's own browser, with its own
    settings and extensions, can show that it does not. Check its saved passwords afterwards: none is listed
    for the page.
14. Read the test: every check passes, and "What this key may do" says "Upload only". A key that may also list
    or delete works, and the test says so; ask for an upload-only one.
15. Check that nothing was left behind: the settings file you imported from is not in a source tree, and the key
    is not in a file, a note or a chat.

**The first upload**

16. Record a short batch, end it (New batch), and press **Upload now** with "Upload automatically" still off.
17. Have whoever reads the uploaded data confirm that the takes arrived in the right folders, each under its
    task's name (`<folder>/<task>/<session>/<take>`), and that their
    tools accept what upload adds beside them: a `.upload-records/` area in each folder with one small record
    for each take and one for each batch that arrived whole (`<session>.batch.json`), and a `.upload-check/`
    area with the connection test's files.
18. Switch **Upload automatically** on if the station is to upload by itself.

**Afterwards**

- A key with an end date: note when it ends. The page says when it has run out; nothing is lost meanwhile.
- When the station is retired or its login is handed on: Forget key, and have the key cancelled at the storage.

## For maintainers

### How it works

Upload is a part of the backend: one worker thread of the backend process, with a small pool for the parts of
large files. There is no second process, so the key exists in one memory only.

| Where | What it is |
| --- | --- |
| [`backend/egocap_web/upload_settings.py`](backend/egocap_web/upload_settings.py) | The station settings file: where it may be, what it may hold, who may read it |
| [`upload_keychain.py`](backend/egocap_web/upload_keychain.py) | The secret type and the key store: the operating system's keychain, else this process's memory |
| [`upload_state.py`](backend/egocap_web/upload_state.py) | Upload's own saved state: the switch, the pause, the key's record, the last test |
| [`upload_plan.py`](backend/egocap_web/upload_plan.py) | Which takes of a batch are uploaded and where to, read-only from the recorder's manifests |
| [`upload_ledger.py`](backend/egocap_web/upload_ledger.py) | What was uploaded, outside every session |
| [`upload_hold.py`](backend/egocap_web/upload_hold.py) | Which batches an operator holds back, outside every session |
| [`upload_client.py`](backend/egocap_web/upload_client.py) | The storage client: explicit configuration only, and each kind of failure told apart |
| [`upload_check.py`](backend/egocap_web/upload_check.py) | The connection test |
| [`upload_service.py`](backend/egocap_web/upload_service.py) | The uploader: the worker, the queue, pausing during a take, retries |
| [`upload_status.py`](backend/egocap_web/upload_status.py), [`upload_text.py`](backend/egocap_web/upload_text.py) | The page's one answer and every operator sentence |
| [`upload_routes.py`](backend/egocap_web/upload_routes.py) | The routes; listed in [`backend/README.md`](backend/README.md) |
| [`upload_unavailable.py`](backend/egocap_web/upload_unavailable.py), [`upload_kinds.py`](backend/egocap_web/upload_kinds.py) | The stand-in that answers `unavailable` when the uploader could not start, and the kinds of failure |
| [`frontend/src/`](frontend/src/) | `uploadApi` (the calls), `useUploadStatus` (reading), `UploadTab`, `UploadEntryForm`, `ForgetKeyDialog`, `UploadDayCard`, `uploadParts`, `uploadMarks`; see [`frontend/README.md`](frontend/README.md) |
| [`tools/upload_leak_scan.py`](tools/upload_leak_scan.py) | The leak scan |
| [`tests/support/s3_stand_in.py`](tests/support/s3_stand_in.py) | The storage stand-in every test uses |

What holds everywhere:

- **Which takes, and where.** A take's outcome is the day report's own, so upload and the report cannot
  disagree, and so is its task (`day_report.take_task`). What a task's folder is called has one rule,
  `upload_plan.task_segment`, and a take's name under its folder one maker, `upload_plan.place_under`. The
  station's records know a take by its directory, never by that name, and keep the task's folder beside it:
  what lies where is always read from the record, not worked out again from the take on disk. The task is
  part of a batch's plan, so `takes_changed` makes the plan be read again, and a take is not sent under a
  task read before a correction was reported. A batch has ended when it is not the recorder's open session, its lock is free, and two looks a
  watch time apart found its beat unchanged. Takes are sent of a batch that has ended and of the one this
  backend's own recorder has open (`upload_plan.sends_now`, the one rule; the status goes by the same through
  `BatchRow.sends`). The open one's plan holds only takes whose record says FINALIZED or QUARANTINED, which the
  recorder writes after the take is in its final place and never changes again (a discard refuses such a
  take), so nothing of a take being written, checked or left waiting is read. Its lock is never asked for:
  it is told by its name. A batch another recorder has open, or one not yet seen to have ended, sends nothing;
  the rule is asked again before each batch and, for the open one, before each take, so one the recorder
  lets go of while it is sent finishes the take on its way and then waits for its end to be seen.
  A label correction is refused for the open session, and holds the lock of an ended one while it checks and
  writes, so a session being corrected is not ended to upload; afterwards the correction, of a task or of a studio, hands
  the takes it rewrote to `takes_changed`, and one that failed with a label it could not put back hands over
  every take of the session.
- **A recording is never touched.** Upload reads a session and writes nothing into it or beside it.
- **Only what the recorder wrote is sent.** With a take go the files the recorder itself writes beside the takes
  (its configuration, the root's metadata, the calibration files it preserved). Any other file found there is
  never sent. The preserved files are named by the recorder's own record of them
  (`.recording/calibration_assets.json`), so whatever the application hands a session is sent with it and
  nothing needs listing here: today the station's calibration files, the run's `rectification.json` and lens
  files, and the session's copy of the glove pair. They go under a task's folder once a take of the session
  is uploaded there, also while the batch is open. One the open session gains later is sent by itself; one
  that changed is sent again with the next take, and at the latest before the batch's own record, so what
  lies at the storage is the session's last state once the batch is complete. A folder beside a session is a batch only when it holds the
  recorder's records, so `<session>_rectified` and `_quarantine` are none; a quarantined take is sent from
  where its session's record says it lies.
- **Recording comes first.** The backend tells the worker a few times a second whether a take is coming or
  being recorded; the worker asks before every file and every part, so parts in flight finish and no new one
  starts. The answer is the application's one answer for work in the background
  (`take_holds_background_work` in `app.py`), which the corrected-copy job goes by too: true from the moment a
  take is asked for (`RecordingSessionCoordinator.take_asked_for`), through what the gloves do before it, and
  while it is written. With the same word it says how many takes of the open session still wait for their
  verdict; when that number falls the worker looks at once, and otherwise at its usual look. Nothing else
  watches the open session.
- **Every take says where its capture came from.** The mark is written by the recorder for every take it
  starts, the page's and a calibration tool's alike, and is kept through a recovery.
- **One rule keeps a take on the station.** `upload_plan.stays_on_station` reads a take's own record: a
  practice take (`practice`), or one recorded with mock capture (`synthetic_capture`). It is asked first for
  every take a batch is planned from, and the plan is the one thing every send starts from: Upload now, the
  switch, Retry now, the slow timer after a stop, End of day, a changed destination and a corrected label all
  send what the plan lists and nothing else.
- **Sentences are the backend's.** Every sentence an operator reads is in `upload_text.py` or composed in
  `upload_status.py` from counts, sizes and times. The page shows them as sent and adds button labels, the
  form's own labels and hints, the Forget key question, the notice described under
  [The station computer](#the-station-computer), and a few fixed sentences for what only the page can know (a
  file it would not read, an answer it could not read, a form it closed). The page's own sentences say nothing
  the backend decides: not where a key is kept, not which addresses are taken, not what an unset number comes
  to, and the Forget key question promises no removal. Where the page needs such a sentence it shows the
  backend's (the `memory` notice in the key's part of the form, the `key_left` notice in the question). A sentence quotes nothing the storage or its client library
  said: their text holds the address and the object's name.
- **Failures are told apart by kind**, and a key the storage does not take is tried once, then held until
  another key is entered, also across a restart.

### Where the settings and the key live

| What | Where | Notes |
| --- | --- | --- |
| The destination and client settings | `station-upload.json` in `<XDG_CONFIG_HOME or ~/.config>/egocap/upload/` | Mode 0600 in a 0700 directory, written whole. Refused inside a git checkout (a home directory that is itself one does not count; a checkout below it does), this source tree, the recording output or the calibration directory, through a link, with another owner or an open mode |
| The certificate authority | `storage-ca.pem` beside it | The text the page sent, for the client to read |
| Upload's state | `state.json` beside it | The switch, the pause, when and by whom the key was saved, the last test, and digests that tie the key and the test to the settings they were made for. While a large file is being sent in parts it also names that file |
| The digests' random value | `digest-salt` beside it | A random value of this station's own, private to the login, mixed into every digest, so that the state file alone confirms no guessed address or bucket. It is never in the state file. When it is lost, damaged or not private, a new one is made at the next start: every digest made before is then another's, so the key is forgotten (the state is `key_dropped`, with sentences of its own that say a file beside the settings was lost and that no storage setting was changed) and the last test no longer counts. That is the safe side: the operator enters the key and tests again |
| The access key | The operating system's keychain, one item | Through `keyring`, and only the operating systems' own keychains, by name: `keyring`'s configuration cannot point it at a file store. With no usable keychain, this process's memory. Beside the key the item holds a digest of the server the key was entered for and the id of the station's record, so the item says whose it is. The item's name is the configuration directory's own (`access-key-` and sixteen digits derived from the directory's random value, which they do not give away), and the key's record names its item: two configuration directories of one login neither share an item nor remove each other's |
| What was uploaded | `.egocap/uploads/<session>.json` under the recording output | Private. It names no address, bucket or folder: an uploaded take names the random revision of the settings that were in force, and it, files sent part-way and the batch's own record name their destination by its digest, which without the random value above confirms no guess. A take is known there by its directory under the recording output; the folder its task filed it under is kept with it (`task`), and a record with none is of a take uploaded before takes were filed by task. Where a take that was forgotten to be sent again had been uploaded is kept under `earlier` |
| Which batches are held back | `.egocap/held-batches/<session>` under the recording output | One small private file for each held batch, there for as long as the batch is held. Written whole (beside its place, synced, renamed) and removed at a release; it names nothing but the session |
| On the storage, beside the takes | `.upload-records/` in each folder | One small record for each take, `<task>/<session>/<take>.json`, named as the take is: its name under the folder (`take`), its files' names relative to the take, their sizes and SHA-256. It is what says a take arrived whole. And one for each batch that arrived whole, `<session>.batch.json`: see [The batch's record](#the-batchs-record) |
| On the storage, the test's files | `.upload-check/` in each folder | An upload-only key cannot remove them, so they stay: about 6 MB for each test, in a new area each time |

There is no second place for any of these: no environment variable, command-line flag, station-file field or
default. A station file that holds a storage credential's name (`access_key`, `access_key_id`, `secret_key`,
`secret_access_key`), or an `upload` section that is not a plain yes or no, holds recording until the field is
removed (`station_config.py`). `storage` is an ordinary word there and is accepted in any place and shape.

**A key is used only by the record it was entered for.** A configuration folder put back from another day
(settings and state together) finds a key in the keychain that is not its own: nothing is signed with it, it is
taken out of the keychain, and the page asks for the key again (`key_forgotten`, with a sentence that says
why). The same happens once to a key saved before the item said whose it is, and to one saved under the name
all configuration directories once shared (`access-key`): such an item is not used and is taken out when it is
found, so a key saved earlier is asked for again once. When the state file is absent, or was read and names no
key, while a key is in the keychain, the next start of a station that has upload settings asks the keychain to
take out the key that no record owns. A station that never set upload up is not asked, since asking a locked
keychain can put a question on the screen; a keychain that would not answer is asked again once a minute at
most; while no keychain can be reached at all nothing can be known, and every round looks for one. **A state
file that could not be read** (not readable, not a state, its place refused) **leaves the keychain alone**:
the station runs as if nothing had been recorded, says so in the notice `state_unreadable`, and takes no key
out.

Once a key is held, core files are switched off for the backend process (the soft `RLIMIT_CORE` is set to
zero): a core file would hold the key. The price is that a crash of the recorder in the same process leaves no
core file either.

**Every take's record is written as schema version 6**, on every station, whether or not upload is set up: the
record now says whether the take's capture was synthetic (`synthetic_capture`). A build from before this change
reads versions up to 5 and refuses a version 6 record, so after a rollback to such a build the takes recorded
meanwhile cannot be read back by it (listed, recovered, checked) until the newer build runs again.

### The batch's record

A take's record says that one take arrived whole. Nothing in it says whether more takes of its batch are still
to come. The batch's own record does: `<folder>/.upload-records/<session>.batch.json`, written to every folder
something of the batch lies in, with the same content in each. It is one record for the batch, whatever
tasks its takes are filed under. A take's record is named after the take, which always lies inside a task's
folder and a session or a group, so no take's record lies directly in `.upload-records/` and none can have
this name.

```json
{
  "egocap_batch_complete": 1,
  "batch": "session_20260102-081500_abc123",
  "uploaded": [
    {
      "take": "stack_blocks/session_20260102-081500_abc123/episode_0",
      "task": "stack_blocks",
      "episode": "session_20260102-081500_abc123/episode_0",
      "outcome": "kept",
      "files": 3,
      "bytes": 2104,
      "record_sha256": "<SHA-256 of the take's own record>",
      "aligned_copy": {"files": 3, "bytes": 1080, "record_sha256": "<SHA-256 of the copy's record>"}
    }
  ],
  "counts": {"takes": 2, "uploaded": {"kept": 1}, "not_sent": {"rejected": 1}, "aligned_copies": 1}
}
```

- **What it holds.** Under `uploaded`, each take of the batch that was sent: its name under the folder
  (`take`: the task's folder, then the session and the take), that task's folder by itself (`task`; absent
  for a take uploaded before takes were filed by task, whose `take` has no task in it), the take as the
  recorder knows it (`episode`), what became of it (`outcome`: `kept`, `flagged` or `quarantined`, which says which folder it is
  in), its files and bytes, and the SHA-256 of its own record in `.upload-records/`; with `aligned_copy` when
  its time-aligned copy was sent too. Under `counts`, how many takes the batch has, how many were uploaded by
  outcome, how many copies, and how many stay on the station by why (`rejected`, `discarded`, `calibration`,
  `mock`, `practice`). Of a take that stays on the station the record holds that count and nothing else: no
  name of it leaves the station.
- **When it appears.** Never while the batch is open, whatever of it is at the storage
  (`UploadService._still_open`). Once the batch has ended and every take and copy of it that is to be sent is recorded as
  uploaded to the destination in force. It is sent last, after every take's record and the files beside the
  takes. A batch is not called complete while a take of it waits, is part-way, is pending (it may still be
  recovered), is held, is set aside (a copy too), or is missing (its data is not where the recorder's record says) without having been
  uploaded; nor while a time-aligned copy is held or one of its records cannot be read. A batch with a take
  that is missing for good never gets a record. A batch nothing of which is sent has none either: a practice
  batch, one recorded with mock capture, one whose takes were all rejected.
- **It waits for the copies still to be made.** Where time-aligned copies are uploaded and the station aligns
  by itself (it has an aligner, and the switch in Settings is on, or cannot be read), a kept take that has no
  copy yet keeps the record back until the copy is uploaded, or until the aligner refused the take or failed
  on it with no further try of its own to come: while it still tries a failed take again by itself, the
  record waits. A take the aligner passes by holds nothing: one recorded without the timing it goes by, or
  with alignment switched off. While only a copy is awaited nothing waits to be uploaded, and the page says
  so.
- **A batch held back gets none.** While a batch is held back its record is not sent, also when every take of
  it is uploaded, and the batch does not count as waiting; released, it gets its record with the next run.
- **What a reader may rely on.** Where the record is, every take it lists under `uploaded` was at the storage
  whole when the record was written, with the files beside its group, and the station then knew of no other
  take or copy of that batch still to send and of no copy the aligner still owed it. Each `record_sha256`
  lets a reader check that the record agrees with the take records it lists, and nothing more: matching
  digests do not prove that the record is the newest one, or that no further object will arrive. A copy can
  still come later: of a take the aligner gave up and is asked for again or takes up at its next start, or
  after alignment is switched on. So can a correction, and while one is under way a reader may briefly see a stale record, also a newer
  one in one folder than in another: see below.
- **What holds the record back besides the takes.** The files beside the takes of every group the batch has
  at the storage must be noted as sent; they are sent again, without their takes, while the group's directory
  is on the station, and a group whose directory is gone before its files were sent leaves the batch without
  a record. A time-aligned copy that is on the station and not at the storage holds the record back too, also
  the copy of a take whose own data was removed: such a copy is not uploaded, since only takes the plan lists
  are sent, so that batch gets no record until the copy is removed or its take is back. What only the disk
  decides is asked of it again at every look, so neither needs a restart.
- **An uploaded take stays listed.** The list is made from the station's record of what it uploaded, not from
  the recordings disk. A take whose data was removed from the station after it was uploaded stays in the
  record as it was sent, and the record is not sent again for it.
- **It is sent again when what it says changed.** A label corrected at End of day sends the corrected takes
  again, and the batch's record after them. A time-aligned copy made after its take was uploaded does the
  same, while the destination is still the one the batch's takes went to. An upload-only key cannot remove the
  earlier record, so between the first corrected take and the new record the storage holds the earlier one:
  its `record_sha256` of a corrected take then differs from that take's record. A correction of a take that
  was never sent changes nothing at the storage and sends no record.
- **A take sent again under another task names the copy it left.** Such a take is listed once, under its new
  name, with `superseded`: the names under the same folder at which an earlier sending of it still lies (its
  `aligned_copy` has a `superseded` of its own for the folder of the copies). Those copies and their take
  records are not removed by the station; a reader leaves them out. A take sent again under the same name
  wrote over itself and supersedes nothing. A take that was only part-way under the earlier task left files
  there and no take record, and is not named.
- **A changed destination.** A batch is called complete at one destination, and the destination is everything
  that decides where data goes: the storage, the bucket and each folder, also a folder for time-aligned copies
  that is added or taken away. Takes that were uploaded whole are not sent again after such a change, so a
  batch whose takes lie at the earlier destination gets no record at the new one, and its record at the
  earlier one is not brought up to date: a copy made afterwards is uploaded to the new place with no record
  that says so. The same holds after the file `digest-salt` was lost, since the station then no longer
  recognises the destination its takes went to.
- **Batches uploaded before this record existed get none.** Their takes do not say where they lie, and the
  station does not guess.
- **On the station.** What was sent is kept in the batch's upload record (`complete`: the content's digest, the
  destination's digest, the folders), so it is sent once, and a station stopped between the last take and the
  record sends it at the next run. A correction of a take it lists forgets it; when that cannot be written to
  the disk, the station writes it at a later round, so that a restart does not bring the record back. It is
  sent by the same worker and the same rules as a take: after a passing test, with the switch on or after a
  press, not while a take is recorded, and a failure stops or holds uploading as any other does. Before each
  folder's request the station looks again: a correction, a recorder that reopened the batch or a record
  written into it since ends the sending, and the batch is planned anew.
- **On the page.** A record that is due counts as something waiting, in the words a take's would: the batch is
  listed as waiting, the header says "Upload: 1 batch waiting" (or "Upload off: ...", with Upload now), and
  never "Upload up to date" before the record is at the storage. With nothing but records to send the state
  line names no take and no size: "1 batch is waiting to be uploaded."

### Where a typed value goes

| Step | Where it is | What proves it goes no further |
| --- | --- | --- |
| Typed into the form | The form's own boxes, which are not controlled by React state and have no `name`; a chosen certificate authority file's text in a ref of the open form | `frontend/src/uploadNothingKept.test.tsx`: markers in every box and both files, then a search of the whole document with its attributes, every field, web storage, the address, cookies and what was logged, after a save, a cancel, Escape, a refusal, a 403, a status that says another device, a changed control token, an error while the tab is drawn, a change of tab and closing the dialog |
| Imported from the settings file | A ref of the open form and nowhere else: no box, no text, no attribute. Each box the file sets says "Set by the settings file."; a typed value replaces the file's for that box. A file with anything named like a key (the backend's words: `key`, `secret`, `token`, `password`, `credential`) in a name that is not a setting's, at any depth, is refused before anything is kept; a file larger than the backend takes is not read | The same tests ("what a settings file holds") search the page while the form is still open; `UploadEntryForm.test.tsx`; `uploadApi.test.ts` |
| Sent | The body of `PUT /api/upload/settings` or `PUT /api/upload/key`, once, with `cache: "no-store"` and `redirect: "error"`; never while the newest read of the status failed, and nothing more once the form has left the page | The same tests, through the page's own calls over a stubbed `fetch`: no address, header or other request holds a marker |
| A refusal | The backend's sentence and the name of the field; never the value. The field is looked up in the form's own table of boxes, never put in a selector. After a refused settings save the key's boxes are emptied; after a refusal of the file itself what was imported is dropped; after a 403 everything is emptied and the form closes | `uploadApi.test.ts`; `UploadEntryForm.test.tsx`; `tests/backend/test_upload_routes.py` |
| An answer the page cannot read | One fixed sentence (`UPLOAD_UNREADABLE_ANSWER`) for an answer of 200 that is not JSON or not a status, and `UPLOAD_NOT_REACHED` for any error neither the backend nor the page worded (`uploadFailure`): a reader's or a browser's own message is never shown, since it can quote what it was given | `uploadApi.test.ts`; `uploadNothingKept.test.tsx` |
| An error while the tab is drawn | `UploadBoundary` puts one fixed sentence in the tab's place; the form leaves the page, which empties every box | `uploadParts.test.tsx`; `uploadNothingKept.test.tsx` |
| In the backend | See the module docstrings | `tests/backend/test_upload_canary.py` plants markers and searches every reply, every log line, every file under the recordings and the configuration directory, the process's arguments and the environment |

### The station computer

A key and a storage setting are typed at the station computer's own page only, and "Upload automatically" is
switched on there only. The backend decides from the request itself (`upload_routes.station_problem`): a
loopback peer address, no header a proxy adds, a loopback `Host`, no cross-site mark, and a page that says it
is open at the same loopback host and port as the request's own `Host` (its `Origin`, else its `Referer`), so a
page of another service on the station computer does not count; the three requests that enter something must
carry an `Origin`, which a browser always sends with them. The answer's `at_station` tells the page, with a
notice that says why when it is false: `remote` for another device, `address` for the station computer's own
browser at an address that does not name it. `auto.held` is the sentence for the switch.

The page has a check of its own on top (`uploadParts.typedHere`): it offers the form only when the backend says
`at_station` **and** the page was opened under `localhost`, `127.0.0.1` or `[::1]`. Behind a forwarder that adds
no header the backend cannot tell a far device from the station, and a key typed there would already have
crossed the network by the time a route refused it. So the rule for a deployment is: no proxy or tunnel in
front of the page unless it adds `X-Forwarded-For`, and a key is typed in a browser on the station computer
opened at the loopback address. What remains untold is a forwarder on the station that hides the far device
completely, such as a tunnel through which a far browser opens its own `localhost`.

The form is drawn only while the rule holds. The tab checks it on every status, not only at the click: a status
that says `at_station: false`, a status that is gone (the control token changed or was taken away) and a save
answered with 403 each close the form, which empties every box and what was imported, and the tab says that it
did. A closed form does not come back by itself. While the newest read of the status failed the form is not
opened, and an open one sends nothing until the status is read again; it stays, so that one failed read does
not cost the operator what was typed. While a take is being recorded (`recording` in the status) the form is
not opened; one that is open when a take starts stays.

### The key's boxes

A browser offers to save what it takes for a login or a new password, and that offer would put the storage's
key into the browser's password store, or into an account that syncs it. So the key's boxes are built to look
like neither. They are the page's one box for a secret, which the control token is typed into as well
(`secretBoxProps` in `frontend/src/secretBox.ts`; `keyBox` in `UploadEntryForm.tsx` adds this form's classes):

- They are **text boxes drawn as dots**, not password boxes: `type="text"` with `-webkit-text-security: disc`
  (and the standard `text-security`), set by the style sheet's `.upload-key-box` and again on the box itself.
  A browser's password manager acts on password boxes.
- `autocomplete="off"`, spelling, capitals and correction off, and the opt-out attributes the common manager
  extensions read.
- **No box has a `name`**, and a key box's `id` says nothing of what it holds; the names the backend takes the
  key's parts under are used in the request alone.
- **The form is not a `<form>`** and has no submit button: Save and test is an ordinary button, and Enter in a
  box is handled by the page. With no form submitted, a browser has nothing to take for a login.
- Copying, cutting and dragging out of a key box do nothing; pasting works. That is the page not offering the
  text, not a guarantee: the browser's developer tools can still read a box.
- Where a browser cannot draw the dots (`CSS.supports` says so), the boxes fall back to `type="password"` with
  `autocomplete="one-time-code"`, the one kind of password box a browser does not offer to save. Never
  `new-password` or `current-password`.

The cost: a screen reader may read out characters typed into a text box where it would not for a password
box. A key is pasted, not typed, and the station computer's operator is the one entitled to it.

What was tried: in the installed Chrome, run headless with a throwaway profile, the browser's own log of its
password manager (`chrome://password-manager-internals`) was read while a key was pasted into the form and
saved. For an ordinary sign-up form on the same page's address, submitted as a control, that log says "Form is
a password form", "Decision: ASK the user" and "Show password prompt". For the entry form it parsed no password
form, named none of the form's boxes and reached no decision; the profile's store of saved logins stayed
empty. That is one browser, one version, no extension and no window to show an offer in. An offer to save can
only be ruled out in the station's own browser, which is why the checklist has a step for it.

### The leak scan

[`tools/upload_leak_scan.py`](tools/upload_leak_scan.py) fails when a file of this tree holds what only a
station may hold: an access key ID's shape, a generated-looking value given to a credential's name, an address
with a user and password in it, an object-store address whose bucket is not a placeholder, a web address whose
host reads like a storage endpoint, or a station settings file by its name or its content. Hosts and buckets
reserved for documentation pass. It prints file, line and rule, never the text that matched. A secret written
without quotes is found as well, also with a comment after it or as an item of a list; a value that is plainly a
path is not taken for one: an unquoted secret that happens to have the shape of a path (it begins with `/` and
has two more) is let through, about one generated secret in 1160. The settings file is found by its own names
and copies of them (`station-upload.json`, the spellings with `_`, a space or no separator, a copy mark before
`.json`, a suffix after it), and by how its content begins; a name that merely holds both words is not it.

On a computer that has a station settings file the scan also looks for that file's own host, bucket and
folders. It says only how many times it found them, with no file and no line, so the output never points at
where a station's value stands. A value is looked for only when it is long enough not to be an everyday word
(twelve characters, or eight with a digit or one of `. - _ /` in it), and the run says how many values it left
out for that reason.

One rule can be answered for one line: an address that only reads like a storage endpoint (a public download, a
product's documentation) passes when its line also says `leak-scan: allow-address`. The marker answers that
rule and no other: a credential's shape, an address with a login in it, an object-store address, the settings
file and a station's own value cannot be allowed.

It runs as a pre-commit hook over this tree. The entry is in the repository's `.pre-commit-config.yaml`, among
the local hooks:

```yaml
      - id: egocap-upload-leak-scan
        name: "Ego Capture: nothing shaped like a storage address, key or station settings file"
        entry: python3 examples/egocap/tools/upload_leak_scan.py
        language: system
        files: ^examples/egocap/
        stages: [pre-commit]
```

Run it by hand before a push as well, over the whole tree, untracked and ignored files included:

```bash
python3 tools/upload_leak_scan.py
```

A test or a document that needs an address uses `storage.example.com` and `example-bucket`; a test that needs a
key makes one when it runs. See "Upload values never enter the tree" in [`AGENTS.md`](AGENTS.md).

### Dependencies

| Package | Why | Licence |
| --- | --- | --- |
| `botocore` | The storage client, called operation by operation. Nothing of the environment or of a configuration file reaches it | Apache-2.0 |
| `keyring` | The one library the key reaches the operating system's keychain through | MIT |
| `trustme` (tests only) | A certificate authority made when the tests run, so no key material is in the tree | MIT or Apache-2.0 |

All are in [`pyproject.toml`](pyproject.toml), the two runtime ones as regular dependencies.

### When a key expires, is replaced or is exposed

- **It ran out.** The storage says so, the backend removes the key from the station and the page says "The
  access key has run out". Hand the operator a fresh key; they press Enter the key again. Nothing is uploaded
  twice: the ledger says what arrived.
- **It is replaced on purpose.** Replace key on the page, at the station computer. The old key is overwritten
  in the keychain. Cancel the old one at the storage.
- **It may have been seen or copied.** Cancel it at the storage first: Forget key removes it from the station
  only. Then Forget key, and enter a new one.
- **The storage moves.** Hand out a new settings file. Importing one with another address forgets the key, and
  the page asks for the key again.

### What to know before changing it

- A take recorded exempt from the capture checks is never uploaded: that mark is how a calibration recording is
  known. A calibration take recorded before the mark existed has none, and would be uploaded as a kept take.
- A take recorded while the capture side serves its mock or replays a recording is marked so in its own record
  when it starts (`synthetic_capture` in the take's manifest, set by the recording session from the capture
  side's own report) and is never uploaded, whatever the checks made of it. The page cannot set or clear the
  mark. A take whose record does not say is treated as a real take.
- A take recorded in a practice batch is marked so in its own record when it starts (`practice` in the take's
  manifest, record version 7; an older record has none and reads as not practice). The mark is the batch's:
  the recording coordinator holds whether the batch being recorded is a practice batch
  (`RecordingSessionCoordinator.practice`), changes it only in `new_batch` once the session of the batch
  before is released, and hands it to every take's start. So one recording session holds takes of one kind,
  no command of a take can set or clear it, and nothing rewrites it afterwards. `new_batch(practice=None)`,
  which every rotation that no operator chose uses, keeps what the batch before was, and so does a command
  of the page that names no kind (a page from before practice batches). The page sends `true` from New batch
  while in practice and `false` only from End practice, once its question was answered. A practice batch is
  also noted in a small file under the recording output (`recording_session.PRACTICE_MARKER`), written whole
  (beside its place, synced, renamed) as the batch starts and removed when practice ends, so that a backend
  that starts again goes on in practice; a note that cannot be looked at is taken for one that is there. A
  change of kind whose note cannot be written or removed is refused (`PRACTICE_NOT_NOTED`,
  `PRACTICE_NOT_CLEARED`, each with a sentence in `recording_command.py`), and the kind in memory stays what
  it was: what the page shows and what a restart finds never differ. Only a record that says exactly `false`
  is a real take: any other word there keeps the take on the station, and a record of version 7 that lacks
  the word is refused by `read_manifest` as unreadable, so it is reported and never sent. What counts as practice has one reading,
  `egocap.analytics.day_report.is_practice`, which the day's report and upload both ask.
- A practice take is time-aligned like any kept take. Its aligned copy is never uploaded either: copies are
  sent only for takes the plan lists.
- A batch held back is a fact about the batch, not about a take: it is not in a take's record, so it is no part
  of `stays_on_station` or of the plan. What a send goes by has one reading, `upload_hold.BatchHolds.is_held`, asked of the disk
  and never kept: where the worker lists what waits of each batch (`UploadService._look`, the list every send
  starts from), before every take and copy of a run (`_send_batch`), so that a hold that comes mid-run stops
  the batch after the take in flight, after a hold or a release for its row, and for the day's report
  (`take_states`). A second reading, `is_marked`, is only what a hold is acknowledged by; the two are not one.
  A batch that has takes at this destination while a file beside them has no record of being sent there owes
  that file (`files_owed`, from `_group_files_never_sent`), held or not: a run can end between the last take and
  those files. Both the take's record and the files' name the destination (`sent_to`), and a record that names
  none owes nothing. A batch that is not held then waits like any other. A held one is still visited by a
  send, for those files alone; a file that changed stays held. While only they are sent the state line says
  so, and with the switch off the page offers Upload now for them. A failure there is logged and put off for
  some minutes, so that it never stops the batches behind it; a press tries at once. A look that a hold or
  a release overtakes is made again, a few times at most, and then left for the next wake with nothing sent. A hold or a release (`POST /api/upload/hold`, `/release`) writes the disk,
  reads back what it holds and puts that on the row, one command at a time; when the disk does not say what was
  asked for, the command is refused (`hold_not_noted`, `hold_not_cleared`). A hold whose write failed is
  acknowledged only by a mark that was seen: a folder that cannot be looked into keeps the batch on the station,
  is said in the notice `holds_unreadable` for as long as a listed batch's hold cannot be read, and is not
  taken for a hold that was noted. The status itself reads no disk: it is put together on the
  event loop, from the rows the worker and these two commands keep. Whether the open batch is a practice batch
  or one of mock capture is what the application tells the uploader (`observe`), and such a batch is not held. The status counts held batches apart from what waits (`held_back`: batches and their
  takes not yet uploaded): beside another state the header's line ends with "; n batches held back" and the
  notice `held_back` says it; when nothing else is left the state is `held_back` (never `up_to_date`), with
  `ready` still true. Takes held for a file are said first when both apply.
- A closed batch can still change: a task correction at End of day marks the corrected takes to be sent again.
  A take whose files change while it is being sent is sent again as well; it is not recorded as uploaded until
  what was sent is what is on disk.
- The capture side's report covers what the capture server serves. Camera pictures come from the video sender,
  which does not say whether it plays made-up frames: a mock video sender behind a live capture server gives
  takes that are marked as real and are uploaded. Closing that needs the sender to report it.
- **What the record at the storage vouches for.** The list of a take's files that is uploaded with it holds the
  digest of each file as it was sent. A take is recorded as uploaded only when, after the last file, every file
  is still on disk with the size and time it had when it was sent and no correction was reported meanwhile. A
  file rewritten by something other than the page's correction with the same size and time, or in the instant
  between that check and the write of the record, is not noticed and not sent again: the list vouches for what
  the storage holds, not for what the disk holds afterwards. Files are not read a second time to compare.
- A command that stops a run (Pause, Upload now, a test, a key, a setting) lets go of the request in flight at
  once, and the next send first waits until that request has ended, so an older request never lands after a
  newer one. When the storage stalls, the next send can begin up to one read time-out later. Closing the
  backend waits for nothing, and the connection test runs on a thread of its own for the same reason.
- A press of Upload now is dropped by Forget key, a new key, new settings, a hold, a failed test, and whenever
  the station is found not ready; the test's result speaks for the settings by their revision and by a digest
  of everything that decides where data goes, so a settings file replaced on disk needs a new test.
- When the keychain could not be reached while a key was replaced or dropped, the earlier key may stay in it.
  It is never used, and the uploader takes it out by itself: it asks a keychain that is there and refuses at
  most once a minute, since asking can put a prompt on the screen, and looks for an absent one at every round.
- Started without the storage client's library (by another route than `uv run`), the application starts and
  records, and upload answers `unavailable` (`upload_unavailable.py`, with the kinds of failure in
  `upload_kinds.py`).
- **What is not uploaded from a session written by someone else.** The recorder writes none of these, so they
  mark a session something else touched: a session directory that is a link, or whose own name is hidden or
  holds a control character; a take that holds a hard-linked file or a name with a control character (held
  whole, with its time-aligned copy, counted under `odd` in the row's `never` and said in the row's sentence);
  a file beside the takes that is hard-linked, or named in the session's record under another spelling than the
  directory's own (on a file system that is blind to case). A recordings disk snapshotted with hard links
  (`rsync --link-dest`, some backup tools working inside the output) has its takes held: such tools must copy,
  not link, or work outside the output. Making a hard link needs rights over the linked file. The time
  aligner's second names are the station's own and hold nothing: it links a kept take's videos
  (`aligned_writer._link_or_copy`) under the same name into `<episode>` of a staging directory beside the
  folder of copies (`.<group>_aligned.staging-<pid>-…`, named by `aligned_writer.staging_prefix`), and
  publishes by renaming that into `<group>_aligned/<episode>`. Upload takes a file with more than one name
  for the take's own only when every other name is found at one of those places and is the same file, in
  directories that stand there themselves, not a link standing there (`upload_plan._aligner_names`); with
  a name anywhere else, the take and its copy are held. The names are counted and looked for up to three
  times (`_NAME_LOOKS`) before a take is held, since the aligner's rename moves a name from the one place
  to the other between two looks without changing the count. So a take is sent while its copy is being
  made, and a link the aligner makes during the send does not hold it. Staging that a stopped aligner left behind
  holds nothing either: its link is still the aligner's, and the aligner removes such staging when it stops
  the run, or, once it is a day old, when it next looks for work. A link count of 0
  (a file system that does not count names) is the take's own file. A take none of whose files can be listed
  is held as well ("no file to send"), never recorded as uploaded; one whose directory could not be listed
  at its send is not that, and is set aside and tried again.
- **A held take is never left unsaid.** The status counts held takes apart from what waits (`takes_held`:
  batches and takes). While anything else waits or is sent the state is that one's, the header's line ends
  with "; n takes held" and the notice `takes_held` says it; when nothing else is left the state is
  `takes_held` (never `up_to_date`), with its steps, the header "Upload needs attention: n takes held" and
  `ready` still true, so the switch and Upload now are not held by it. A batch of an earlier day that is
  uploaded but for held takes stays on the list. The station's log names each held take once in a run, one
  line a take: "a take is held and not uploaded (<rule>): <the take's directory>", the rule being "a file with
  a link count above one", "a name with a control character" or "no file to send". The file's other name is
  never looked for or logged.
- **One take's own failure sets it aside.** A failure raised while one take or copy is sent
  (`UploadService._send_tree`) is that take's own when it is a file of it that cannot be read or changes
  under the read, or a folder of it that cannot be listed or a file of it that is there and cannot be
  looked at (`disk`; `take_files` raises for one, since a listing without it would pass for the whole take), or a request that still arrives damaged after every try (`damaged`):
  `_set_aside` notes it in memory, logs "a take is set aside and not uploaded (<reason>): <the take's
  directory>" and the batch's send goes on. Everything else ends the run as before: the ledger that cannot be
  written (`record`), every other kind the storage's client names (no network, busy, parts lost, a refusal),
  and a failure outside a take's own send, which is a session's file beside the takes or the batch's record.
  What is set aside is counted under `aside` in the row's `never`, is no part of the row's takes, and is in
  the status's `takes_held` with the held takes: the state, the notice and the header's line word the two
  apart (`upload_status._held_words`), and offer Upload now for a take set aside. It stays among the batch's
  trees, which is what keeps `_still_open` from calling the batch complete. It is put among what waits again
  when its wait is over (`_aside_wait`: five minutes, doubled up to half an hour) or Upload now was pressed
  since its last try began; a restart forgets the list, so each is simply tried. The row of takes failing
  (`_ASIDE_IN_A_ROW`, three) counts takes set aside for the first time, by location, so a take and its copy
  are one, whichever of the two kinds each failed with; it drops those set aside longer ago than
  `_COME_BACK_CAP_SECONDS`, and is ended by anything that arrives; reaching it raises the last failure,
  which stops uploading with `several` in the stop. A batch held back sends nothing, so nothing of it is tried or set aside.
- **The canary's limit.** `test_upload_canary.py` does not catch a thread that is renamed to a secret inside a
  request and ends before the search; a thread started under such a name is caught. Left as it is.
- **Requests already on their way when Forget key answers still go out**, signed with that key: the rest of a
  file in parts and its clean-up, a handful at most. The page says "forgotten" a moment early.
- **A request an earlier run left on its way is waited for** before anything new is sent. While that takes more
  than a tenth of a second the state is `settling` ("Waiting for the storage to answer an earlier request."),
  in place of `queued` or "Uploading ...: 0 of n takes"; with a storage that stopped answering it lasts one or
  two read time-outs. A pause is still said before it.
- A file larger than one part is sent in parts and starts over, not from where it stopped, after an
  interruption.
- **A stop that comes back by itself.** A stop is kept in memory until Retry now, a passing test, a new key or
  new settings. One kind is also lifted by the worker: a stop whose last failure the storage client marked as
  passing by itself (`StorageError.passes_by_itself`, decided in `upload_client.classify` from what the client
  library raised and nowhere else). That is: no connection, a name that could not be looked up, no connection
  or no answer in time, a connection closed part-way; one of the storage's own codes for "later"
  (`_LATER_CODES`) with a status that can mean later (`_LATER_STATUSES`: not a 403 or a 404); and an answer
  of 429, 500, 502, 503 or 504 that names nothing but its status: no code, the status as its code, or the
  status in words (`_RESTATES_STATUS`). An answer with any other code is false whatever its status, since a
  storage can report a key, a quota or an account with a 503 and a code of its own. Everything else is false,
  also every failure made without saying so: a proxy that refused, any other failure of the client library, any other status of 500 or above, files that
  arrive damaged, parts the storage lost, a recording that cannot be read, a ledger that cannot be written
  (the first and the third only when they are not one take's own, which sets that take aside instead).
  When in doubt it is false. A refusal that needs someone to act never becomes a stop at all: it is a hold in
  the saved state.
  The worker lifts such a stop at the top of a round (`UploadService._come_back`) once its wait is over, and
  only while "Upload automatically" is on, uploading is not paused, no take is being recorded and the station
  is ready (a failed test holds it). The round then sends as any other does, so the ledger, the one worker and
  the wait for a take all apply unchanged. The wait is `_COME_BACK_SECONDS` (five minutes) doubled for each
  stop in a row up to `_COME_BACK_CAP_SECONDS` (half an hour), and each station waits a share of it between
  `_COME_BACK_SPREAD` and the whole, picked anew each time. The wait is measured on the monotonic clock,
  which stands still while the computer sleeps: the try is then late, never early, and the page shows no time
  of day that is already past. A take or a whole run that gets through, and
  anything someone does that lifts a stop, starts the row again. With the switch off a stop made by a press
  stays until the next press: a press is for one run.

Tests: `uv run pytest tests/backend -q` holds the upload modules to full line and branch coverage and reaches
only the stand-in; `uv run pytest tests/tools -q` covers the leak scan; `npm run test` in `frontend/` covers the
page.

## Not yet verified

No real storage and no real keychain has been reached. Everything below is known only from the storage stand-in
and from a keychain held in memory by the tests.

- **A real storage.** Its certificate chain, both address styles (the bucket in the host name is configured and
  never exercised), how it tags what it receives, whether it refuses a damaged file, its rate limits, and what
  it calls each refusal: a real storage may word one in a way the client takes for another kind.
- **A real keychain.** Writing to and reading from one was never done. Whether the Linux Secret Service asks for
  a password, blocks, or is absent when the station's services are started by the launcher is unknown.
- **Whether tools that read the uploaded data tolerate `.upload-records/` and `.upload-check/`** beside the
  takes in each folder.
- **A take set aside.** That a file which cannot be read, or one that keeps arriving damaged, sets only its take
  aside is known from files made unreadable by their permissions and from the stand-in's refusals; no failing
  disk and no real storage's damage was tried. Whether three takes in a row is the right count to tell a take
  from a disk is a guess.
- **The batch's record.** That it is sent last, once, and again after a correction is known from the stand-in.
  No reader of a real storage has used it, and how long a real storage shows an earlier record after a newer
  one was written under the same name was not tried.
- **No take from real capture has been uploaded.** Every take that was uploaded here was written by the tests'
  helpers or recorded with mock capture before such takes were excluded. That a take from the real devices is
  not marked as a mock take, and is uploaded, is known only from the tests.
- **A mock video sender behind a live capture server is not known to the station.** Its takes count as real
  and are uploaded.
- **Practice batches.** That a practice batch's takes carry the mark and are not uploaded is known from the
  tests, with takes recorded through the real recorder from frames built in the test and the storage stand-in.
  No practice batch was recorded with real devices, and none stood beside a real batch on a station that
  uploads to a real storage.
- **Holding a batch back.** That a held batch is sent by no path, that a restart finds the hold, and that a
  hold which cannot be written is refused, is known from the tests with the storage stand-in. No batch was held
  on a station that uploads to a real storage, and no recordings disk was made to refuse the write.
- **Whether a far device is told apart** depends on there being no silent forwarder on the station: a tunnel
  through which a far browser opens what it calls `localhost`, or a proxy that adds no forwarding header and
  rewrites the page's address. The backend's rule and the page's own check of the address it was opened under
  were tried with requests made for the purpose; nothing was tried against a real proxy or tunnel.
- **Held takes and hard links.** That a take with a hard-linked file or a control character in a name is held,
  and that a backup tool's snapshot inside the recordings causes it, is known only from the tests; no backup
  tool was run against a station's recordings. That a take the station time-aligned is uploaded with its copy
  was run with the real aligner on a take built in the test and the storage stand-in, on one file system; no
  station's aligned take was uploaded.
- **A configuration folder put back from another day**, and a lost `digest-salt`: that the key is then not used
  and asked for again is known only from the tests' stand-in keychain.
- **Coming back after a stop.** Which failures pass by themselves was decided from the client library's own
  errors and the stand-in's answers. What a real storage, a real proxy or a real network outage raises, and
  whether the waits suit a real site, was not tried.
- **A storage that stops answering.** "Waiting for the storage to answer an earlier request" was produced with
  the stand-in only; how long a real storage leaves a request unanswered is not known.
- **A locked keychain.** That a keychain which cannot be reached is told apart from a computer with none, and
  that a key left in it is taken out later, is known only from the tests' stand-in keychain.
- **Large files and real speeds.** Parts are held in memory (parts at once times part size); nothing was measured
  at the size of a real batch or on a real link.
- **How fast uploading pauses for a take.** It asks a few times a second and lets parts in flight finish; on a
  slow link one part can take longer than that.
- **Lowering the uploader's priority** works on Linux only and was tested with the call replaced.
- **The proxy setting "this computer's"** maps the system's proxy settings and its list of hosts reached without
  a proxy; only the mapping was tested.
- **A browser's password manager.** The key's boxes are text boxes drawn as dots, in no form a browser could
  submit, so that no browser takes them for a login (see [The key's boxes](#the-keys-boxes)). In the installed
  Chrome run headless, the boxes were drawn as dots, the browser's password manager logged no password form and
  no decision for them (it logged "ASK the user" for an ordinary sign-up form used as a control), and no
  credential was stored. That is one browser and version, without extensions and without a window to show an
  offer in; other browsers, password-manager extensions and a browser's own form history were not tried.
  An offer to save can only be ruled out in the station's own browser. On each station, paste a key once in the
  station's browser and check that it does not offer to save it; if it does, choose Never and report it. Do
  the same for the control token on the recording page, which is typed into the same kind of box: type it, press
  **Set control token**, and check that the browser offers to save nothing. That was not tried in any browser. What
  the boxes ask of a browser beyond that (not to complete or remember them) depends on the browser and its
  extensions; what a given browser or
  extension does with them on a station was not tried.
