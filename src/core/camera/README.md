<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Camera interface

The camera interface is the one place Isaac Capture applications get camera frames from. Each
camera is owned by one process, a camera plugin, which keeps its frames in fixed pools of shared
buffers; viewers, encoders and recorders in other processes on the same machine read those
buffers in place.

The library has two sides: publishing, which a camera plugin is built on, and reading, which an
application uses. It is Linux only: the part that crosses between processes, the shared memory
and the socket, is what ties it to Linux.

What is in it, included as `<camera/NAME.hpp>` from the target `camera::camera`:

- `types.hpp`: the description of a group and its streams, the frame event a reader is sent,
  and `problem_with`, the check of a description.
- `publisher.hpp`: `Publisher`, which decides which pool slot holds which frame set and who may
  still read it.
- `host_pool.hpp`: `HostPool` and `HostPoolView`, one stream's slots in shared host memory.
- `cuda_pool.hpp`: `CudaPool` and `CudaPoolView`, one stream's slots in the memory of a CUDA
  device, shared the same way.
- `dmabuf_pool.hpp`: `DmabufPool` and `DmabufPoolView`, one stream's slots as hardware
  buffers, one DMA-BUF per slot, which a Jetson has.
- `counter_clock.hpp`: `CounterClock`, which places a time on a board's counter, where a
  Jetson's camera SDKs stamp an image's start of frame, on the host's clock.
- `message_socket.hpp`: `MessageListener` and `MessageSocket`, the connection between the
  processes.
- `endpoint_path.hpp`: where a camera plugin listens.
- `unique_fd.hpp`: `UniqueFd`, which owns one file descriptor and closes it.
- `messages.hpp`: the messages a camera plugin and a reader send each other, and the codec that
  turns them into bytes and back.
- `endpoint.hpp`: `Endpoint`, a camera plugin's end of the connection, which serves a
  `Publisher`'s groups to readers.
- `camera_reader.hpp`: `CameraReader`, the reader's end and what an application uses.
- `camera_source.hpp`: `Backend`, `CameraSource` and `FrameOutput`, what a vendor's capture code
  implements and what it publishes through.
- `camera_host.hpp`: `CameraHost`, which gives each camera its pools and puts all of them behind
  one endpoint.
- `options.hpp`: `OptionReader`, how a backend reads a camera's options, so that one it does
  not know is an error.
- `config.hpp`: `load_config_file`, the cameras a configuration file names for one backend.
- `calibration.hpp`: `load_calibration_file`, the lens and the pose of a camera's streams
  from a file, for a camera whose SDK gives none.
- `camera_plugin.hpp`: `run_camera_plugin`, everything a camera plugin's `main` does.

## Terms

- **Stream**: one sensor's images. It has a pool of **slots**; a slot holds one image.
- **Group**: one or more streams captured together, such as a stereo pair or a triggered rig.
  A group publishes one **frame set** at a time: one image per stream, under one sequence number.
- **Window**: how many frame sets are kept for a reader at a time, unread and held together.
- **Order**: `NEWEST` hands the reader the newest frame set there is each time it asks, and skips
  the rest (a viewer, a live encoder). `IN_ORDER` sends every frame set in sequence (a recorder).
  The default is `NEWEST` for a window of one and `IN_ORDER` otherwise.
- **Lease**: a reader's hold on a frame set. Its slots are not reused until the reader releases
  it or goes away.
- **Session**: one run of a group, from the plugin starting to publish it until that plugin
  ends, named by a random `session_id` in the group's description.
- **Sequence**: a frame set's place among those the group published in the session. It is the
  same for every reader, so a reader that skips sees a gap, and with the session id it names
  a capture for good. A capture that was dropped before publication takes no number; it
  shows as a gap in the images' `device_frame_id`.
- **Generation**: counts restarts of the camera within the session, so a reader can tell a
  restart from a skip. A restart does not reset the sequence.

## Reading cameras

`CameraReader` is what an application uses to get camera frames. It finds the camera plugin
that publishes a camera group, talks to that plugin's [endpoint](#the-endpoint) and hands out
frame sets whose pixels are the plugin's own buffers, mapped read-only; nothing is copied.

```cpp
#include <camera/camera_reader.hpp>

CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0);
    process(left.plane(0), left.stream->width, left.stream->height, left.stream->planes[0].stride_bytes);
}
```

- **A `FrameSet` is a hold on the frames.** While it exists the plugin does not reuse those
  buffers, so the pixels stay as they are, across a restart of the camera and after the
  reader object is gone. It gives them back when it is destroyed, or earlier with
  `release()`; give it back only when nothing reads its views any more.
- **Window and order** are chosen in `open` ([terms](#terms)). The window is how many frame
  sets the reader may hold at once. The default, a window of one in newest order, gives the
  newest frame set and says in `skipped()` how many were passed over. A recorder asks for a
  larger window and gets every frame set in order.
- **Newest means newest when you ask.** In newest order `next` asks the plugin for a frame
  set, and the plugin holds the newest one it has at that moment, or the next one published.
  Nothing is held for a reader between calls, so a reader that was busy for a second gets
  what the camera saw last, not what it saw a second ago. See "A frame set that waited".
- **`next` returns nothing on timeout** and throws `CameraDisconnected` when the plugin is
  gone. A camera that stops delivering while its plugin runs is a timeout as well: the
  reader decides how long without a frame set is too long, and the plugin's log says why.
  The loop above ends at the first second without one. A camera that went away comes back
  on the same reader, so a reader that is to go on with it calls `next` again.
  Called by a reader that already holds its window's worth, it throws
  `CameraWindowExhausted` at once, because no frame set could arrive.
- **Opening checks the plugin's answer.** It fails with a `CameraReaderError` that says why:
  no plugin publishes the group or two do, nothing answers on the endpoint that was named,
  the group does not exist, the subscription does not fit the pool, the plugin speaks a
  protocol version this reader does not, the answer is not the group that was asked for, the
  group uses a kind of memory or a format this build does not know, or its description would
  let a view run off the end of a pool. A group that is not published, which may change, is a
  `CameraGroupNotPublished`: no plugin that answers publishes it, or the plugin that was named
  is not running or does not publish it. An application that waits for its camera opens again
  on that error only.
- **`list` reports every group**, also one this build cannot read, with the reason in
  `unsupported`, and with the `endpoint` of the plugin that publishes it. A camera that its
  plugin is adding is listed once a reader can subscribe to it.
- **Which plugin.** The reader finds it; see "How a reader finds its camera". A
  `PluginLocation` names one plugin instead, by its instance or by its socket path.
- **The reader does not start a plugin.** Like every Isaac Capture plugin, a camera plugin is
  started by the application through the plugin manager, or by hand or a service. A reader
  that finds none says where it looked and how to start one.
- **One reader reads one group.** For two groups, open two readers; `descriptor()` lets an
  application wait on several at once.
- A `FrameSet` may be given back from another thread than the one that calls `next`, and
  after its reader is gone. The connection stays open until the last frame set of a reader
  that is gone has been given back, because the hold is the connection's.

### How a reader finds its camera

There is one camera plugin per vendor or SDK. Each is a process of its own with an endpoint
of its own, a socket file in the user's endpoint directory
([Where a plugin listens](#where-a-plugin-listens)). An application knows the name of a
camera group, not which plugin publishes it.

- **An empty `PluginLocation` means: look.** `open` asks each endpoint in that directory what
  it publishes, one after another, and opens the group on the one that publishes it. `list`
  returns the groups of every one that says what it publishes, in the order of their socket
  paths. No plugin running is an empty list for `list`, and for `open` an error.
- **A plugin that does not serve yet is passed over at once.** An endpoint accepts readers
  only from its `start()`, so a plugin that is still opening its cameras refuses the
  connection, and so does a socket file left by a plugin that was killed. Neither is an
  error and neither costs a wait.
- **A plugin that takes the connection and does not say what it publishes is passed over.**
  One that stays silent is given half a second; one that refuses the reader, closes the
  connection or answers something the reader cannot use costs no wait. An endpoint that
  cannot be connected to for another reason than a refusal is passed over the same way. That
  includes a plugin that stopped accepting long ago and whose queue of connections is full:
  the connect is refused at once, so it costs no wait either.
  `list` leaves such a plugin out. If `open` does not find the group, the error names the
  endpoint and the reason.
- **Nobody publishes the group:** the error names the group and the directory that was
  searched, lists what is published there and by which endpoint, and says how to start a
  plugin.
- **Two plugins publish the group:** the error names both endpoints. The reader does not
  pick one; a `PluginLocation` says which.
- **A `PluginLocation` with an instance or an endpoint is that one plugin.** Nothing else is
  asked. The plugin gets the full two seconds to answer, and one that is not there is an
  error, for `list` too. `open` asks it what it publishes before it subscribes, so that a
  group it does not publish is told apart from a refusal.
- **Nothing is remembered.** Every `open` and `list` looks again, so a plugin that was
  started or stopped a moment ago is seen as it is now.

### A frame set that waited

A newest-order reader that asked and stopped waiting (its `next` timed out) is still owed a
frame set, and is sent the next one published, whether or not it is in `next` at that
moment. By the time it comes back, that frame set may have been overtaken. So a frame set
that is already waiting when `next` is called is not handed out: `next` gives it back and
asks again. The plugin answers at once with the newest one, which is the same frame set
when nothing newer exists, so this costs a round trip and never a frame. A reader that
waits in `next` until its frame set comes never pays it.

Not covered: a process that is stopped while it waits inside `next` is handed, when it
continues, the frame set that arrived meanwhile. A reader that needs to know how old its
frame is has the times of every step in `timeline()`.

### A camera on a GPU

A camera plugin may publish a camera's frames on a GPU instead of in host memory;
`stream->on_gpu()` says which. The reader maps the plugin's buffers on that device,
read-only, and nothing is copied: not to the host and not on the device.

```cpp
const ImageView left = frames->image(0);
if (left.stream->on_gpu())
{
    // The plane starts at this address on the device, in the device's primary context.
    process_on_gpu(left.cuda_plane(0), left.cuda_device_index, left.stream->planes[0].stride_bytes);
}
```

- **Ask `on_gpu()`, not for the kind of memory.** `stream->memory` says how the memory
  crosses between the processes, which is the platform's business: memory of a CUDA device,
  or DMA-BUFs, which are a Jetson's hardware buffers. What `cuda_plane()` gives is a CUDA address whichever kind
  it is. Each plane has an address of its own; do not work one out from another's.
- **The address is good in the device's primary context**, the context CuPy, PyTorch and the
  CUDA runtime (`cudaMalloc`, `cudaMemcpy`) use. `cuda_device_index` is the device's index in
  this process.
- **The reader is on the same device.** A process that does not see the device, for example
  through `CUDA_VISIBLE_DEVICES`, cannot open the camera, and the error says so.
- **Give the frame set back when the device has finished.** A read that is queued on a CUDA
  stream may run later. Hold the frame set until it has (`cudaStreamSynchronize`, or a copy
  back to the host); once it is given back the camera writes the buffer again, and a read
  that runs late sees the newer pixels.
- **The buffers cannot be written to.** The device refuses a write through the reader's
  mapping. A kernel that tries fails, and CUDA is not usable in that process afterwards, so
  an in-place operation needs a copy first.
- **A hardware encoder copies first, except on a Jetson.** NVENC does not register memory
  of a CUDA device as an input, from the plugin's process or a reader's. Copy the image on
  the device into memory of your own and encode that; the frame set can go back as soon as
  the copy has finished. A Jetson's buffers go to its encoder as they are (below).
- `plane()` and `data` are for host memory and throw for an image on a GPU;
  `cuda_plane()` is the other way round. `copy_from_cuda` (`cuda_pool.hpp`) copies an image
  to the host for code that has no use for it on the device.
- The library needs the CUDA Toolkit's headers when it is built and the NVIDIA driver when
  CUDA memory is used, and nothing else: a process that reads cameras in host memory runs
  where no driver is installed. Built without the toolkit, it reports such a camera as one it
  cannot map.

**On a Jetson** a camera's frames are in the board's hardware buffers, each a DMA-BUF
(`MemoryKind::DMABUF`), which is the memory its camera SDKs capture into. An image is then
on the GPU as above, and it is also a buffer the board's hardware takes as it is:

```cpp
const ImageView left = frames->image(0);
// The image's buffer as a DMA-BUF: for the hardware encoder, or the image hardware.
encoder.queue(left.dmabuf);
```

- **`dmabuf` is the image's buffer** as a descriptor of the reader's own, which the board's
  libraries take (`NvBufSurfaceFromFd`) and the hardware encoder takes as its input, without
  a copy. It stays open while the reader or one of its frame sets exists. What it holds
  changes when the frame set is given back, as for an address.
- **A buffer stores the image in rows or in blocks**, as the camera was configured
  (`stream->dmabuf_layout`). Rows have CUDA addresses, and the encoder takes them too, at
  the cost of converting each image to its own layout. Blocks are that layout and cost the
  encoder nothing, and nothing else reads them: such an image has a `dmabuf` and no
  address, and `cuda_plane()` throws for it. A camera that is only encoded is configured
  for blocks; one that anything else reads, for rows.
- **A buffer's planes are where the board puts them.** Rows are `stride_bytes` apart, which
  is more than the width for most sizes, and the second plane starts where the description
  says, not where the first one's pixels end.
- **A reader is not kept from writing.** A DMA-BUF cannot be sealed as host memory is, so
  `dmabuf` is a handle the board's hardware could write through. The reader's views give no
  way to, and a reader that hands the buffer on gives it as an input only.
- The library needs the Jetson Multimedia API's headers when it is built and the board's
  libraries when dmabuf memory is used; it links none of them. Anywhere else it reports
  such a camera as one it cannot map. The wheel is built without those headers, so a Python
  reader installed from it cannot open a camera in dmabuf memory: on a Jetson, build the
  library on the board.

### Camera parameters and inertial samples

A camera says what it knows about itself, and a reader has it with the group's description.

```cpp
const StreamDescription& left = reader.group().streams[0];
if (left.intrinsics)
{
    // A pinhole in pixels, for the image as it is published, and what the lens does to it.
    use(left.intrinsics->fx, left.intrinsics->fy, left.intrinsics->cx, left.intrinsics->cy);
    use(left.intrinsics->distortion_model, left.intrinsics->distortion);
}

while (auto frames = reader.next(std::chrono::seconds(1)))
{
    for (const ImuSample& sample : frames->imu())   // since the frame set before
    {
        integrate(sample.time_ns, sample.acceleration, sample.angular_velocity);
    }
}
```

- **Intrinsics** are `fx`, `fy`, `cx`, `cy` in pixels, counted as OpenCV counts them, from
  the centre of the upper-left pixel, and a distortion model with its coefficients: `NONE` for an ideal pinhole, which is what a rectified image has; `OPENCV`
  for OpenCV's model, with as many of `k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty` as the lens
  has, which for OpenCV is the first four, five, eight, twelve or all fourteen; `FISHEYE` for
  OpenCV's fisheye model, `k1 k2 k3 k4`. The coefficients are in OpenCV's
  order, so they go to `cv::undistort` and `cv::fisheye` as they are.
- **A pose** says where a sensor is in the camera's reference frame, which the plugin's
  README names: a position in metres and a unit quaternion `x y z w` that turns the sensor's
  frame into the reference frame. Frames are optical ones: x to the right, y down, z forward.
  `stream.pose` is the sensor of a stream, and the pose of the inertial sensor is with it.
- **A shutter and a capture moment** say how a stream's sensor exposes an image (`shutter`:
  `GLOBAL`, every row over the same time, or `ROLLING`, row after row) and which moment of
  that exposure a frame set's `capture_ns` marks (`capture_moment`: the start, the middle or
  the end of the exposure, or the end of the readout). Of a rolling shutter it is the first
  row's exposure that is meant.
- **A colour range and matrix** say how the values of a luma and chroma image such as NV12
  or YUYV are to be read (`color_range`: `LIMITED`, luma from 16 to 235, or `FULL`, 0 to 255;
  `color_matrix`: `BT601`, `BT709` or `BT2020`). A reader that turns such an image into RGB,
  or an encoder that signals what it carries, takes them from here. They mean nothing for an
  RGB or a gray format.
- **What a camera does not say is empty**, not zero. A camera whose SDK has no calibration
  has no `intrinsics`, unless it was given a calibration file
  ([A camera's calibration file](#a-cameras-calibration-file)), and a reader asks before it
  uses them. A shutter, a capture moment, a
  colour range and a colour matrix the camera does not say are `UNKNOWN`.
- **Inertial samples** are what the camera's inertial sensor measured, if it has one
  (`group().imu`): a time on the host's monotonic clock, the same clock as a frame set's
  timeline, the sensor's own time, the acceleration in metres per second squared and the
  angular velocity in radians per second, both in the sensor's frame.
- **A frame set comes with the samples since the frame set before.** `frames->imu()` are the
  samples that had come when the frame set was published, after those of the frame set this
  reader was given before; compare their times with `timeline().capture_ns`. This holds in
  either order: a reader that skips frame sets skips no sample. A reader's first frame set
  has none.
- **Samples are kept for a while, not for ever.** The plugin keeps about two seconds of them
  (`group().imu->capacity`). A reader that was away for longer gets the newest, and
  `imu_count()` says how many there were.
- **Between frame sets** a reader reads on with `reader.imu(frames->imu_end())`: samples are
  there as soon as the camera has them, and do not wait for a frame.

### Python

The same reader as `isaaccapture.camera`:

```python
from isaaccapture.camera import CameraReader

with CameraReader.open("head") as reader:
    for frames in reader:
        left = frames.image(0).array()   # (height, width, 4) uint8, read-only
```

- An array is a view of the plugin's buffer, not a copy, and cannot be written to. **It
  keeps its frame set held**: it shows that frame for as long as the array exists, after
  `release()`, after the loop has moved on and after the reader is closed. The price is the
  window: an array that is kept counts as a frame set the reader holds.
- `open` takes the window and the order (`"newest"`, `"in_order"`) as keyword arguments. The
  window is two by default, not one as in C++: in the loop above `left` still names the array
  of the frame before while the next frame set is asked for. The order is `"newest"` unless
  `"in_order"` is given; a larger window alone does not change it, as it does in C++.
- **Which plugin** is as in C++ ("How a reader finds its camera"). `open` and `list` look
  through this user's camera plugins; `instance=` or `endpoint=` names one plugin instead.
  Each `GroupListing` of `list` has the `endpoint` of the plugin that publishes the group.
- A reader that holds its window's worth raises `CameraWindowExhausted` from `next()`, with
  what to do about it: drop an array, or copy what is needed from it.
- `for frames in reader` lets go of the frame set before at each step. With `reader.next()`
  the caller does: `frames.release()`, or a `with` block.
- **From an event loop**, wait on `reader.fileno()` and read with `next(0)` until it returns
  `None`. In newest order the plugin sends a frame set only when it is asked, and `next(0)`
  is what asks, so call it once before waiting:

  ```python
  def on_readable():
      while (frames := reader.next(0)) is not None:   # takes what came, asks for the next
          use(frames)
          frames.release()

  loop.add_reader(reader.fileno(), on_readable)
  on_readable()                                       # the first request
  ```

  `next(0)` does not wait for a frame set, but it may take up to 20 ms when it exchanges one
  that waited for the newest (see "A frame set that waited"). A thread that blocks in
  `next()` is the other way to keep a loop free.
- **One thread reads a reader.** While a thread is in `next()`, a second one that calls it
  gets a `RuntimeError`. `close()` may come from another thread, and ends a `next()` that
  waits.
- `with frames.borrow() as frames:` is for code that must not keep anything: the frame set
  goes back to the plugin when the block ends, and an array of it that still exists then
  raises `BufferError` instead of holding the frame set without a word.
- Arrays are NumPy arrays over host memory. An image on a GPU
  (`image.stream.on_gpu`) is handed out on the device instead: `cuda_array()` and
  `cuda_plane(i)` return a `CudaArray`, which CuPy, PyTorch and Numba turn into an array of
  theirs without a copy, through `__cuda_array_interface__`:

  ```python
  plane = frames.image(0).cuda_array()             # shape (height, width, 4), on plane.device
  with cupy.cuda.Device(plane.device):
      left = cupy.asarray(plane)
  # or: left = torch.as_tensor(plane, device=f"cuda:{plane.device}")
  ```

  Both name the camera's device, which need not be device 0: CuPy makes its array on the
  device that is current, and fails when the buffer is on another.
  It keeps its frame set held like a NumPy array does, and so does every array made from it.
  The rules of "A camera on a GPU" apply: the buffer cannot be written to, and the
  array is kept until the device has finished what reads it.
- `bgra8` and `rgba8` images are `(height, width, 4)`, `gray8` is `(height, width)`; `nv12`
  has two planes, `plane(0)` and `plane(1)`; `yuyv` is `(height, width, 2)`, a pixel's luma
  and the chroma value it shares with its neighbour, U in an even column and V in an odd
  one. An image of odd width ends in half a pair: the array stops at the last pixel, and
  that pixel's V is the fourth byte of its pair, in `data`. `data` is the flat bytes of the
  whole slot.
- A stream's `intrinsics` and `pose`, and the group's `imu`, are `None` when the camera does
  not say, and its `shutter`, `capture_moment`, `color_range` and `color_matrix` are then
  the string `'unknown'`.
  `intrinsics.matrix` is the 3 by 3 camera matrix and `intrinsics.distortion` the
  coefficients, as OpenCV takes them. `frames.imu` is a NumPy array of records, one per
  sample, with the fields `time_ns`, `device_time_ns`, `acceleration` and
  `angular_velocity`; `reader.imu(frames.imu_end)` reads on between frame sets. Ask for
  `frames.imu` before the frame set is given back.

  ```python
  lens = reader.group.streams[0].intrinsics
  flat = cv2.undistort(pixels, lens.matrix, np.array(lens.distortion))
  turned = frames.imu["angular_velocity"]          # shape (samples, 3), radians per second
  ```
- The synthetic camera plugin ships in the package under `plugins/camera_synthetic`. The
  plugin manager, given `BUNDLED_PLUGINS_DIR` (the package's `plugins` directory, from
  `isaaccapture.teleop_session_manager`) as its search path, starts it by its name,
  `camera_synthetic`.

## Publishing cameras

A camera plugin combines one capture backend with this library. The backend
opens the cameras and writes the images. The library gives each camera its pools, publishes the
frame sets, serves them on the plugin's [endpoint](#the-endpoint), and is the plugin's command
line and configuration.

```cpp
#include <camera/camera_plugin.hpp>

int main(int argc, char** argv)
{
    return core::camera::run_camera_plugin(argc, argv, my_backend());
}
```

There is one camera plugin per vendor or SDK. Each is a small executable with its own
`plugin.yaml` and install folder, and its own build option when it needs an SDK. Readers find
the plugin that publishes a camera
([How a reader finds its camera](#how-a-reader-finds-its-camera)); none of them links a camera
SDK. [`camera_synthetic`](../../plugins/camera_synthetic) is the plugin that needs no hardware
and the one to copy; see [Writing a camera plugin](#writing-a-camera-plugin).
[`camera_v4l2`](../../plugins/camera_v4l2) reads the cameras the Linux kernel has a driver for
and needs no SDK either. [`camera_zed`](../../plugins/camera_zed) and
[`camera_oak`](../../plugins/camera_oak) are plugins for a vendor's SDK.
[`camera_replay`](../../plugins/camera_replay) plays recorded video files as cameras.

`run_camera_plugin` is everything a plugin's `main` does. It reads the arguments, chooses the
cameras, takes the endpoint, opens the cameras through the plugin's backend, serves until
`SIGINT` or `SIGTERM`, and returns the exit code: 0 after a clean stop or `--help`, 2 for a
command line it cannot parse, 1 when the plugin cannot run. An argument that parses and cannot
be honoured, such as an option its backend refuses, returns 1.

`CameraHost` gives each camera a pool of shared memory per stream ([Host pool](#host-pool)) and
puts all of them behind one endpoint. `run_camera_plugin` uses it; a test can use it without a
process.

### Running a plugin

What follows is true of every camera plugin, because all of it is this library.

**Which cameras.** A camera has an id that readers ask for and the options of the plugin's
backend. The plugin takes its cameras from, in this order:

1. `--camera=ID[:KEY=VALUE,...]` on the command line, once per camera;
2. `--config=FILE`, or without it `$XDG_CONFIG_HOME/isaaccapture/cameras.yaml`
   (`~/.config/isaaccapture/cameras.yaml`) when that file exists;
3. otherwise, or with `--auto`, every camera its backend finds plugged in.

`--camera`, `--config` and `--auto` are alternatives: a command line that mixes them is
refused.

**The configuration file** is one for all the camera plugins of a user. A camera takes two
lines, its id and `backend:`, and one more for each option of that backend as `name: value`.
`slots:` at the top level sets the pool size.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: synthetic
    width: 1920
slots: 8
```

A plugin serves the cameras whose `backend:` is its own and leaves the others to their
plugins. A file that names cameras, but none for this plugin's backend, stops the plugin with
an error that names the file and lists its cameras with their backends. That is how a
misspelt backend shows.

<a name="a-cameras-calibration-file"></a>

**A camera's calibration file.** A camera whose SDK holds no calibration publishes no
`intrinsics` and no `pose`. Its lens and its sensors' poses then come from a file, named in
the camera's configuration as `calibration:`, or as `calibration=FILE` in `--camera`. It is
a setting of the camera as `backend:` is, read by this library and never shown to the
backend, so it is the same for every camera plugin. In the configuration file, a file named
without its directory is beside that file; in `--camera` the path is as written, from the
directory the plugin is started in.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: argus
    left: 0
    right: 1
    calibration: head.yaml
```

```yaml
# ~/.config/isaaccapture/head.yaml
streams:
  left:
    width: 1920                # the image the intrinsics are for
    height: 1080
    intrinsics:
      fx: 1052.4
      fy: 1051.9
      cx: 961.3
      cy: 542.7
      distortion_model: opencv   # none, opencv or fisheye; none when left out
      distortion: [-0.041, 0.012, 0.0003, -0.0002, 0.0]
    pose:
      position: [0.0, 0.0, 0.0]           # metres
      orientation: [0.0, 0.0, 0.0, 1.0]   # x y z w
  right:
    pose:
      position: [0.12, 0.0, 0.0]
      orientation: [0.0, 0.0, 0.0, 1.0]
```

The file lists streams by the name that follows the camera's id in the stream's id: `left`
for `head/left`, `0` for the one stream of a single sensor. A stream has `intrinsics`, a
`pose` or both, with the meanings of
[Camera parameters and inertial samples](#camera-parameters-and-inertial-samples); `width`
and `height` go with `intrinsics` and say which image they were measured on. What the file
says of a stream takes the place of what the camera says, so a camera with a calibration of
its own can be given a better one; what the file leaves out stays the camera's. The images
are published as they are: the file describes them and changes none.

The file is read once, when the plugin starts, and a file that cannot be used stops the
plugin as any mistake in the configuration does: one that is not there, a name its form
does not have, numbers that are not a lens or a rotation. An orientation written to a few
decimals is scaled to length one. Whether the file is for the camera, its streams and their
size, shows when the camera is opened: at the start that stops the plugin too, and for a
camera that comes later the camera is left out and the log says why.

**A camera that is not there, or goes away.** A plugin runs with whichever of its cameras
are there, also with none. Every two seconds it looks again for each camera that is not
running, and it serves a camera from when it is first opened; until then a reader that asks
for it is told that no plugin publishes it, and asks again. Why a camera is not served is
logged once, and again when the reason changes.

A camera that goes away while the plugin runs, unplugged or no longer answering, is let go
of and looked for like the others. Its readers stay connected. They get no frame set while it
is away (`next` returns nothing), and neither does a reader that opens it meanwhile: what the
camera saw before it left is not handed out. When it is back its frame sets go on, in the next
generation, and the samples of its inertial sensor go on in their numbering. A camera that
comes back with other streams than it had, another size or format, or without the inertial
sensor it had, is not taken back, because its readers have the memory of the camera it was;
the log says so, and the plugin has to be started again for it. The plugin takes a camera
that comes back under an id for the one that left: the description stays as it was first
given, the camera's parameters with it. So a camera whose options leave the device to its
backend, the first one found, stays that device for as long as the plugin runs: while it is
away the plugin waits for it and does not take another in its place.

A plugin that serves what it finds plugged in also finds a camera that is plugged in later.
What is wrong with the configuration as written still stops a plugin: an option a backend
does not accept, a file without a camera for its backend.

**Where it listens.** On `camera-<instance>.sock` in the user's endpoint directory
([Where a plugin listens](#where-a-plugin-listens)). A plugin's instance name is the name of
its backend, so the synthetic plugin listens on `camera-synthetic.sock`. A second plugin of
the same backend takes another name with `--instance=NAME`. Give it its own cameras with
`--camera` or `--config` as well: the instance name does not change which cameras a plugin
takes, so without them it serves the same cameras as the first, and a reader that looks for
one of them finds it on two plugins and is refused. `--endpoint=PATH` sets the socket file
outright; a reader is then told the path. Only one plugin serves an endpoint at a time: a
plugin takes its endpoint before it opens its cameras, and accepts readers once they are
open ([When readers can reach it](#when-readers-can-reach-it)).

**Pool size.** `--slots=N`, 8 by default, is the number of frames kept per stream. A pool
holds the newest frame set, one slot for the camera to write ahead, and the windows of all
readers; a reader that does not fit is refused with the numbers. When readers want every
frame in order, the frame sets waiting for them are kept in place of the newest one: as many
as the largest of their windows ([Pool budget](#pool-budget)).

**Who starts it.** The application, through the plugin manager, like every other Isaac
Capture plugin: `plugin.yaml` sits next to the executable, and the handle the plugin manager
returns stops the plugin when it goes away. The `--plugin-root-id` the plugin manager adds is
accepted and not used. A plugin can also be run by hand or from a service. A reader never
starts it ([Reading cameras](#reading-cameras)).

A misspelt argument, option or setting is an error, not something ignored. `SIGINT` and
`SIGTERM` stop the plugin cleanly, also while it is still opening its cameras; readers see
their connection close. `--help` prints the
arguments under the name of the executable.

Every ten seconds the plugin logs, per camera, how many frame sets it published. It warns
when a camera had to drop frame sets because its pool was full, or when a reader did not take
its events; both mean the pool or a reader's window needs another look. The loggers are
`isaaccapture.camera.run_camera_plugin` and `isaaccapture.camera.CameraHost`. The usage, and
the refusal of an argument that comes with it, are for the terminal and are not logged.

### What a backend implements

Each plugin has one backend and links at most one external camera SDK. The backend
provides a function that returns a `Backend` (`camera_source.hpp`) with these members.

- a `name`: what a camera's configuration says in `backend:`, and the plugin's instance name;
- a `description`: a short phrase without a full stop, which the plugin's `--help` shows
  after the backend's name;
- `open`, which is given cameras and returns one entry per camera: its `CameraSource`, or
  for a camera that is not there (not plugged in, held by another process) the reason. What
  the SDK has open is the backend's, not a camera's: an SDK that serves a whole rig from one
  object, or keeps state for the process, opens it once in that call and lets the sources
  share it. The plugin calls `open` with all its cameras first, and then every two seconds
  with the ones that are not running, so the call returns promptly for a camera that is not
  there and does not log. An option the backend does not accept is an error, which stops the
  plugin;
- optionally `discover`, which returns the cameras that are plugged in, for a plugin that is
  not told which to serve.

Each source publishes one group. It reads its options through `OptionReader` and calls
`finish()`, so a misspelt option is refused.

A source says when its camera is gone (`lost()`): it ends its thread, and the plugin stops
it, lets go of it and asks `open` for the camera again until it is back. The camera then goes
on in its group, so the source that `open` returns for it is the same device, also when the
backend chose it, and describes the streams it had.
Sources that share what the SDK has open say so together, so that it is opened once for all
of them. A backend has no reconnect loop of its own.

A source gets the slot for an image through its `FrameOutput` in one of two ways:

- **The library picks the slot.** `acquire()` hands out a free slot, the source writes the
  image into it and calls `publish()`. When nothing is free the frame is dropped. This is the
  way to start with.
- **The SDK picks the buffer.** For an SDK that is given its buffers up front and says which
  one it filled: the source asks to be told which slots are free (`on_slot_free()`) and
  hands the SDK the memory of each slot it is told of (`slot_memory()`,
  `slot_cuda_memory()` or `slot_dmabuf()`), calls `claim()` for the buffer the SDK filled,
  then `publish()`. It is told of every slot that is free when it asks, and of each slot
  again when nobody holds it any more, so a camera that comes back while a reader still
  holds a frame set gets that buffer later and not twice. `backend_reserve()` says how many
  buffers the SDK needs in hand to keep capturing; readers are never given so many that it
  is left with fewer.

In both, `publish()` says the images are complete. A slot is not handed out or given back to
the SDK while a reader holds it, also across `restart()`, which is how a source says that
its camera restarted.

Every image carries its capture's number in `device_frame_id`, one more for each capture:
the SDK's where it counts that way, otherwise the source's own count. A capture that is
dropped keeps its number, so a source numbers its captures and not what it publishes: the
gap a drop leaves is the only way a reader sees what was lost before publication.

**A camera plugin publishes images as pixels and does not encode them.** The backend
interface and the protocol carry no encoded video and no encoder control. A consumer that
streams or records is a reader: it reads the frames and encodes them itself, with the
settings its own purpose needs, and what it does about a lost or late frame is its own.

**What a camera knows of itself goes into its description.** A stream's `intrinsics` are for
the image as the source publishes it: a source that asks its SDK for a scaled, cropped or
rectified image gives the parameters of that image. A source whose SDK has no calibration
gives none, and does not read one from a file of its own: the library does that for every
plugin ([A camera's calibration file](#a-cameras-calibration-file)). A `pose` is relative to the camera's
reference frame, which the plugin's README names, and one frame serves every camera of a
device. A `shutter` and a `capture_moment` are what the SDK or the sensor's data sheet says,
and a `color_range` and a `color_matrix` what the SDK writes a luma and chroma image in.
What the SDK does not give stays empty.

**A camera with an inertial sensor** says so in its description (`GroupDescription::imu`, with
the rate) and hands over the samples with `add_imu()`, as they come and the oldest first,
from one thread, which need not be the capture thread. A sample is both instruments at one
time, in SI units: a source whose SDK gives the acceleration and the angular velocity apart
puts them together, at the time of the one it takes as the clock. Its `time_ns` is on the
host's monotonic clock.

**A camera whose frames are on a GPU** describes its streams with `MemoryKind::CUDA` and the
device they are on (`cuda_device_uuid()` in `cuda_pool.hpp`). Its slots are then memory of
that device: `acquire()` gives the slot's address in `WritableImage::cuda`, and
`slot_cuda_memory()` gives it for an SDK that is handed its buffers up front. The source
writes there in the device's primary context and publishes **when the device has finished
writing**, not when the write was queued: readers are other processes, and nothing orders
their reads behind this process's CUDA streams. A copy from host memory is not finished
when it returns either; `copy_to_cuda` waits. A camera that can do both takes the option
`memory`, with `host` or `gpu`: the option says where the frames are, and the plugin takes
the kind of GPU memory the platform has.

**A camera whose SDK captures into a Jetson's hardware buffers** describes its streams with
`describe_dmabuf_stream()` (`dmabuf_pool.hpp`), which fills in the planes and the slot size
as the board's allocator lays a buffer out, for the layout the camera asks for: rows, or the
encoder's blocks. Its slots are then buffers the library allocates, one per slot, and the
SDK is handed them the second way: `slot_dmabuf()` is a slot's buffer as a DMA-BUF, and
`acquire()` is not for such a stream. The SDK writes into the buffer a reader reads, so
nothing is copied between the sensor and a reader, or a reader's encoder.

**A camera whose SDK fills only buffers it allocated itself** brings them: it describes each
stream from one of its buffers (`describe_dmabuf_stream()` with the buffer's descriptor), and
when the camera is first published the library asks it for a copy of each slot's descriptor
(`CameraSource::own_dmabufs()`), with the number of slots the stream has. The pool is then
of the camera's buffers, and readers see no difference. Such a camera knows its buffers
itself: the slot-free callback tells it which one nobody holds, and `claim()` says which one
the SDK filled. It keeps the buffers for as long as its plugin runs, since a camera that is
lost and comes back is not asked again and its readers still read the ones it left with.

### Writing a camera plugin

[`src/plugins/camera_synthetic`](../../plugins/camera_synthetic) is the template. For a
vendor or SDK called `<name>`:

1. **Directory.** Copy `src/plugins/camera_synthetic` to `src/plugins/camera_<name>`, without
   `tools/`: `camera_bench` reads any camera plugin and stays where it is. Leave out the block
   in `app/CMakeLists.txt` that bundles the plugin into the Python package as well: the wheel
   does not ship a vendor's SDK.
2. **`core/`: the backend.** A static library `camera_<name>_core` that links
   `camera::camera` and the SDK. It implements `CameraSource` for one camera, as
   [What a backend implements](#what-a-backend-implements) says, and has one function that
   returns the `Backend`, named `<name>`. No type of the SDK leaves this directory.
3. **`app/main.cpp`.** A few lines: `return run_camera_plugin(argc, argv, <name>_backend());`.
   The executable is `camera_<name>_plugin`. There is nothing else to write for the command line,
   the configuration file or the endpoint.
4. **`plugin.yaml`.** `name: camera_<name>`, `command: "./camera_<name>_plugin"`, a version, a
   description and the `devices:` entry of type `camera`. `app/CMakeLists.txt` copies it next
   to the built executable, so the plugin manager can start the plugin from the build tree
   when it is given the directory above the executable's (`build/src/plugins/camera_<name>`),
   as it is given `<install>/plugins` for an install. The plugin is installed to
   `plugins/camera_<name>`.
5. **Build option.** A plugin that needs an SDK gets its own `BUILD_PLUGIN_CAMERA_<NAME>`
   option, off by default, next to the other plugin options in the top-level `CMakeLists.txt`, and
   `src/plugins/CMakeLists.txt` adds its directory only when the option is on. So nobody
   builds or installs an SDK they do not use. `camera_synthetic` needs none and is built
   whenever plugins are.
6. **Tests.** In `tests/cpp/plugins/camera_<name>`, wired under the same option, with a
   CTest label that starts with `camera_`. Tag what runs without the camera `unit` (the
   backend's options and what it describes) and what starts the plugin as a process
   `integration`; the cases of `tests/cpp/plugins/camera_synthetic` show both. A case that
   needs the camera is tagged `device` instead, and skips where the camera is not there: a
   run without hardware leaves that label out.
7. **Documents.** A `README.md` with the backend's options and what the SDK needs, and an
   `AGENTS.md` that points to "Publishing cameras" in [`AGENTS.md`](AGENTS.md) here for the
   rules every camera plugin follows.

## How it works

### Slots, windows and leases

`Publisher` decides which pool slot holds which frame set and who may still read it. It has no
slot memory and no sockets in it, and uses the standard library only.

A backend gets a slot in one of two ways, then publishes:

```cpp
// The backend writes the image itself.
auto slot = publisher.acquire_slot(group, stream);  // nothing: every slot is in use, drop the frame
// ... write the pixels into that slot ...
publisher.publish(group, images, timeline);

// The camera SDK owns the buffers and picked one.
publisher.claim_slot(group, stream, slot_the_sdk_filled);
publisher.publish(group, images, timeline);
```

For the second way, `set_slot_free_callback` tells the backend which slots are held by
nobody, so that their buffers are with the SDK: every slot that is free when the callback is
set, and from then on each slot the moment its last holder lets go. A group uses one way or
the other: once it has that callback, its slots are handed out with `claim_slot` only.

A reader subscribes with a window and an order, receives `FrameEvent`s through an `EventSink`,
and returns each one with `release`. Events carry slot indices, the frame set's timeline and the
number of frame sets the reader skipped. A slow reader skips; it never slows capture or another
reader, and no call blocks on a reader. Each group has its own lock, so one camera never waits
while another camera's events are being sent.

A subscription starts in two steps: `subscribe` reserves it, which counts it in the pool's
budget, and `activate` starts delivery. In between, whoever serves the reader tells it what it
subscribed to, so that answer always comes before the first frame set.

#### When a frame set is held for a reader

An in-order reader is sent each frame set as it is published, while its window has room. It
starts, the moment its delivery is activated, with what the ring kept: nothing published
between its reservation and its activation waits for the next publish.

A newest-order reader is sent one only when it asks, with `request_newest`: the newest frame set
there is at that moment, or the next one published if it already has the newest. Nothing is
held for a reader that is not asking. Holding a frame set ahead of time, the moment it is
published, would hand a reader that was busy for a second a frame that is a second old, and
keep every newer one from it.

The request names the last frame set the reader took. That lets a reader give back a frame
set it did not use (it had stopped waiting when the frame set arrived) and ask again: it gets
the same one back if nothing newer exists, and the newer one otherwise.

#### A camera SDK that owns its buffers

Some capture stacks are given their buffers up front and pick the one they fill, and stop
capturing when they run out. They map onto the second way like this:

- every buffer the SDK was given is a slot, and the group is added with a **backend reserve**
  equal to the number of buffers the SDK needs in hand to keep capturing;
- when the SDK hands a filled buffer over, the backend calls `claim_slot` for it, and
  `publish` once the images of the group are there. An image whose partner does not arrive
  in time is given up with `abandon_slot` and goes straight back to the SDK;
- the slot-free callback returns a buffer to the SDK the moment the ring and every reader
  have let go of it.

Because the budget below counts the reserve, readers can never take so many buffers that the
SDK is left short. A consumer that works on the buffers in place, such as an encoder, is a
reader like any other: it holds a buffer until it has finished consuming it.

#### What publishing, holding and releasing mean

Three different things are true of a slot at different times, and they are kept apart:

- **Ready**: `publish` says the image is complete. A backend publishes a slot only when
  everything that writes it has finished.
- **Held**: a lease says a reader may read the slot. It is not reused or rewritten while any
  lease or the ring refers to it, across a camera restart as well.
- **Done**: `release` says everything the reader started on the slot has finished. For host
  memory that is the moment it stops reading. For CUDA memory it is when the device has
  finished the reads the reader queued.

When a reader goes away its leases are taken back at once. That is right for host memory: a
reader that is gone reads nothing, and one that closed its connection while still reading
gets changing pixels, never memory that is gone. It holds for CUDA memory for the same
reason: a reader's mapping is read-only and keeps the memory alive, so work that a reader
left on the device when it released too early, or when it went away, reads newer pixels and
harms nobody else. A pool kind where late work could write, or could outlive the memory, has
to bring its own rule for these slots before it is added.

#### Pool budget

A slot is in use while the ring of recent frame sets or any lease refers to it, so a subscription
is accepted only when the pool can cover it:

```text
slots >= ring history + sum of reader windows + backend reserve
```

Ring history is one frame set, or the largest window among in-order readers. The backend reserve
is the number of slots the backend needs for itself: one to write ahead, more for an SDK that
keeps several captures in flight. A subscription that does not fit is refused with a message that
gives these numbers.

### Shared memory and the socket

The memory behind the slots, and the connection that tells a reader which slot to look at.

#### Host pool

`HostPool` is one stream's slots in host memory: a single anonymous file in memory
(`memfd_create`), with the slots laid out one page-aligned stride apart. The owner maps it
writable, then seals it. A reader is sent the descriptor and maps it with `HostPoolView`, read
only. Both sides derive the layout from the slot count and slot size, which the stream's
description carries.

```cpp
HostPool pool(stream.slot_count, stream.slot_bytes, "camera.left");
std::span<std::byte> pixels = pool.slot(index);          // the owner writes here

HostPoolView view(std::move(received_descriptor), stream.slot_count, stream.slot_bytes);
std::span<const std::byte> image = view.slot(index);     // a reader sees the same bytes
```

Both sides map the pool with its pages already in place (`MAP_POPULATE`), so neither the first
frames a camera writes nor the first frames a reader looks at pay for page faults.

Why an anonymous sealed file and not named shared memory (`shm_open`):

- **Nothing to clean up.** There is no name to collide with another instance and no file left in
  `/dev/shm` after a crash. The memory is freed when the last process that holds it goes away.
- **Readers cannot damage it.** The seals stop any process that receives the descriptor from
  mapping it writable, writing to it, or resizing it. One misbehaving reader cannot change what
  the others see, and cannot make the owner fault by shrinking the file under it.
- **Access follows the connection.** Only a process that was handed the descriptor can map the
  pool.

#### CUDA pool

`CudaPool` is one stream's slots in the memory of one CUDA device: a single allocation, with
the slots one stride apart, that the driver exports as a file descriptor
(`cuMemCreate`, `cuMemExportToShareableHandle`). A reader is sent the descriptor like a host
pool's and maps the allocation on the same device with `CudaPoolView`, read-only.

```cpp
const CudaDeviceUuid device = cuda_device_uuid(0);
CudaPool pool(device, stream.slot_count, stream.slot_bytes);
CudaAddress pixels = pool.slot(index);                   // the owner's GPU code writes here

CudaPoolView view(std::move(received_descriptor), device, stream.slot_count, stream.slot_bytes);
CudaAddress image = view.slot(index);                    // a reader's GPU code reads the same memory
```

It keeps what a host pool gives:

- **Nothing to clean up.** The memory has no name, and is freed when the pool and every
  mapping of it are gone. A reader's view stays good when the plugin ends or is killed.
- **A reader's mistake cannot damage it.** A view is mapped read-only, and the device refuses
  a write through it.
- **Access follows the connection.** Only a process that was handed the descriptor can map
  the pool.

What differs:

- **Read-only is the view's doing, not the descriptor's.** The driver cannot seal an
  allocation or export it read-only: a process that maps the descriptor with its own code can
  map it writable. `CudaPoolView` never does, which is what stops a reader's mistake. A
  process that means to write is not stopped; only processes of the plugin's own user can
  connect ("Where a plugin listens").
- **A device is named by its UUID.** A device's index differs from process to process, so a
  stream's description carries the UUID (`nvidia-smi -L` prints it), and each side finds its
  own index for it.
- **The layout is derived on both sides**, as for a host pool: the slots one stride apart,
  rounded up to what the device allocates in. A reader maps the allocation whole, and a
  description that does not fit the allocation it came with is refused by the driver.
- **Addresses are per process.** A slot is at a different address in each process that maps
  the pool; what the processes share is the slot's index.
- **The driver is loaded when CUDA memory is first used** (`libcuda.so.1`), and the library
  does not link against it. `cuda_unavailable()` says why CUDA memory cannot be used in this
  process: built without the CUDA Toolkit, no driver, or no device.

#### Dmabuf pool

`DmabufPool` is a stream's slots as hardware buffers of a Jetson: one buffer per slot, each
a DMA-BUF, allocated by the board's allocator in the layout the stream describes.

```cpp
StreamDescription stream = ...;          // pixel format, size, rows or blocks
describe_dmabuf_stream(stream);          // the board says where the planes are
DmabufPool pool(stream);
camera_sdk.use(pool.descriptor(slot));   // the SDK captures into the buffer

// in the reader, with the descriptors it was sent, one per slot
DmabufPoolView view(std::move(descriptors), stream);
view.cuda_plane(slot, 0);                // rows: where the plane is on the GPU
view.descriptor(slot);                   // the buffer, for the encoder or the image hardware
```

What differs from the other pools:

- **A buffer per slot, and so a descriptor per slot.** The camera SDKs of the board take
  buffers one by one, and a DMA-BUF cannot be cut into slots. A reader is sent a stream's
  descriptors in slot order, and a group may have no more of them than a message carries
  (`MAX_DESCRIPTORS_PER_MESSAGE`); the plugin refuses a camera that has more when it is added.
- **The board lays a buffer out.** Where the planes are and how long a row is are the
  allocator's to decide, so a camera asks (`describe_dmabuf_stream()`), the pool refuses a
  stream that is described in another way, and a reader imports each buffer from the
  description it was sent: the planes, the buffer's size, and for blocks their heights.
  A reader checks the buffer's size against what the kernel says the descriptor holds.
- **A pool of buffers a camera brings.** `DmabufPool(stream, descriptors)` takes a copy of
  each buffer's descriptor instead of allocating: for an SDK that fills only buffers it made
  itself. The stream is described from one of the buffers, in the process that has it
  (`describe_dmabuf_stream(stream, descriptor)`), and the buffer decides the layout. The
  pool checks that each descriptor holds a slot, as a reader does, and gives CUDA nothing:
  the SDK fills these buffers.
- **Rows have CUDA addresses, blocks have none.** The reader gives each buffer in rows to
  CUDA once, when it opens the camera, and for reading only. A buffer in blocks is not
  given to CUDA at all, so a reader of such a camera starts no CUDA.
- **A descriptor cannot be sealed.** What keeps a reader from writing is that the view
  gives it no way to: CUDA has the planes for reading only. A process that means to write
  is not stopped, as for a CUDA pool.
- **A reader's view keeps the buffers.** They live until the pool and every view are gone,
  so what a reader holds stays good when the plugin ends or is killed.
- **One EGL display for the process.** A buffer reaches CUDA as an EGL image, which needs
  the process's EGL display started: the board's default one, or the GPU's own where there
  is no display server. `dmabuf_display()` gives it, for a camera SDK that takes its buffers
  as EGL images and must be told the display, so that EGL is started in one place.
- **The board's libraries are loaded when dmabuf memory is first used**
  (`libnvbufsurface.so.1.0.0`, and `libEGL.so.1` for the way to CUDA), and the library does
  not link against them. The buffer library is asked for by the name it gives itself, with
  its version, as a program linked against it would. That name is the same on JetPack 6 and
  on JetPack 7 while the structures behind it differ, so the camera library is built against
  the headers of the JetPack it runs on. One built for another JetPack refuses every buffer:
  what the board says of it and what CUDA sees do not agree. `dmabuf_unavailable()` says why
  dmabuf memory cannot be used in this process: built without the board's headers, not on a
  Jetson, or a buffer library under another name than this build knows.

#### Sample ring

`ImuRing` holds the newest samples of one inertial sensor, in shared host memory of the
kind a host pool is made of: sealed, and mapped read-only by a reader with `ImuRingView`.

```cpp
ImuRing ring(capacity, "camera.head.imu");
ring.write(samples);                                      // the owner, as samples come

ImuRingView view(std::move(received_descriptor), capacity);
std::vector<ImuSample> since = view.read(begin, end);     // a reader, whenever it likes
```

- **Samples are numbered** from the first one written, and a sample keeps its number. The
  ring starts with the count of samples written, and sample n is at place n modulo the
  capacity. A frame set carries the count at its publication, which is how a reader knows
  which samples go with it.
- **Nothing waits.** The owner writes a sample over the oldest and then raises the count; a
  reader copies the range it wants and looks at the count again, and drops what the owner
  reached meanwhile. There is no lock between processes and no message per sample. Both
  sides go through the ring word by word as atomics, with a memory fence before the owner
  writes over a sample and before the reader looks at the count again, so that what a reader
  keeps is whole on any processor.
- **Why a ring and not the frame event.** Samples come several hundred times a second on a
  thread of their own. In the event, a reader that skips frame sets would lose the samples
  of the ones it skipped, and every sample would wait for the next frame.
- **The layout is part of the protocol**, like a pool's: the count is a `uint64` at offset 0,
  the samples start at offset 64, and a sample is 40 bytes (two `int64` times, then six
  `float32`). `camera_protocol.fbs` has it.

#### Message socket

`MessageListener` and `MessageSocket` are the connection: a Unix domain socket of the
sequenced-packet kind (`SOCK_SEQPACKET`). The owner listens on a socket file, each reader
connects, and either side sends messages with file descriptors attached.

```cpp
MessageListener listener(path);                          // the owner takes the path
listener.listen();                                       // and accepts once it can answer
auto reader = listener.accept(timeout);
const int descriptors[] = { pool.descriptor() };
reader->send(description_bytes, descriptors);

MessageSocket socket = MessageSocket::connect(path);     // a reader
ReceivedMessage message = socket.receive(buffer, timeout);
HostPoolView view(std::move(message.descriptors[0]), slot_count, slot_bytes);
```

- **Whole messages.** One `send` is one `receive`, in order, so there is no framing to get wrong.
- **Sending never blocks.** If a reader stops draining its queue the sender gets `WOULD_BLOCK`
  and moves on; capture never waits for a reader.
- **A dead peer is seen at once.** When a process exits or crashes the other end reads
  `CLOSED`, which is how the frames a crashed reader held are taken back.
- **Owner only.** The socket file is created with mode `0600`.
- **One listener per path.** A lock file next to the socket file (`<path>.lock`) decides who
  owns the path, so of two processes that start together exactly one gets it, and a socket
  file left by a crashed process is replaced safely. Anything else found at the path is left
  alone. The lock file stays behind, empty.
- **The path is taken first, connections come later.** Constructing a listener locks the path
  and puts the socket file there; `listen()` starts accepting. In between, a connect is refused
  at once (`ECONNREFUSED`) rather than queued. A camera plugin takes its endpoint before it
  opens its cameras, so a second copy of it fails early, and listens when it can answer, so no
  reader is left waiting on a plugin that is still starting.
- **A connect never waits.** It is made or refused at once. A listener whose owner has stopped
  accepting keeps every connection in its queue; when the queue is full a connect is refused
  (`EAGAIN`) instead of waiting for that owner, so one stuck plugin cannot hold up a reader
  that is looking through the endpoints.

#### Where a plugin listens

Each camera plugin is a process of its own with an endpoint of its own. A user's endpoints are
socket files in one directory: `$XDG_RUNTIME_DIR/isaaccapture`, or `/tmp/isaaccapture-<uid>`
when that variable is not set. A plugin makes the directory for its owner alone and refuses one
that others can enter.

`default_endpoint_path(instance)` is the socket path of the plugin with that instance name:
`camera-<instance>.sock` in that directory. A plugin's instance name is by default the name of
its backend, and a reader that is told the instance gets the same path.
`default_endpoint_directory()` is the directory itself.

`default_endpoint_paths()` lists the endpoints in that directory, sorted: the socket files with
those names, without the lock files beside them. A reader that was not told which plugin serves
a camera group looks through this list. The call only reads the directory. It does not connect,
so a socket file left by a plugin that was killed is listed too, and the reader finds out when
it connects. A directory that does not exist yet gives an empty list and is not created.

#### Why a socket and shared memory, and not a messaging library

Three things have to cross between the processes: the frame memory, a small event per frame
set, and the news that a peer has gone.

Frame memory is named by a file descriptor: a sealed memory file or an exported CUDA
allocation here, and the same holds for the buffers of hardware capture and codec stacks
(DMA-BUF). Attaching a descriptor to a message on a Unix socket is the standard way to hand
one to another process, so a socket is needed whatever else is used. Once it is there it also
carries the events and reports dead peers, which leaves a messaging library nothing to do.

| Considered | Why it is not used |
|---|---|
| iceoryx2 | It moves self-contained data through host memory that it allocates. Frame memory that exists only as a descriptor would still need a socket beside it, and its C++ binding adds a Rust toolchain to the build. |
| CUDA inter-process handles | A way to share one kind of GPU memory, not a way to connect processes: the handle still has to travel over some connection, and host memory and DMA-BUF are not covered. A CUDA pool is shared by the descriptor the driver exports, over this socket. |
| ZeroMQ, gRPC, DDS | They copy the payload or share host memory only, and none of them pass descriptors. |
| PipeWire, GStreamer | The same mechanism underneath, wrapped in a media graph and, for PipeWire, a daemon. A reader here needs neither. |

### The protocol

What a camera plugin and a reader say to each other over their socket. Each message is one
socket message:

```text
reader                                  plugin
  |  handshake request                     |
  |  (version, group, window, order)       |
  |--------------------------------------->|
  |  handshake response (the group) with   |
  |  the descriptors of each stream's      |
  |  memory and optional IMU ring          |
  |<---------------------------------------|
  |  acquire (after which frame set)       |   newest order only: once per frame set
  |--------------------------------------->|
  |  frame set (lease, slot per stream,    |
  |  times)                                |
  |<---------------------------------------|
  |  release (lease)                       |
  |--------------------------------------->|
```

- **One connection, one purpose.** A connection carries one subscription, so the reader says
  what it came for in its first message and the plugin's answer settles it. A reader that
  wants two groups opens two connections. A request that names no group asks only what the
  plugin publishes, and the response lists every group a reader can subscribe to.
- **The answer comes first.** The handshake response is the first message a plugin sends. The
  subscription is reserved, the response is sent, and only then does delivery start.
- **A refusal ends the connection.** The response then carries the reason: a protocol version
  the plugin no longer speaks, a group that does not exist, or a window that does not fit
  the pool.
- **A newest-order reader asks for each frame set.** `acquire` means: hold the newest frame
  set for me, now if there is one after the one I name, otherwise as soon as there is. The
  frame set is chosen when the request is served, so a reader that was busy gets what the
  camera saw last. An in-order reader is sent every frame set without asking.
- **Closing the connection is the unsubscribe.** Every frame set the reader still held goes
  back to the pool.

#### What this protocol is not

It is spoken between two processes on one machine. A lease id means something on one
connection; a slot index and the file descriptors that travel with the handshake response
name memory of that machine. None of that is a network packet's identity, and nothing here
is a recording format. A transport that sends frames to another machine carries what
identifies a capture there (the group's `session_id` and a frame set's `sequence`, its
times, its flags) in its own messages, and a recorder maps the times to its own timestamps.

For a successful subscription, follow `CameraHandshakeResponse` in the schema below.
Attach pools in stream order. Host and CUDA streams each send one descriptor.
A dmabuf stream sends one per slot in slot order and requires version 3 or later.
For a group with an inertial sensor, append the ring descriptor after all streams
on version 2 or later. A listing carries no descriptors.

#### Schema

The messages are FlatBuffers tables in
[`schema/fbs/camera_protocol.fbs`](../schema/fbs/camera_protocol.fbs), with the other
schemas of the repository. They are never recorded, but they are a contract in the same
way: a reader and a plugin can come from different releases. The golden check of
[`schema`](../schema/README.md) therefore guards them like any other schema, and the same
rules apply: fields are appended with fresh ids and left optional, nothing is renumbered.
The numbers of the messages in their union and the bits of the frame flags are written out
in the schema and pinned by the codec and its tests. Keep all inline structs immutable,
including `CameraPlaneLayout` and `CameraPose`.

A matching golden says the bytes still line up. It does not say two releases still
understand each other, so the rules below are tested with messages built the way a newer
and an older peer would build them.

#### A reader and a plugin from different releases

- **Version.** Each side has a newest and an oldest protocol version it speaks. The reader
  sends its newest; the plugin answers with the older of that and its own newest, and
  refuses a reader that is older than its oldest. The reader checks the answer against its
  own range. A version is added when one side comes to depend on an operation the other
  must carry out; fields and messages that only inform need none.
- **A message type this build does not know** is ignored when its sender marked it
  `skippable`, which is for messages that only inform. Not marked, it is an operation the
  sender counts on, and the receiver does not carry on as if it had not been sent: a plugin
  drops the reader, which the reader notices, and a reader's `open` or `next` fails with
  the reason.
- **A group this build cannot read**, because it uses a pixel format or a kind of memory
  added later, is still listed, with the reason. The groups next to it are
  unaffected, and a reader that asks for it is told why it cannot have it.
- **A request for something added later**, such as a delivery order, is refused with the
  reason.
- **Version 2** sends the descriptor of an inertial sensor's ring after the pools'. A reader
  of version 1 is sent the pools alone, which is what it expects, and reads the camera
  without its samples. Camera parameters and the count of samples in a frame set are fields
  that only inform: an older reader passes them over, and for an older plugin they are empty.
- **Version 3** sends a stream in dmabuf memory with a descriptor per slot, where every
  stream before had one. A reader of an older version counts on one per stream, so it is
  refused such a group with the reason, and still reads the plugin's other groups.

#### Codec

`MessageEncoder` and `decode_message` turn the types of `types.hpp` into bytes and back, so
nothing outside the codec sees FlatBuffers. The encoder reuses its buffer; a frame set is
encoded without allocating. It refuses a message that names more streams, images or planes
than a group can have, and writes nothing in its place.

The decoder treats its input as coming from another process: it verifies the buffer and bounds
the counts that have a limit: streams per group, planes per stream, images per frame set. That
establishes that the bytes are a message, not that what they describe makes sense. Whether a
group's planes fit its slots is checked by `problem_with`, by the plugin for what a backend
declares and by the reader for what it was sent.

### The endpoint

`Endpoint` is a camera plugin's side of the conversation with readers. It puts a `Publisher`
on a socket and speaks the protocol.

```cpp
Publisher publisher;
Endpoint endpoint(publisher, socket_path);             // takes the path

// ... the plugin opens its cameras, and so knows what each one publishes ...
const GroupId head = publisher.add_group(description);
HostPool left(slots, bytes, "head.left"), right(slots, bytes, "head.right");
endpoint.set_group_memory(head, { left.descriptor(), right.descriptor() });
endpoint.start();                                      // readers can connect from here

// ... the backend acquires slots, writes pixels and publishes; readers come and go ...
endpoint.stop();                                       // before the pools go away
```

#### When readers can reach it

An endpoint is visible to readers from `start()` to `stop()`, and at no other time.

- **Constructing it takes the path.** The socket file is there and the path is locked, so a
  second process that wants the same path fails at once with "another process has taken ...",
  before it has opened a camera.
- **Until `start()` a reader that connects is refused at once.** It is not accepted and then
  left waiting for an answer nobody sends. A reader that looks through the user's camera
  plugins ([How a reader finds its camera](#how-a-reader-finds-its-camera)) passes over such
  an endpoint without waiting. So a plugin constructs its endpoint first, opens its cameras,
  and calls `start()` when it can answer.
- **`stop()` gives the path up.** The socket file is removed and a reader is refused again.
  A later `start()` takes the path again.

#### What runs where

- **One thread of its own** accepts readers and handles what they send: the handshake, the
  requests for the newest frame set and the releases. It sleeps in `poll` until a reader
  sends something.
- **A frame set is sent from the thread that publishes** to a reader that is waiting for it:
  straight from `Publisher::publish`, with a send that does not block. There is no queue and
  no hand-over to another thread between a frame set being published and its event being on
  the socket. A frame set that already exists when a newest-order reader asks, and the one
  that follows a release, are sent from the endpoint's thread.
- **The answer to a handshake comes before any frame set.** The subscription is reserved,
  which counts it in the pool's budget, then the response is sent, then delivery starts.
  Capture does not wait for any of it. A reader that is gone before it could be answered
  leaves no reservation behind.

#### When a reader goes away

A closed connection is the signal, whether the reader exited, crashed or was killed. Its
subscription ends and every frame set it held goes back to the pool. A reader that sends
bytes that are not a message, a message only a plugin sends, or an operation this build
does not know, is dropped the same way; other readers are not affected.

Why taking the frame sets back at once is right for host and for CUDA memory, and what
another kind of memory needs before it is served from here, is in
[What publishing, holding and releasing mean](#what-publishing-holding-and-releasing-mean).

#### Logging

`isaaccapture.camera.Endpoint` logs a reader subscribing, being refused and leaving.
A reader that only asks what is published is logged at debug, because a reader that looks for
its camera asks that of every plugin of its user. Nothing is logged per frame.

## Tests

`tests/cpp/core/camera`, built as one executable, `camera_tests`. `ctest -L camera` runs them. A
label is a regular expression, so that also runs the tests of the camera plugins, whose labels
start with `camera_`, and in a build with the Python bindings the Python tests below
(`camera_python`); `ctest -L "^camera$"` is the form that selects this library's tests alone.

- **Unit** (`ctest -L unit`): everything that runs in one process. The endpoint's cases play the
  reader's part with the socket and the codec directly. The reader's cases run it against a
  real endpoint in the same process, and against a stand-in plugin for what a real one does not
  do on demand. The cases about finding a plugin point `XDG_RUNTIME_DIR` at a temporary
  directory and put there what the case is about: plugins with different groups or the same
  one, a plugin that has not started, a socket file nobody is behind, a plugin that does not
  answer, a plugin that refuses the reader or goes away while it is asked.

  The publishing side's cases use stand-in backends, and what they serve is read with a real
  reader in the same process. Camera arguments, options and configuration files: a camera of
  the command line is the plugin's backend's; a plugin takes its own cameras from a file it
  shares with other plugins; a file with cameras and none for the plugin's backend is refused
  with what it names. The host with a camera that publishes on demand, with one whose SDK owns
  the buffers, with one that cannot start, across a camera restart, and with a camera that
  is added while it serves, is lost and is taken back. `run_camera_plugin` on
  a thread, stopped with the signal a plugin process is stopped with: the instance name is the
  backend's unless it is given; the backend is opened once with all its cameras; a camera
  that is not there is waited for and served when it comes; one that goes away and comes
  back goes on for its readers; a camera found after the plugin started; what is served
  without arguments; what ends a plugin with an error; a stop signal that another thread of
  the process is handed; what is answered with the usage.

  Camera parameters and inertial samples: a description with them is encoded and read back
  as it was, and refused when a number in it cannot be; a lens model of a newer plugin
  leaves the pinhole readable, and its shutter or capture moment reads as unknown; a sample
  ring keeps the newest samples, numbers them, and is read while it is written; a frame set comes with the samples since the one before, for a
  reader that takes every frame set and for one that skips; the ring's descriptor goes to a
  reader that knows of it and not to an older one.
- **Integration** (`ctest -L integration`): the cases that start a second process. One sends
  it a pool over the socket: it maps the pool, sees the owner's writes and cannot write itself.
  The others have the reader in the test process and `camera_test_peer`
  (`tests/cpp/core/camera/test_peer`) as the other process, over the real socket. A reader gets
  whole frame sets from a plugin in another process; a reader that was away for sixty frame
  periods is handed a frame set published while it was away; a reader process that is killed
  while it holds frame sets gives them back; a reader is told when the plugin's process is
  killed and can still read what it holds; a reader finds two groups on two plugin processes by
  name, and still finds the one after the other was killed.

- **GPU** (`ctest -L gpu`): the cases that need a CUDA device, which are skipped where there
  is none. A pool and a view of it: the view sees the owner's writes, cannot be written
  through, and keeps the memory when the pool is gone. A camera in CUDA memory behind a host,
  read on the device by a reader, next to one in host memory.

- **Dmabuf memory** (the `gpu` cases named `dmabuf_pool`): skipped anywhere but on a Jetson,
  with a library built there. The board lays a stream out in rows and in blocks; a view sees what
  the owner writes, keeps the buffers when the pool is gone, and gives its descriptors
  back; a buffer in blocks has a descriptor and no address; a camera whose SDK is handed
  the buffers is read by the buffer the SDK filled; a pool is made of buffers a camera
  brings, a camera that brings them publishes in them and keeps them when it comes back, and
  buffers that are not what their camera says are refused; and a reader gets the buffers of a
  plugin in another process and reads them in place. What needs no board runs everywhere:
  the description's rules, the codec, the endpoint sending a descriptor per slot only to
  readers that know of it, and what the library says where there is no Jetson.

`tests/python/core/camera` (`ctest -L camera_python`) reads from the synthetic camera plugin
that is bundled into the package, started as a process and, in one case, through the plugin
manager. Besides the reading, the cases cover the finding, each in a user's directories of
its own: a reader that is told nothing finds the plugin; a listing names the endpoint of its
plugin; two plugins side by side are both found by group; a group on two plugins, and a
group nobody publishes, are errors that name the endpoints and the directory. The cases
that read a camera in CUDA memory as a CuPy array need a CUDA device and CuPy
(`uv run --extra dev --extra cuda pytest`), and are skipped without. A camera's lens
parameters and the samples of its inertial sensor are read as OpenCV and NumPy take them.
