<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="camera-interface-calibration"></a>

<a id="add-a-camera-s-calibration"></a>

# Add a Camera’s Calibration

A reader gets a camera’s parameters with the camera: each stream’s `intrinsics`, the lens,
and its `pose`, where the sensor is. A camera whose SDK holds a calibration publishes it
by itself, as the ZED and OAK cameras do. A camera whose SDK holds none publishes neither:
the sensors of a Jetson are of that kind. For such a camera, write the parameters into a
calibration file and name the file in the camera’s configuration. The plugin reads it and
publishes what it says, and a reader finds the parameters where it finds any camera’s.

This is part of the camera library, so the file and the setting are the same for every
camera plugin. A camera that publishes parameters of its own can be given a file too, and
then the file’s take their place.

<a id="step-1-measure-the-camera"></a>

## Step 1: Measure the camera

Calibrate the camera at the size it publishes: intrinsics are for one image size, and the
plugin refuses a file measured at another. Any tool that reports a pinhole in pixels and
OpenCV’s distortion coefficients does, for example `cv2.calibrateCamera` or
`cv2.fisheye.calibrate` with a checkerboard. What goes into the file:

| Value                  | Meaning                                                                                                                                                                                                                                                                                                                                                                                           |
|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `fx`, `fy`, `cx`, `cy` | The camera matrix, in pixels. Pixels are counted as OpenCV counts them, from the<br/>centre of the upper-left pixel.                                                                                                                                                                                                                                                                              |
| `distortion_model`     | `opencv` for OpenCV’s model, `fisheye` for OpenCV’s fisheye model, `none` for an<br/>image without distortion, such as a rectified one. Left out, it is `none`.                                                                                                                                                                                                                                   |
| `distortion`           | The model’s coefficients in OpenCV’s order: 4, 5, 8, 12 or 14 of<br/>`k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty` for `opencv`, and `k1 k2 k3 k4` for<br/>`fisheye`.                                                                                                                                                                                                                               |
| `pose`                 | Where the stream’s sensor is in the camera’s reference frame: a `position` in<br/>metres and an `orientation`, a unit quaternion `x y z w` that turns the sensor’s<br/>frame into the reference frame. Frames are optical ones: x to the right, y down, z<br/>forward. An orientation written to two decimals or more is taken as the rotation it<br/>rounds: the plugin scales it to length one. |

The reference frame is yours to choose, and one frame serves every stream of a camera. For
a pair it is usually the left sensor, whose pose is then the origin.

### The pose of a pair’s right sensor from OpenCV’s stereo calibration

`cv2.stereoCalibrate` returns `R` and `T`, which take a point from the left
sensor’s frame to the right one’s. The pose of the right sensor in the left sensor’s
frame is the inverse:

```python
from scipy.spatial.transform import Rotation

position = (-R.T @ T).ravel()                    # metres, if the board was in metres
orientation = Rotation.from_matrix(R.T).as_quat()   # x y z w
```

<a id="step-2-write-the-calibration-file"></a>

## Step 2: Write the calibration file

A calibration file lists the camera’s streams by name. A stream’s name is what follows the
camera’s id in the stream’s id: `left` for `head/left`, and `0` for the one stream of
a single sensor. Each stream has `intrinsics`, a `pose` or both, and `width` and
`height` say which image the intrinsics are for.

```yaml
# ~/.config/isaaccapture/head.yaml
streams:
  left:
    width: 1920
    height: 1080
    intrinsics:
      fx: 1052.4
      fy: 1051.9
      cx: 961.3
      cy: 542.7
      distortion_model: opencv
      distortion: [-0.041, 0.012, 0.0003, -0.0002, 0.0]
    pose:
      position: [0.0, 0.0, 0.0]
      orientation: [0.0, 0.0, 0.0, 1.0]
  right:
    width: 1920
    height: 1080
    intrinsics:
      fx: 1053.1
      fy: 1052.6
      cx: 958.8
      cy: 540.2
      distortion_model: opencv
      distortion: [-0.039, 0.010, 0.0001, -0.0004, 0.0]
    pose:
      position: [0.12, 0.0, 0.0]
      orientation: [0.0, 0.0, 0.0, 1.0]
```

<a id="step-3-name-the-file-in-the-camera-s-configuration"></a>

## Step 3: Name the file in the camera’s configuration

`calibration` is a setting of the camera, beside its `backend`. In the configuration
file, a file named without a directory is looked for beside the configuration file. On the
command line the path is taken as written, from the directory the plugin is started in.

### Configuration file

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: argus
    left: 0
    right: 1
    calibration: head.yaml
```

### Command line

```bash
camera_argus_plugin --camera=head:left=0,right=1,calibration=$HOME/.config/isaaccapture/head.yaml
```

Start the plugin as before. It reads the file once, when it starts.

<a id="step-4-read-the-parameters"></a>

## Step 4: Read the parameters

The parameters are in the description a reader gets when it opens the camera.

### Python

```python
from isaaccapture.camera import CameraReader

with CameraReader.open("head") as reader:
    left, right = reader.group.streams
    print(left.intrinsics.matrix, left.intrinsics.distortion)
    print(right.pose.position, right.pose.orientation)
```

### C++

```cpp
CameraReader reader = CameraReader::open("head");
const StreamDescription& left = reader.group().streams[0];
use(left.intrinsics->fx, left.intrinsics->fy, left.intrinsics->cx, left.intrinsics->cy);
use(left.intrinsics->distortion_model, left.intrinsics->distortion);
```

#### IMPORTANT
**The plugin does not run with a calibration file it cannot use.** A file that is not
there, a name the file’s form does not have, a stream the camera does not publish,
intrinsics for another image size, or an orientation that is not a unit quaternion each
stop the plugin with a message that says which. The file’s form and its numbers are
checked when the plugin starts. Whether the file fits its camera, the streams and their
size, shows when the camera is opened, so for a camera that is plugged in after the
plugin started the plugin leaves that camera out and logs why.

### What the file changes, and what it leaves

- The file’s `intrinsics` and `pose` take the place of what the camera says of that
  stream. What the file leaves out stays as the camera said it: a stream that is not in
  the file, or a stream with a `pose` and no `intrinsics`.
- The images are not changed. The plugin publishes the parameters; undistorting or
  rectifying is the reader’s.
- The parameters describe the image as it is published. A camera that is set to another
  size needs a calibration for that size.
- The file is read when the plugin starts. A camera that is unplugged and comes back has
  the parameters its readers were given; start the plugin again after changing the file.
