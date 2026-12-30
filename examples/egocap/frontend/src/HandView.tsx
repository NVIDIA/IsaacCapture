// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The hand view: both hands as the gloves report them, side by side in a panel of their own, the left on the
 * left. Each is drawn flat with the wrist at the bottom and the fingers up, at a size taken from the hand itself,
 * so it shows how the fingers are bent and not where the hand is in the room. Nothing is drawn over a camera
 * picture. A glove that sends nothing leaves a dashed outline and says so in words; with no current tracking
 * sample both halves say that instead, and name no glove.
 *
 * The hands are told apart by colour and by the shape of their joints (discs on the left, diamonds on the
 * right), and every state is also a sentence under the drawing and in the drawing's text alternative.
 */
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { currentTracking } from "./CaptureTree";
import { NO_HAND_DEVICES, type HandDevice, type HandDevices } from "./deviceHealth";
import { DRAWN_JOINTS, fitScale, flattenHand, handBones, smoothReach, type FlatPoint, type HandCell, type HandSide } from "./handProjection";
import { HAND_WRIST, handJointIndex } from "./handJoints";
import type { HandDisplay } from "./trackingDecoder";
import type { AcceptedTracking } from "./useCaptureSession";

/** The drawing's own coordinates: two cells side by side, one per hand. */
const VIEW_WIDTH = 320;
const VIEW_HEIGHT = 158;
/** The wrist sits low in its cell and off-centre toward the outside, which leaves a spread thumb the wider side. */
const WRIST_Y = 146;
const WRIST_X: Record<HandSide, number> = { left: 70, right: VIEW_WIDTH - 70 };
/** The room each wrist has, short of the cell's edges by a joint mark, so no mark is cut off or crosses over. */
const CELLS: Record<HandSide, HandCell> = {
  left: { up: 138, down: 6, left: 64, right: 84 },
  right: { up: 138, down: 6, left: 84, right: 64 },
};
/** Half the width of a joint mark, and of the larger wrist mark. A diamond is wider than a disc of the same
 * weight, so the two shapes are sized to look alike rather than to measure alike. */
const DISC_RADIUS = { joint: 4.4, wrist: 7 };
const DIAMOND_REACH = { joint: 5.6, wrist: 8.8 };

const WRIST = handJointIndex(HAND_WRIST);

/** An open left hand as drawing offsets from the wrist (x to the viewer's right, y up), one line per finger from
 * the wrist out, then the line across the knuckles. It stands in for a hand there is no data for, so it is a
 * fixed picture and never a measurement; the right hand is its mirror image. */
const REST_OUTLINE: ReadonlyArray<ReadonlyArray<readonly [number, number]>> = [
  [[0, 0], [22, 17.6], [41.8, 37.4], [55, 55], [63.8, 70.4]],
  [[0, 0], [15.4, 57.2], [20.9, 88], [24.2, 108.9], [26.4, 125.4]],
  [[0, 0], [0, 61.6], [0, 96.8], [0, 119.9], [0, 138.6]],
  [[0, 0], [-14.3, 57.2], [-18.7, 88], [-22, 108.9], [-23.1, 123.2]],
  [[0, 0], [-26.4, 48.4], [-34.1, 70.4], [-39.6, 86.9], [-42.9, 99]],
  [[15.4, 57.2], [0, 61.6], [-14.3, 57.2], [-26.4, 48.4]],
];

/** What one half of the panel has to show. */
type HandState =
  /** Every joint of the drawing can be placed. */
  | "tracked"
  /** The hand can be drawn, with some joints left out. */
  | "partial"
  /** The glove is reporting, but not the joints a drawing is built on. */
  | "unusable"
  /** The current sample has no data for this hand. */
  | "silent"
  /** There is no current sample: none has arrived, the feed is not live, or the last one has gone stale. Nothing
   * is known about either glove then, so neither is blamed. */
  | "no-sample";

/** The caption of both halves while there is no current sample. It names the tracking data, not a glove. */
const NO_SAMPLE_CAPTION = "No current tracking data";

/** The sentences for each side and state: the caption under the drawing, and the clause that goes into the
 * drawing's text alternative (the left clause opens the sentence, the right one follows a semicolon). */
const WORDS: Record<HandSide, Record<HandState, { caption: string; spoken: string }>> = {
  left: {
    tracked: { caption: "Left hand", spoken: "Left hand tracked" },
    partial: { caption: "Left hand, some joints missing", spoken: "Left hand tracked, some joints missing" },
    unusable: { caption: "Not enough valid joints from the left glove", spoken: "The left glove sends too few valid joints" },
    silent: { caption: "No data from the left glove", spoken: "The left glove sends nothing" },
    "no-sample": { caption: NO_SAMPLE_CAPTION, spoken: "No current tracking data for the left hand" },
  },
  right: {
    tracked: { caption: "Right hand", spoken: "right hand tracked" },
    partial: { caption: "Right hand, some joints missing", spoken: "right hand tracked, some joints missing" },
    unusable: { caption: "Not enough valid joints from the right glove", spoken: "the right glove sends too few valid joints" },
    silent: { caption: "No data from the right glove", spoken: "the right glove sends nothing" },
    "no-sample": { caption: NO_SAMPLE_CAPTION, spoken: "none for the right hand" },
  },
};

/** The mark beside a caption that reports a problem; the mark is decoration, the caption is the message. */
const CAPTION_MARK: Record<HandState, { mark: string; tone: string } | null> = {
  tracked: null,
  partial: { mark: "!", tone: "warning" },
  unusable: { mark: "✗", tone: "critical" },
  silent: { mark: "✗", tone: "critical" },
  "no-sample": { mark: "✗", tone: "critical" },
};

/** One hand ready to draw. */
interface DrawnHand {
  /** What this half shows. */
  state: HandState;
  /** The joints' places in drawing coordinates, by wire index; null when there is no hand to draw. */
  points: ReadonlyArray<FlatPoint | null> | null;
  /** The size the drawing was scaled by, carried to the next sample; null when no hand is drawn, so the next
   * hand to appear starts from its own size. */
  reach: number | null;
}

/** A coordinate as written into the drawing: a tenth of a unit is finer than a screen can show. */
function fmt(value: number): string {
  return value.toFixed(1);
}

/** What both halves show while there is no current sample. */
const NO_SAMPLE: DrawnHand = { state: "no-sample", points: null, reach: null };

/** Works out what one half shows from the hand in the current sample and from the hand's tracking device, which
 * is null when the capture status reports none. */
function drawHand(hand: HandDisplay, side: HandSide, previousReach: number | null, device: HandDevice | null): DrawnHand {
  // A hand the sample marks absent can still carry leftover joint values; they are not a measurement.
  if (!hand.present) return { state: "silent", points: null, reach: null };
  // Nor is the pose the capture session goes on sending for a glove that delivers nothing.
  if (device !== null && !device.delivering) return { state: "silent", points: null, reach: null };
  const flat = flattenHand(hand.joints, side);
  if (flat === null) return { state: "unusable", points: null, reach: null };
  const reach = smoothReach(previousReach, flat.reach);
  const scale = fitScale(flat.points, reach, CELLS[side]);
  // Drawing coordinates grow downward, the hand's frame upward.
  const points = flat.points.map((point) => (point === null ? null : { x: WRIST_X[side] + point.x * scale, y: WRIST_Y - point.y * scale }));
  const complete = DRAWN_JOINTS.every((joint) => points[joint] != null);
  return { state: complete ? "tracked" : "partial", points, reach };
}

/** The dashed outline of an open hand, for a half with no hand to draw. */
function RestOutline({ side }: { side: HandSide }) {
  const mirror = side === "left" ? 1 : -1;
  return (
    <g className="hand-view-outline">
      {REST_OUTLINE.map((line, index) => (
        <polyline key={index} points={line.map(([x, y]) => `${fmt(WRIST_X[side] + mirror * x)},${fmt(WRIST_Y - y)}`).join(" ")} />
      ))}
    </g>
  );
}

/** One joint's mark: a disc on the left hand, a diamond on the right, so the hands differ in more than colour. */
function JointMark({ side, point, wrist }: { side: HandSide; point: FlatPoint; wrist: boolean }) {
  if (side === "left") return <circle cx={fmt(point.x)} cy={fmt(point.y)} r={wrist ? DISC_RADIUS.wrist : DISC_RADIUS.joint} />;
  const reach = wrist ? DIAMOND_REACH.wrist : DIAMOND_REACH.joint;
  const { x, y } = point;
  return <polygon points={`${fmt(x)},${fmt(y - reach)} ${fmt(x + reach)},${fmt(y)} ${fmt(x)},${fmt(y + reach)} ${fmt(x - reach)},${fmt(y)}`} />;
}

/** One hand's bones and joints. The bones are two paths, not a line each, to keep a sample's update small. */
function Skeleton({ side, points }: { side: HandSide; points: ReadonlyArray<FlatPoint | null> }) {
  const solid: string[] = [];
  const bridged: string[] = [];
  for (const bone of handBones(points)) {
    const from = points[bone.from] as FlatPoint;
    const to = points[bone.to] as FlatPoint;
    (bone.bridged ? bridged : solid).push(`M${fmt(from.x)} ${fmt(from.y)}L${fmt(to.x)} ${fmt(to.y)}`);
  }
  return (
    <g className={`hand-view-hand hand-view-hand--${side}`}>
      {solid.length > 0 && <path className="hand-view-bones" d={solid.join("")} />}
      {bridged.length > 0 && <path className="hand-view-bones hand-view-bones--bridged" d={bridged.join("")} />}
      <g className="hand-view-joints">
        {DRAWN_JOINTS.map((joint) => {
          const point = points[joint];
          return point == null ? null : <JointMark key={joint} side={side} point={point} wrist={joint === WRIST} />;
        })}
      </g>
    </g>
  );
}

/** One half's caption: the hand's name, or what is wrong with its data. */
function Caption({ side, state }: { side: HandSide; state: HandState }) {
  const mark = CAPTION_MARK[state];
  return (
    <span className={`hand-view-caption${mark === null ? "" : " hand-view-caption--problem"}`}>
      {mark !== null && (
        <span className={`hand-view-caption-mark tone-${mark.tone}`} aria-hidden="true">
          {mark.mark}
        </span>
      )}
      {WORDS[side][state].caption}
    </span>
  );
}

export interface HandViewProps {
  /** The tracking sample the page currently accepts; null before one arrives and while the feed is not live. */
  trackingSample: AcceptedTracking | null;
  /** Switches the hand view off, exactly as the setting in Settings does. */
  onHide: () => void;
  /** The hands' tracking devices by the capture status; a hand whose device does not deliver is not drawn. */
  handDevices?: HandDevices;
}

/** The hand view panel. It redraws when a new tracking sample arrives and at no other time, apart from a slow
 * tick that lets a sample which has gone stale stop being shown as a live hand. */
export const HandView = memo(function HandView({ trackingSample, onHide, handDevices = NO_HAND_DEVICES }: HandViewProps) {
  const [, forceTick] = useState(0);
  useEffect(() => {
    // Staleness is a matter of elapsed time: without this, the last pose of a stream that stopped would stay up.
    const id = setInterval(() => forceTick((n) => n + 1), 1_000);
    return () => clearInterval(id);
  }, []);

  // The size each hand was last drawn at. It only eases the next drawing's scale, so it is carried in a ref and
  // committed after the render: a state update here would draw every sample twice.
  const reaches = useRef<Record<HandSide, number | null>>({ left: null, right: null });
  const tracking = currentTracking(trackingSample, performance.now());
  // One easing step per sample: a render that brings no new sample (the tick above, a parent's render) must draw
  // the picture it drew before, or the easing rate would follow how often React renders. The devices are one
  // object until a hand's values change (``useHandDevices``), so they do not undo that.
  const { left, right } = useMemo(
    () => ({
      left: tracking === null ? NO_SAMPLE : drawHand(tracking.handLeft, "left", reaches.current.left, handDevices.left),
      right: tracking === null ? NO_SAMPLE : drawHand(tracking.handRight, "right", reaches.current.right, handDevices.right),
    }),
    [tracking, handDevices],
  );
  useEffect(() => {
    reaches.current = { left: left.reach, right: right.reach };
  }, [left, right]);

  return (
    <div className="hand-view">
      <div className="hand-view-header">
        <h3 className="group-sublabel">Hands, as the gloves report them</h3>
        <button type="button" className="hand-view-hide" onClick={onHide} aria-label="Hide the hand view">
          Hide
        </button>
      </div>
      <figure className="hand-view-figure">
        <svg
          className="hand-view-drawing"
          viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
          role="img"
          aria-label={`Both hands as the gloves report them. ${WORDS.left[left.state].spoken}; ${WORDS.right[right.state].spoken}.`}
        >
          {left.points !== null ? <Skeleton side="left" points={left.points} /> : <RestOutline side="left" />}
          {right.points !== null ? <Skeleton side="right" points={right.points} /> : <RestOutline side="right" />}
        </svg>
        <figcaption className="hand-view-captions">
          <Caption side="left" state={left.state} />
          <Caption side="right" state={right.state} />
        </figcaption>
      </figure>
    </div>
  );
});
