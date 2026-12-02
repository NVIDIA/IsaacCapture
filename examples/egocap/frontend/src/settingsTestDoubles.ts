// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Settings bodies for tests, as the backend sends them: a development default with one camera, its operator
 * settings, task files, calibration tools, and an in-memory station registry. */
import type { EffectiveSettings, OperatorSettings, TaskFileContents, TaskFileListing, ToolInfo } from "./settingsApi";
import type { StationChange, StationListing, StationRecord } from "./stationsApi";

/** The operator settings of a site with no camera type or roles chosen, no task file, and calibration not required. */
export const OPERATOR_SETTINGS_FIXTURE: OperatorSettings = {
  camera_type: null,
  camera_types: ["sensing_gmsl", "oak_d"],
  camera_roles: { ego: null, wrist_left: null, wrist_right: null },
  roles: ["ego", "wrist_left", "wrist_right"],
  task_file: null,
  preselected_task: null,
  require_calibration: false,
};

/** A registry with no stations: the configuration-free default, where the deployment's own label applies. */
export const STATIONS_FIXTURE: StationListing = {
  stations: [],
  selected: null,
  roles: ["ego", "wrist_left", "wrist_right"],
  camera_types: ["sensing_gmsl", "oak_d"],
  tracking_devices: [
    { id: "headset", name: "Headset" },
    { id: "controller_left", name: "Left controller" },
    { id: "controller_right", name: "Right controller" },
    { id: "glove_left", name: "Left glove" },
    { id: "glove_right", name: "Right glove" },
  ],
  label: "Station 01",
  locked_reason: null,
};

/** A task-file directory holding one catalog, with nothing imported. */
export const TASK_FILES_FIXTURE: TaskFileListing = { files: ["Kitchen.csv"], imported: [] };

/** That catalog's contents: two tasks of one studio. */
export const KITCHEN_FIXTURE: TaskFileContents = {
  name: "Kitchen.csv",
  format: "studio_csv",
  tasks: [
    { name: "wash_cup", instruction: "Wash the cup in the sink.", studio: "A", scenario: "Sink" },
    { name: "pour_water", instruction: "Pour water into the cup.", studio: "A", scenario: "Counter" },
  ],
};

/** The calibration tools as the backend lists them: this build can launch every one, and the two that calibrate
 * cameras name the camera roles they are for. */
export const TOOLS_FIXTURE: ToolInfo[] = [
  {
    id: "headset_calibration",
    name: "Headset calibration",
    description: "Record a ChArUco board with live guidance, then solve, grade and install the head camera's intrinsics and its position on the headset.",
    applies_to: null,
    camera_roles: ["ego"],
    available: true,
    unavailable_reason: null,
  },
  {
    id: "wrist_camera_calibration",
    name: "Wrist camera calibration",
    description: "Record a ChArUco board with live guidance, then solve, grade and install a wrist camera's intrinsics; the left or the right camera is chosen in the tool.",
    applies_to: null,
    camera_roles: ["wrist_left", "wrist_right"],
    available: true,
    unavailable_reason: null,
  },
  {
    id: "rectification",
    name: "Rectification",
    description: "Choose, preview and save how each camera's picture is corrected; the camera bridge applies it when the capture stack is next started.",
    applies_to: null,
    camera_roles: null,
    available: true,
    unavailable_reason: null,
  },
];

/** Operator settings of a station with a head camera and a left wrist camera, and no right wrist camera. */
export const OPERATOR_WITH_CAMERAS_FIXTURE: OperatorSettings = { ...OPERATOR_SETTINGS_FIXTURE, camera_roles: { ego: "head_cam", wrist_left: "left_cam", wrist_right: null } };

/** A complete `/api/settings` body: a development default with one camera. */
export const SETTINGS_FIXTURE: EffectiveSettings = {
  capture: {
    server_url: "ws://127.0.0.1:8082",
    station_label: "Station 01",
    profile_label: "Headset and hands",
    sources: ["head", "controllers", "hands"],
    plugins: [],
    cameras: [{ name: "head_human_camera", type: "human" }],
  },
  preview: { camera_sample_hz: 10, tracking_sample_hz: 10 },
  station: {
    path: null,
    error: null,
    id: null,
    operator_name: null,
    auto_fill_operator_name: false,
    task_description: null,
    data_dir: null,
  },
  recording: { output_root: "/var/egocap/recordings" },
  quality_checks: {
    error: null,
    defaults_file: "data_check_config.yaml",
    defaults_sha256: "<sha-256 of the defaults file>",
    station_overrides: { "guardrails.gloves_expected": true },
    notices: [],
    effective: {
      guardrails: {
        enabled: true,
        quarantine: true,
        camera_min_fps_enabled: true,
        camera_min_fps_ratio: 0.86,
        freeze_enabled: true,
        freeze_seconds: 1,
        gloves_expected: true,
        tracking_gap_seconds: 1,
        tracking_gap_marks_bad: false,
      },
      duration: { default: { min_duration_s: 1, max_duration_s: 600 }, marks_bad: false },
    },
  },
  visualization: {
    error: null,
    enabled: true,
    host: "127.0.0.1",
    port: 8085,
    public_url: null,
    device: "pico-4-ultra",
    head_model: null,
    head_model_scale: 1,
  },
  recordings_browser: { enabled: false },
  task_files: { dir: "/repo/examples/egocap/data/taskfiles", available: true },
  origins: { allowed: [], trusted_hostnames: null },
};

/** An in-memory station registry that answers like the backend's, so a change shows up in the next listing. */
export function fakeStationRegistry(initial: StationListing = STATIONS_FIXTURE) {
  let listing = initial;
  let nextId = initial.stations.length + 1;
  /** Replace one station and return the listing, as every backend change does. */
  const replace = (id: string, change: (station: StationRecord) => StationRecord): StationListing => {
    listing = { ...listing, stations: listing.stations.map((station) => (station.id === id ? change(station) : station)) };
    return listing;
  };
  /** The label recordings carry: the station in use, else the deployment's own. */
  const relabel = (): StationListing => {
    const inUse = listing.stations.find((station) => station.id === listing.selected);
    listing = { ...listing, label: inUse?.name ?? STATIONS_FIXTURE.label };
    return listing;
  };
  return {
    get listing() {
      return listing;
    },
    set listing(next: StationListing) {
      listing = next;
    },
    /** The station in use, or null. */
    inUse: (): StationRecord | null => listing.stations.find((station) => station.id === listing.selected) ?? null,
    addStation: async (_token: string, fields: StationChange): Promise<StationListing> => {
      const station: StationRecord = {
        id: `st_${nextId++}`,
        name: fields.name ?? "",
        camera_type: fields.camera_type ?? null,
        camera_roles: { ego: null, wrist_left: null, wrist_right: null, ...fields.camera_roles },
        problems: [],
      };
      listing = { ...listing, stations: [...listing.stations, station] };
      return listing;
    },
    updateStation: async (_token: string, id: string, changes: StationChange): Promise<StationListing> => {
      // As the backend does: roles are merged, and a list of required devices replaces the saved one.
      replace(id, (station) => ({ ...station, ...changes, camera_roles: { ...station.camera_roles, ...changes.camera_roles } }));
      return relabel();
    },
    deleteStation: async (_token: string, id: string): Promise<StationListing> => {
      listing = { ...listing, stations: listing.stations.filter((station) => station.id !== id), selected: listing.selected === id ? null : listing.selected };
      return relabel();
    },
    selectStation: async (_token: string, id: string | null): Promise<StationListing> => {
      listing = { ...listing, selected: id };
      return relabel();
    },
  };
}

/** Longer than the slice React's scheduler gives work before it lets other tasks in, in milliseconds. */
const RENDER_SLICE_OUTLASTED_MS = 12;

/**
 * Hold the caller as a slow render does. Called from something a component reads while it renders, it makes that
 * render outlast the scheduler's slice, so the render's effects run in a later task than the one that changed the
 * page: what any render can do on a loaded machine. Whatever must hold by the time the page has changed can then
 * be seen not to, by looking between the two.
 */
export function outlastRenderSlice(): void {
  const until = performance.now() + RENDER_SLICE_OUTLASTED_MS;
  while (performance.now() < until);
}
