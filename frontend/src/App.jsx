import { useEffect, useRef, useState } from "react";

import { apiRequest, apiUrl, clearTokens, getRefreshToken, mediaUrl } from "./api";

const DASHBOARD_VIEW_STORAGE_KEY = "facefinder_dashboard_view";
const DASHBOARD_VIEWS = ["logs", "credentials", "credits", "members", "audit"];
const DATABASE_ONLY_CHECK_KEYS = ["face_center_check", "multiple_faces", "hand_on_face", "face_brightness", "is_face_upside_down"];
const FACE_DETECTOR_MODEL_URL = import.meta.env.VITE_FACE_DETECTOR_MODEL_URL || "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const FACE_LANDMARKER_MODEL_URL = import.meta.env.VITE_FACE_LANDMARKER_MODEL_URL || "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const HAND_LANDMARKER_MODEL_URL = import.meta.env.VITE_HAND_LANDMARKER_MODEL_URL || "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const DEFAULT_CAPTURE_POLICY = {
  minimum_consecutive_passes: 3,
  thresholds: { too_far: 0.25, too_close: 0.35, rotation: 10, dark_check: 60 },
};
const EYE_ASPECT_RATIO_MINIMUM = 0.16;
const INITIAL_CHECKS = { faceCount: null, failures: ["no_face"], consecutivePasses: 0, allPassed: false };
let visionTasksPromise;
const visionModelPromises = new Map();

// Effects can be replaced before the request starts (including StrictMode).
function loadForView(path, onSuccess, onError) {
  const controller = new AbortController();
  const { signal } = controller;
  queueMicrotask(async () => {
    if (signal.aborted) return;
    try {
      const data = await apiRequest(path, { signal });
      if (!signal.aborted) onSuccess(data);
    } catch (error) {
      if (!signal.aborted) onError(error);
    }
  });
  return () => controller.abort();
}

function capturePolicyFromSession(policy) {
  const source = policy && typeof policy === "object" ? policy : {};
  const sourceThresholds = source.thresholds && typeof source.thresholds === "object" ? source.thresholds : {};
  const sourceChecks = source.checks && typeof source.checks === "object" ? source.checks : {};
  return {
    minimum_consecutive_passes: Math.max(1, Number(source.minimum_consecutive_passes) || DEFAULT_CAPTURE_POLICY.minimum_consecutive_passes),
    thresholds: { ...DEFAULT_CAPTURE_POLICY.thresholds, ...sourceThresholds },
    checks: { ...sourceChecks },
  };
}

function isEnabled(value) {
  if (typeof value === "boolean") return value;
  return ["1", "true", "yes", "on"].includes(String(value ?? "").trim().toLowerCase());
}

async function createVisionModel(Model, vision, options) {
  const baseOptions = options.baseOptions || {};
  try {
    return await Model.createFromOptions(vision, {
      ...options,
      baseOptions: { ...baseOptions, delegate: "GPU" },
    });
  } catch (error) {
    console.warn("[FaceFinder] GPU vision delegate unavailable; using CPU", error);
    return Model.createFromOptions(vision, {
      ...options,
      baseOptions: { ...baseOptions, delegate: "CPU" },
    });
  }
}

function loadVisionTasks() {
  if (!visionTasksPromise) {
    visionTasksPromise = import("./vision")
      .then(({ loadVisionRuntime }) => loadVisionRuntime())
      .catch((error) => {
        visionTasksPromise = null;
        throw error;
      });
  }
  return visionTasksPromise;
}

function loadVisionModel(Model, vision, options) {
  const key = `${Model.name}:${JSON.stringify(options)}`;
  if (!visionModelPromises.has(key)) {
    const modelPromise = createVisionModel(Model, vision, options).catch((error) => {
      visionModelPromises.delete(key);
      throw error;
    });
    visionModelPromises.set(key, modelPromise);
  }
  return visionModelPromises.get(key);
}

function pixelBoundingBox(detection, video) {
  const box = detection?.boundingBox;
  if (!box || !video.videoWidth || !video.videoHeight) return null;
  const normalized = Math.abs(Number(box.width)) <= 1 && Math.abs(Number(box.height)) <= 1;
  const scaleX = normalized ? video.videoWidth : 1;
  const scaleY = normalized ? video.videoHeight : 1;
  const originX = Number(box.originX) * scaleX;
  const originY = Number(box.originY) * scaleY;
  const width = Math.abs(Number(box.width)) * scaleX;
  const height = Math.abs(Number(box.height)) * scaleY;
  if (![originX, originY, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
  return { originX, originY, width, height };
}

function faceSizeRatio(detection, video, landmarks) {
  const box = pixelBoundingBox(detection, video);
  const detectionRatio = box ? Math.max(box.width / video.videoWidth, box.height / video.videoHeight) : 0;
  if (!landmarks?.length) return detectionRatio;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const point of landmarks) {
    if (!Number.isFinite(point?.x) || !Number.isFinite(point?.y)) continue;
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
  }
  const landmarkRatio = Math.max(maxX - minX, maxY - minY);
  return landmarkRatio > 0 ? Math.min(detectionRatio || landmarkRatio, landmarkRatio) : detectionRatio;
}

function faceIsCentered(detection, video) {
  const box = pixelBoundingBox(detection, video);
  if (!box || !video.videoWidth || !video.videoHeight) return null;
  const centerX = (box.originX + (box.width / 2)) / video.videoWidth;
  const centerY = (box.originY + (box.height / 2)) / video.videoHeight;
  const left = box.originX / video.videoWidth;
  const right = (box.originX + box.width) / video.videoWidth;
  const top = box.originY / video.videoHeight;
  const bottom = (box.originY + box.height) / video.videoHeight;
  return Math.abs(centerX - 0.5) <= 0.16
    && Math.abs(centerY - 0.5) <= 0.16
    && left >= 0.03 && right <= 0.97 && top >= 0.03 && bottom <= 0.97;
}

function createBrightnessContext() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  return context ? { context, samples: [], isDark: true, darkFrames: 0, brightFrames: 0 } : null;
}

function faceBrightness(video, detection, context) {
  const box = pixelBoundingBox(detection, video);
  if (!box || !context?.context) return null;
  const canvasContext = context.context;
  const size = canvasContext.canvas.width;
  const insetX = box.width * 0.15;
  const insetY = box.height * 0.15;
  const sourceX = Math.max(0, Math.min(video.videoWidth - 1, box.originX + insetX));
  const sourceY = Math.max(0, Math.min(video.videoHeight - 1, box.originY + insetY));
  const sourceWidth = Math.max(1, Math.min(video.videoWidth - sourceX, box.width - insetX * 2));
  const sourceHeight = Math.max(1, Math.min(video.videoHeight - sourceY, box.height - insetY * 2));
  canvasContext.drawImage(video, sourceX, sourceY, sourceWidth, sourceHeight, 0, 0, size, size);
  const pixels = canvasContext.getImageData(0, 0, size, size).data;
  let total = 0;
  for (let index = 0; index < pixels.length; index += 4) total += (0.299 * pixels[index]) + (0.587 * pixels[index + 1]) + (0.114 * pixels[index + 2]);
  context.samples.push(total / Math.max(1, pixels.length / 4));
  if (context.samples.length > 5) context.samples.shift();
  const orderedSamples = [...context.samples].sort((first, second) => first - second);
  return orderedSamples[Math.floor(orderedSamples.length / 2)];
}

function faceIsTooDark(brightness, context, threshold) {
  if (brightness === null || !context || context.samples.length < 3) {
    if (context) context.isDark = true;
    return true;
  }

  if (context.isDark) {
    context.brightFrames = brightness >= threshold + 5 ? context.brightFrames + 1 : 0;
    context.darkFrames = 0;
    if (context.brightFrames >= 3) {
      context.isDark = false;
      context.brightFrames = 0;
    }
  } else {
    context.darkFrames = brightness < threshold - 5 ? context.darkFrames + 1 : 0;
    context.brightFrames = 0;
    if (context.darkFrames >= 3) {
      context.isDark = true;
      context.darkFrames = 0;
    }
  }
  return context.isDark;
}

function landmarkDistance(first, second) {
  if (!first || !second) return null;
  return Math.hypot(first.x - second.x, first.y - second.y);
}

function blendshapeScore(result, names) {
  const categories = result?.faceBlendshapes?.[0]?.categories;
  if (!Array.isArray(categories)) return null;
  const category = categories.find((item) => names.includes(item.categoryName) || names.includes(item.displayName));
  const score = Number(category?.score);
  return Number.isFinite(score) ? score : null;
}

function eyeAspectRatio(landmarks, indices, video) {
  const points = indices.map((index) => landmarks?.[index]);
  if (points.some((point) => !point)) return null;
  const width = Number(video?.videoWidth) || 1;
  const height = Number(video?.videoHeight) || 1;
  const pixelDistance = (first, second) => Math.hypot(
    (first.x - second.x) * width,
    (first.y - second.y) * height,
  );
  const horizontal = pixelDistance(points[0], points[3]);
  if (!horizontal) return null;
  return (pixelDistance(points[1], points[5]) + pixelDistance(points[2], points[4])) / (2 * horizontal);
}

function eyesAreClosed(landmarks, faceBlendshapes, video) {
  const leftRatio = eyeAspectRatio(landmarks, [33, 160, 158, 133, 153, 144], video);
  const rightRatio = eyeAspectRatio(landmarks, [263, 387, 385, 362, 380, 373], video);
  if (leftRatio !== null && rightRatio !== null) {
    return leftRatio < EYE_ASPECT_RATIO_MINIMUM || rightRatio < EYE_ASPECT_RATIO_MINIMUM;
  }

  // Blendshape blink scores are less reliable with glasses, glare, and
  // partially occluded landmarks. Use them only when geometric eye ratios
  // cannot be measured, and require a stronger score to avoid false alerts.
  const leftBlink = blendshapeScore(faceBlendshapes, ["eyeBlinkLeft"]);
  const rightBlink = blendshapeScore(faceBlendshapes, ["eyeBlinkRight"]);
  if (leftBlink !== null && rightBlink !== null) return Math.max(leftBlink, rightBlink) >= 0.65;
  return null;
}

function mouthIsOpen(landmarks, faceBlendshapes) {
  const jawOpen = blendshapeScore(faceBlendshapes, ["jawOpen"]);
  if (jawOpen !== null) return jawOpen >= 0.35;
  const opening = landmarkDistance(landmarks?.[13], landmarks?.[14]);
  const width = landmarkDistance(landmarks?.[61], landmarks?.[291]);
  if (opening === null || !width) return null;
  return opening / width >= 0.25;
}

function matrixRotationDegrees(matrix) {
  const data = matrix?.data;
  if (!data || typeof data.length !== "number" || data.length < 16) return null;
  const row0Scale = Math.hypot(data[0], data[1], data[2]);
  const row1Scale = Math.hypot(data[4], data[5], data[6]);
  const row2Scale = Math.hypot(data[8], data[9], data[10]);
  if (row0Scale < 0.0001 || row1Scale < 0.0001 || row2Scale < 0.0001) return null;
  const trace = (data[0] / row0Scale) + (data[5] / row1Scale) + (data[10] / row2Scale);
  return Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2))) * (180 / Math.PI);
}

function faceOrientation(detection, landmarks, transformationMatrix) {
  const rawAngle = Number(detection?.boundingBox?.angle);
  const hasDetectorAngle = Number.isFinite(rawAngle);
  const normalizedAngle = hasDetectorAngle ? ((rawAngle % 360) + 360) % 360 : 0;
  const detectorRotation = hasDetectorAngle ? Math.min(normalizedAngle, 360 - normalizedAngle) : null;
  const detectorUpsideDown = hasDetectorAngle && normalizedAngle > 135 && normalizedAngle < 225;
  const leftEye = landmarks?.[33];
  const rightEye = landmarks?.[263];
  const nose = landmarks?.[1];
  const upperLip = landmarks?.[13];
  const lowerLip = landmarks?.[14];
  const chin = landmarks?.[152];
  const forehead = landmarks?.[10];
  const hasLandmarkPose = Boolean(leftEye && rightEye && nose && upperLip && lowerLip && chin && forehead);
  if (!hasLandmarkPose) return { rotation: detectorRotation ?? 0, upsideDown: detectorUpsideDown, available: false };

  const eyeMidY = (leftEye.y + rightEye.y) / 2;
  const mouthY = (upperLip.y + lowerLip.y) / 2;
  const eyeRoll = Math.abs(Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * (180 / Math.PI));
  const landmarkRotation = Math.min(eyeRoll, 180 - eyeRoll);
  const eyeMid = { x: (leftEye.x + rightEye.x) / 2, y: (leftEye.y + rightEye.y) / 2, z: ((leftEye.z || 0) + (rightEye.z || 0)) / 2 };
  const horizontal = { x: rightEye.x - leftEye.x, y: rightEye.y - leftEye.y, z: (rightEye.z || 0) - (leftEye.z || 0) };
  const vertical = { x: chin.x - eyeMid.x, y: chin.y - eyeMid.y, z: (chin.z || 0) - eyeMid.z };
  const crossY = (horizontal.z * vertical.x) - (horizontal.x * vertical.z);
  const crossZ = (horizontal.x * vertical.y) - (horizontal.y * vertical.x);
  const eyeToChinPitch = Number.isFinite(crossY) && Number.isFinite(crossZ) && Math.abs(crossZ) > 0.0001 ? Math.atan2(Math.abs(crossY), Math.abs(crossZ)) * (180 / Math.PI) : 0;
  const foreheadToChin = { x: chin.x - forehead.x, y: chin.y - forehead.y, z: (chin.z || 0) - (forehead.z || 0) };
  const foreheadCrossY = (horizontal.z * foreheadToChin.x) - (horizontal.x * foreheadToChin.z);
  const foreheadCrossZ = (horizontal.x * foreheadToChin.y) - (horizontal.y * foreheadToChin.x);
  const foreheadToChinPitch = Number.isFinite(foreheadCrossY) && Number.isFinite(foreheadCrossZ) && Math.abs(foreheadCrossZ) > 0.0001 ? Math.atan2(Math.abs(foreheadCrossY), Math.abs(foreheadCrossZ)) * (180 / Math.PI) : 0;
  const matrixRotation = matrixRotationDegrees(transformationMatrix) || 0;
  return {
    rotation: Math.max(detectorRotation ?? 0, landmarkRotation, eyeToChinPitch, foreheadToChinPitch, matrixRotation),
    upsideDown: detectorUpsideDown || (nose.y < eyeMidY && mouthY < eyeMidY && chin.y < eyeMidY),
    available: true,
  };
}

function handTouchesFace(handResult, detection, video) {
  const box = pixelBoundingBox(detection, video);
  const hands = Array.isArray(handResult?.landmarks) ? handResult.landmarks : [];
  if (!box || !hands.length || !video.videoWidth || !video.videoHeight) return false;
  const paddingX = box.width * 0.08;
  const paddingY = box.height * 0.08;
  const left = box.originX - paddingX;
  const right = box.originX + box.width + paddingX;
  const top = box.originY - paddingY;
  const bottom = box.originY + box.height + paddingY;
  const fingertipIndexes = [4, 8, 12, 16, 20];
  return hands.some((hand) => {
    if (!Array.isArray(hand) || hand.length < 21) return false;
    const points = hand.map((point) => ({ x: Number(point?.x) * video.videoWidth, y: Number(point?.y) * video.videoHeight }));
    if (points.some((point) => !Number.isFinite(point.x) || !Number.isFinite(point.y))) return false;
    const insideFace = (point) => point.x >= left && point.x <= right && point.y >= top && point.y <= bottom;
    return points.slice(1).filter(insideFace).length >= 3 && fingertipIndexes.some((index) => insideFace(points[index]));
  });
}

function evaluateCaptureChecks({ detections, faceLandmarks, facialTransformationMatrix, faceBlendshapes, handLandmarks, video, policy, brightnessContext }) {
  const thresholds = policy.thresholds;
  const checks = policy.checks;
  const failures = [];
  const faceCount = Math.max(detections.length, faceLandmarks?.faceLandmarks?.length || 0);
  if (!faceCount) return { faceCount, failures: ["no_face"] };
  if (checks.multiple_faces && faceCount > 1) return { faceCount, failures: ["multiple_faces"] };
  const detection = detections[0];
  const landmarks = faceLandmarks?.faceLandmarks?.[0];
  if (checks.face_center_check && !faceIsCentered(detection, video)) failures.push("face_center");
  const size = faceSizeRatio(detection, video, landmarks);
  if (size < Number(thresholds.too_far)) failures.push("too_far");
  if (size > Number(thresholds.too_close)) failures.push("too_close");
  const orientation = faceOrientation(detection, landmarks, facialTransformationMatrix);
  const orientationCheckEnabled = checks.is_face_upside_down || Number(thresholds.rotation) > 0;
  if (orientationCheckEnabled && !orientation.available) failures.push("face_orientation_unavailable");
  if (checks.is_face_upside_down && orientation.upsideDown) failures.push("face_upside_down");
  if (orientation.rotation > Number(thresholds.rotation)) failures.push("rotation");
  if (checks.eyes_open_strict) {
    const eyesClosed = eyesAreClosed(landmarks, faceBlendshapes, video);
    if (eyesClosed === true) failures.push("eyes_open_strict");
    else if (eyesClosed === null) failures.push("eyes_check_unavailable");
  }
  if (checks.open_mouth) {
    const mouthOpen = mouthIsOpen(landmarks, faceBlendshapes);
    if (mouthOpen === null || mouthOpen) failures.push("open_mouth");
  }
  if (checks.face_brightness) {
    const brightness = faceBrightness(video, detection, brightnessContext);
    if (faceIsTooDark(brightness, brightnessContext, Number(thresholds.dark_check))) failures.push("face_brightness");
  }
  if (checks.hand_on_face && handTouchesFace(handLandmarks, detection, video)) failures.push("hand_on_face");
  return { faceCount, failures };
}

function capturePolicyMessage(checkResult) {
  const firstFailure = checkResult.failures[0];
  return {
    no_face: "No face detected. Please ensure your face is fully visible and properly lit, then try again.",
    multiple_faces: "Multiple faces detected. Please ensure only one face is visible.",
    face_center: "Face not centered. Please align your face within the frame and ensure proper lighting.",
    too_close: "Face is too close to the camera. Please move slightly backward.",
    too_far: "Face is too far from the camera. Please move slightly closer.",
    rotation: "Please keep your face straight and avoid tilting it.",
    face_upside_down: "Please keep your face upright.",
    face_orientation_unavailable: "Please look directly at the camera and keep your head upright.",
    eyes_open_strict: "Please keep both eyes open and look at the camera.",
    eyes_check_pending: "Hold still while we verify that both eyes are open.",
    eyes_check_unavailable: "Unable to check your eyes clearly. Please face the camera with both eyes visible.",
    open_mouth: "Please close your mouth and keep a neutral expression.",
    hand_on_face: "Please remove your hand from your face.",
    face_brightness: "Face is too dark. Please improve the lighting.",
  }[firstFailure] || (firstFailure === "checks_unavailable" ? "Capture checks are unavailable. Please reload the page." : "Preparing capture checks…");
}


const emptyRegistration = { company_name: "", company_email: "", password: "", first_name: "", last_name: "", phone: "" };
const emptyCredential = {
  capture_image: true,
  capture_video: false, auto_capture: false, check_location: false,
  check_spoofing: false, glasses_detection: false, face_center_check: true,
  eyes_open_strict: true, open_mouth: false, multiple_faces: true, hand_on_face: true,
  face_brightness: true, is_face_upside_down: true, face_mask: false, nakedness_detection: false, gender_check: false, age_check: false,
  mail_alert: false, is_active: true,
  location_to_check: { include: [], exclude: [] },
  video_time: 10, redirect_url: "",
};

function locationPolicyForm(value) {
  const policy = value && typeof value === "object" ? value : {};
  const list = (items) => Array.isArray(items) ? items.map((item) => String(item).trim()).filter(Boolean) : [];
  return { include: list(policy.include), exclude: list(policy.exclude) };
}

function credentialFormFromData(credential) {
  return {
    capture_image: credential.capture_image !== false,
    capture_video: credential.capture_video,
    auto_capture: (credential.video_with_auto_capture ?? credential.auto_capture) === true,
    check_location: credential.check_location,
    check_spoofing: credential.check_spoofing,
    glasses_detection: credential.glasses_detection,
    face_center_check: credential.face_center_check,
    eyes_open_strict: credential.eyes_open_strict,
    open_mouth: credential.open_mouth,
    multiple_faces: credential.multiple_faces,
    hand_on_face: credential.hand_on_face,
    face_brightness: credential.face_brightness,
    is_face_upside_down: credential.is_face_upside_down,
    face_mask: credential.face_mask,
    nakedness_detection: credential.nakedness_detection,
    gender_check: credential.gender_check === true,
    age_check: credential.age_check === true,
    mail_alert: credential.mail_alert,
    is_active: credential.is_active !== false,
    location_to_check: locationPolicyForm(credential.location_to_check),
    video_time: credential.video_time || 10,
    redirect_url: credential.redirect_url || "",
  };
}

function Brand() {
  return <div className="brand"><span className="brand-mark"><i /><i /><i /></span><span><strong>face</strong>finder</span></div>;
}

function Field({ label, ...props }) {
  return <label className="field"><span>{label}</span><input {...props} /></label>;
}

function Toggle({ label, checked, onChange, disabled = false }) {
  return <label className={disabled ? "toggle disabled" : "toggle"}><input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} disabled={disabled} /><span>{label}</span><i className="toggle-switch" aria-hidden="true" /></label>;
}

const COUNTRY_CODES = `AF AL DZ AS AD AO AI AQ AG AR AM AW AU AT AZ BS BH BD BB BY BE BZ BJ BM BT BO BQ BA BW BV BR IO BN BG BF BI CV KH CM CA KY CF TD CL CN CX CC CO KM CG CD CK CR CI HR CU CW CY CZ DK DJ DM DO EC EG SV GQ ER EE SZ ET FK FO FJ FI FR GF PF TF GA GM GE DE GH GI GR GL GD GP GU GT GG GN GW GY HT HM VA HN HK HU IS IN ID IR IQ IE IM IL IT JM JP JE JO KZ KE KI KP KR KW KG LA LV LB LS LR LY LI LT LU MO MG MW MY MV ML MT MH MQ MR MU YT MX FM MD MC MN ME MS MA MZ MM NA NR NP NL NC NZ NI NE NG NU NF MK MP NO OM PK PW PS PA PG PY PE PH PN PL PT PR QA RE RO RU RW BL SH KN LC MF PM VC WS SM ST SA SN RS SC SL SG SX SK SI SJ SB SO ZA GS SS ES LK SD SR SE CH SY TW TJ TZ TH TL TG TK TO TT TN TR TM TC TV UG UA AE GB US UM UY UZ VU VE VN VG VI WF EH YE ZM ZW`.split(/\s+/);
const COUNTRY_DISPLAY_NAMES = typeof Intl !== "undefined" && Intl.DisplayNames ? new Intl.DisplayNames(["en"], { type: "region" }) : null;
const COUNTRY_OPTIONS = COUNTRY_CODES.map((code) => ({ code, name: COUNTRY_DISPLAY_NAMES?.of(code) || code })).sort((first, second) => first.name.localeCompare(second.name));

function CountryMultiSelect({ label, value, onChange, disabled = false }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const pickerRef = useRef(null);
  const selected = Array.isArray(value) ? value : [];
  const visibleOptions = COUNTRY_OPTIONS.filter((country) => country.name.toLowerCase().includes(query.trim().toLowerCase()));

  useEffect(() => {
    function closePicker(event) {
      if (pickerRef.current && !pickerRef.current.contains(event.target)) setOpen(false);
    }
    document.addEventListener("mousedown", closePicker);
    return () => document.removeEventListener("mousedown", closePicker);
  }, []);

  function toggleCountry(countryName) {
    onChange(selected.includes(countryName) ? selected.filter((item) => item !== countryName) : [...selected, countryName]);
  }

  return <div className="country-multi-select" ref={pickerRef}>
    <span className="country-field-label">{label}</span>
    <div className={`country-picker-control ${open ? "open" : ""} ${disabled ? "disabled" : ""}`} onClick={() => !disabled && setOpen(true)}>
      <div className="country-chip-list">{selected.map((country) => <span className="country-chip" key={country}>{country}<button type="button" onClick={(event) => { event.stopPropagation(); toggleCountry(country); }} disabled={disabled}>×</button></span>)}<input value={query} onChange={(event) => { setQuery(event.target.value); setOpen(true); }} onFocus={() => setOpen(true)} placeholder={selected.length ? "Add country…" : "Select countries…"} disabled={disabled} /></div>
      {selected.length > 0 && <button type="button" className="country-clear-button" onClick={(event) => { event.stopPropagation(); onChange([]); }} disabled={disabled}>×</button>}
      <span className="country-chevron">⌄</span>
    </div>
    {open && !disabled && <div className="country-picker-menu"><div className="country-picker-menu-header"><button type="button" onClick={() => onChange(COUNTRY_OPTIONS.map((country) => country.name))}>Select all countries</button><span>{selected.length}/{COUNTRY_OPTIONS.length}</span></div><div className="country-options">{visibleOptions.length ? visibleOptions.map((country) => <button type="button" className={selected.includes(country.name) ? "selected" : ""} key={country.code} onClick={() => toggleCountry(country.name)}><span>{selected.includes(country.name) ? "✓" : ""}</span>{country.name}</button>) : <div className="country-no-results">No countries found.</div>}</div></div>}
  </div>;
}

function passwordValidationError(value) {
  if (typeof value !== "string" || value.length < 8) return "Password must be at least 8 characters.";
  if (!/[A-Za-z]/.test(value) || !/\d/.test(value)) return "Password must contain at least one letter and one number.";
  return "";
}

function AuthScreen({ mode, setMode, onAuthenticated }) {
  const [form, setForm] = useState(mode === "register" ? emptyRegistration : { email: "", password: "" });
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [darkCard, setDarkCard] = useState(false);

  function update(field, value) {
    setForm((current) => ({ ...current, [field]: value }));
  }

  async function submit(event) {
    event.preventDefault();
    if (mode === "register") {
      const passwordError = passwordValidationError(form.password);
      if (passwordError) {
        setError(passwordError);
        return;
      }
    }
    setLoading(true);
    setError("");
    try {
      const path = mode === "register" ? "/companies/" : "/auth/login/";
      const result = await apiRequest(path, { method: "POST", body: JSON.stringify(form) });
      if (mode === "register") {
        setForm({ email: form.company_email, password: "" });
        setMode("login");
        setNotice("Company created successfully. Please sign in to continue.");
      } else {
        onAuthenticated(result);
      }
    } catch (requestError) {
      setError(requestError.message || "Unable to continue.");
    } finally {
      setLoading(false);
    }
  }

  const passwordError = mode === "register" && form.password ? passwordValidationError(form.password) : "";
  const passwordHint = form.password ? (passwordError || "Password format looks good.") : "Use at least 8 characters, including one letter and one number.";

  return <div className="auth-page">
    <main className="auth-main">
      <section className="auth-copy">
        <div className="workspace-pill">✧ &nbsp; COMPANY WORKSPACE</div>
        <h1>Your verification<br />operations,<br /><span>clear and under<br />control.</span></h1>
        <p>Monitor IPV activity, manage credentials, and run assisted verification from one secure workspace.</p>
        <div className="trust-cards"><div><b>♢</b><strong>Protected access</strong><small>Secure authenticated sessions</small></div><div><b>♧</b><strong>Operational clarity</strong><small>Focused workspace controls</small></div><div><b>✧</b><strong>Trusted platform</strong><small>Role-aware authorization</small></div></div>
      </section>
      <section className={darkCard ? "auth-panel theme-dark" : "auth-panel"}>
        <div className="auth-card-top"><Brand /><button className="theme-button" onClick={() => setDarkCard((value) => !value)} aria-label="Toggle theme">{darkCard ? "☀" : "☾"}</button></div>
        <div className="eyebrow">COMPANY WORKSPACE</div>
        <h2>{mode === "register" ? "Create your workspace" : "Welcome back"}</h2>
        <p className="intro">{mode === "register" ? "Set up your company workspace and owner account." : "Sign in to manage identity verification operations and reporting."}</p>
        <form onSubmit={submit}>
          {mode === "register" ? <>
            <div className="form-grid two"><Field label="Company name" value={form.company_name} onChange={(event) => update("company_name", event.target.value)} placeholder="John Company" autoComplete="organization" required /><Field label="Company email" type="email" value={form.company_email} onChange={(event) => update("company_email", event.target.value)} placeholder="john@gmail.com" autoComplete="email" required /></div>
            <div className="form-grid two"><Field label="First name" value={form.first_name} onChange={(event) => update("first_name", event.target.value)} placeholder="John" autoComplete="given-name" required /><Field label="Last name" value={form.last_name} onChange={(event) => update("last_name", event.target.value)} placeholder="Face" autoComplete="family-name" required /></div>
            <div className="form-grid two"><div className="password-field"><Field label="Password" type="password" minLength="8" value={form.password} onChange={(event) => update("password", event.target.value)} placeholder="Minimum 8 characters" autoComplete="new-password" required aria-invalid={Boolean(passwordError)} /><small className={passwordError ? "password-hint invalid" : form.password ? "password-hint valid" : "password-hint"}>{passwordHint}</small></div><Field label="Phone" type="tel" value={form.phone} onChange={(event) => update("phone", event.target.value)} placeholder="9876543210" autoComplete="tel" required /></div>
          </> : <><Field label="Email or username" type="email" value={form.email} onChange={(event) => update("email", event.target.value)} placeholder="Enter email or username" autoComplete="email" required /><label className="field"><span>Password</span><div className="input-with-action"><input type={showPassword ? "text" : "password"} value={form.password} onChange={(event) => update("password", event.target.value)} placeholder="Enter your password" autoComplete="current-password" required /><button type="button" className="eye-button" onClick={() => setShowPassword((value) => !value)} aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? "◉" : "◎"}</button></div></label></>}
          {error && <div className="error">{error}</div>}
          {notice && <div className="success">{notice}</div>}
          <button className="workspace-button" type="submit" disabled={loading}>{loading ? "Please wait…" : mode === "register" ? "Create company  →" : "♢  Enter company workspace  →"}</button>
        </form>
        <div className="auth-footer"><span>♢ &nbsp; Protected company access</span><button className="text-button" onClick={() => { const nextMode = mode === "register" ? "login" : "register"; setMode(nextMode); setForm(nextMode === "register" ? emptyRegistration : { email: form.company_email || form.email || "", password: "" }); setError(""); setNotice(""); }}>{mode === "register" ? "Already have an account? Sign in" : "Register now"}</button></div>
      </section>
    </main>
  </div>;
}

function QrIllustration({ generated }) {
  const cells = Array.from({ length: 121 }, (_, index) => {
    const row = Math.floor(index / 11);
    const column = index % 11;
    const inFinder = (startRow, startColumn) => row >= startRow && row < startRow + 3 && column >= startColumn && column < startColumn + 3;
    const finderCell = (startRow, startColumn) => {
      const innerRow = row - startRow;
      const innerColumn = column - startColumn;
      return Math.max(innerRow, innerColumn) === 0 || Math.min(innerRow, innerColumn) === 2 || (innerRow === 1 && innerColumn === 1);
    };
    const finder = (inFinder(0, 0) && finderCell(0, 0)) || (inFinder(0, 8) && finderCell(0, 8)) || (inFinder(8, 0) && finderCell(8, 0));
    const data = ((row * 7 + column * 11 + row * column) % 5) < 2;
    return <span key={index} className={finder || data ? "qr-cell filled" : "qr-cell"} />;
  });

  return <div className={generated ? "qr-illustration generated" : "qr-illustration"} aria-hidden="true">
    <div className="qr-glow" />
    <div className="qr-phone"><div className="qr-speaker" /><div className="qr-screen"><div className="qr-grid">{cells}</div><span className="qr-logo">ff</span></div><div className="qr-home" /></div>
    <div className="qr-hand"><span /><i /></div>
  </div>;
}

function RecordingProgress({ duration }) {
  const progressRef = useRef(null);

  useEffect(() => {
    const progressElement = progressRef.current;
    if (!progressElement) return undefined;

    const durationMs = Math.max(1, Number(duration) || 10) * 1000;
    const startedAt = performance.now();
    let frameId;

    const updateProgress = (now) => {
      const progress = Math.min(1, Math.max(0, (now - startedAt) / durationMs));
      progressElement.style.setProperty("--recording-angle", `${progress * 360}deg`);
      if (progress < 1) frameId = requestAnimationFrame(updateProgress);
    };

    progressElement.style.setProperty("--recording-angle", "0deg");
    frameId = requestAnimationFrame(updateProgress);

    return () => cancelAnimationFrame(frameId);
  }, [duration]);

  return <span ref={progressRef} className="camera-recording-progress" aria-hidden="true"><span /></span>;
}

function CameraFrame({ cameraState, cameraError, videoRef, checksPassed, previewUrl, previewType, isRecording = false, recordingDuration = 10 }) {
  if (previewUrl) {
    return <div className="camera-stage capture-preview-stage">
      <div className="camera-corner top-left" /><div className="camera-corner top-right" /><div className="camera-corner bottom-left" /><div className="camera-corner bottom-right" />
      <div className="camera-ring valid"><div className="camera-feed">
        {previewType === "video"
          ? <video className="capture-preview" src={previewUrl} autoPlay loop muted playsInline aria-label="Recorded verification video" />
          : <img className="capture-preview" src={previewUrl} alt="Captured verification" />}
      </div></div>
    </div>;
  }
  return <div className="camera-stage">
    <div className="camera-corner top-left" /><div className="camera-corner top-right" /><div className="camera-corner bottom-left" /><div className="camera-corner bottom-right" />
    <div className={`camera-ring${checksPassed ? " valid" : ""}${isRecording ? " recording" : ""}${isRecording && !checksPassed ? " recording-warning" : ""}`}>
      {isRecording && <RecordingProgress duration={recordingDuration} />}
      <div className="camera-feed"><video ref={videoRef} autoPlay playsInline muted /></div>
    </div>
    {(cameraState === "waiting_location" || cameraState === "starting") && <div className="camera-overlay camera-loading"><span className="camera-spinner" />{cameraState === "starting" ? "Restoring camera preview…" : "Waiting for location…"}</div>}
    {cameraState === "error" && <div className="camera-overlay camera-error-overlay"><span className="camera-spinner" />{cameraError || "Unable to start the camera."}</div>}
  </div>;
}

function VerificationResultScreen() {
  const params = new URLSearchParams(window.location.search);
  const transactionId = params.get("transaction_id") || "";
  const status = params.get("status") || "captured";
  return <div className="verification-state-page">
    <Brand />
    <div className="verification-state-card">
      <span className="verification-state-icon success">✓</span>
      <h1>Verification completed</h1>
      <p>Your verification was completed successfully.</p>
      {transactionId && <small className="verification-hash">Transaction: {transactionId}</small>}
      <small className="verification-hash">Status: {status}</small>
    </div>
  </div>;
}

function QrJourneyScreen({ expiresAt, onExpired }) {
  const expiryTimestamp = expiresAt ? new Date(expiresAt).getTime() : null;
  const [remaining, setRemaining] = useState(() => (
    Number.isFinite(expiryTimestamp)
      ? Math.max(0, Math.ceil((expiryTimestamp - Date.now()) / 1000))
      : null
  ));

  useEffect(() => {
    if (!Number.isFinite(expiryTimestamp)) {
      setRemaining(null);
      return undefined;
    }
    const updateRemaining = () => setRemaining(Math.max(0, Math.ceil((expiryTimestamp - Date.now()) / 1000)));
    updateRemaining();
    const timer = window.setInterval(updateRemaining, 1000);
    return () => window.clearInterval(timer);
  }, [expiryTimestamp]);

  useEffect(() => {
    if (remaining === 0) onExpired?.();
  }, [remaining, onExpired]);

  return <div className="qr-journey-page">
    <div className="qr-journey-content">
      <div className="qr-journey-icon" aria-hidden="true"><span>◌</span><b>▦</b></div>
      <h1>QR journey in progress. Please complete the capture on your mobile device.</h1>
      <p>{remaining === null
        ? "Waiting for your phone to open the QR code…"
        : <>Time Remaining: {Math.floor(remaining / 60)}:{String(remaining % 60).padStart(2, "0")}</>}</p>
    </div>
  </div>;
}

function VerificationScreen({ hash }) {
  const qrUid = new URLSearchParams(window.location.search).get("qr_uid") || "";
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const cameraRequestRef = useRef(null);
  const cameraUsersRef = useRef(0);
  const recorderRef = useRef(null);
  const recordingTimerRef = useRef(null);
  const [session, setSession] = useState(null);
  const [sessionState, setSessionState] = useState("loading");
  const [sessionError, setSessionError] = useState("");
  const [cameraState, setCameraState] = useState("starting");
  const [cameraError, setCameraError] = useState("");
  const [captureState, setCaptureState] = useState("ready");
  const [captureError, setCaptureError] = useState("");
  const [capturePreviewUrl, setCapturePreviewUrl] = useState("");
  const [capturePreviewType, setCapturePreviewType] = useState("");
  const [captureResultMessage, setCaptureResultMessage] = useState("Capture completed successfully ✓");
  const pendingCaptureRef = useRef(null);
  const recordingAttemptRef = useRef(0);
  const submittingCaptureRef = useRef(false);
  const [locationState, setLocationState] = useState("not_required");
  const [locationCoords, setLocationCoords] = useState(null);
  const [qrDataUrl, setQrDataUrl] = useState("");
  const [qrLoading, setQrLoading] = useState(false);
  const [qrExpiresAt, setQrExpiresAt] = useState(null);
  const [qrExpiresIn, setQrExpiresIn] = useState(null);
  const [qrJourneyActive, setQrJourneyActive] = useState(false);
  const autoCaptureTriggeredRef = useRef(false);
  const [faceDetectionState, setFaceDetectionState] = useState("idle");
  const [captureChecks, setCaptureChecks] = useState(INITIAL_CHECKS);
  const latestChecks = useRef(INITIAL_CHECKS);
  const liveChecksActive = captureState === "ready" || captureState === "recording";
  // Keep the public verification journey light by default on every page load.
  // The toggle still changes the theme for the current session, but a reload
  // starts from the predictable light theme again.
  const [theme, setTheme] = useState("light");

  useEffect(() => {
    const qrQuery = qrUid ? `?qr_uid=${encodeURIComponent(qrUid)}` : "";
    return loadForView(
      `/backend/get_transaction_information/${encodeURIComponent(hash)}/${qrQuery}`,
      (response) => {
        const sessionData = response?.data || response;
        // Fetch the vision code while the browser handles camera/location permission.
        loadVisionTasks().catch(() => {});
        setSession(sessionData);
        // A reload starts the main URL at its normal capture screen. QR state
        // is intentionally local to the QR generated in this browser tab.
        // The qr_uid page never shows the desktop waiting overlay.
        setQrDataUrl("");
        setQrExpiresAt(null);
        setQrExpiresIn(null);
        setQrJourneyActive(false);
        setSessionState("ready");
      },
      (error) => {
        setSessionError(error.message || "This verification session is invalid or expired.");
        setSessionState("error");
      },
    );
  }, [hash, qrUid]);

  useEffect(() => {
    if (!session || qrUid || !qrDataUrl) return undefined;
    const events = new EventSource(apiUrl(`/backend/verification/${encodeURIComponent(hash)}/qr-events/`));
    events.addEventListener("qr_opened", (event) => {
      try {
        const payload = JSON.parse(event.data || "{}");
        if (payload.expires_at) setQrExpiresAt(new Date(payload.expires_at).getTime());
      } catch {
        // The event still means the QR journey has started.
      }
      setQrJourneyActive(true);
    });
    events.addEventListener("expired", () => setQrJourneyActive(false));
    events.addEventListener("completed", () => setQrJourneyActive(false));
    events.addEventListener("invalid", () => setQrJourneyActive(false));
    events.onerror = () => events.close();
    return () => events.close();
  }, [hash, qrUid, qrDataUrl, session]);

  useEffect(() => {
    if (!session) return undefined;
    if (!session.check_location) {
      setLocationState("not_required");
      return undefined;
    }
    let disposed = false;
    let permissionStatus;
    const checkLocation = (permissionState = permissionStatus?.state) => {
      if (disposed) return;
      if (permissionState === "granted") {
        setLocationState("allowed");
        getLocation({ background: true }).catch(() => { });
        return;
      }
      if (permissionState === "denied") {
        setLocationState("denied");
        return;
      }
      setLocationState("checking");
      getLocation().catch(() => { });
    };
    const handlePermissionChange = () => {
      if (disposed) return;
      checkLocation(permissionStatus?.state);
    };
    const retryWhenPageIsActive = () => {
      if (!document.hidden) checkLocation(permissionStatus?.state);
    };
    setCameraState("waiting_location");
    setLocationState("checking");
    window.addEventListener("focus", retryWhenPageIsActive);
    document.addEventListener("visibilitychange", retryWhenPageIsActive);
    if (navigator.permissions?.query) {
      navigator.permissions.query({ name: "geolocation" }).then((status) => {
        if (disposed) return;
        permissionStatus = status;
        permissionStatus.addEventListener?.("change", handlePermissionChange);
        checkLocation(permissionStatus.state);
      }).catch(checkLocation);
    } else {
      checkLocation();
    }
    return () => {
      disposed = true;
      permissionStatus?.removeEventListener?.("change", handlePermissionChange);
      window.removeEventListener("focus", retryWhenPageIsActive);
      document.removeEventListener("visibilitychange", retryWhenPageIsActive);
    };
  }, [session]);

  useEffect(() => {
    if (!session) return undefined;
    let disposed = false;
    let stream;
    let stopTimer;

    if (session.check_location && locationState !== "allowed") return undefined;
    cameraUsersRef.current += 1;
    setCameraState("starting");
    setCameraError("");

    const stopIfUnused = (candidate) => {
      stopTimer = window.setTimeout(() => {
        if (cameraUsersRef.current > 0) return;
        if (candidate && streamRef.current === candidate) {
          streamRef.current = null;
          candidate.getTracks().forEach((track) => track.stop());
        }
      }, 0);
    };

    async function startCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("Camera access is not available in this browser.");
        setCameraState("error");
        return;
      }
      try {
        if (streamRef.current?.active) {
          stream = streamRef.current;
        } else {
          const request = cameraRequestRef.current || navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: { ideal: 720 }, height: { ideal: 720 } },
            audio: false,
          });
          cameraRequestRef.current = request;
          stream = await request;
          if (cameraRequestRef.current === request) cameraRequestRef.current = null;
        }
        if (disposed) {
          if (cameraUsersRef.current === 0) stopIfUnused(stream);
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
        setCameraState("ready");
      } catch (error) {
        if (cameraRequestRef.current) cameraRequestRef.current = null;
        const message = error?.name === "NotAllowedError"
          ? "Camera permission is blocked. Allow camera access and reload the page."
          : error?.name === "NotReadableError" || error?.name === "AbortError"
            ? "Camera is already in use by another app or browser tab."
            : error?.name === "OverconstrainedError"
              ? "This camera does not support the requested video settings."
              : "Unable to start the camera. Please try again.";
        console.warn("[FaceFinder] camera_start_failed", error.name, error.message || "");
        setCameraError(message);
        setCameraState("error");
      }
    }

    startCamera();
    return () => {
      disposed = true;
      cameraUsersRef.current = Math.max(0, cameraUsersRef.current - 1);
      if (stopTimer) window.clearTimeout(stopTimer);
      if (stream && cameraUsersRef.current === 0) stopIfUnused(stream);
    };
  }, [session, locationState]);

  useEffect(() => {
    if (capturePreviewUrl || cameraState !== "ready" || !videoRef.current || !streamRef.current) return;
    videoRef.current.srcObject = streamRef.current;
    videoRef.current.play().catch(() => { });
  }, [capturePreviewUrl, cameraState, qrJourneyActive]);

  useEffect(() => {
    latestChecks.current = INITIAL_CHECKS;
    setCaptureChecks(INITIAL_CHECKS);
    if (!liveChecksActive || qrJourneyActive || !session || (session.check_location && locationState !== "allowed") || !videoRef.current) {
      setFaceDetectionState("idle");
      return undefined;
    }

    const policy = capturePolicyFromSession(session?.capture_policy);
    const needsFaceLandmarker = policy.checks.is_face_upside_down
      || policy.checks.eyes_open_strict
      || policy.checks.open_mouth
      || policy.checks.multiple_faces
      || Number(policy.thresholds.rotation) > 0;
    const needsHandLandmarker = policy.checks.hand_on_face;
    const brightnessContext = policy.checks.face_brightness ? createBrightnessContext() : null;
    const video = videoRef.current;
    const useVideoFrames = typeof video.requestVideoFrameCallback === "function";
    let frameId;
    const scheduleFrame = (callback) => {
      frameId = useVideoFrames
        ? video.requestVideoFrameCallback(callback)
        : window.requestAnimationFrame(callback);
    };
    let disposed = false;
    let lastDetectionAt = 0;
    let lastDetectorTimestamp = 0;
    let lastVideoTime = -1;
    let consecutivePasses = 0;
    let closedEyeFrameStreak = 0;
    setFaceDetectionState("loading");

    async function startFaceDetection() {
      try {
        const { vision, FaceDetector, FaceLandmarker, HandLandmarker } = await loadVisionTasks();
        if (disposed) return;
        const [detector, faceLandmarker, handLandmarker] = await Promise.all([
          loadVisionModel(FaceDetector, vision, {
            baseOptions: { modelAssetPath: FACE_DETECTOR_MODEL_URL },
            runningMode: "VIDEO",
            minDetectionConfidence: policy.checks.multiple_faces ? 0.25 : 0.35,
            minSuppressionThreshold: 0.3,
          }),
          needsFaceLandmarker ? loadVisionModel(FaceLandmarker, vision, {
            baseOptions: { modelAssetPath: FACE_LANDMARKER_MODEL_URL },
            runningMode: "VIDEO",
            numFaces: policy.checks.multiple_faces ? 5 : 1,
            minFaceDetectionConfidence: policy.checks.multiple_faces ? 0.35 : 0.5,
            minFacePresenceConfidence: policy.checks.multiple_faces ? 0.35 : 0.5,
            minTrackingConfidence: 0.5,
            outputFaceBlendshapes: Boolean(policy.checks.eyes_open_strict || policy.checks.open_mouth),
            outputFacialTransformationMatrixes: true,
          }) : Promise.resolve(null),
          needsHandLandmarker ? loadVisionModel(HandLandmarker, vision, {
            baseOptions: { modelAssetPath: HAND_LANDMARKER_MODEL_URL },
            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          }) : Promise.resolve(null),
        ]);

        if (disposed) {
          return;
        }

        setFaceDetectionState("ready");

        const detectFrame = (timestamp) => {
          if (disposed) return;
          if (video.readyState >= 2 && video.videoWidth && video.currentTime !== lastVideoTime && timestamp - lastDetectionAt >= 140) {
            lastVideoTime = video.currentTime;
            lastDetectionAt = timestamp;
            try {
              const detectorTimestamp = Math.max(lastDetectorTimestamp + 1, Math.round(timestamp));
              const result = detector.detectForVideo(video, detectorTimestamp);
              const hasFace = Boolean(result.detections?.length);
              const multiple = policy.checks.multiple_faces && result.detections?.length > 1;
              const landmarks = hasFace && !multiple ? faceLandmarker?.detectForVideo(video, detectorTimestamp) : null;
              const hands = hasFace && !multiple && !(policy.checks.multiple_faces && landmarks?.faceLandmarks?.length > 1)
                ? handLandmarker?.detectForVideo(video, detectorTimestamp) : null;
              lastDetectorTimestamp = detectorTimestamp;
              const evaluatedChecks = evaluateCaptureChecks({
                detections: result.detections || [],
                faceLandmarks: landmarks,
                facialTransformationMatrix: landmarks?.facialTransformationMatrixes?.[0],
                faceBlendshapes: landmarks,
                handLandmarks: hands,
                video,
                policy,
                brightnessContext,
              });
              const eyeWasReportedClosed = evaluatedChecks.failures.includes("eyes_open_strict");
              closedEyeFrameStreak = eyeWasReportedClosed ? closedEyeFrameStreak + 1 : 0;
              const checks = eyeWasReportedClosed && closedEyeFrameStreak < 3
                ? {
                  ...evaluatedChecks,
                  failures: [
                    ...evaluatedChecks.failures.filter((failure) => failure !== "eyes_open_strict"),
                    "eyes_check_pending",
                  ],
                }
                : evaluatedChecks;
              const checksPassed = checks.failures.length === 0;
              consecutivePasses = checksPassed ? consecutivePasses + 1 : 0;
              const stableChecksPassed = checksPassed && consecutivePasses >= policy.minimum_consecutive_passes;
              const nextChecks = { ...checks, consecutivePasses, allPassed: stableChecksPassed };
              const previous = latestChecks.current;
              latestChecks.current = nextChecks;
              // The exact streak goes into the upload. Only visible changes need a render.
              if (previous.faceCount !== nextChecks.faceCount || previous.allPassed !== nextChecks.allPassed
                || previous.failures.length !== nextChecks.failures.length
                || previous.failures.some((failure, i) => failure !== nextChecks.failures[i])) {
                setCaptureChecks(nextChecks);
              }
            } catch (error) {
              console.warn("[FaceFinder] capture_checks_failed", error);
              setFaceDetectionState("error");
              latestChecks.current = { ...INITIAL_CHECKS, failures: ["checks_unavailable"] };
              setCaptureChecks(latestChecks.current);
              return;
            }
          }
          scheduleFrame(detectFrame);
        };

        scheduleFrame(detectFrame);
      } catch (error) {
        if (disposed) return;
        console.warn("[FaceFinder] capture_checks_unavailable", error);
        setFaceDetectionState("error");
        setCaptureChecks({ ...INITIAL_CHECKS, failures: ["checks_unavailable"] });
      }
    }

    startFaceDetection();
    return () => {
      disposed = true;
      if (frameId !== undefined) {
        if (useVideoFrames) video.cancelVideoFrameCallback(frameId);
        else window.cancelAnimationFrame(frameId);
      }
    };
  }, [session, locationState, qrJourneyActive, liveChecksActive]);

  useEffect(() => () => {
    window.clearTimeout(recordingTimerRef.current);
    recorderRef.current?.stop();
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  useEffect(() => () => {
    if (capturePreviewUrl) URL.revokeObjectURL(capturePreviewUrl);
  }, [capturePreviewUrl]);

  function getLocation({ background = false } = {}) {
    if (!session?.check_location) return Promise.resolve(null);
    if (locationCoords) return Promise.resolve(locationCoords);
    if (!navigator.geolocation) {
      setLocationState("denied");
      return Promise.reject(new Error("Location access is required for this verification."));
    }
    return new Promise((resolve, reject) => navigator.geolocation.getCurrentPosition(
      (position) => {
        setLocationCoords(position.coords);
        setLocationState("allowed");
        resolve(position.coords);
      },
      (error) => {
        console.warn("[FaceFinder] location_request_failed", { code: error.code, message: error.message });
        if (!background) setLocationState("denied");
        reject(new Error("Please allow location access to continue."));
      },
      { enableHighAccuracy: false, timeout: 20000, maximumAge: 60000 },
    ));
  }

  async function submitCapture(captures, checks) {
    const coordinates = await getLocation();
    setCaptureState("uploading");
    const capturePath = `/backend/verification/${encodeURIComponent(session.transaction_id)}/capture/`;
    const formData = new FormData();

    captures.forEach(({ blob, fieldName, filename }) => {
      formData.append(fieldName, new File([blob], filename, { type: blob.type || "application/octet-stream" }), filename);
    });
    if (qrUid) formData.append("qr_uid", qrUid);
    if (coordinates) {
      formData.append("latitude", String(coordinates.latitude));
      formData.append("longitude", String(coordinates.longitude));
      formData.append("location", session.location || `${coordinates.latitude}, ${coordinates.longitude}`);
      formData.append("source", "gps");
    }
    formData.append("capture_checks", JSON.stringify({
      failures: checks.failures,
      face_count: checks.faceCount,
      consecutive_passes: checks.consecutivePasses,
    }));

    const response = await fetch(apiUrl(capturePath), {
      method: "POST",
      body: formData,
      credentials: "include",
      headers: {
        Accept: "application/json",
      },
    });
    const contentType = response.headers.get("content-type") || "";
    const responseData = contentType.includes("application/json")
      ? await response.json()
      : null;
    if (!response.ok) {
      throw new Error(responseData?.detail || "Unable to complete the verification capture.");
    }

    // The backend remains the source of truth for the final redirect URL.
    // The browser only navigates after the backend confirms a successful save.
    const target = responseData?.redirect_url || (response.redirected ? response.url : "");
    if (!target) throw new Error("Capture completed but no redirect target was returned.");
    window.location.assign(target);
  }

  function captureImageBlob() {
    const video = videoRef.current;
    if (!video?.videoWidth || !video.videoHeight) throw new Error("Camera is not ready yet.");
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    // The live selfie preview is horizontally mirrored. Mirror the captured
    // still as well so the submitted photo has the same orientation the user
    // sees on screen instead of appearing reversed after capture.
    const context = canvas.getContext("2d");
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve, reject) => canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Unable to capture an image."));
        return;
      }
      const filename = `face-${session.transaction_id}.jpg`;
      resolve({ blob, filename });
    }, "image/jpeg", .92));
  }

  async function captureImage(checks) {
    const { blob, filename } = await captureImageBlob();
    const captures = [{ blob, fieldName: "image", filename }];
    const previewUrl = URL.createObjectURL(blob);
    pendingCaptureRef.current = {
      captures,
      previewUrl,
      captureChecks: checks,
    };
    setCapturePreviewUrl(previewUrl);
    setCapturePreviewType("image");
    setCaptureResultMessage("Image captured successfully!");
    setCaptureState("pending");
    setCameraState("captured");
  }

  async function captureVideo(checks, initialImage = null) {
    const stream = streamRef.current;
    if (!stream) throw new Error("Camera is not ready yet.");
    if (typeof MediaRecorder === "undefined") throw new Error("This browser does not support video recording.");
    const videoStream = new MediaStream(stream.getVideoTracks());
    const captures = initialImage ? [{ ...initialImage, fieldName: "image" }] : [];
    const attempt = recordingAttemptRef.current + 1;
    recordingAttemptRef.current = attempt;
    const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(videoStream, mimeType ? { mimeType } : undefined);
    const chunks = [];
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => {
      window.clearTimeout(recordingTimerRef.current);
      if (recordingAttemptRef.current !== attempt) return;
      setCaptureState("error");
      setCaptureError("Unable to record the verification video.");
    };
    recorder.onstop = async () => {
      window.clearTimeout(recordingTimerRef.current);
      if (recorderRef.current === recorder) recorderRef.current = null;
      if (recordingAttemptRef.current !== attempt) return;
      try {
        const recordedType = recorder.mimeType || mimeType || "video/webm";
        const videoBlob = new Blob(chunks, { type: recordedType });
        if (!videoBlob.size) throw new Error("The verification video is empty. Please record again.");
        captures.push({ blob: videoBlob, fieldName: "video", filename: `face-${session.transaction_id}.webm` });
        // In dual mode the still is captured before recording starts. The
        // backend then validates the image first and the video second, so an
        // image failure never starts a video submission.
        if (!initialImage && isEnabled(session.capture_image)) {
          const image = await captureImageBlob();
          captures.unshift({ ...image, fieldName: "image" });
        }
        if (recordingAttemptRef.current !== attempt) return;
        const previewUrl = URL.createObjectURL(videoBlob);
        pendingCaptureRef.current = {
          captures,
          previewUrl,
          captureChecks: checks,
        };
        setCapturePreviewUrl(previewUrl);
        setCapturePreviewType("video");
        setCaptureResultMessage(isEnabled(session.capture_image) ? "Image and video captured successfully!" : "Video captured successfully!");
        setCaptureState("pending");
        setCameraState("captured");
      } catch (error) {
        if (recordingAttemptRef.current !== attempt) return;
        setCaptureState("error");
        setCaptureError(error.message || "Unable to capture the verification video.");
      }
    };
    recorder.start(250);
    setCaptureState("recording");
    const duration = Math.max(1, Math.min(300, Number(session.video_time) || 10)) * 1000;
    recordingTimerRef.current = window.setTimeout(() => {
      if (recorder.state !== "inactive") recorder.stop();
    }, duration);
  }

  async function capture() {
    const locationReady = !session.check_location || locationState === "allowed";
    const checks = latestChecks.current;
    if (!locationReady || cameraState !== "ready" || faceDetectionState !== "ready" || !checks.allPassed || captureState !== "ready") return;
    setCaptureError("");
    try {
      if (isEnabled(session.capture_image) && isEnabled(session.capture_video)) {
        // Capture the image first. This preserves the requested dual-flow
        // order: image checks must pass before recording the video.
        const image = await captureImageBlob();
        await captureVideo(checks, image);
      } else if (isEnabled(session.capture_video)) await captureVideo(checks);
      else await captureImage(checks);
    } catch (error) {
      // Keep the failed capture in an explicit error state.  Returning to
      // `ready` here makes the Capture button look usable while the previous
      // capture has already failed; the user must Retake instead.
      setCaptureState("error");
      setCaptureError(error.message || "Unable to capture verification.");
    }
  }

  async function submitPendingCapture() {
    const pendingCapture = pendingCaptureRef.current;
    if (!pendingCapture || captureState === "uploading" || submittingCaptureRef.current) return;
    submittingCaptureRef.current = true;
    setCaptureError("");
    setCaptureState("uploading");
    try {
      await submitCapture(pendingCapture.captures, pendingCapture.captureChecks);
    } catch (error) {
      pendingCaptureRef.current = null;
      setCaptureState("error");
      setCaptureError(error.message || "Unable to upload the captured verification.");
    } finally {
      submittingCaptureRef.current = false;
    }
  }

  function retakeCapture() {
    recordingAttemptRef.current += 1;
    recorderRef.current?.stop();
    window.clearTimeout(recordingTimerRef.current);
    if (pendingCaptureRef.current?.previewUrl) URL.revokeObjectURL(pendingCaptureRef.current.previewUrl);
    else if (capturePreviewUrl) URL.revokeObjectURL(capturePreviewUrl);
    pendingCaptureRef.current = null;
    setCapturePreviewUrl("");
    setCapturePreviewType("");
    setCaptureResultMessage("Capture completed successfully ✓");
    setCaptureError("");
    setCaptureState("ready");
    setCameraState("ready");
    autoCaptureTriggeredRef.current = false;
  }

  useEffect(() => {
    const autoCaptureEnabled = isEnabled(session?.video_with_auto_capture ?? session?.auto_capture);
    const videoCaptureEnabled = isEnabled(session?.capture_video);
    const autoCaptureReady = Boolean(session && autoCaptureEnabled && videoCaptureEnabled && cameraState === "ready" && (!session.check_location || locationState === "allowed") && faceDetectionState === "ready" && captureChecks.allPassed);
    if (!autoCaptureReady || captureState !== "ready" || autoCaptureTriggeredRef.current) return;
    autoCaptureTriggeredRef.current = true;
    capture().catch((error) => {
      setCaptureState("error");
      setCaptureError(error.message || "Unable to capture verification.");
    });
  }, [session, cameraState, locationState, faceDetectionState, captureChecks.allPassed, captureState]);

  useEffect(() => {
    const autoSubmitEnabled = isEnabled(session?.video_with_auto_capture ?? session?.auto_capture)
      && isEnabled(session?.capture_video);
    if (!autoSubmitEnabled || captureState !== "pending" || !pendingCaptureRef.current) return;
    void submitPendingCapture();
  }, [session, captureState]);

  function cancelVerification() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    window.history.back();
  }

  async function generateQr() {
    setQrLoading(true);
    try {
      const [{ default: QRCode }, response] = await Promise.all([
        import("qrcode"),
        apiRequest(`/backend/verification/${encodeURIComponent(hash)}/qr/`, { method: "POST" }),
      ]);
      const qr = response?.data || response;
      const dataUrl = await QRCode.toDataURL(qr.url, {
        errorCorrectionLevel: "M",
        width: 240,
        margin: 2,
        color: { dark: "#111827", light: "#ffffff" },
      });
      setQrDataUrl(dataUrl);
      setQrExpiresAt(qr.expires_at ? new Date(qr.expires_at).getTime() : null);
      setQrExpiresIn(null);
      setQrJourneyActive(false);
    } catch (error) {
      setCaptureError("Unable to generate the QR code.");
    } finally {
      setQrLoading(false);
    }
  }

  useEffect(() => {
    if (!qrExpiresAt) {
      setQrExpiresIn(null);
      return undefined;
    }
    const updateExpiry = () => {
      const remaining = Math.max(0, Math.ceil((qrExpiresAt - Date.now()) / 1000));
      setQrExpiresIn(remaining);
    };
    updateExpiry();
    const timer = window.setInterval(updateExpiry, 1000);
    return () => window.clearInterval(timer);
  }, [qrExpiresAt]);

  if (sessionState === "loading") return <div className="verification-state-page"><Brand /><p>Validating verification session…</p></div>;
  if (sessionState === "error") {
    const errorText = sessionError || "Verification link is invalid.";
    const isExpired = /expired/i.test(errorText);
    const isUsed = /already been used/i.test(errorText);
    const isInvalid = /invalid/i.test(errorText);
    const stateTitle = isUsed
      ? "Verification link already used"
      : isExpired
        ? (qrUid ? "QR code has expired" : "Verification link has expired")
        : isInvalid ? "Verification link is invalid" : "Verification link unavailable";
    const stateEyebrow = isUsed
      ? "SESSION COMPLETE"
      : isExpired
        ? "SESSION EXPIRED"
        : isInvalid ? "SESSION INVALID" : "SESSION UNAVAILABLE";
    const stateClass = isUsed || isExpired ? "verification-state-card expired" : "verification-state-card";
    return <div className="verification-state-page">
      <Brand />
      <div className={stateClass}>
        <span className={isUsed || isExpired ? "verification-state-icon expired" : "verification-state-icon"}>{isUsed ? "✓" : isExpired ? "◷" : "!"}</span>
        <span className="verification-state-eyebrow">{stateEyebrow}</span>
        <h1>{stateTitle}</h1>
        <p>{errorText}</p>
      </div>
    </div>;
  }
  if (!qrUid && qrJourneyActive) return <QrJourneyScreen expiresAt={qrExpiresAt || session?.qr_expires_at} onExpired={() => setQrJourneyActive(false)} />;

  const locationReady = !session.check_location || locationState === "allowed";
  const captureActionReady = cameraState === "ready" && locationReady && faceDetectionState === "ready" && captureChecks.allPassed && captureState === "ready";
  const captureReady = captureActionReady;
  const displayedCameraState = session.check_location && !locationReady ? "waiting_location" : cameraState;
  const recordingWarning = captureState === "recording" && captureChecks.failures.length > 0;
  const verificationStatus = captureState === "error"
    ? captureError || "Unable to complete capture. Please retake."
    : captureState === "pending"
    ? isEnabled(session.video_with_auto_capture ?? session.auto_capture) && isEnabled(session.capture_video)
      ? "Capture complete. Submitting automatically…"
      : captureResultMessage
    : captureState === "captured"
      ? captureResultMessage
        : captureState === "recording"
          ? recordingWarning ? capturePolicyMessage(captureChecks) : "Recording… Keep your face correctly positioned"
          : captureState === "uploading"
            ? "Uploading secure capture…"
            : cameraState === "error"
              ? cameraError || "Unable to start the camera."
              : cameraState === "starting"
                ? "Preparing your capture session…"
                : !locationReady
                  ? "Waiting for location…"
                  : faceDetectionState === "error"
                    ? "Face detection is unavailable. Please reload the page."
                    : faceDetectionState !== "ready"
                      ? "Preparing face detection…"
                      : captureChecks.failures.length
                        ? capturePolicyMessage(captureChecks)
                        : captureReady
                          ? "Face is correctly positioned"
                          : "Hold still while we verify your face…";
  const verificationStatusClass = captureState === "error"
    ? "verification-status error"
    : captureChecks.failures.includes("eyes_check_pending")
      ? "verification-status checking"
    : !recordingWarning && (captureState === "recording" || captureState === "pending" || captureState === "captured" || captureReady)
      ? "verification-status passed"
      : "verification-status";
  const captureLabel = captureState === "captured"
    ? "Captured"
    : captureState === "recording"
      ? "Recording…"
      : captureState === "uploading"
        ? "Uploading…"
        : locationState === "checking"
          ? "Waiting for location…"
          : captureChecks.faceCount === 0
            ? "Face required"
            : faceDetectionState !== "ready"
              ? "Preparing…"
              : "Capture";
  const qrHasBeenGenerated = Boolean(qrDataUrl);
  const qrExpired = Boolean(qrHasBeenGenerated && qrExpiresAt && qrExpiresIn === 0);
  const recordingDuration = Math.max(1, Math.min(300, Number(session.video_time) || 10));

  return <div className={`verification-page ${theme === "dark" ? "theme-dark" : "theme-light"}`}>
    <header className="verification-header">
      <div className="verification-header-inner">
        <Brand />
        <div className="verification-header-actions">
          <span className="security-badge">♢&nbsp; Secure biometric verification</span>
          <button
            type="button"
            className="verification-theme-toggle"
            onClick={() => setTheme((current) => current === "dark" ? "light" : "dark")}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            aria-pressed={theme === "dark"}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span>
            <span className="theme-toggle-label">{theme === "dark" ? "Light" : "Dark"}</span>
          </button>
        </div>
      </div>
    </header>
    {cameraState === "error" && <div className="camera-permission-banner">{cameraError || "Unable to start the camera."}</div>}
    <main className={qrUid ? "verification-main qr-mobile-main" : "verification-main"}>
      <section className="verification-camera-panel verification-card">
        <CameraFrame cameraState={displayedCameraState} cameraError={cameraError} videoRef={videoRef} checksPassed={captureState === "recording" ? captureChecks.allPassed : captureReady} previewUrl={capturePreviewUrl} previewType={capturePreviewType} isRecording={captureState === "recording"} recordingDuration={recordingDuration} />
        <p className={verificationStatusClass}>{verificationStatus}</p>
        {captureError && captureState !== "error" && <p className="camera-help">{captureError}</p>}
        <div className={captureState === "captured" || captureState === "error" ? "capture-actions single" : "capture-actions"}>
          {captureState === "pending"
            ? isEnabled(session.video_with_auto_capture ?? session.auto_capture) && isEnabled(session.capture_video)
              ? <><button className="retake-button" onClick={retakeCapture}>Retake</button><button className="primary-button capture-submit-button" disabled>Submitting…</button></>
              : <><button className="retake-button" onClick={retakeCapture}>Retake</button><button className="primary-button capture-submit-button" onClick={submitPendingCapture}>Submit</button></>
            : captureState === "captured" || captureState === "error"
              ? <button className="retake-button" onClick={retakeCapture}>Retake</button>
              : <><button className="cancel-button" onClick={cancelVerification} disabled={captureState === "uploading"}>Cancel</button><button className={captureState === "recording" ? "capture-button recording" : captureActionReady ? "capture-button active valid" : "capture-button"} onClick={capture} disabled={!captureActionReady}>{captureLabel}</button></>}
        </div>
        <small className="verification-hash">Session: {hash.slice(0, 8)}…</small>
      </section>
      {!qrUid && <aside className={`qr-panel ${qrExpired ? "expired" : ""} ${qrDataUrl ? "has-qr" : "no-qr"}`}>
        <div className="qr-art-wrap">{qrExpired ? <div className="qr-expired-art" aria-hidden="true"><span>◷</span><b>!</b></div> : qrDataUrl ? <img className="real-qr" src={qrDataUrl} alt="Verification session QR code" /> : <QrIllustration />}</div>
        <h1>{qrExpired ? "QR Code has expired" : qrDataUrl ? "Continue on your phone" : "Generate QR Code"}</h1>
        <p>{qrExpired ? "Expired QR Code. For security, it was valid for just 5 minutes. Generate a new one to proceed." : qrDataUrl ? "Scan the QR code with your phone camera to continue securely." : "Generate your QR code to continue face verification."}</p>
        {!qrExpired && qrDataUrl && <div className="qr-ready"><span>✓</span> QR code ready to scan</div>}
        {!qrExpired && qrDataUrl && qrExpiresIn !== null && <div className="qr-expiry"><span>◷</span><div><small>QR EXPIRES IN</small><strong>{Math.floor(qrExpiresIn / 60)}:{String(qrExpiresIn % 60).padStart(2, "0")} minutes</strong></div><b>♢</b></div>}
        <button className="generate-button" onClick={generateQr} disabled={qrLoading}>{qrLoading ? "Generating…" : qrExpired || !qrDataUrl ? "Generate" : "Regenerate"}</button>
      </aside>}
    </main>
    {captureState === "uploading" && <div className="capture-submitting-overlay" role="status" aria-live="polite"><div className="capture-submitting-content"><span className="capture-submitting-spinner"><span>◉</span></span><p>Just a moment… we're getting things ready for you</p></div></div>}
    {session.check_location && (locationState === "checking" || locationState === "denied") && <div className="location-modal-backdrop"><section className="location-modal" role="alertdialog" aria-modal="true" aria-labelledby="location-title">
      <div className="location-illustration"><span>×</span></div>
      <div className="location-copy"><h2 id="location-title">Location Access Denied!</h2><p>Oops! It seems location access is not allowed. Please enable location services to proceed with capturing your image.</p></div>
      <div className="location-steps"><strong>To enable location access, please follow these steps:</strong><p><b>1.</b> Click the lock icon near the URL in your browser <span>ⓘ</span></p><p><b>2.</b> Select “Site Settings” or “Permissions”. <span>⚙</span></p><p><b>3.</b> Find “Location” and set it to “Allow”. <span>⌖</span></p><p><b>4.</b> Reload the page and try again <span>↻</span></p></div>
    </section></div>}
  </div>;
}

function Sidebar({ activeView, setActiveView, session, onLogout }) {
  const items = [
    ["logs", "⌁", "IPV Logs"],
    ["credentials", "⌘", "Credentials"],
    ["credits", "▣", "Credits"],
    ["members", "♙", "Company members"],
    ["audit", "◷", "Audit logs"],
  ];
  return <aside className="sidebar">
    <div className="sidebar-brand"><Brand /><button className="collapse-button">‹</button></div>
    <nav>{items.map(([key, icon, label]) => <button key={key} className={activeView === key ? "nav-item active" : "nav-item"} onClick={() => setActiveView(key)}><span>{icon}</span>{label}</button>)}</nav>
    <div className="sidebar-bottom"><div className="account"><span className="avatar">{(session.member.first_name || "U").slice(0, 1).toUpperCase()}</span><div><strong>{session.member.first_name} {session.member.last_name}</strong><small>{session.member.role}</small></div></div><button className="logout-button" onClick={onLogout}>Sign out</button></div>
  </aside>;
}

function PageHeader({ title, description, action }) {
  return <div className="page-header"><div><div className="eyebrow">{title.toUpperCase()}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

function LogsView({ logs, total, filters, setFilters, applyFilters, downloadLogs, loading, pagination, onPageChange, onPageSizeChange }) {
  function selectStatus(status) {
    const nextFilters = { ...filters, status };
    setFilters(nextFilters);
    applyFilters(nextFilters);
  }

  const pageStart = pagination.total === 0 ? 0 : ((pagination.page - 1) * pagination.page_size) + 1;
  const pageEnd = Math.min(pagination.page * pagination.page_size, pagination.total);
  const firstPage = Math.max(1, Math.min(pagination.page - 2, pagination.page_count - 4));
  const lastPage = Math.min(pagination.page_count, firstPage + 4);
  const pageNumbers = Array.from({ length: Math.max(0, lastPage - firstPage + 1) }, (_, index) => firstPage + index);

  return <>
    <PageHeader title="IPV Logs" description="Review verification transactions for your company." action={<button className="secondary-button" onClick={downloadLogs} disabled={loading}>Download CSV</button>} />
    <section className="filter-card"><div className="form-grid three"><Field label="From date" type="date" value={filters.from} onChange={(event) => setFilters((current) => ({ ...current, from: event.target.value }))} /><Field label="To date" type="date" value={filters.to} onChange={(event) => setFilters((current) => ({ ...current, to: event.target.value }))} /><label className="field"><span>Status</span><select value={filters.status} onChange={(event) => selectStatus(event.target.value)}><option value="">All statuses</option><option value="captured">Captured</option><option value="initiated">Initiated</option><option value="failed">Failed</option></select></label></div><div className="filter-actions"><button className="primary-button compact" onClick={() => applyFilters()}>Apply filter</button><button className="secondary-button compact" onClick={() => { const nextFilters = { from: "", to: "", status: "captured" }; setFilters(nextFilters); applyFilters(nextFilters); }}>Clear filter</button></div></section>
    <section className="table-card logs-card"><div className="table-heading logs-table-heading"><div className="segmented" role="tablist" aria-label="Transaction status"><button type="button" role="tab" aria-selected={filters.status === "captured"} className={filters.status === "captured" ? "selected" : ""} onClick={() => selectStatus("captured")}>Captured</button><button type="button" role="tab" aria-selected={filters.status === "initiated"} className={filters.status === "initiated" ? "selected" : ""} onClick={() => selectStatus("initiated")}>Initiated</button></div><div className="logs-heading-actions"><strong>Total: {total.toLocaleString()}</strong><label className="audit-page-size"><span>Rows per page</span><select value={pagination.page_size} onChange={(event) => onPageSizeChange(Number(event.target.value))} disabled={loading}><option value="10">10</option><option value="25">25</option><option value="50">50</option></select></label></div></div><div className="table-scroll"><table><thead><tr><th>Transaction ID</th><th>Latitude</th><th>Longitude</th><th>Status</th><th>Date &amp; time</th><th>Media</th></tr></thead><tbody>{loading ? <tr><td colSpan="6" className="empty">Loading transactions…</td></tr> : logs.length === 0 ? <tr><td colSpan="6" className="empty">No transactions found.</td></tr> : logs.map((item) => <tr key={item.transaction_pk}><td className="mono">{item.transaction_id}</td><td>{item.latitude || "—"}</td><td>{item.longitude || "—"}</td><td><span className={`status ${item.status}`}>{item.status}</span></td><td>{new Date(item.created_at).toLocaleString()}</td><td className="actions">{item.image_url ? <a href={mediaUrl(item.image_url)} target="_blank" rel="noreferrer">Image</a> : <span>—</span>}{item.video_url ? <a href={mediaUrl(item.video_url)} target="_blank" rel="noreferrer">Video</a> : <span>—</span>}</td></tr>)}</tbody></table></div><div className="audit-pagination logs-pagination"><span className="audit-range">Showing <strong>{pageStart}–{pageEnd}</strong> of <strong>{pagination.total.toLocaleString()}</strong> transactions</span><div className="pagination-controls"><button className="page-button page-arrow" onClick={() => onPageChange(pagination.page - 1)} disabled={loading || !pagination.has_previous} aria-label="Previous page">‹</button>{pageNumbers.map((page) => <button className={page === pagination.page ? "page-button selected" : "page-button"} key={page} onClick={() => onPageChange(page)} disabled={loading}>{page}</button>)}<button className="page-button page-arrow" onClick={() => onPageChange(pagination.page + 1)} disabled={loading || !pagination.has_next} aria-label="Next page">›</button></div></div></section>
  </>;
}

function CreditsView({ credits, ledger, refreshCredits, rechargeCredits, loading, canRecharge }) {
  const [rechargeForm, setRechargeForm] = useState({ face: "", video: "" });
  const faceBalance = Number(credits?.face || 0);
  const videoBalance = Number(credits?.video || 0);

  async function submitRecharge() {
    const success = await rechargeCredits(rechargeForm);
    if (success) setRechargeForm({ face: "", video: "" });
  }

  function walletStatus(balance) {
    return balance > 0 ? "Active" : "Empty";
  }

  return <>
    <PageHeader title="Credits" description="Manage your face and video verification wallets." action={<button className="credit-refresh-button" onClick={refreshCredits} disabled={loading}>↻ <span>{loading ? "Refreshing…" : "Refresh"}</span></button>} />
    <section className="wallet-grid">
      <article className="wallet-card face-wallet">
        <div className="wallet-card-header"><div className="wallet-title"><span className="wallet-icon">▣</span><div><h2>Face Wallet</h2><small>FACE_VERIFICATION</small></div></div><span className={`wallet-status ${faceBalance > 0 ? "active" : "empty"}`}>{walletStatus(faceBalance)}</span></div>
        <div className="wallet-stat-grid"><div><small>Balance</small><strong>{faceBalance.toLocaleString()}</strong><span>credits available</span></div><div><small>Billing</small><strong>Prepaid</strong><span>1 credit per successful face capture</span></div></div>
      </article>
      <article className="wallet-card video-wallet">
        <div className="wallet-card-header"><div className="wallet-title"><span className="wallet-icon">▣</span><div><h2>Video Wallet</h2><small>VIDEO_VERIFICATION</small></div></div><span className={`wallet-status ${videoBalance > 0 ? "active" : "empty"}`}>{walletStatus(videoBalance)}</span></div>
        <div className="wallet-stat-grid"><div><small>Balance</small><strong>{videoBalance.toLocaleString()}</strong><span>credits available</span></div><div><small>Billing</small><strong>Prepaid</strong><span>1 credit per successful video capture</span></div></div>
      </article>
    </section>
    {canRecharge && <section className="credit-recharge-card"><div><div className="eyebrow">WALLET TOP-UP</div><h2>Recharge credits</h2><p>Add credits to either wallet. Dual capture uses one credit from each wallet.</p></div><div className="credit-recharge-form"><Field label="Face credits" type="number" min="0" value={rechargeForm.face} onChange={(event) => setRechargeForm((current) => ({ ...current, face: event.target.value }))} placeholder="0" disabled={loading} /><Field label="Video credits" type="number" min="0" value={rechargeForm.video} onChange={(event) => setRechargeForm((current) => ({ ...current, video: event.target.value }))} placeholder="0" disabled={loading} /><button className="primary-button" onClick={submitRecharge} disabled={loading || (!rechargeForm.face && !rechargeForm.video)}>{loading ? "Updating…" : "Add credits"}</button></div></section>}
    <section className="table-card credit-activity-card"><div className="table-heading"><div><div className="eyebrow">ACTIVITY</div><h2>Credit activity</h2><p>Recent recharge and successful capture transactions.</p></div><span className="count-badge">{ledger.length} records</span></div><div className="table-scroll"><table className="credit-activity-table"><thead><tr><th>Type</th><th>Action</th><th>Amount</th><th>Balance after</th><th>Transaction</th><th>Date</th></tr></thead><tbody>{ledger.length === 0 ? <tr><td colSpan="6" className="empty">No credit activity yet.</td></tr> : ledger.map((entry) => <tr key={entry.ledger_id}><td><span className={`credit-type ${entry.credit_type}`}>{entry.credit_type === "face" ? "Face verification" : "Video verification"}</span></td><td><span className={`credit-action ${entry.action}`}>{entry.action === "recharge" ? "Recharge" : "Consumed"}</span></td><td className={entry.action === "consume" ? "credit-negative" : "credit-positive"}>{entry.action === "consume" ? "−" : "+"}{entry.amount}</td><td>{Number(entry.balance_after || 0).toLocaleString()}</td><td className="mono">{entry.transaction_id ? `${entry.transaction_id.slice(0, 12)}…` : "—"}</td><td>{new Date(entry.created_at).toLocaleString()}</td></tr>)}</tbody></table></div></section>
  </>;
}

function credentialControlItems(item) {
  return [
    ["capture_image", "Capture image", item.capture_image], ["capture_video", "Capture video", item.capture_video], ["auto_capture", "Video auto capture", item.video_with_auto_capture ?? item.auto_capture],
    ["check_location", "Check location", item.check_location],
    ["check_spoofing", "Spoofing", item.check_spoofing],
    ["mail_alert", "Mail alert", item.mail_alert],
    ["glasses_detection", "Glasses", item.glasses_detection], ["face_center_check", "Face center", item.face_center_check],
    ["eyes_open_strict", "Eyes strict", item.eyes_open_strict], ["open_mouth", "Open mouth check", item.open_mouth],
    ["multiple_faces", "Multi face", item.multiple_faces], ["face_mask", "Face mask", item.face_mask],
    ["nakedness_detection", "Nakedness", item.nakedness_detection], ["hand_on_face", "Hand on face", item.hand_on_face],
    ["gender_check", "Gender check", item.gender_check], ["age_check", "Age check", item.age_check],
    ["face_brightness", "Brightness", item.face_brightness], ["is_face_upside_down", "Face upright", item.is_face_upside_down],
  ];
}


function CredentialsViewManaged({ credentials, form, setForm, saveCredential, rotateCredential, loading, error, canEdit, canRotate }) {
  const [editingCredential, setEditingCredential] = useState(null);
  const [copyFeedback, setCopyFeedback] = useState("");
  const copyFeedbackTimer = useRef(null);
  const toggleFields = [
    ["capture_image", "Capture image"], ["capture_video", "Capture video"], ["auto_capture", "Video auto capture"], ["check_location", "Check location"],
    ["check_spoofing", "Spoofing"], ["glasses_detection", "Glasses"],
    ["face_center_check", "Face center", true], ["eyes_open_strict", "Eyes open strict"],
    ["open_mouth", "Open mouth"], ["multiple_faces", "Multiple faces", true],
    ["hand_on_face", "Hand on face", true], ["face_brightness", "Face brightness", true],
    ["is_face_upside_down", "Face upright", true], ["face_mask", "Face mask"],
    ["nakedness_detection", "Nakedness"], ["gender_check", "Gender check"], ["age_check", "Age check"], ["mail_alert", "Send mail notification"],
    ["is_active", "Active credential"],
  ];
  const disabled = !canEdit;
  useEffect(() => () => window.clearTimeout(copyFeedbackTimer.current), []);

  async function copyValue(value, label) {
    if (!value) {
      setCopyFeedback(`${label} is unavailable.`);
      return;
    }

    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(String(value));
        copied = true;
      }
    } catch {
      // Clipboard permissions may reject access on HTTP or managed browsers.
    }

    if (!copied) {
      const field = document.createElement("textarea");
      field.value = String(value);
      field.setAttribute("readonly", "");
      field.style.position = "fixed";
      field.style.top = "0";
      field.style.left = "-9999px";
      document.body.appendChild(field);
      field.focus();
      field.select();
      field.setSelectionRange(0, field.value.length);
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      } finally {
        field.remove();
      }
    }

    setCopyFeedback(copied
      ? `${label} copied to clipboard.`
      : `Could not copy ${label.toLowerCase()}. Please select and copy it manually.`);
    window.clearTimeout(copyFeedbackTimer.current);
    copyFeedbackTimer.current = window.setTimeout(() => setCopyFeedback(""), 3000);
  }
  function editCredential(item) {
    setForm(credentialFormFromData(item));
    setEditingCredential(item);
  }
  function updateLocationPolicy(type, values) {
    setForm((current) => {
      const currentPolicy = locationPolicyForm(current.location_to_check);
      const otherType = type === "include" ? "exclude" : "include";
      return {
        ...current,
        location_to_check: {
          ...currentPolicy,
          [type]: values,
          [otherType]: currentPolicy[otherType].filter((country) => !values.includes(country)),
        },
      };
    });
  }
  async function submitCredential() {
    const success = await saveCredential();
    if (success) setEditingCredential(null);
  }
  return <>
    <PageHeader title="Credentials" description="Manage secure verification credentials and enabled capabilities." action={<span className="credential-count-pill">{credentials.length} {credentials.length === 1 ? "credential" : "credentials"}</span>} />
    <section className="credential-card-grid">
      {credentials.length === 0 ? <div className="form-card credential-empty-state">No credentials found.</div> : credentials.map((item, index) => <article className="credential-node-card" key={item.credential_id}>
        <div className="credential-node-header"><div className="credential-node-identity"><span className="credential-key-icon">⌕</span><div><small>CREDENTIAL NODE #{index + 1}</small><strong>{item.client_id}</strong></div><button type="button" className="icon-copy-button" title="Copy client ID" aria-label="Copy client ID" onClick={() => copyValue(item.client_id, "Client ID")}>⧉</button></div><div className="credential-node-actions"><button className="icon-action-button" title="Edit credential" onClick={() => editCredential(item)}>☷</button>{canRotate && <button className="icon-action-button" title="Rotate secret" onClick={() => rotateCredential(item.credential_id)} disabled={loading}>↗</button>}</div></div>
        <div className="credential-node-badges"><span className={`status ${item.is_active ? "captured" : "failed"}`}>{item.is_active ? "✓ Active" : "Disabled"}</span><span className="credential-profile-pill">▱ DEFAULT · CLASSIC</span></div>
        <div className="credential-detail-box"><div><small>CLIENT SECRET</small><strong>{item.client_secret || "Protected"}</strong></div><button type="button" className="icon-copy-button" title={item.client_secret ? "Copy client secret" : "Client secret unavailable"} aria-label="Copy client secret" onClick={() => copyValue(item.client_secret, "Client secret")} disabled={!item.client_secret}>⧉</button></div>
        <div className="credential-detail-box"><div><small>↗ REDIRECT URL</small><strong>{item.redirect_url || "Not configured"}</strong></div></div>
        <div className="credential-controls-title">VERIFICATION CONTROLS</div>
        <div className="credential-controls-grid">{credentialControlItems(item).map(([key, label, enabled]) => <span className={`credential-control ${enabled ? "enabled" : "disabled"}`} key={key}><b>{enabled ? "✓" : "○"}</b>{label}</span>)}</div>
      </article>)}
    </section>
    {copyFeedback && <div className="credential-copy-feedback" role="status" aria-live="polite">{copyFeedback}</div>}
    {editingCredential && <div className="credential-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !loading) setEditingCredential(null); }}><section id="credential-settings" className="form-card credential-editor-card credential-modal" role="dialog" aria-modal="true" aria-labelledby="edit-credentials-title">
      <div className="credential-modal-header"><h2 id="edit-credentials-title">Edit Credentials</h2><button className="credential-modal-close" onClick={() => setEditingCredential(null)} disabled={loading} aria-label="Close edit credentials">×</button></div>
      <div className="credential-modal-body">
        <div className="settings-section-heading"><strong>Verification controls</strong><span>Choose the checks required for every request.</span></div>
        <div className="toggle-grid">{toggleFields.map(([key, label, databaseOnly]) => <Toggle key={key} label={label} checked={form[key]} onChange={(value) => setForm((current) => ({ ...current, [key]: value }))} disabled={disabled || databaseOnly} />)}</div>
        <div className="settings-section-heading"><strong>Routing &amp; thresholds</strong><span>Configure capture and callback behavior.</span></div>
        <div className="form-grid two"><Field label="Video time (seconds)" type="number" min="1" max="300" value={form.video_time} onChange={(event) => setForm((current) => ({ ...current, video_time: event.target.value }))} disabled={disabled} /><Field label="Redirect URL" type="url" value={form.redirect_url} onChange={(event) => setForm((current) => ({ ...current, redirect_url: event.target.value }))} placeholder="https://example.com/callback" disabled={disabled} /></div>
        <div className="settings-section-heading"><strong>Location policy</strong><span>Select every country that should be allowed or blocked.</span></div>
        <div className="country-policy-grid"><CountryMultiSelect label="Location include" value={form.location_to_check?.include || []} onChange={(values) => updateLocationPolicy("include", values)} disabled={disabled} /><CountryMultiSelect label="Location exclude" value={form.location_to_check?.exclude || []} onChange={(values) => updateLocationPolicy("exclude", values)} disabled={disabled} /></div>
        {error && <div className="error">{error}</div>}
        {canEdit && <button className="primary-button" onClick={submitCredential} disabled={loading}>{loading ? "Saving…" : "Save settings"}</button>}
      </div>
    </section></div>}
  </>;
}

function MembersView({ members }) {
  return <><PageHeader title="Company members" description="View members and their access roles in this company workspace." /><section className="table-card"><div className="table-heading"><div><h2>Members</h2><p>Owner and team access.</p></div><span className="count-badge">{members.length} records</span></div><div className="table-scroll"><table><thead><tr><th>Name</th><th>Email</th><th>Phone</th><th>Role</th><th>Status</th></tr></thead><tbody>{members.length === 0 ? <tr><td colSpan="5" className="empty">No members found.</td></tr> : members.map((item) => <tr key={item.member_id}><td>{item.first_name} {item.last_name}</td><td>{item.email}</td><td>{item.phone || "—"}</td><td><span className="role-pill">{item.role}</span></td><td>{item.is_active ? "Active" : "Inactive"}</td></tr>)}</tbody></table></div></section></>;
}

function AuditView({ auditLogs, pagination, onPageChange, onPageSizeChange, loading }) {
  const pageStart = pagination.total === 0 ? 0 : ((pagination.page - 1) * pagination.page_size) + 1;
  const pageEnd = Math.min(pagination.page * pagination.page_size, pagination.total);
  const firstPage = Math.max(1, Math.min(pagination.page - 2, pagination.page_count - 4));
  const lastPage = Math.min(pagination.page_count, firstPage + 4);
  const pageNumbers = Array.from({ length: Math.max(0, lastPage - firstPage + 1) }, (_, index) => firstPage + index);

  return <>
    <PageHeader title="Audit logs" description="Track important actions inside your company workspace." action={<span className="audit-total-pill">{pagination.total.toLocaleString()} events</span>} />
    <section className="table-card audit-card">
      <div className="table-heading audit-table-heading">
        <div><div className="eyebrow">ACTIVITY STREAM</div><h2>Recent activity</h2><p>Every important action, ordered from newest to oldest.</p></div>
        <label className="audit-page-size"><span>Rows per page</span><select value={pagination.page_size} onChange={(event) => onPageSizeChange(Number(event.target.value))} disabled={loading}><option value="10">10</option><option value="20">20</option><option value="50">50</option></select></label>
      </div>
      <div className="table-scroll"><table><thead><tr><th>Action</th><th>Actor</th><th>Status</th><th>Date &amp; time</th></tr></thead><tbody>{loading ? <tr><td colSpan="4" className="empty">Loading audit activity…</td></tr> : auditLogs.length === 0 ? <tr><td colSpan="4" className="empty">No audit events yet.</td></tr> : auditLogs.map((item) => <tr key={item.audit_id}><td><span className="audit-action">{item.action}</span></td><td>{item.actor}</td><td><span className="status captured">{item.status}</span></td><td>{new Date(item.created_at).toLocaleString()}</td></tr>)}</tbody></table></div>
      <div className="audit-pagination"><span className="audit-range">Showing <strong>{pageStart}–{pageEnd}</strong> of <strong>{pagination.total.toLocaleString()}</strong></span><div className="pagination-controls"><button className="page-button page-arrow" onClick={() => onPageChange(pagination.page - 1)} disabled={loading || !pagination.has_previous} aria-label="Previous page">‹</button>{pageNumbers.map((page) => <button className={page === pagination.page ? "page-button selected" : "page-button"} key={page} onClick={() => onPageChange(page)} disabled={loading}>{page}</button>)}<button className="page-button page-arrow" onClick={() => onPageChange(pagination.page + 1)} disabled={loading || !pagination.has_next} aria-label="Next page">›</button></div></div>
    </section>
  </>;
}

const DEFAULT_FILTERS = { from: "", to: "", status: "captured" };
const DEFAULT_PAGE = { page: 1, page_size: 10 };
const EMPTY_PAGE = { ...DEFAULT_PAGE, total: 0, page_count: 1, has_previous: false, has_next: false };
const VIEW_PATHS = {
  logs: "/transactions/", audit: "/audit_logs/", members: "/members/",
  credentials: "/credentials/", credits: "/credits/",
};

function Dashboard({ session, onLogout }) {
  const [activeView, setActiveView] = useState(() => {
    const storedView = window.localStorage.getItem(DASHBOARD_VIEW_STORAGE_KEY);
    return DASHBOARD_VIEWS.includes(storedView) ? storedView : "logs";
  });
  const [summary, setSummary] = useState(null);
  const [summaryError, setSummaryError] = useState("");
  const [filters, setFilters] = useState(DEFAULT_FILTERS);
  const [logQuery, setLogQuery] = useState({ ...DEFAULT_PAGE, status: "captured" });
  const [auditQuery, setAuditQuery] = useState(DEFAULT_PAGE);
  const [logsPagination, setLogsPagination] = useState(EMPTY_PAGE);
  const [auditPagination, setAuditPagination] = useState(EMPTY_PAGE);
  const [credentials, setCredentials] = useState([]);
  const [credentialForm, setCredentialForm] = useState(emptyCredential);
  const [members, setMembers] = useState([]);
  const [creditLedger, setCreditLedger] = useState([]);
  const [error, setError] = useState("");
  const [viewError, setViewError] = useState("");
  const [fetching, setFetching] = useState(true);
  const [saving, setSaving] = useState(false);
  const loading = fetching || saving;
  const query = activeView === "logs" ? logQuery : activeView === "audit" ? auditQuery : null;
  const logs = logsPagination.transactions || [];

  useEffect(() => loadForView("/dashboard/summary/", setSummary, (requestError) => {
    setSummaryError(requestError.message || "Unable to load dashboard totals.");
  }), []);

  useEffect(() => {
    window.localStorage.setItem(DASHBOARD_VIEW_STORAGE_KEY, activeView);
    setError("");
    setViewError("");
    setFetching(true);
    const path = VIEW_PATHS[activeView] + (query ? `?${new URLSearchParams(query)}` : "");
    return loadForView(path, (data) => {
      if (activeView === "logs") setLogsPagination(data);
      if (activeView === "audit") setAuditPagination(data);
      if (activeView === "members") setMembers(data.members || []);
      if (activeView === "credentials") {
        setCredentials(data.credentials || []);
        setCredentialForm(data.credentials?.[0] ? credentialFormFromData(data.credentials[0]) : emptyCredential);
      }
      if (activeView === "credits") {
        setCreditLedger(data.ledger || []);
        setSummary((current) => current && {
          ...current,
          face_verification_credits: data.face_verification_credits,
          video_verification_credits: data.video_verification_credits,
        });
      }
      setFetching(false);
    }, (requestError) => {
      setViewError(requestError.message || "Unable to load this section.");
      setFetching(false);
    });
  }, [activeView, query]);

  function applyFilters(nextFilters = filters, page = 1, pageSize = logQuery.page_size) {
    const params = { page, page_size: pageSize };
    if (nextFilters.from) params.from = nextFilters.from;
    if (nextFilters.to) params.to = nextFilters.to;
    if (nextFilters.status) params.status = nextFilters.status;
    setLogQuery(params);
  }


  async function saveCredential(nextForm = credentialForm) {
    setSaving(true); setError("");
    try {
      const payload = {
        ...nextForm,
        send_mail_notification: nextForm.mail_alert,
      };
      DATABASE_ONLY_CHECK_KEYS.forEach((key) => delete payload[key]);
      const result = await apiRequest("/credentials/", { method: "POST", body: JSON.stringify(payload) });
      setCredentials((current) => current.map((item) => item.credential_id === result.credential.credential_id ? result.credential : item));
      setCredentialForm(credentialFormFromData(result.credential));
      return true;
    } catch (requestError) {
      setError(requestError.message || "Unable to save credential settings.");
    } finally {
      setSaving(false);
    }
  }

  async function rechargeCredits(values) {
    setSaving(true); setError("");
    try {
      await apiRequest("/companies/credits/recharge/", {
        method: "POST",
        body: JSON.stringify({ face_verification_credits: values.face, video_verification_credits: values.video }),
      });
      const [summaryData, creditsData] = await Promise.all([apiRequest("/dashboard/summary/"), apiRequest("/credits/")]);
      setSummary(summaryData);
      setSummaryError("");
      setCreditLedger(creditsData.ledger || []);
      return true;
    } catch (requestError) {
      setError(requestError.message || "Unable to recharge credits.");
    } finally {
      setSaving(false);
    }
  }

  async function refreshCredits() {
    setSaving(true); setError("");
    try {
      const [summaryData, creditsData] = await Promise.all([apiRequest("/dashboard/summary/"), apiRequest("/credits/")]);
      setSummary(summaryData);
      setSummaryError("");
      setCreditLedger(creditsData.ledger || []);
    } catch (requestError) {
      setError(requestError.message || "Unable to refresh credits.");
    } finally {
      setSaving(false);
    }
  }

  async function rotateCredential(credentialId) {
    setSaving(true); setError("");
    try {
      const result = await apiRequest(`/credentials/${credentialId}/rotate/`, { method: "POST" });
      setCredentials((current) => current.map((item) => item.credential_id === credentialId ? result.credential : item));
    } catch (requestError) {
      setError(requestError.message || "Unable to rotate client secret.");
    } finally {
      setSaving(false);
    }
  }

  const role = String(session.member.role || "").trim().toLowerCase();
  const canEditCredentials = role === "owner" || role === "admin";
  const canRotateCredentials = role === "owner";
  const canResetCredentials = role === "owner";

  function downloadLogs() {
    const rows = [["Transaction ID", "Latitude", "Longitude", "Status", "Created at"], ...logs.map((item) => [item.transaction_id, item.latitude || "", item.longitude || "", item.status, item.created_at])];
    const csv = rows.map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); const anchor = document.createElement("a"); anchor.href = url; anchor.download = "ipv-logs.csv"; anchor.click(); URL.revokeObjectURL(url);
  }

  function renderView() {
    if (fetching && !query) return <p role="status">Loading…</p>;
    if (viewError && !query) return null;
    if (activeView === "credentials") return <CredentialsViewManaged credentials={credentials} form={credentialForm} setForm={setCredentialForm} saveCredential={saveCredential} rotateCredential={rotateCredential} loading={loading} error={error} canEdit={canEditCredentials} canRotate={canRotateCredentials} />;
    if (activeView === "credits") return <CreditsView credits={{ face: summary?.face_verification_credits || 0, video: summary?.video_verification_credits || 0 }} ledger={creditLedger} refreshCredits={refreshCredits} rechargeCredits={rechargeCredits} loading={loading} canRecharge={canResetCredentials} />;
    if (activeView === "members") return <MembersView members={members} />;
    if (activeView === "audit") return <AuditView
      auditLogs={auditPagination.audit_logs || []} pagination={auditPagination} loading={loading}
      onPageChange={(page) => setAuditQuery({ ...auditQuery, page })}
      onPageSizeChange={(page_size) => setAuditQuery({ page: 1, page_size })}
    />;
    return <LogsView
      logs={logs} total={logsPagination.total} filters={filters} setFilters={setFilters} applyFilters={applyFilters}
      downloadLogs={downloadLogs} loading={loading} pagination={logsPagination}
      onPageChange={(page) => setLogQuery({ ...logQuery, page })}
      onPageSizeChange={(page_size) => setLogQuery({ ...logQuery, page: 1, page_size })}
    />;
  }

  const globalError = viewError || (activeView !== "credentials" && error) || summaryError;

  return <div className="console-shell"><Sidebar activeView={activeView} setActiveView={setActiveView} session={session} onLogout={onLogout} /><main className="console-main"><header className="console-header"><Brand /><div className="company-chip"><span className="avatar">{session.company.company_name.slice(0, 1).toUpperCase()}</span><span>{session.company.company_name}</span></div></header><div className="console-content">{globalError && <div className="error global-error">{globalError}</div>}{summary && <div className="summary-strip"><div><span>Workspace</span><strong>{summary.company.company_name}</strong></div><div><span>Transactions</span><strong>{summary.transactions}</strong></div><div><span>Captured</span><strong>{summary.captured}</strong></div><div><span>Credentials</span><strong>{summary.credentials}</strong></div><div><span>Face credits</span><strong>{summary.face_verification_credits}</strong></div><div><span>Video credits</span><strong>{summary.video_verification_credits}</strong></div></div>}{renderView()}</div></main></div>;
}

export default function App() {
  const [session, setSession] = useState(null);
  const [mode, setMode] = useState("register");
  const [checking, setChecking] = useState(true);
  const verificationHash = new URLSearchParams(window.location.search).get("hash");
  const isVerificationResult = window.location.pathname === "/verification-result";

  useEffect(() => {
    if (verificationHash || isVerificationResult) {
      setChecking(false);
      return undefined;
    }
    return loadForView("/auth/me/", (data) => {
      setSession(data);
      setChecking(false);
    }, () => setChecking(false));
  }, [verificationHash, isVerificationResult]);

  if (verificationHash) return <VerificationScreen hash={verificationHash} />;
  if (isVerificationResult) return <VerificationResultScreen />;
  function handleAuthenticated(nextSession) {
    window.localStorage.removeItem(DASHBOARD_VIEW_STORAGE_KEY);
    setSession(nextSession);
  }
  async function logoutUser() {
    await apiRequest("/auth/logout/", {
      method: "POST",
      body: JSON.stringify({ refresh_token: getRefreshToken() }),
    }).catch(() => { });
    clearTokens();
    window.localStorage.removeItem(DASHBOARD_VIEW_STORAGE_KEY);
    setSession(null); setMode("login");
  }

  if (checking) return <div className="loading-page">Loading FaceFinder…</div>;
  if (!session) return <AuthScreen mode={mode} setMode={setMode} onAuthenticated={handleAuthenticated} />;
  return <Dashboard session={session} onLogout={logoutUser} />;
}
