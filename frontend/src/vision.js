import { FaceDetector, FaceLandmarker, FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import simdLoader from "@mediapipe/tasks-vision/vision_wasm_internal.js?url";
import simdBinary from "@mediapipe/tasks-vision/vision_wasm_internal.wasm?url";
import basicLoader from "@mediapipe/tasks-vision/vision_wasm_nosimd_internal.js?url";
import basicBinary from "@mediapipe/tasks-vision/vision_wasm_nosimd_internal.wasm?url";

export async function loadVisionRuntime() {
  const customUrl = import.meta.env.VITE_FACE_DETECTOR_WASM_URL;
  // Serve the matching runtime from this build. The browser fetches only
  // the variant it supports, and can reuse it across all three detectors.
  const vision = customUrl
    ? await FilesetResolver.forVisionTasks(customUrl)
    : await FilesetResolver.isSimdSupported()
      ? { wasmLoaderPath: simdLoader, wasmBinaryPath: simdBinary }
      : { wasmLoaderPath: basicLoader, wasmBinaryPath: basicBinary };
  return { vision, FaceDetector, FaceLandmarker, HandLandmarker };
}
