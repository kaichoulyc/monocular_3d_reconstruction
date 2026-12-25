import { dyno } from "@sparkjsdev/spark";
import * as THREE from "three";

export const MAX_DYNO_LIGHTS = 32;

function createDummyTexture(r = 0, g = 0, b = 0, a = 0) {
  const data = new Uint8Array([r, g, b, a]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

export function createLightDataTexture() {
  // 2 rows x MAX_DYNO_LIGHTS cols:
  // row 0: (x_cv, y_cv, z_cv, radius_m)
  // row 1: (r, g, b, activeBoost)
  const data = new Float32Array(MAX_DYNO_LIGHTS * 2 * 4);
  const tex = new THREE.DataTexture(
    data,
    MAX_DYNO_LIGHTS,
    2,
    THREE.RGBAFormat,
    THREE.FloatType,
  );
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.flipY = false;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Shared uniform bag powering the composable SparkJS `dyno` modifier
 * (sky near-clip, light emissive modulation, and water ripple / advection).
 */
export function createSplatEffectsUniforms(phaseOffset = 0.0) {
  const dummySky = createDummyTexture(0, 0, 0, 255);
  const dummyFlow = createDummyTexture(128, 128, 0, 0);
  const lightTex = createLightDataTexture();

  const uTime = dyno.dynoFloat(0.0, "fxTime");
  const uLoopDuration = dyno.dynoFloat(4.0, "fxLoopDuration");
  const uFocalPx = dyno.dynoFloat(1000.0, "fxFocalPx");
  const uImageSize = dyno.dynoVec2(
    new THREE.Vector2(1024, 1024),
    "fxImageSize",
  );

  // Sky near-clip uniforms (removes broken legacy near-sky splats)
  const uSkyClipEnabled = dyno.dynoFloat(0.0, "fxSkyClipEnabled");
  const uSkyClipDepth = dyno.dynoFloat(120.0, "fxSkyClipDepth");
  const uSkyMaskTex = dyno.dynoSampler2D(dummySky, "fxSkyMaskTex");

  // Dynamic light emitters (RGBA32F DataTexture: MAX_DYNO_LIGHTS x 2)
  const uLightCount = dyno.dynoInt(0, "fxLightCount");
  const uLightTex = dyno.dynoSampler2D(lightTex, "fxLightTex");

  // Water animation uniforms
  const uWaterEnabled = dyno.dynoFloat(0.0, "fxWaterEnabled");
  // 0 = calm_lake, 1 = rippling_river, 2 = waterfall_cascade
  const uWaterMode = dyno.dynoInt(1, "fxWaterMode");
  const uWaterSpeed = dyno.dynoFloat(1.0, "fxWaterSpeed");
  const uWaterAmp = dyno.dynoFloat(0.5, "fxWaterAmp");
  const uWaterAdvection = dyno.dynoFloat(0.75, "fxWaterAdvection");
  const uWaterShimmer = dyno.dynoFloat(0.35, "fxWaterShimmer");
  const uPhaseOffset = dyno.dynoFloat(phaseOffset, "fxPhaseOffset");
  const uFlowTex = dyno.dynoSampler2D(dummyFlow, "fxFlowTex");

  return {
    dummySky,
    dummyFlow,
    lightTex,
    uTime,
    uLoopDuration,
    uFocalPx,
    uImageSize,
    uSkyClipEnabled,
    uSkyClipDepth,
    uSkyMaskTex,
    uLightCount,
    uLightTex,
    uWaterEnabled,
    uWaterMode,
    uWaterSpeed,
    uWaterAmp,
    uWaterAdvection,
    uWaterShimmer,
    uPhaseOffset,
    uFlowTex,
    dispose() {
      dummySky.dispose();
      dummyFlow.dispose();
      lightTex.dispose();
    },
  };
}

/**
 * Build a SparkJS `objectModifier`operating in OpenCV camera coordinates
 * (`+X` right, `+Y` down, `+Z` forward).
 */
export function buildSplatEffectsModifier(fx) {
  return dyno.dynoBlock(
    { gsplat: dyno.Gsplat },
    { gsplat: dyno.Gsplat },
    ({ gsplat }) => {
      if (!gsplat) throw new Error("No gsplat input");
      const out = dyno.dyno({
        inTypes: {
          gsplat: dyno.Gsplat,
          uTime: "float",
          uLoopDuration: "float",
          uFocalPx: "float",
          uImageSize: "vec2",
          uSkyClipEnabled: "float",
          uSkyClipDepth: "float",
          uSkyMaskTex: "sampler2D",
          uLightCount: "int",
          uLightTex: "sampler2D",
          uWaterEnabled: "float",
          uWaterMode: "int",
          uWaterSpeed: "float",
          uWaterAmp: "float",
          uWaterAdvection: "float",
          uWaterShimmer: "float",
          uPhaseOffset: "float",
          uFlowTex: "sampler2D",
        },
        outTypes: { gsplat: dyno.Gsplat },
        inputs: {
          gsplat,
          uTime: fx.uTime,
          uLoopDuration: fx.uLoopDuration,
          uFocalPx: fx.uFocalPx,
          uImageSize: fx.uImageSize,
          uSkyClipEnabled: fx.uSkyClipEnabled,
          uSkyClipDepth: fx.uSkyClipDepth,
          uSkyMaskTex: fx.uSkyMaskTex,
          uLightCount: fx.uLightCount,
          uLightTex: fx.uLightTex,
          uWaterEnabled: fx.uWaterEnabled,
          uWaterMode: fx.uWaterMode,
          uWaterSpeed: fx.uWaterSpeed,
          uWaterAmp: fx.uWaterAmp,
          uWaterAdvection: fx.uWaterAdvection,
          uWaterShimmer: fx.uWaterShimmer,
          uPhaseOffset: fx.uPhaseOffset,
          uFlowTex: fx.uFlowTex,
        },
        statements: ({ inputs, outputs }) =>
          dyno.unindentLines(`
            ${outputs.gsplat} = ${inputs.gsplat};
            vec3 fxCenter = ${inputs.gsplat}.center;
            vec3 fxRgb = ${inputs.gsplat}.rgba.rgb;
            float fxAlpha = ${inputs.gsplat}.rgba.a;
            float fxZ = max(fxCenter.z, 0.001);
            vec2 fxUv;
            fxUv.x = (fxCenter.x / fxZ) * (${inputs.uFocalPx} / max(${inputs.uImageSize}.x, 1.0)) + 0.5;
            fxUv.y = (fxCenter.y / fxZ) * (${inputs.uFocalPx} / max(${inputs.uImageSize}.y, 1.0)) + 0.5;
            bool fxInImg = fxCenter.z > 0.05 && fxUv.x >= 0.0 && fxUv.x <= 1.0 && fxUv.y >= 0.0 && fxUv.y <= 1.0;

            // 1. Legacy near-sky splat clip
            if (${inputs.uSkyClipEnabled} > 0.5 && fxInImg) {
              float skyM = texture(${inputs.uSkyMaskTex}, fxUv).r;
              if (skyM > 0.5 && fxCenter.z < ${inputs.uSkyClipDepth}) {
                fxAlpha = 0.0;
              }
            }

            // 2. Water ripples & dual-phase Make-It-Flow Eulerian advection
            if (${inputs.uWaterEnabled} > 0.5 && fxInImg) {
              vec4 flowSample = texture(${inputs.uFlowTex}, fxUv);
              float wMask = flowSample.a;
              if (wMask > 0.02) {
                float dur = max(${inputs.uLoopDuration}, 0.5);
                float omega = 6.2831853 / dur;
                float t = ${inputs.uTime};
                float spd = max(${inputs.uWaterSpeed}, 0.0);
                float amp = ${inputs.uWaterAmp};
                vec2 fVec = (flowSample.rg * 2.0 - 1.0);
                float turb = flowSample.b;
                float pxScale = fxZ / max(${inputs.uFocalPx}, 1.0);

                if (${inputs.uWaterMode} == 0) {
                  // Calm lake: reflection-preserving horizontal ripples + glint
                  float wave = sin(fxUv.y * 120.0 - omega * t * max(1.0, round(spd)) + fxUv.x * 18.0);
                  float wave2 = cos(fxUv.x * 55.0 + omega * t * max(1.0, round(spd)) - fxUv.y * 40.0);
                  fxCenter.x += wave * amp * pxScale * 6.0 * wMask;
                  fxCenter.y += wave2 * amp * pxScale * 2.2 * wMask;
                  float lum = dot(fxRgb, vec3(0.299, 0.587, 0.114));
                  float glint = smoothstep(0.45, 0.92, lum) * max(0.0, wave * wave2);
                  fxRgb += vec3(glint * ${inputs.uWaterShimmer} * 0.25 * wMask);
                } else if (${inputs.uWaterMode} == 1) {
                  // Rippling river: directional Gerstner ripples + gentle drift
                  float dirPhase = dot(fxUv * vec2(75.0, 110.0), normalize(fVec + vec2(0.001, 0.0)));
                  float r1 = sin(dirPhase - omega * t * max(1.0, round(spd)));
                  float r2 = cos(fxUv.x * 90.0 + fxUv.y * 65.0 - omega * t * 2.0 * max(1.0, round(spd)));
                  fxCenter.x += (fVec.x * r1 * 0.6 + r2 * 0.4) * amp * pxScale * 9.0 * wMask;
                  fxCenter.y += (r1 * 0.5 + fVec.y * r2 * 0.5) * amp * pxScale * 5.0 * wMask;
                  float lum = dot(fxRgb, vec3(0.299, 0.587, 0.114));
                  float glint = smoothstep(0.42, 0.95, lum) * max(0.0, r1);
                  fxRgb += vec3(glint * ${inputs.uWaterShimmer} * 0.30 * wMask);
                } else {
                  // Waterfall cascade: dual-phase cyclic Eulerian advection
                  float cycles = max(1.0, round(spd));
                  float phi = fract(t * cycles / dur + ${inputs.uPhaseOffset});
                  float fade = 1.0 - abs(2.0 * phi - 1.0);
                  float advPx = (18.0 + 36.0 * amp) * (1.0 + 0.5 * turb);
                  vec2 dispUv = fVec * (phi - 0.5) * advPx * pxScale;
                  fxCenter.x += dispUv.x * wMask;
                  fxCenter.y += dispUv.y * wMask;
                  float wob = sin(fxUv.x * 140.0 + fxUv.y * 90.0 - omega * t * cycles * 2.0);
                  fxCenter.x += wob * pxScale * 3.0 * turb * amp * wMask;
                  if (${inputs.uPhaseOffset} > 0.25) {
                    fxAlpha *= fade * ${inputs.uWaterAdvection} * wMask;
                  } else {
                    fxAlpha *= mix(1.0, fade, ${inputs.uWaterAdvection} * wMask);
                  }
                  float foamBoost = max(0.0, wob) * turb * ${inputs.uWaterShimmer} * 0.18 * wMask;
                  fxRgb += vec3(foamBoost);
                }
              } else if (${inputs.uPhaseOffset} > 0.25) {
                fxAlpha = 0.0;
              }
            } else if (${inputs.uPhaseOffset} > 0.25) {
              fxAlpha = 0.0;
            }

            // 3. Dynamic light emissive glow on nearby splats
            int fxLc = min(${inputs.uLightCount}, ${MAX_DYNO_LIGHTS});
            if (fxLc > 0 && fxAlpha > 0.004) {
              vec3 fxAdd = vec3(0.0);
              for (int i = 0; i < ${MAX_DYNO_LIGHTS}; i++) {
                if (i >= fxLc) break;
                vec4 pr = texelFetch(${inputs.uLightTex}, ivec2(i, 0), 0);
                vec4 ca = texelFetch(${inputs.uLightTex}, ivec2(i, 1), 0);
                if (ca.a <= 0.001 || pr.w <= 0.001) continue;
                vec3 d = fxCenter - pr.xyz;
                float r2 = pr.w * pr.w;
                float d2 = dot(d, d);
                if (d2 < r2 * 12.25) {
                  float invR2 = 1.0 / max(r2, 0.0001);
                  float attCore = exp(-1.1 * d2 * invR2);
                  float attBounce = 0.42 * exp(-0.22 * d2 * invR2);
                  fxAdd += ca.rgb * (ca.a * (attCore + attBounce));
                }
              }
              fxRgb += fxAdd * (0.45 + 0.55 * (1.0 - fxRgb));
            }

            ${outputs.gsplat}.center = fxCenter;
            ${outputs.gsplat}.rgba = vec4(clamp(fxRgb, 0.0, 1.0), clamp(fxAlpha, 0.0, 1.0));
          `),
      });
      return { gsplat: out.outputs.gsplat };
    },
  );
}
