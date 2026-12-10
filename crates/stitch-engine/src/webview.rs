//! Standalone interactive HTML5/WebGL 360° equirectangular panorama viewer export.

use anyhow::{Context, Result};
use std::path::Path;

/// Exports a self-contained HTML5 WebGL 360° viewer referencing `image_filename` (relative path).
pub fn write_web_viewer_html(html_path: &Path, image_filename: &str, title: &str) -> Result<()> {
    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no" />
<title>{title} — Carbon 360 Viewer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #121418; color: #e5e7eb; font-family: system-ui, -apple-system, sans-serif; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  .hud {{
    position: fixed; left: 16px; bottom: 16px; display: flex; gap: 10px; align-items: center;
    background: rgba(18, 20, 24, 0.82); border: 1px solid #262A34; border-radius: 10px;
    padding: 8px 14px; backdrop-filter: blur(8px); font-size: 13px;
  }}
  .brand {{ color: #F59E0B; font-weight: 700; letter-spacing: 0.08em; }}
  .sep {{ color: #374151; }}
  .hint {{ color: #9CA3AF; }}
  button {{
    background: #1F242E; color: #E5E7EB; border: 1px solid #303644; border-radius: 6px;
    padding: 4px 10px; cursor: pointer; font-size: 12px;
  }}
  button:hover {{ border-color: #F59E0B; color: #F59E0B; }}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <span class="brand">CARBON</span>
  <span class="sep">|</span>
  <span>{title}</span>
  <span class="sep">|</span>
  <span class="hint">Drag to look · Scroll/pinch to zoom</span>
  <button id="reset">Reset</button>
  <button id="fs">Fullscreen</button>
</div>
<script>
const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl');
const vs = `attribute vec2 p; varying vec2 v; void main(){{ v = p; gl_Position = vec4(p,0.0,1.0); }}`;
const fs = `
precision highp float;
varying vec2 v;
uniform sampler2D tex;
uniform float yaw, pitch, fov, aspect;
const float PI = 3.14159265359;
void main(){{
  float t = tan(fov * 0.5);
  vec3 d = normalize(vec3(v.x * t * aspect, -v.y * t, 1.0));
  float cp = cos(pitch), sp = sin(pitch);
  d = vec3(d.x, cp * d.y - sp * d.z, sp * d.y + cp * d.z);
  float cy = cos(yaw), sy = sin(yaw);
  d = vec3(cy * d.x + sy * d.z, d.y, -sy * d.x + cy * d.z);
  float lon = atan(d.x, d.z);
  float lat = asin(clamp(d.y, -1.0, 1.0));
  vec2 uv = vec2(lon / (2.0 * PI) + 0.5, lat / PI + 0.5);
  gl_FragColor = texture2D(tex, uv);
}}`;
function compile(type, src){{ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
const uYaw = gl.getUniformLocation(prog, 'yaw'), uPitch = gl.getUniformLocation(prog, 'pitch');
const uFov = gl.getUniformLocation(prog, 'fov'), uAspect = gl.getUniformLocation(prog, 'aspect');
const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
let yaw = 0, pitch = 0, fov = 1.25, dragging = false, lx = 0, ly = 0;
const img = new Image();
img.onload = () => {{ gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); render(); }};
img.src = "{image_filename}";
function resize(){{ const dpr = window.devicePixelRatio || 1; canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr; gl.viewport(0,0,canvas.width,canvas.height); render(); }}
function render(){{
  gl.uniform1f(uYaw, yaw); gl.uniform1f(uPitch, pitch); gl.uniform1f(uFov, fov);
  gl.uniform1f(uAspect, canvas.width / Math.max(1, canvas.height));
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}}
window.addEventListener('resize', resize); resize();
canvas.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); }});
canvas.addEventListener('pointerup', () => {{ dragging = false; }});
canvas.addEventListener('pointermove', e => {{
  if (!dragging) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  yaw -= dx * fov / Math.max(300, canvas.height);
  pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * fov / Math.max(300, canvas.height)));
  render();
}});
canvas.addEventListener('wheel', e => {{ e.preventDefault(); fov = Math.max(0.3, Math.min(2.2, fov * (1 + e.deltaY * 0.001))); render(); }}, {{ passive: false }});
document.getElementById('reset').onclick = () => {{ yaw = 0; pitch = 0; fov = 1.25; render(); }};
document.getElementById('fs').onclick = () => {{ if (!document.fullscreenElement) document.documentElement.requestFullscreen(); else document.exitFullscreen(); }};
</script>
</body>
</html>
"#
    );
    std::fs::write(html_path, html)
        .with_context(|| format!("Failed to write web viewer HTML {}", html_path.display()))
}
