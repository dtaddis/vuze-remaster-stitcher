// WebGL2 renderers for the editor. Same conventions as vuze/rig.py + vuze/gpu.py:
// world x right, y down, z forward; equirect lon left->right, lat top->bottom; proxy = 360 over-under (L top).
"use strict";

const VERT = `#version 300 es
in vec2 p; out vec2 vUv;
void main(){ vUv = vec2(p.x*0.5+0.5, 0.5-p.y*0.5); gl_Position = vec4(p,0.,1.); }`;

const COMMON = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D tex; uniform mat3 M; uniform int fmt180;
const float PI = 3.141592653589793;
vec3 dirLL(float lon, float lat){ return vec3(cos(lat)*sin(lon), -sin(lat), cos(lat)*cos(lon)); }
vec3 samp(vec3 d, float e){
  float lon = atan(d.x, d.z), lat = asin(clamp(-d.y, -1., 1.));
  float u = (lon + PI) / (2.*PI), v = (0.5*PI - lat) / PI;
  v = clamp(v, 0.0015, 0.9985) * 0.5 + e * 0.5;
  return texture(tex, vec2(u, v)).rgb;
}
vec3 anaglyph(vec3 d){
  vec3 l = samp(d, 0.), r = samp(d, 1.);
  return vec3(dot(l, vec3(.299,.587,.114)), r.g, r.b);   // half-colour red/cyan
}`;

const PANO_FRAG = COMMON + `
uniform int eye;           // 0 L, 1 R, 2 anaglyph
void main(){
  float lon = (vUv.x*2.-1.)*PI, lat = (0.5-vUv.y)*PI;
  vec3 d = dirLL(lon, lat);
  vec3 c = eye == 2 ? anaglyph(d) : samp(d, float(eye));
  vec3 f = M * vec3(0,0,1), right = M * vec3(1,0,0);
  float cs = dot(d, f);
  vec3 hi = vec3(1., .71, .28);
  // 45 degree grid, brighter on the lens-pair axes (0, +-90, 180)
  float g = lon / (PI/4.);
  float gl = abs(fract(g + .5) - .5) / fwidth(g);
  float axis = mod(floor(g + .5), 2.) == 0. ? .35 : .15;
  c = mix(c, vec3(1), axis * (1. - smoothstep(0., 1., gl)));
  float eq = abs(lat) / fwidth(lat);
  c = mix(c, vec3(1), .15 * (1. - smoothstep(0., 1., eq)));
  if (fmt180 == 1) {
    if (cs < 0.) c *= .28;
    float e = abs(cs) / fwidth(cs);
    c = mix(c, hi, 1. - smoothstep(.5, 1.8, e));
  } else {
    // the output's wrap-around seam: the meridian directly behind
    float sr = abs(dot(d, right)) / fwidth(dot(d, right));
    if (cs < 0.) c = mix(c, vec3(1., .35, .35), .9 * (1. - smoothstep(.5, 1.8, sr)));
  }
  float ang = acos(clamp(cs, -1., 1.));
  float ring = abs(ang - radians(4.)) / fwidth(ang);
  c = mix(c, hi, 1. - smoothstep(.5, 1.8, ring));
  o = vec4(c, 1.);
}`;

const OUT_FRAG = COMMON + `
uniform int omode;          // 0 frame (L), 1 both eyes, 2 anaglyph, 3 headset look
uniform mat3 Lk; uniform float tanHalf; uniform float aspect;
void main(){
  vec2 uv = vUv; float e = 0.;
  if (omode == 1) {
    if (fmt180 == 1) { e = step(.5, uv.x); uv.x = fract(uv.x*2.); }
    else { e = step(.5, uv.y); uv.y = fract(uv.y*2.); }
  }
  vec3 dOut;
  if (omode == 3) {
    vec3 r = normalize(vec3((uv.x*2.-1.)*tanHalf*aspect, (uv.y*2.-1.)*tanHalf, 1.));
    dOut = Lk * r;
    if (fmt180 == 1 && dOut.z < 0.) { o = vec4(vec3(.06), 1.); return; }
  } else {
    float lon = fmt180 == 1 ? (uv.x-.5)*PI : (uv.x*2.-1.)*PI;
    float lat = (.5-uv.y)*PI;
    dOut = dirLL(lon, lat);
  }
  vec3 d = M * dOut;
  o = vec4(omode == 2 ? anaglyph(d) : samp(d, e), 1.);
}`;

function rotMatrix(yawDeg, pitchDeg, rollDeg) {
  // Row-major R = Ry(yaw) Rx(pitch) Rz(roll), identical to vuze.gpu.View.matrix
  const r = Math.PI / 180, y = yawDeg * r, p = pitchDeg * r, l = rollDeg * r;
  const Ry = [[Math.cos(y), 0, Math.sin(y)], [0, 1, 0], [-Math.sin(y), 0, Math.cos(y)]];
  const Rx = [[1, 0, 0], [0, Math.cos(p), -Math.sin(p)], [0, Math.sin(p), Math.cos(p)]];
  const Rz = [[Math.cos(l), -Math.sin(l), 0], [Math.sin(l), Math.cos(l), 0], [0, 0, 1]];
  const mul = (A, B) => A.map((row, i) => B[0].map((_, j) => row.reduce((s, _, k) => s + A[i][k] * B[k][j], 0)));
  return mul(mul(Ry, Rx), Rz);
}
const colMajor = m => new Float32Array([m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]]);

class GLView {
  constructor(canvas, frag) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error("WebGL2 not available");
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = this.prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
    this.u = {};
    this.hasFrame = false;
  }
  uni(name) { return this.u[name] ?? (this.u[name] = this.gl.getUniformLocation(this.prog, name)); }
  upload(video) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    this.hasFrame = true;
  }
  // fit the canvas inside its container with a given aspect (w/h); null = fill
  fit(aspect) {
    const wrap = this.canvas.parentElement, W = wrap.clientWidth, H = wrap.clientHeight;
    let w = W, h = H;
    if (aspect) { if (W / H > aspect) w = H * aspect; else h = W / aspect; }
    const dpr = window.devicePixelRatio || 1;
    this.canvas.style.width = w + "px"; this.canvas.style.height = h + "px";
    const pw = Math.max(1, Math.round(w * dpr)), ph = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== pw || this.canvas.height !== ph) { this.canvas.width = pw; this.canvas.height = ph; }
    return { w, h };
  }
  draw(uniforms) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.prog);
    for (const [k, v] of Object.entries(uniforms)) {
      const l = this.uni(k);
      if (l === null) continue;
      if (v instanceof Float32Array && v.length === 9) gl.uniformMatrix3fv(l, false, v);
      else if (typeof v === "number" && Number.isInteger(v) && k !== "tanHalf" && k !== "aspect") gl.uniform1i(l, v);
      else gl.uniform1f(l, v);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
