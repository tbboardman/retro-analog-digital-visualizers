"""Headless particle-sim debug: step the sim shader N frames, read positions back."""

import moderngl
import numpy as np

VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

import re, pathlib
src = pathlib.Path("main.py").read_text()
SIM = re.search(r'SIM_FRAGMENT_SHADER = """(.*?)"""', src, re.S).group(1)
PVERT = re.search(r'PARTICLE_VERTEX_SHADER = """(.*?)"""', src, re.S).group(1)
DFRAG = re.search(r'DENSITY_FRAGMENT_SHADER = """(.*?)"""', src, re.S).group(1)

STATE_W, STATE_H = 512, 256
N = STATE_W * STATE_H
STEPS = 600

ctx = moderngl.create_context(standalone=True)
prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=SIM)
verts = np.array([-1, -1, 3, -1, -1, 3], dtype=np.float32)
vao = ctx.vertex_array(prog, [(ctx.buffer(verts.tobytes()), "2f", "in_pos")])

tex = [ctx.texture((STATE_W, STATE_H), 4, dtype="f4") for _ in range(2)]
fbo = [ctx.framebuffer(color_attachments=[t]) for t in tex]
rng = np.random.default_rng(7)
init = np.zeros((STATE_H, STATE_W, 4), dtype=np.float32)
init[..., 0] = rng.random((STATE_H, STATE_W))
init[..., 1] = rng.random((STATE_H, STATE_W))
tex[0].write(init.tobytes())

density = ctx.texture((256, 256), 4, dtype="f4")
density.filter = (moderngl.LINEAR, moderngl.LINEAR)
density.write(np.zeros((256, 256, 4), dtype=np.float32).tobytes())
density_fbo = ctx.framebuffer(color_attachments=[density])

density_prog = ctx.program(vertex_shader=PVERT, fragment_shader=DFRAG)
density_vao = ctx.vertex_array(density_prog, [])
density_prog["u_state"] = 0
density_prog["u_state_size"] = (STATE_W, STATE_H)
density_prog["u_point_size"] = 6.0
ctx.enable(moderngl.PROGRAM_POINT_SIZE)

prog["u_state"] = 0
prog["u_density"] = 1
prog["u_bands"] = (0.5, 0.4, 0.3)
prog["u_peaks"] = (220.0, 440.0, 880.0)
prog["u_drive_hz"] = 400.0
prog["u_chladni"] = 0.8
prog["u_harm"] = 0.4
prog["u_grain"] = 0.55
prog["u_dt"] = 1.0 / 60.0

ping = 0
for i in range(STEPS):
    # density splat pass (same as app)
    density_fbo.use()
    ctx.clear(0.0, 0.0, 0.0, 0.0)
    tex[ping].use(0)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.ONE, moderngl.ONE)
    density_vao.render(moderngl.POINTS, vertices=N)
    ctx.disable(moderngl.BLEND)
    ctx.blend_func = moderngl.DEFAULT_BLENDING

    fbo[ping ^ 1].use()
    tex[ping].use(0)
    density.use(1)
    prog["u_time"] = i / 60.0
    vao.render(moderngl.TRIANGLES)
    ping ^= 1

data = np.frombuffer(tex[ping].read(), dtype=np.float32).reshape(STATE_H, STATE_W, 4)
pos = data[..., :2].reshape(-1, 2)
vel = data[..., 2:].reshape(-1, 2)

print("pos mean:", pos.mean(axis=0))
print("pos min :", pos.min(axis=0))
print("pos max :", pos.max(axis=0))
near_corner = ((pos[:, 0] < 0.05) & (pos[:, 1] < 0.05)).sum()
print(f"near (0,0) corner: {near_corner} / {N} = {near_corner/N:.1%}")
print("vel mean:", vel.mean(axis=0), "vel max:", np.abs(vel).max())
print("NaNs:", np.isnan(pos).sum())

# quadrant histogram
qs = [((pos[:,0]<.5)&(pos[:,1]<.5)).sum(), ((pos[:,0]>=.5)&(pos[:,1]<.5)).sum(),
      ((pos[:,0]<.5)&(pos[:,1]>=.5)).sum(), ((pos[:,0]>=.5)&(pos[:,1]>=.5)).sum()]
print("quadrants BL BR TL TR:", qs)

# center weighting: mean distance from plate center (uniform grid ~= 0.38)
radius = np.linalg.norm(pos - 0.5, axis=1)
print("mean radius:", radius.mean(), "| inner-half share:", (radius < 0.25).mean())
