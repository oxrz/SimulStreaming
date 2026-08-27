"""Exercise the per-connection session header on the real module.

Run from the SimulStreaming checkout root. Uses fake Connection / cfg objects, so
it touches no model and no socket.
"""
import logging
import sys

logging.basicConfig(level=logging.DEBUG, stream=sys.stdout,
                    format="        %(levelname)s %(name)s %(message)s")

from simulstreaming.whisper.whisper_streaming.whisper_server import (
    ServerProcessor, HANDSHAKE_MAGIC, MAX_HANDSHAKE_BYTES, SESSION_CONFIG_KEYS,
)


class FakeConn:
    """Hands out a scripted sequence of receive_audio_with_timeout results."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def receive_audio_with_timeout(self, timeout):
        self.calls += 1
        if not self.script:
            return None  # EOF once the script runs out
        return self.script.pop(0)


class FakeCfg:
    def __init__(self, **kw):
        for k in SESSION_CONFIG_KEYS:
            setattr(self, k, kw.get(k))


class FakeModel:
    def __init__(self, cfg):
        self.cfg = cfg


class FakeOnline:
    """Mimics VACOnlineASRProcessor -> SimulWhisperOnline -> model -> cfg."""

    def __init__(self, cfg):
        self.online = type("Inner", (), {"model": FakeModel(cfg)})()


def make(script, defaults=None, session_config=True):
    conn = FakeConn(script)
    cfg = FakeCfg(**(defaults or {}))
    proc = ServerProcessor(conn, FakeOnline(cfg), min_chunk=0.9, out_txt=False,
                           client_timeout=5.0, recv_poll=1.0,
                           session_config=session_config,
                           config_defaults=dict(defaults or {}))
    return proc, cfg, conn


fails = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got  {got!r}\n        want {want!r}")
        fails.append(name)


PROMPT = "A discussion of Kimi K3 and US export controls."
HDR = HANDSHAKE_MAGIC + b'{"static_init_prompt": "' + PROMPT.encode() + b'"}\n'
AUDIO = bytes(range(64)) * 4  # 256 bytes of arbitrary "PCM"

print("\n-- read_session_header --")

proc, _, _ = make([HDR])
check("a) header alone -> parsed", proc.read_session_header(),
      {"static_init_prompt": PROMPT})
check("a) header alone -> nothing buffered", proc._buffered, b"")

proc, _, _ = make([HDR + AUDIO])
check("b) header+audio coalesced -> parsed", proc.read_session_header(),
      {"static_init_prompt": PROMPT})
check("b) header+audio -> audio buffered", proc._buffered, AUDIO)

proc, _, _ = make([AUDIO])
check("c) plain PCM -> no header", proc.read_session_header(), None)
check("c) plain PCM -> all bytes kept", proc._buffered, AUDIO)

# First byte matches the magic's first byte, then diverges -- the decision must not
# consume the stream or wait for more.
near = b"SSCFG9 not really" + AUDIO
proc, _, conn = make([near])
check("d) near-miss magic -> no header", proc.read_session_header(), None)
check("d) near-miss -> all bytes kept", proc._buffered, near)

# Split mid-magic, then mid-JSON, then the newline.
proc, _, _ = make([HDR[:3], HDR[3:20], HDR[20:]])
check("e) header across 3 reads -> parsed", proc.read_session_header(),
      {"static_init_prompt": PROMPT})

proc, _, _ = make([HANDSHAKE_MAGIC + b'{"static_init_prompt": oops}\n' + AUDIO])
check("f) malformed JSON -> ignored", proc.read_session_header(), None)
check("f) malformed JSON -> audio still buffered", proc._buffered, AUDIO)

proc, _, _ = make([HANDSHAKE_MAGIC + b'["not", "a", "dict"]\n'])
check("f2) JSON array -> ignored", proc.read_session_header(), None)

proc, _, _ = make([])
check("g) immediate EOF -> None", proc.read_session_header(), None)

proc, _, _ = make([b""] * 3 + [HDR])
check("h) silence then header -> parsed", proc.read_session_header(),
      {"static_init_prompt": PROMPT})

proc, _, _ = make([b""] * 10)
check("i) silent past client_timeout -> None", proc.read_session_header(), None)

flood = HANDSHAKE_MAGIC + b"x" * (MAX_HANDSHAKE_BYTES + 100)
proc, _, _ = make([flood])
check("j) magic with no newline -> None", proc.read_session_header(), None)
check("j) magic with no newline -> bytes kept", proc._buffered, flood)

proc, _, _ = make([HDR], session_config=False)
check("k) --no-session-config -> header not read", proc.read_session_header(), None)

print("\n-- apply_session_config --")

proc, cfg, _ = make([HDR], defaults={"static_init_prompt": "LAUNCH DEFAULT"})
proc.apply_session_config(proc.read_session_header())
check("l) header overrides launch default", cfg.static_init_prompt, PROMPT)

proc, cfg, _ = make([AUDIO], defaults={"static_init_prompt": "LAUNCH DEFAULT"})
proc.apply_session_config(proc.read_session_header())
check("m) no header -> launch default restored", cfg.static_init_prompt, "LAUNCH DEFAULT")

# The leak case this feature exists to prevent: a stale value on the shared cfg
# object from a previous connection must not survive into one that sends no header.
proc, cfg, _ = make([AUDIO], defaults={"static_init_prompt": None})
cfg.static_init_prompt = "PREVIOUS MEETING'S PROMPT"
proc.apply_session_config(proc.read_session_header())
check("n) previous connection's prompt cleared", cfg.static_init_prompt, None)

proc, cfg, _ = make([HANDSHAKE_MAGIC + b'{"static_init_prompt": ""}\n'],
                    defaults={"static_init_prompt": "LAUNCH DEFAULT"})
proc.apply_session_config(proc.read_session_header())
check("o) empty string clears for one connection", cfg.static_init_prompt, None)

proc, cfg, _ = make([HANDSHAKE_MAGIC + b'{"static_init_prompt": 42}\n'],
                    defaults={"static_init_prompt": "LAUNCH DEFAULT"})
proc.apply_session_config(proc.read_session_header())
check("p) non-string rejected -> default kept", cfg.static_init_prompt, "LAUNCH DEFAULT")

proc, cfg, _ = make([HANDSHAKE_MAGIC + b'{"init_prompt": "extra", "unknown_key": 1}\n'],
                    defaults={"static_init_prompt": "LAUNCH DEFAULT"})
proc.apply_session_config(proc.read_session_header())
check("q) unknown keys ignored", cfg.init_prompt, "extra")
check("q) absent key falls back", cfg.static_init_prompt, "LAUNCH DEFAULT")

print("\n-- apply_session_config: frame_threshold (an int key, not a prompt) --")


def ft(payload, default=25):
    """Apply one header against a launch default of `default` and report the result."""
    script = [HANDSHAKE_MAGIC + payload + b"\n"] if payload is not None else [AUDIO]
    proc, cfg, _ = make(script, defaults={"frame_threshold": default})
    proc.apply_session_config(proc.read_session_header())
    return cfg.frame_threshold


check("u) int applied", ft(b'{"frame_threshold": 15}'), 15)
check("u2) applied alongside a prompt",
      ft(b'{"static_init_prompt": "x", "frame_threshold": 15}'), 15)
check("v) no header -> launch default", ft(None), 25)

# The leak case, and the reason an A/B can interleave arms on one process at all: an
# arm that sets 15 must not bleed into the next connection, which expects 25.
proc, cfg, _ = make([AUDIO], defaults={"frame_threshold": 25})
cfg.frame_threshold = 15
proc.apply_session_config(proc.read_session_header())
check("w) previous connection's value cleared", cfg.frame_threshold, 25)

check("x) string rejected", ft(b'{"frame_threshold": "15"}'), 25)
check("x2) float rejected", ft(b'{"frame_threshold": 15.5}'), 25)
# bool is a subclass of int, so this one needs its own guard or it becomes 1.
check("x3) bool rejected", ft(b'{"frame_threshold": true}'), 25)
# Null means "no prompt" for a string key; for a number it would fail in the decoder.
check("x4) null rejected", ft(b'{"frame_threshold": null}'), 25)
check("y) zero rejected", ft(b'{"frame_threshold": 0}'), 25)
check("y2) negative rejected", ft(b'{"frame_threshold": -1}'), 25)
check("y3) absurdly large rejected", ft(b'{"frame_threshold": 99999}'), 25)
check("y4) 1 accepted (lower bound)", ft(b'{"frame_threshold": 1}'), 1)

print("\n-- apply_session_config: max_context_tokens (an int key that may be null) --")


def mct(payload, default=None):
    """Apply one header against a launch default of `default` and report the result."""
    script = [HANDSHAKE_MAGIC + payload + b"\n"] if payload is not None else [AUDIO]
    proc, cfg, _ = make(script, defaults={"max_context_tokens": default})
    proc.apply_session_config(proc.read_session_header())
    return cfg.max_context_tokens


check("z) int applied", mct(b'{"max_context_tokens": 64}'), 64)
check("z2) no header -> launch default", mct(None, default=64), 64)
# Unlike frame_threshold, null here is a request rather than a mistake: "no cap of my
# own", which sends the decoder back to its own text-context length. It is how a
# client puts one connection back on the launch default without having to know the
# model's dimensions.
check("z3) null accepted as a request",
      mct(b'{"max_context_tokens": null}', default=64), None)

# The leak case, same as for frame_threshold: cfg is shared across connections.
proc, cfg, _ = make([AUDIO], defaults={"max_context_tokens": None})
cfg.max_context_tokens = 64
proc.apply_session_config(proc.read_session_header())
check("z4) previous connection's value cleared", cfg.max_context_tokens, None)

check("z5) string rejected", mct(b'{"max_context_tokens": "64"}', default=64), 64)
check("z6) bool rejected", mct(b'{"max_context_tokens": true}', default=64), 64)
check("z7) below lower bound rejected", mct(b'{"max_context_tokens": 7}', default=64), 64)
check("z8) 8 accepted (lower bound)", mct(b'{"max_context_tokens": 8}', default=64), 8)
check("z9) above n_text_ctx rejected", mct(b'{"max_context_tokens": 449}', default=64), 64)
check("z10) 448 accepted (upper bound)",
      mct(b'{"max_context_tokens": 448}', default=64), 448)

# The two integer keys must not share one bound, which is what the code did while
# frame_threshold was the only one.
check("z11) frame_threshold's ceiling is not this key's",
      mct(b'{"max_context_tokens": 1500}', default=64), 64)
check("z12) this key's ceiling is not frame_threshold's",
      ft(b'{"frame_threshold": 448}'), 448)

# A backend with no cfg must not raise.
proc = ServerProcessor(FakeConn([HDR]), object(), 0.9, False, session_config=True,
                       config_defaults={"static_init_prompt": None})
try:
    proc.apply_session_config(proc.read_session_header())
    check("r) missing cfg -> no crash", True, True)
except Exception as e:
    check("r) missing cfg -> no crash", f"raised {e!r}", True)

print("\n-- PaddedAlignAttWhisper.max_context_tokens --")

# Accepting the key in the header proves nothing on its own: __init__ used to copy
# cfg.max_context_tokens into an attribute once, so a per-connection value was set on
# cfg and then never read again. These checks are on the property that replaced the
# copy, and they need no model.
from simulstreaming.whisper.simul_whisper.simul_whisper import PaddedAlignAttWhisper


class FakeDecoder:
    """Just enough of the decoder for the property: a cfg, and the model's text ctx."""

    def __init__(self, value):
        self.cfg = type("FakeCfg", (), {"max_context_tokens": value})()
        self.max_text_len = 448


prop = PaddedAlignAttWhisper.__dict__.get("max_context_tokens")
check("aa) it is a property, not an attribute copied in __init__",
      isinstance(prop, property), True)
check("ab) an int is passed through", prop.fget(FakeDecoder(64)), 64)
check("ac) None falls back to the model's text-context length",
      prop.fget(FakeDecoder(None)), 448)

# The whole point: a value that changes after the model was built is visible on the
# next read, so the header can set it per connection with no reload.
d = FakeDecoder(None)
check("ad) starts on the fallback", prop.fget(d), 448)
d.cfg.max_context_tokens = 96
check("ae) a later change is visible without rebuilding", prop.fget(d), 96)

print("\n-- _next_raw_bytes --")

proc, _, _ = make([HDR + AUDIO, b"MORE"])
proc.read_session_header()
check("s) buffered audio comes out first, joined with the next read",
      proc._next_raw_bytes(1.0), AUDIO + b"MORE")

proc, _, _ = make([HDR + AUDIO])
proc.read_session_header()
check("t) buffered audio survives an immediate EOF", proc._next_raw_bytes(1.0), AUDIO)

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
