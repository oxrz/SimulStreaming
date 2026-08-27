"""Minimal client for the per-connection session header.

Connects, optionally sends the SSCFG1 header, streams a wav as PCM16 in
min-chunk-sized slices, prints whatever JSON comes back. Deliberately does not
reuse audio/stt.py -- the point is to exercise the wire format the server sees.

    python test_session_client.py <port> <wav> [prompt]

With no prompt argument, sends no header at all, which is the case that must
reset the server to its launch-time values.
"""
import json
import socket
import sys
import time
import wave

MAGIC = b"SSCFG1 "
SLICE_SECONDS = 0.9

port = int(sys.argv[1])
wav_path = sys.argv[2]
prompt = sys.argv[3] if len(sys.argv) > 3 else None

with wave.open(wav_path, "rb") as w:
    assert w.getnchannels() == 1 and w.getsampwidth() == 2, (w.getnchannels(), w.getsampwidth())
    rate = w.getframerate()
    pcm = w.readframes(w.getnframes())
print(f"[client] {wav_path}: {len(pcm) // 2 / rate:.2f}s at {rate} Hz")

sock = socket.create_connection(("127.0.0.1", port), timeout=10)
sock.settimeout(30)

if prompt is not None:
    header = MAGIC + json.dumps({"static_init_prompt": prompt}).encode() + b"\n"
    sock.sendall(header)
    print(f"[client] sent header: {header!r}")
else:
    print("[client] no header sent")

step = int(SLICE_SECONDS * rate) * 2  # bytes
sent = 0
t0 = time.time()
for off in range(0, len(pcm), step):
    sock.sendall(pcm[off:off + step])
    sent += len(pcm[off:off + step])
    time.sleep(0.15)  # faster than realtime; just enough to keep chunks distinct
print(f"[client] sent {sent} bytes in {time.time() - t0:.2f}s, now reading")

# Drain until the server goes quiet -- it emits nothing more once the audio runs out.
sock.settimeout(8)
buf = b""
words = []
try:
    while True:
        data = sock.recv(4096)
        if not data:
            break
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[client] non-JSON line: {line[:120]!r}")
                continue
            text = msg.get("text", "")
            if text:
                words.append(text)
            print(f"[client] <- is_final={msg.get('is_final')} "
                  f"emission_time={msg.get('emission_time')} text={text!r}")
except socket.timeout:
    print("[client] no more output for 8s, done")
finally:
    sock.close()

print(f"[client] TRANSCRIPT: {''.join(words).strip()!r}")
