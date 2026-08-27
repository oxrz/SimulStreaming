#!/usr/bin/env python3
from .whisper_online_main import *

import sys
import argparse
import os
import logging
import json
import numpy as np
import socket
import time
import wave

logger = logging.getLogger(__name__)

SAMPLING_RATE = 16000

from simulstreaming.utils.server_utils import Connection


import io
import soundfile

# How long a single bounded read waits before we re-check the idle budget.
# Only affects responsiveness of the idle accounting, not latency of real audio:
# select() returns as soon as any byte arrives.
RECV_POLL_SECONDS = 1.0

# Optional per-connection configuration header, sent by the client before any audio:
#
#     SSCFG1 {"static_init_prompt": "A discussion of ..."}\n
#
# followed immediately by the raw PCM stream as before. Everything up to the first
# newline is the header; bytes after it are audio.
#
# Why this exists: static_init_prompt is the only lever in this server that fixes
# proper-noun accuracy outright, but it only helps when it describes the audio at
# hand, and a mismatched prompt measurably makes things worse. As a command-line
# flag it was fixed for the whole process lifetime, so using it correctly meant a
# ~32s restart between meetings -- in practice, not using it at all. Reading it per
# connection costs nothing, because the ASR context is rebuilt per connection
# anyway (see apply_session_config).
#
# The same argument turned out to apply to frame_threshold for a different reason:
# comparing two values of it as launch flags means one process per arm, so the
# comparison carries a process restart it cannot rule out, and the arms cannot be
# interleaved to cancel drift. Per connection they alternate against one set of
# loaded weights. See SESSION_CONFIG_TYPES for what may be set this way and why.
#
# The magic prefix is what keeps this backward compatible. A client that just opens
# a socket and streams PCM -- the previous protocol, and anything else pointed at
# this port -- never matches it, so its bytes fall through untouched as audio. The
# alternative, sniffing for a leading '{', would misfire on real audio samples.
HANDSHAKE_MAGIC = b"SSCFG1 "

# A header longer than this is treated as a client bug rather than buffered
# indefinitely. Also the ceiling on prompt length, which is the point: the prompt
# permanently occupies part of the decoder's context budget.
MAX_HANDSHAKE_BYTES = 8192

# Prompts beyond this are almost certainly a mistake (a pasted transcript rather
# than a description of one). Warned about, not rejected.
PROMPT_WARN_CHARS = 1000

# Keys a client may set, and the type each one takes. Anything else in the header is
# ignored, so a newer client talking to an older server degrades instead of failing.
#
# A key belongs here only if the decoder re-reads it after this runs: the prompts are
# re-tokenized into a fresh context every connection (see apply_session_config), and
# frame_threshold is read on every inference step (simul_whisper.py consults
# cfg.frame_threshold each time it decides whether attention has reached the end of
# the audio it holds). A value consumed once while the model is being built cannot be
# applied this way and has to stay a launch flag.
SESSION_CONFIG_TYPES = {
    "static_init_prompt": str,
    "init_prompt": str,
    # AlignAtt's stop condition, and the parameter most worth comparing: as a launch
    # flag every A/B of it costs a restart, which puts the two arms in different
    # processes and rules out interleaving them. Per connection they can alternate
    # inside one process, against the same loaded weights.
    "frame_threshold": int,
    # How much decoded history conditions the next step. Qualifies for the same
    # reason: trim_context consults it through cfg on every trim, so it can differ
    # per connection without the model being rebuilt.
    "max_context_tokens": int,
}
SESSION_CONFIG_KEYS = tuple(SESSION_CONFIG_TYPES)

# Bounds for the integer keys. These guard against a header typo turning into a
# silently useless connection, nothing more -- they are not tuning ranges.
#
# frame_threshold: the encoder holds at most 1500 frames, and a threshold near that
#   is always satisfied, so the decoder would stop before emitting anything at all.
# max_context_tokens: trim_context caps total length at max_text_len - 20 regardless
#   (n_text_ctx, 448 on large-v3), so anything above that changes nothing; a handful
#   of tokens leaves no room for history worth keeping.
FRAME_THRESHOLD_MAX = 1500
SESSION_CONFIG_INT_RANGE = {
    "frame_threshold": (1, FRAME_THRESHOLD_MAX),
    "max_context_tokens": (8, 448),
}

# Keys where null is a request rather than a mistake. For a prompt it means "no
# prompt". For max_context_tokens it means "no cap of my own", which sends the
# decoder back to its own text-context length -- the same thing the launch default
# of None does, so a client can put one connection back on the default without
# knowing the model's dimensions.
SESSION_CONFIG_NULLABLE = frozenset((
    "static_init_prompt", "init_prompt", "max_context_tokens",
))


def coerce_session_value(key, candidate, default):
    '''This connection's value for `key`, or `default` if the client's is unusable.

    A bad value costs the connection its override, never the connection itself: a
    live recording in progress is worth more than strictness about a header. But the
    client believes it set something, so every rejection is logged as an error.
    '''
    want = SESSION_CONFIG_TYPES[key]
    if candidate is None:
        # For most keys null is how a client turns off a launch-time default for one
        # connection: no prompt, or no context cap of its own. frame_threshold has no
        # such reading -- setting it to None would fail inside the decoder, not here.
        if key in SESSION_CONFIG_NULLABLE:
            return None
        logger.error(f"[cfg] {key} cannot be null -- using default {default!r}")
        return default
    if want is str:
        if not isinstance(candidate, str):
            logger.error(f"[cfg] {key} must be a string or null, got "
                         f"{type(candidate).__name__} -- using default")
            return default
        # Empty string is the same "no prompt" request as null.
        if not candidate:
            return None
        if len(candidate) > PROMPT_WARN_CHARS:
            logger.warning(
                f"[cfg] {key} is {len(candidate)} chars, over {PROMPT_WARN_CHARS}. It occupies the "
                "decoder's context budget for the whole connection; a sentence describing the "
                "material works better than a long passage."
            )
        return candidate
    # bool is a subclass of int, and `true` in a header is a confused client rather
    # than a request for frame_threshold=1.
    if not isinstance(candidate, int) or isinstance(candidate, bool):
        logger.error(f"[cfg] {key} must be an integer, got "
                     f"{type(candidate).__name__} -- using default {default!r}")
        return default
    low, high = SESSION_CONFIG_INT_RANGE[key]
    if not low <= candidate <= high:
        logger.error(f"[cfg] {key}={candidate} is outside {low}-{high} "
                     f"-- using default {default!r}")
        return default
    return candidate


def resolve_asr_config(online_asr_proc):
    '''Find the AlignAttConfig behind an online processor, or None.

    The chain is VACOnlineASRProcessor.online -> SimulWhisperOnline.model -> .cfg,
    and the VAC wrapper is only present when --vac is passed, hence the getattr
    fallbacks rather than a fixed path.
    '''
    proc = getattr(online_asr_proc, "online", online_asr_proc)
    return getattr(getattr(proc, "model", None), "cfg", None)


# wraps socket and ASR object, and serves one client connection.
# next client should be served by a new instance of this object
class ServerProcessor:

    def __init__(self, c, online_asr_proc, min_chunk, out_txt: bool, client_timeout=0.0,
                 recv_poll=RECV_POLL_SECONDS, session_config=True, config_defaults=None,
                 dump_audio_dir=None):
        self.connection = c
        self.online_asr_proc = online_asr_proc
        self.min_chunk = min_chunk
        self.out_txt = out_txt
        # Drop the connection after this many seconds without any audio, so a
        # client that is connected but mute cannot hold the (single-threaded,
        # one-client-at-a-time) server hostage. 0 disables the check.
        self.client_timeout = client_timeout
        self.recv_poll = recv_poll
        # Whether to look for a HANDSHAKE_MAGIC header at the start of this
        # connection. When False the first bytes are treated as audio unconditionally.
        self.session_config = session_config
        # The launch-time values of the configurable keys. A connection that sends no
        # header, or omits a key, is reset to these -- otherwise one meeting's prompt
        # would silently carry into the next connection, which is the exact failure
        # this feature is meant to avoid.
        self.config_defaults = config_defaults or {}
        # Directory to write this connection's decoder input to, or None. Off by
        # default: it writes audio to disk, which the rest of this pipeline never does.
        self.dump_audio_dir = dump_audio_dir
        self._dump = None
        self._dump_path = None

        self.is_first = True
        # Bytes already read off the socket that belong to the audio stream: the
        # remainder of the recv() that delivered the header. Prepended to the next
        # read rather than decoded on their own, so that a header ending on an odd
        # byte boundary cannot desync 16-bit sample framing.
        self._buffered = b""
        # For comparing against emission_time: tells apart "the audio had not arrived
        # yet" from "it had arrived and decoding was slow".
        self._total_audio_seconds = 0.0
        self._chunk_count = 0

    def read_session_header(self):
        '''Read an optional per-connection config header. Returns a dict, or None if
        this connection did not send one (including on EOF or timeout, where the
        audio loop reports the closed connection).

        Any bytes read past the header are kept in self._buffered.
        '''
        if not self.session_config:
            return None
        buf = b""
        idle = 0.0
        while True:
            # Decide as soon as the bytes in hand rule the magic in or out, so a
            # plain-PCM client is not delayed waiting for a header it will never send.
            if not HANDSHAKE_MAGIC.startswith(buf[:len(HANDSHAKE_MAGIC)]):
                self._buffered = buf
                return None
            if len(buf) >= len(HANDSHAKE_MAGIC) and b"\n" in buf:
                break
            if len(buf) > MAX_HANDSHAKE_BYTES:
                logger.warning(
                    f"[cfg] no newline within {MAX_HANDSHAKE_BYTES} bytes of a "
                    f"{HANDSHAKE_MAGIC.decode()!r} header -- treating the whole stream as audio"
                )
                self._buffered = buf
                return None
            chunk = self.connection.receive_audio_with_timeout(self.recv_poll)
            if chunk is None:  # peer closed, or socket error
                self._buffered = buf
                return None
            if not chunk:
                idle += self.recv_poll
                if self.client_timeout and idle >= self.client_timeout:
                    logger.warning(f"[cfg] client sent nothing for {idle:.0f}s -- closing")
                    self._buffered = buf
                    return None
                continue
            buf += chunk
        line, self._buffered = buf.split(b"\n", 1)
        payload = line[len(HANDSHAKE_MAGIC):]
        try:
            header = json.loads(payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            # The magic matched, so this was meant as a header. Ignoring it and
            # running with launch defaults is safer than dropping the connection,
            # but it must be loud: the client believes it set a prompt.
            logger.error(f"[cfg] malformed session header, ignoring it and using launch defaults: {e}")
            return None
        if not isinstance(header, dict):
            logger.error(f"[cfg] session header must be a JSON object, got {type(header).__name__} -- ignoring")
            return None
        return header

    def apply_session_config(self, header):
        '''Point the ASR at this connection's settings before its context is built.

        Must be called before online_asr_proc.init(): init() reaches
        PaddedAlignAttWhisper.refresh_segment(complete=True), which calls
        init_context(), which reads cfg.static_init_prompt at that moment. That is
        also why no model reload is needed -- none of these are baked into the loaded
        weights. The prompts are re-tokenized into a fresh context every connection,
        and frame_threshold is consulted on every inference step.

        Every key is written on every connection, from config_defaults when the
        header does not set it. That is what keeps a value one client sent from
        leaking into the next connection, since cfg is shared across them.
        '''
        cfg = resolve_asr_config(self.online_asr_proc)
        if cfg is None:
            if header:
                logger.error("[cfg] client sent a session header but this backend exposes no config to apply it to")
            return
        for key in SESSION_CONFIG_KEYS:
            value = default = self.config_defaults.get(key)
            if header is not None and key in header:
                value = coerce_session_value(key, header[key], default)
            previous = getattr(cfg, key, None)
            setattr(cfg, key, value)
            if value != previous:
                # Logged as a transition rather than a value, because the interesting
                # case is invisible otherwise: a prompt left on the shared cfg by the
                # previous connection being cleared for this one. That is the
                # difference between two recordings being decoded under the right and
                # the wrong conditioning, and it should not take a debug run to see it.
                logger.info(f"[cfg] {key}: {previous!r} -> {value!r}")
            elif value is not None:
                logger.info(f"[cfg] {key} unchanged for this connection: {value!r}")

    def _next_raw_bytes(self, timeout):
        '''One bounded read, with any bytes left over from the header prepended.

        Same three-way contract as Connection.receive_audio_with_timeout: bytes,
        b"" for "nothing yet, still connected", None for "connection finished".
        '''
        if self._buffered:
            pending, self._buffered = self._buffered, b""
            chunk = self.connection.receive_audio_with_timeout(timeout)
            if chunk is None:
                # Peer is gone, but the leftover bytes are still valid audio.
                return pending
            return pending + chunk
        return self.connection.receive_audio_with_timeout(timeout)

    def receive_audio_chunk(self):
        # receive all audio that is available by this time
        # blocks operation if less than self.min_chunk seconds is available
        # unblocks if connection is closed or a chunk is available
        t_recv_start = time.time()
        out = []
        minlimit = self.min_chunk*SAMPLING_RATE
        n_reads = 0
        idle = 0.0
        while sum(len(x) for x in out) < minlimit:
            raw_bytes = self._next_raw_bytes(self.recv_poll)
            n_reads += 1
            if raw_bytes is None:  # peer closed the connection, or socket error
                break
            if not raw_bytes:
                # Nothing arrived within recv_poll. The client only transmits
                # while it detects speech, so silence is normal here and must
                # not be mistaken for a hangup.
                idle += self.recv_poll
                if out and not self.is_first:
                    # We already hold audio and the stream stalled: flush what
                    # we have rather than waiting out the full min_chunk.
                    break
                if self.client_timeout and idle >= self.client_timeout:
                    logger.warning(
                        f"[recv] no audio for {idle:.0f}s (--client-timeout={self.client_timeout:.0f}s) -- "
                        "closing this connection so the server can serve another client"
                    )
                    return None
                continue
            idle = 0.0
#            print("received audio:",len(raw_bytes), "bytes", raw_bytes[:10])
            sf = soundfile.SoundFile(io.BytesIO(raw_bytes), channels=1,endian="LITTLE",samplerate=SAMPLING_RATE, subtype="PCM_16",format="RAW")
            audio, _ = librosa.load(sf,sr=SAMPLING_RATE,dtype=np.float32)
            out.append(audio)
        recv_wait = time.time() - t_recv_start
        if not out:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"[recv] no audio this round (connection likely closed) after {n_reads} "
                    f"polls, {recv_wait:.3f}s"
                )
            return None
        conc = np.concatenate(out)
        chunk_seconds = len(conc) / SAMPLING_RATE
        if self.is_first and len(conc) < minlimit:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"[recv] first chunk below min_chunk ({chunk_seconds:.3f}s < {self.min_chunk:.3f}s), "
                    f"discarding and waiting for more, {recv_wait:.3f}s"
                )
            return None
        self.is_first = False
        self._chunk_count += 1
        self._total_audio_seconds += chunk_seconds
        self._dump_chunk(conc)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"[recv] #{self._chunk_count} got {chunk_seconds:.3f}s of audio "
                f"({n_reads} polls, {recv_wait:.3f}s wait), {self._total_audio_seconds:.3f}s total"
            )
        return conc

    def _dump_chunk(self, audio):
        '''Append one chunk of decoder input to a per-connection wav file.

        Writes what is handed to the decoder, not what arrives on the socket, so
        the file is a replayable equivalent of the connection: audio the client
        withheld during silence is absent, segments are spliced end to end, and a
        sub-min_chunk first read that was discarded is not in it either. Replaying
        the file therefore reproduces what this connection transcribed, which is
        the only reason to keep it.

        Failures here must never take the connection down -- a full disk or a bad
        --dump_audio_dir is a problem with the recording, not with the ASR.
        '''
        if not self.dump_audio_dir:
            return
        try:
            if self._dump is None:
                os.makedirs(self.dump_audio_dir, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                path = os.path.join(self.dump_audio_dir, f"conn-{stamp}.wav")
                n = 2
                while os.path.exists(path):
                    path = os.path.join(self.dump_audio_dir, f"conn-{stamp}-{n}.wav")
                    n += 1
                self._dump = wave.open(path, "wb")
                self._dump.setnchannels(1)
                self._dump.setsampwidth(2)
                self._dump.setframerate(SAMPLING_RATE)
                self._dump_path = path
                logger.info(f"[dump] writing decoder input to {path}")
            # librosa scaled PCM_16 down by 32768, so scale back by the same
            # factor for a bit-exact round trip; clip only guards the +1.0 edge.
            pcm = np.clip(np.round(audio * 32768.0), -32768, 32767).astype(np.int16)
            self._dump.writeframes(pcm.tobytes())
        except Exception as e:
            logger.warning(f"[dump] disabling audio dump for this connection: {e}")
            self._close_dump()
            self.dump_audio_dir = None

    def _close_dump(self):
        if self._dump is None:
            return
        try:
            frames = self._dump.getnframes()
            self._dump.close()
            logger.info(f"[dump] wrote {frames / SAMPLING_RATE:.1f}s to {self._dump_path}")
        except Exception as e:
            logger.warning(f"[dump] could not close {self._dump_path}: {e}")
        finally:
            self._dump = None

    def send_result(self, iteration_output):
        # output format in stdout is like:
        # 0 1720 Takhle to je
        # - the first two words are:
        #    - beg and end timestamp of the text segment, as estimated by Whisper model. The timestamps are not accurate, but they're useful anyway
        # - the next words: segment transcript
        if iteration_output:
            if self.out_txt:
                if 'text' in iteration_output:
                    message = "%1.0f %1.0f %s" % (iteration_output['start'] * 1000, iteration_output['end'] * 1000, iteration_output['text'])
                    print(message, flush=True, file=sys.stderr)
                    self.connection.send(message)
            else:
                message = json.dumps(iteration_output)
                print(message, flush=True, file=sys.stderr)
                self.connection.send(message)
            if logger.isEnabledFor(logging.DEBUG):
                emission = iteration_output.get("emission_time")
                if emission is None:
                    logger.debug(f"[send] emitted: {iteration_output}")
                else:
                    logger.debug(
                        f"[send] emitted: is_final={iteration_output.get('is_final')} "
                        f"text={iteration_output.get('text', '')!r} "
                        f"emission_time={emission:.3f}s (since connection established)"
                    )
        else:
            logger.debug("[send] no text in this segment (decoding confirmed no new words)")

    def process(self):
        # handle one client connection
        header = self.read_session_header()
        # Before init(), not after: init() is what rebuilds the decoder context from
        # these values. See apply_session_config.
        self.apply_session_config(header)
        t_init_start = time.time()
        self.online_asr_proc.init()
        init_elapsed = time.time() - t_init_start
        logger.info(f"[process] online_asr_proc.init() took {init_elapsed:.3f}s")
        beg_time = time.time()
        iter_count = 0
        try:
            while True:
                a = self.receive_audio_chunk()
                if a is None:
                    break
                iter_count += 1
                t_iter_start = time.time()
                self.online_asr_proc.insert_audio_chunk(a)
                t_insert_done = time.time()
                o = self.online_asr_proc.process_iter()
                t_process_done = time.time()
                if o:
                    o["emission_time"] = time.time() - beg_time
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"[process] iteration {iter_count}: insert_audio_chunk={t_insert_done - t_iter_start:.3f}s, "
                        f"process_iter={t_process_done - t_insert_done:.3f}s, "
                        f"{t_process_done - beg_time:.3f}s since connection established"
                    )
                try:
                    self.send_result(o)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    logger.info("broken pipe -- connection closed?")
                    break
        finally:
            # A wav with no header is unreadable, so close it even if the
            # connection died mid-stream.
            self._close_dump()

#        o = online.finish()  # this should be working
#        self.send_result(o)
        logger.info(
            f"[process] connection finished after {iter_count} iterations, "
            f"{time.time() - beg_time:.3f}s total"
        )

def main_server(factory, add_args):
    '''
    factory: function that creates the ASR and online processor object from args and logger.  
            or in the default WhisperStreaming local agreement backends (not implemented but could be).
    add_args: add specific args for the backend
    '''
    logger = logging.getLogger(__name__)
    parser = argparse.ArgumentParser()

    # server options
    parser.add_argument("--host", type=str, default='localhost')
    parser.add_argument("--port", type=int, default=43007)
    parser.add_argument("--warmup-file", type=str, dest="warmup_file",
            help="The path to a speech audio wav file to warm up Whisper so that the very first chunk processing is fast. It can be e.g. "
            "https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav .")
    parser.add_argument("--client-timeout", type=float, dest="client_timeout", default=300.0,
            help="Close a client connection after this many seconds without any audio. This server serves one "
            "client at a time, so a client that stays connected but stops sending audio (e.g. its capture thread "
            "died) would otherwise block every other client indefinitely. Clients are expected to reconnect, and "
            "per-connection ASR state is reset anyway, so dropping an idle connection is cheap. Set 0 to disable.")
    parser.add_argument("--session-config", action=argparse.BooleanOptionalAction, dest="session_config", default=True,
            help="Accept an optional per-connection configuration header before the audio stream: "
            "'SSCFG1 {\"static_init_prompt\": \"...\", \"frame_threshold\": 25}' followed by a "
            "newline. This lets a client set the decoder prompt for one meeting, or run two "
            "frame_threshold values against each other, without restarting the server (a restart "
            "costs ~32s of model load and warmup) -- which is the only way the prompt is usable "
            "when each recording is about something different, and the only way an A/B avoids "
            "spanning two processes. Clients that stream raw PCM are unaffected -- the header is "
            "recognized by its magic prefix, and anything that does not match it is treated as "
            "audio. Keys absent from a header, and connections that send none, fall back to the "
            "command-line values. Use --no-session-config to ignore the header entirely.")
    parser.add_argument("--dump-audio-dir", type=str, dest="dump_audio_dir", default=None,
            help="Write each connection's decoder input to a wav file in this directory "
            "(conn-YYYYmmdd-HHMMSS.wav, 16 kHz mono PCM16). Off by default -- nothing else in "
            "this pipeline puts audio on disk. What lands in the file is what the decoder "
            "consumed, not what the client captured: audio withheld during silence is absent and "
            "recording segments are spliced end to end, so replaying the file reproduces what "
            "that connection transcribed. Use it to capture real material for repeatable A/B "
            "runs; leave it off otherwise.")

    # options from whisper_online
    processor_args(parser)

    add_args(parser)

    args = parser.parse_args()

    set_logging(args,logger)

    # setting whisper object by args 


    asr, online = asr_factory(args, factory)
    if args.vac:
        min_chunk = args.vac_chunk_size
    else:
        min_chunk = args.min_chunk_size

    # warm up the ASR because the very first transcribe takes more time than the others. 
    # Test results in https://github.com/ufal/whisper_streaming/pull/81
    msg = "Whisper is not warmed up. The first chunk processing may take longer."
    if args.warmup_file:
        if os.path.isfile(args.warmup_file):
            a = load_audio_chunk(args.warmup_file,0,1)
            asr.warmup(a)
            logger.info("Whisper is warmed up.")
        else:
            logger.critical("The warm up file is not available. "+msg)
            sys.exit(1)
    else:
        logger.warning(msg)

    # server loop

    # Snapshot the command-line prompts before serving anyone. Every connection is
    # reset to these, so a prompt sent by one client cannot leak into the next.
    asr_cfg = resolve_asr_config(online)
    config_defaults = {k: getattr(asr_cfg, k, None) for k in SESSION_CONFIG_KEYS}
    if args.session_config and asr_cfg is None:
        logger.warning("--session-config is on but this backend exposes no config object; headers will be ignored")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((args.host, args.port))
        # Backlog > 1 so a client reconnecting while the previous connection is
        # still being torn down queues instead of being refused. Connections are
        # still served strictly one at a time: the ASR object below is a single
        # stateful instance shared across connections, so it must not be driven
        # concurrently.
        s.listen(8)
        logger.info('Listening on'+str((args.host, args.port)))
        if args.client_timeout:
            logger.info(f'Idle client connections are closed after {args.client_timeout:.0f}s without audio')
        else:
            logger.warning('--client-timeout is disabled: a connected but silent client will block all others')
        if args.session_config:
            logger.info(f'Per-connection config header accepted ({HANDSHAKE_MAGIC.decode().strip()}); '
                        f'defaults {config_defaults}')
        if args.dump_audio_dir:
            logger.warning(f'--dump-audio-dir is set: every connection writes its audio to '
                           f'{args.dump_audio_dir}')
        while True:
            conn, addr = s.accept()
            logger.info('Connected to client on {}'.format(addr))
            connection = Connection(conn)
            proc = ServerProcessor(connection, online, min_chunk, args.out_txt,
                                   client_timeout=args.client_timeout,
                                   session_config=args.session_config,
                                   config_defaults=config_defaults,
                                   dump_audio_dir=args.dump_audio_dir)
            proc.process()
            conn.close()
            logger.info('Connection to client closed')
    logger.info('Connection closed, terminating.')
