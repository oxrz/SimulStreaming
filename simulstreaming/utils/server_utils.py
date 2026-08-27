import logging
import select
import socket

import simulstreaming.utils.line_packet as line_packet

logger = logging.getLogger(__name__)

class Connection:
    '''it wraps conn object'''
    PACKET_SIZE = 32000*5*60 # 5 minutes # was: 65536

    def __init__(self, conn, keepalive=True):
        self.conn = conn
        self.last_line = ""

        # The socket stays fully blocking on purpose: send_one_line() uses
        # sendall(), and a socket-level timeout would apply to sends too,
        # where a mid-sendall timeout leaves the line protocol in an
        # indeterminate state. Bounded *reads* are done with select() in
        # receive_audio_with_timeout() instead, which leaves sends untouched.
        self.conn.setblocking(True)

        if keepalive:
            self._enable_keepalive()

    def _enable_keepalive(self):
        '''Detect a peer that died without closing the socket (crashed process,
        dropped network, powered-off machine). Without this, such a peer looks
        identical to an idle one and recv() blocks forever.

        Note this does NOT cover a peer that is alive but silent (e.g. a client
        whose audio capture crashed while its socket stays healthy) -- that case
        is handled by the idle timeout in ServerProcessor.
        '''
        try:
            self.conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError as e:
            logger.warning(f"could not enable TCP keepalive: {e}")
            return
        # Linux-specific tuning: give up after ~60 + 3*10 = 90s of silence from
        # a peer that is not answering keepalive probes. Skipped where the
        # platform does not expose these options.
        for opt, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
            if hasattr(socket, opt):
                try:
                    self.conn.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), value)
                except OSError as e:
                    logger.debug(f"could not set {opt}: {e}")

    def send(self, line):
        '''it doesn't send the same line twice, because it was problematic in online-text-flow-events'''
        if line == self.last_line:
            return
        line_packet.send_one_line(self.conn, line)
        self.last_line = line

    def receive_lines(self):
        in_line = line_packet.receive_lines(self.conn)
        return in_line

    def non_blocking_receive_audio(self):
        try:
            r = self.conn.recv(self.PACKET_SIZE)
            return r
        except (ConnectionResetError, ConnectionAbortedError):
            return None

    def receive_audio_with_timeout(self, timeout):
        '''Like non_blocking_receive_audio(), but waits at most `timeout` seconds.

        Three distinct outcomes, which the caller must not conflate:
          bytes (non-empty) -- audio data
          b""               -- nothing arrived within `timeout`; the peer is
                               still connected, just silent. Safe to retry.
          None              -- the connection is finished: orderly close (EOF),
                               reset, or a socket error. Do not retry.
        '''
        try:
            ready, _, _ = select.select([self.conn], [], [], timeout)
        except (OSError, ValueError):
            # Socket already closed underneath us.
            return None
        if not ready:
            return b""
        try:
            r = self.conn.recv(self.PACKET_SIZE)
        except (ConnectionResetError, ConnectionAbortedError):
            return None
        except OSError as e:
            logger.debug(f"recv failed: {e}")
            return None
        # select() reported readable but recv() returned nothing: that is EOF,
        # not a timeout. Reporting b"" here would spin forever on a closed peer.
        if not r:
            return None
        return r
