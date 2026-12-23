#!/usr/bin/env python3
"""TLS-realistic loopback traffic generator for live shadow validation.

Run under sudo alongside the GUI server:
  sudo python3 -m gui.server --source live --interface lo0 --shadow \
      --no-kg --no-rag --port 8765 --seconds 90 --num-flows 500
  sudo python3 live_traffic_gen.py

Waits for the run to start, then injects ~75s of scapy-crafted traffic on
lo0 resembling real browsing: full TLS 1.2-style handshakes (ClientHello,
server flight with Certificate, client/server Finished), multi-segment
application responses up to ~60 KB, several requests per keep-alive
connection, plus HTTP, DNS, SSH, SMTP, NTP, mDNS, SSDP, and ICMP echo.
Timing is exponential; packet sizes vary widely. No IPs/ports are drawn
from the training corpus. Loopback has no ARP, so the ARP gate cannot
fire here (validated separately, Phase 3).
"""
from __future__ import annotations

import json
import random
import struct
import time
import urllib.request

from scapy.all import IP, TCP, UDP, ICMP, DNS, DNSQR, DNSRR, Raw, sendp

PORT = 8765
DUR_S = 75
rng = random.Random(20261223)

CLIENTS = ["192.168.1.42", "192.168.1.87", "10.0.0.15"]
HTTPS = ["142.250.80.46", "104.244.42.65", "13.107.42.14", "151.101.1.140",
         "93.184.216.34", "172.217.14.206"]
HTTP = ["93.184.216.34", "104.21.5.11", "151.101.1.140"]
DNS_SRV = ["8.8.8.8", "1.1.1.1", "9.9.9.9"]


def _get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _send(pkt):
    sendp(pkt, iface="lo0", verbose=False)


def _gap():
    """Exponential inter-packet gap (bursty, not metronomic)."""
    return rng.expovariate(1.0 / 0.045)


def _data(src, dst, sport, dport, seq, ack, total, is_server, prefix=b""):
    """Send `total` payload bytes in MSS-sized segments; return new seq/ack.
    The first segment starts with `prefix` (e.g. a TLS record header)."""
    remaining = total
    first = True
    while remaining > 0:
        chunk = min(remaining, rng.randint(900, 1460))
        if first and prefix:
            payload = (prefix + bytes(rng.randint(0, 255)
                                      for _ in range(max(0, chunk - len(prefix)))))[:chunk]
        else:
            payload = bytes(rng.randint(0, 255) for _ in range(chunk))
        first = False
        if is_server:
            _send(IP(src=dst, dst=src) / TCP(sport=dport, dport=sport, flags="PA",
                                             seq=ack, ack=seq) / Raw(load=payload))
            ack += len(payload)
        else:
            _send(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags="PA",
                                             seq=seq, ack=ack) / Raw(load=payload))
            seq += len(payload)
        remaining -= chunk
        time.sleep(_gap())
    return seq, ack


def _tls_msg_prefix(htype, total_len):
    """First bytes of a TLS handshake message: record header + handshake header."""
    return (bytes([0x16, 0x03, 0x03]) + struct.pack(">H", total_len - 5)
            + bytes([htype]) + struct.pack(">I", total_len - 9)[1:])


def _client_hello_prefix():
    """ClientHello: record header, version, random, empty session id, suites."""
    body = bytes([0x03, 0x01]) + bytes(rng.randint(0, 255) for _ in range(32))
    body += bytes([0])
    suites = b"\xc0\x2b\xc0\x2f\xc0\x2c\x00\x9f\xc0\x30\x00\x9e"
    body += struct.pack(">H", len(suites)) + suites + bytes([1, 0])
    return (bytes([0x16, 0x03, 0x01]) + struct.pack(">H", len(body) + 4)
            + bytes([0x01]) + struct.pack(">I", len(body))[1:] + body)


def _server_hello_prefix():
    """ServerHello: record header, version, random, empty session id, suite."""
    body = bytes([0x03, 0x03]) + bytes(rng.randint(0, 255) for _ in range(32))
    body += bytes([0]) + struct.pack(">H", 0xc02b) + bytes([0])
    return (bytes([0x16, 0x03, 0x03]) + struct.pack(">H", len(body) + 4)
            + bytes([0x02]) + struct.pack(">I", len(body))[1:] + body)


def _tls_handshake(src, dst, sport, dport, seq, ack):
    """TLS 1.2-style handshake with real record headers: ClientHello, server
    flight (ServerHello, Certificate, ServerKeyExchange, ServerHelloDone),
    client flight (ClientKeyExchange, ChangeCipherSpec, Finished), server
    ChangeCipherSpec + Finished. Returns updated seq/ack."""
    # ClientHello
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(380, 560),
                     is_server=False, prefix=_client_hello_prefix())
    # ServerHello
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(150, 260),
                     is_server=True, prefix=_server_hello_prefix())
    # Certificate (multi-segment) + ServerKeyExchange + ServerHelloDone
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(2000, 5000),
                     is_server=True, prefix=_tls_msg_prefix(0x0b, 4000))
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(300, 700),
                     is_server=True, prefix=_tls_msg_prefix(0x0c, 500))
    seq, ack = _data(src, dst, sport, dport, seq, ack, 9,
                     is_server=True, prefix=_tls_msg_prefix(0x0e, 9))
    # ClientKeyExchange
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(250, 450),
                     is_server=False, prefix=_tls_msg_prefix(0x10, 350))
    # ChangeCipherSpec (record type 0x14, single byte)
    seq, ack = _data(src, dst, sport, dport, seq, ack, 6,
                     is_server=False, prefix=bytes([0x14, 0x03, 0x03, 0x00, 0x01, 0x01]))
    # Client Finished
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(30, 60),
                     is_server=False, prefix=_tls_msg_prefix(0x14, 40))
    # Server ChangeCipherSpec + Finished
    seq, ack = _data(src, dst, sport, dport, seq, ack, 6,
                     is_server=True, prefix=bytes([0x14, 0x03, 0x03, 0x00, 0x01, 0x01]))
    seq, ack = _data(src, dst, sport, dport, seq, ack, rng.randint(30, 60),
                     is_server=True, prefix=_tls_msg_prefix(0x14, 40))
    return seq, ack


def tcp_flow(src, dst, dport, req_len, resp_len, keep_alive=1, tls=False):
    """TCP session: handshake, optional TLS handshake, keep-alive rounds, teardown."""
    sport = rng.randint(49152, 65535)
    seq, ack = rng.randint(1000, 10**6), rng.randint(1000, 10**6)
    _send(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags="S", seq=seq))
    time.sleep(_gap())
    _send(IP(src=dst, dst=src) / TCP(sport=dport, dport=sport, flags="SA",
                                     seq=ack, ack=seq + 1))
    time.sleep(_gap())
    _send(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags="A",
                                     seq=seq + 1, ack=ack + 1))
    seq, ack = seq + 1, ack + 1
    if tls:
        seq, ack = _tls_handshake(src, dst, sport, dport, seq, ack)
    for _ in range(keep_alive):
        time.sleep(rng.expovariate(1.0 / 0.25))
        seq, ack = _data(src, dst, sport, dport, seq, ack, req_len, is_server=False)
        seq, ack = _data(src, dst, sport, dport, seq, ack, resp_len, is_server=True)
    _send(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags="FA",
                                     seq=seq, ack=ack))
    time.sleep(_gap())
    _send(IP(src=dst, dst=src) / TCP(sport=dport, dport=sport, flags="FA",
                                     seq=ack, ack=seq + 1))
    time.sleep(_gap())
    _send(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags="A",
                                     seq=seq + 1, ack=ack + 1))


def dns_exchange(src, dst, name):
    sport = rng.randint(49152, 65535)
    tid = rng.randint(0, 65535)
    _send(IP(src=src, dst=dst) / UDP(sport=sport, dport=53) /
          DNS(id=tid, rd=1, qd=DNSQR(qname=name, qtype="A")))
    time.sleep(_gap())
    _send(IP(src=dst, dst=src) / UDP(sport=53, dport=sport) /
          DNS(id=tid, qr=1, aa=1, qd=DNSQR(qname=name, qtype="A"),
              an=DNSRR(rrname=name, rdata="93.184.216.34", ttl=300)))


def udp_burst(src, dst, dport, n, payload_len):
    sport = rng.randint(49152, 65535)
    for _ in range(n):
        _send(IP(src=src, dst=dst) / UDP(sport=sport, dport=dport) /
              Raw(load=bytes(rng.randint(0, 255) for _ in range(payload_len))))
        time.sleep(_gap())


def ping(src, dst):
    ident = rng.randint(1, 65535)
    _send(IP(src=src, dst=dst) / ICMP(type=8, id=ident, seq=1) / Raw(load=b"ping"))
    time.sleep(_gap())
    _send(IP(src=dst, dst=src) / ICMP(type=0, id=ident, seq=1) / Raw(load=b"pong"))


def main():
    print("waiting for a live run to start (GET /api/state running=True) ...")
    for _ in range(150):
        try:
            if _get(f"http://127.0.0.1:{PORT}/api/state").get("running"):
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        raise SystemExit("no live run started within 300s; aborting")
    print(f"run detected; generating TLS-realistic loopback traffic for {DUR_S}s ...")
    t_end = time.time() + DUR_S
    flows = 0
    while time.time() < t_end:
        src = rng.choice(CLIENTS)
        kind = rng.random()
        if kind < 0.45:
            tcp_flow(src, rng.choice(HTTPS), 443,
                     rng.randint(300, 2000), rng.randint(5000, 60000),
                     keep_alive=rng.choice([1, 2, 2, 3, 4]), tls=True)
            flows += 1
        elif kind < 0.58:
            tcp_flow(src, rng.choice(HTTP), 80,
                     rng.randint(150, 900), rng.randint(2000, 20000),
                     keep_alive=rng.choice([1, 2, 3]), tls=False)
            flows += 1
        elif kind < 0.78:
            dns_exchange(src, rng.choice(DNS_SRV),
                         rng.choice(["example.com", "google.com", "wikipedia.org",
                                     "cloudflare.com", "github.com", "mozilla.org"]))
            flows += 1
        elif kind < 0.84:
            tcp_flow(src, "45.33.32.156", 22, 120, 300)  # SSH
            flows += 1
        elif kind < 0.89:
            tcp_flow(src, "142.250.80.46", 587, 200, 400)  # SMTP submission
            flows += 1
        elif kind < 0.93:
            udp_burst(src, "129.6.15.28", 123, 2, 48)  # NTP
            flows += 1
        elif kind < 0.96:
            udp_burst(src, "224.0.0.251", 5353, 2, 90)  # mDNS
            flows += 1
        elif kind < 0.98:
            udp_burst(src, "239.255.255.250", 1900, 2, 200)  # SSDP
            flows += 1
        else:
            ping(src, rng.choice(["8.8.8.8", "1.1.1.1"]))  # ICMP echo
            flows += 1
        time.sleep(rng.expovariate(1.0 / 0.3))
    print(f"done: ~{flows} flows injected on lo0")


if __name__ == "__main__":
    main()
