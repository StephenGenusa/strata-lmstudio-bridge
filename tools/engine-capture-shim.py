#!/usr/bin/env python3
"""Recording shim: tools/capture_engine_protocol.py puts this in place of a llama.cpp backend's llama-server.
It runs the real program (llama-server.real) on a spare port and passes LM Studio's port through to it at the TCP
level, writing every byte both ways (HTTP, SSE or WebSocket alike) to the capture folder, with API keys hidden."""
import asyncio, os, signal, socket, sys, time

HERE = os.path.dirname(os.path.realpath(sys.argv[0]))
REAL = os.path.join(HERE, "llama-server.real")
LOGDIR = "@CAPTURE_DIR@"
MAXCHUNK = 6000
args = sys.argv[1:]

if "--port" not in args:                     # --help, --version and the like: just run the real one
    os.execv(REAL, [REAL] + args)

os.makedirs(LOGDIR, exist_ok=True)
LOG = open(os.path.join(LOGDIR, f"session-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"), "a", buffering=1)


def log(msg):
    LOG.write(f"[{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}] {msg}\n")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


host = args[args.index("--host") + 1] if "--host" in args else "127.0.0.1"
port = int(args[args.index("--port") + 1])
shown = ["<redacted>" if i and args[i - 1] == "--api-key" else a for i, a in enumerate(args)]
log("ARGV " + " ".join(shown))
log("ENV " + " ".join(f"{k}={v}" for k, v in os.environ.items() if k.startswith(("LMS", "LM_", "LLAMA", "LD_", "CUDA"))))
inner = free_port()
child_args = list(args)
child_args[child_args.index("--port") + 1] = str(inner)
conn_no = 0


async def pipe(reader, writer, tag):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            text = data[:MAXCHUNK].decode("utf-8", "replace")
            text = "\n".join("Authorization: Bearer <redacted>" if l.lower().startswith("authorization:") else l
                             for l in text.split("\n"))
            log(f"{tag} {len(data)}B\n{text}{' …[truncated]' if len(data) > MAXCHUNK else ''}")
            writer.write(data)
            await writer.drain()
    except Exception as e:
        log(f"{tag} error {e!r}")
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(cr, cw):
    global conn_no
    conn_no += 1
    n = conn_no
    log(f"#{n} OPEN")
    for _ in range(100):
        try:
            ur, uw = await asyncio.open_connection("127.0.0.1", inner)
            break
        except OSError:
            await asyncio.sleep(0.1)
    else:
        log(f"#{n} upstream not reachable")
        cw.close()
        return
    await asyncio.gather(pipe(cr, uw, f"#{n} LMS->ENGINE"), pipe(ur, cw, f"#{n} ENGINE->LMS"))
    log(f"#{n} CLOSE")


async def main():
    proc = await asyncio.create_subprocess_exec(REAL, *child_args)
    log(f"child pid {proc.pid} on port {inner}; proxy {host}:{port}")
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(sig, lambda s=sig: (log(f"signal {s}"), proc.send_signal(s)))
    server = await asyncio.start_server(handle, host, port)
    rc = await proc.wait()
    log(f"child exited rc={rc}")
    server.close()
    return rc


rc = asyncio.run(main())
sys.exit(rc if rc is not None and rc >= 0 else 1)
