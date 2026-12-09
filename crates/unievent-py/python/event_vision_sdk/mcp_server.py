import argparse
import json
import os
import sys
import time

from . import agent

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
PATH = {"type": "string", "description": "a recording on this machine"}
OPEN = {"format": {"type": "string", "description": "only when inspect reports the format ambiguous"},
        "chip": {"type": "string", "description": "AEDAT 2.0 address encoding, only when ambiguous"},
        "stream": {"type": "string", "description": "AEDAT4 stream, archive stream or dataset topic"},
        "geometry": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2}}

TOOLS = {
    "inspect": ("Inspect a recording",
                "Format, sensor, geometry, duration, exact event count with its bound, the loss ledger (clean, clean except declared, "
                "unproven or lossy, with every declaration) and a content fingerprint. Everything is inferred from the file.",
                {"path": PATH, "fingerprint": {"type": "boolean", "default": True}, **OPEN}, ["path"]),
    "open_plan": ("Plan how to open a recording for a task",
                  "The reader route, representation, consumer and next tool call the SDK recommends for a one-sentence task, with why.",
                  {"path": PATH, "task": {"type": "string", "description": "the task in one sentence"}, **OPEN}, ["path", "task"]),
    "read": ("Read a recording into arrays",
             "Decodes every event and saves it for a consumer (numpy .npz, arrow IPC, torch .pt) in the server's working directory.",
             {"path": PATH, "consumer": {"enum": list(agent.CONSUMERS), "default": "numpy"}, "out": {"type": "string"}, **OPEN}, ["path"]),
    "convert": ("Convert a recording and prove nothing was lost",
                "Writes another format, re-reads the output and compares count and sha256 over t, x, y, p. Refuses a damaged input "
                "unless allow_loss.",
                {"path": PATH, "format": {"type": "string", "description": "writer name, e.g. evt2, evt21, evt3, dat, aedat4, npz, csv, arrow"},
                 "out": {"type": "string"}, "allow_loss": {"type": "boolean", "default": False},
                 "rebase_time": {"type": "boolean", "default": False}, "input_format": OPEN["format"], "chip": OPEN["chip"], "stream": OPEN["stream"],
                 "geometry": OPEN["geometry"]}, ["path", "format"]),
    "represent": ("Build a representation",
                  "Event count, time surface or voxel grid of the whole recording, or of windows when params.window_us is given; "
                  "geometry comes from the file. Saved as .npy.",
                  {"path": PATH, "kind": {"enum": sorted(agent.KINDS), "default": "voxel"}, "params": {"type": "object"},
                   "out": {"type": "string"}, "max_windows": {"type": "integer", "minimum": 1, "default": agent.MAX_WINDOWS}, **OPEN},
                  ["path"]),
    "capture": ("Capture from a live backend",
                "Records seconds of events from replay:<EVT 2.1 RAW>, camera:N, genx320:<dev> or synthetic:, with the session ledger.",
                {"backend": {"type": "string"}, "seconds": {"type": "number", "exclusiveMinimum": 0, "default": 10},
                 "out": {"type": "string"}}, ["backend"]),
    "replay": ("Replay a recording through the live session",
               "Paces an EVT 2.1 RAW file through the camera session; reports sensor time against wall time.",
               {"path": PATH, "speed": {"type": "number", "exclusiveMinimum": 0, "default": 1.0},
                "seconds": {"type": "number", "exclusiveMinimum": 0}}, ["path"]),
    "diagnose": ("Diagnose a recording",
                 "What is wrong with a file and the recovery the SDK applied; for archives, what each recovery mode keeps.",
                 {"path": PATH, **OPEN}, ["path"]),
    "ledger": ("Loss ledger of a recording", "The full persisted loss ledger after a complete read.", {"path": PATH, **OPEN}, ["path"]),
    "compare": ("Group recordings by acquisition",
                "Which files hold the same events (relative time, x, y, p in order), whatever their format.",
                {"paths": {"type": "array", "items": {"type": "string"}, "minItems": 2}}, ["paths"]),
}


def tool_list():
    """Each agent tool with its title, description, input schema and output schema."""
    out = []
    for name, (title, description, props, required) in TOOLS.items():
        outputs = dict(agent.RECEIPT_SCHEMA)
        outputs["properties"] = dict(outputs["properties"], outputs={"type": "object", "required": agent.OUTPUTS[name]})
        out.append({"name": name, "title": title, "description": description,
                    "inputSchema": {"type": "object", "properties": props, "required": required, "additionalProperties": False},
                    "outputSchema": outputs})
    return out


def call(name, arguments):
    """Run tool ``name``; bad or missing arguments return a ``bad_argument`` receipt."""
    if name not in TOOLS:
        raise KeyError(name)
    props, required = TOOLS[name][2], TOOLS[name][3]
    unknown = sorted(set(arguments) - set(props))
    missing = sorted(set(required) - set(arguments))
    if unknown or missing:
        ctx = agent._Ctx(name)
        ctx.inputs = arguments
        error = agent.AgentError("bad_argument", f"{name}: " + "; ".join(
            ([f"unknown argument(s) {', '.join(unknown)}"] if unknown else []) + ([f"missing {', '.join(missing)}"] if missing else [])),
            f"arguments: {', '.join(props)}")
        return ctx.receipt(time.perf_counter(), error)
    return agent.TOOL_FUNCTIONS[name](**arguments).receipt


def result(receipt):
    """Wrap a receipt as an MCP tool result, with ``isError`` set when its status is error."""
    return {"content": [{"type": "text", "text": json.dumps(receipt)}], "structuredContent": receipt, "isError": receipt["status"] == "error"}


def handle(message):
    """Answer one JSON-RPC 2.0 message; returns ``None`` for a notification."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or "method" not in message:
        return {"jsonrpc": "2.0", "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": -32600, "message": "not a JSON-RPC 2.0 request"}}
    method, params, mid = message["method"], message.get("params") or {}, message.get("id")
    if "id" not in message:
        return None
    try:
        if method == "initialize":
            asked = params.get("protocolVersion")
            body = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "event_vision_sdk", "title": "event_vision_sdk event-camera SDK", "version": agent._ue.__version__},
                    "instructions": f"Every tool returns a receipt (schema event_vision_sdk.receipt v{agent.VERSION}): inputs, inferred parameters with their source and candidates, "
                                    "outputs, the loss ledger, timings and an explain sentence. Start with inspect or open_plan."}
        elif method == "ping":
            body = {}
        elif method == "tools/list":
            body = {"tools": tool_list()}
        elif method == "tools/call":
            name, arguments = params.get("name"), params.get("arguments") or {}
            if name not in TOOLS:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name!r}"}}
            body = result(call(name, arguments))
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method {method!r} not found"}}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": body}


def serve(stdin=None, stdout=None):
    """Serve MCP as JSON lines on stdin and stdout."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as e:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {e}"}}
        else:
            reply = handle(message) if not isinstance(message, list) else {
                "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batches are not supported"}}
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main(argv=None):
    """The ``event-vision-sdk-mcp`` command; files go to ``--workdir``."""
    p = argparse.ArgumentParser(prog="event-vision-sdk-mcp", description="MCP server (stdio) for the event_vision_sdk agent tools")
    p.add_argument("--workdir", default=os.environ.get("EVENT_VISION_SDK_AGENT_WORKDIR") or os.path.join(os.getcwd(), "event_vision_sdk_out"))
    a = p.parse_args(argv)
    os.makedirs(a.workdir, exist_ok=True)
    os.environ["EVENT_VISION_SDK_AGENT_WORKDIR"] = os.path.abspath(a.workdir)
    os.environ["EVENT_VISION_SDK_AGENT_SAVE"] = "1"
    serve()


if __name__ == "__main__":
    main()
