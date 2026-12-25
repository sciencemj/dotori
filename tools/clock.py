"""How fast is the GPU clocked? Reads the time it spent in each speed step (IOReport, no root needed).
`clock.py <seconds>` prints it for the whole Mac."""

import ctypes as c
import re
import struct
import subprocess
import sys
import time

cf, io = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"), c.CDLL("/usr/lib/libIOReport.dylib")
P, U = c.c_void_p, c.c_uint64
for lib, name, out, args in (
    (cf, "CFStringCreateWithCString", P, [P, c.c_char_p, c.c_uint32]), (cf, "CFStringGetCString", c.c_bool, [P, c.c_char_p, c.c_long, c.c_uint32]),
    (cf, "CFDictionaryGetValue", P, [P, P]), (cf, "CFArrayGetCount", c.c_long, [P]), (cf, "CFArrayGetValueAtIndex", P, [P, c.c_long]), (cf, "CFRelease", None, [P]),
    (io, "IOReportCopyChannelsInGroup", P, [P, P, U, U, U]), (io, "IOReportCreateSubscription", P, [P, P, c.POINTER(P), U, P]),
    (io, "IOReportCreateSamples", P, [P, P, P]), (io, "IOReportCreateSamplesDelta", P, [P, P, P]), (io, "IOReportChannelGetChannelName", P, [P]),
    (io, "IOReportStateGetCount", c.c_int, [P]), (io, "IOReportStateGetNameForIndex", P, [P, c.c_int]), (io, "IOReportStateGetResidency", c.c_int64, [P, c.c_int]),
    (io, "IOReportSimpleGetIntegerValue", c.c_int64, [P, P]), (io, "IOReportChannelGetUnitLabel", P, [P]), (io, "IOReportMergeChannels", None, [P, P, P]),
):  # fmt: skip
    f = getattr(lib, name)
    f.restype, f.argtypes = out, args
text = lambda s: cf.CFStringCreateWithCString(None, s.encode(), 0x08000100)  # noqa: E731


def words(ref) -> str:
    buf = c.create_string_buffer(128)
    return buf.value.decode() if ref and cf.CFStringGetCString(ref, buf, 128, 0x08000100) else ""


CHANNELS, KEPT = io.IOReportCopyChannelsInGroup(text("GPU Stats"), text("GPU Performance States"), 0, 0, 0), P()
io.IOReportMergeChannels(CHANNELS, io.IOReportCopyChannelsInGroup(text("Energy Model"), None, 0, 0, 0), None)
SUB, KEY = io.IOReportCreateSubscription(None, CHANNELS, c.byref(KEPT), 0, None), text("IOReportChannels")


def sample():
    return io.IOReportCreateSamples(SUB, KEPT, None)


def steps(a, b) -> dict[str, float]:
    """Share of the time between two samples in each step; OFF is the GPU switched off."""
    delta, out = io.IOReportCreateSamplesDelta(a, b, None), {}
    rows = cf.CFDictionaryGetValue(delta, KEY)
    for i in range(cf.CFArrayGetCount(rows)):
        row = cf.CFArrayGetValueAtIndex(rows, i)
        if words(io.IOReportChannelGetChannelName(row)) == "GPUPH":
            out = {words(io.IOReportStateGetNameForIndex(row, j)): io.IOReportStateGetResidency(row, j) for j in range(io.IOReportStateGetCount(row))}
    cf.CFRelease(delta)
    return {k: v / (sum(out.values()) or 1) for k, v in out.items()}


def gpu_joules(a, b) -> float:
    delta, out = io.IOReportCreateSamplesDelta(a, b, None), 0.0
    rows = cf.CFDictionaryGetValue(delta, KEY)
    for i in range(cf.CFArrayGetCount(rows)):
        row = cf.CFArrayGetValueAtIndex(rows, i)
        if words(io.IOReportChannelGetChannelName(row)) == "GPU Energy":
            out = io.IOReportSimpleGetIntegerValue(row, None) / {"mJ": 1e3, "uJ": 1e6, "nJ": 1e9}[words(io.IOReportChannelGetUnitLabel(row)).strip()]
    cf.CFRelease(delta)
    return out


def cpu_joules(pid: int) -> float:
    """Energy one process has used on the processor cores so far (rusage_info_v6, ri_energy_nj)."""
    raw = (c.c_uint64 * 64)()
    return raw[2 + 40] / 1e9 if not c.CDLL(None).proc_pid_rusage(pid, 6, raw) else 0.0


def table() -> list[int]:
    """MHz of P1, P2, ... from the device tree."""
    tree = subprocess.check_output(["ioreg", "-p", "IODeviceTree", "-r", "-n", "pmgr", "-w0", "-l"], text=True)
    raw = bytes.fromhex(re.search(r'"voltage-states9" = <([0-9a-f]+)>', tree)[1])
    hz = [f for f, _ in struct.iter_unpack("<II", raw) if f]
    return [round(f / (1e6 if max(hz) > 1e8 else 1e3)) for f in hz]


MHZ = table()


def mhz(share: dict[str, float]) -> tuple[float, float]:
    """(average MHz while switched on, share of the time switched on)"""
    on = {int(k[1:]): v for k, v in share.items() if re.fullmatch(r"P\d+", k)}
    total = sum(on.values())
    return (sum(MHZ[min(k, len(MHZ)) - 1] * v for k, v in on.items()) / total if total else 0.0), total


if __name__ == "__main__":
    a = sample()
    time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 1)
    b = sample()
    s = steps(a, b)
    print(MHZ, {k: round(v, 3) for k, v in s.items() if v > 0.001}, "MHz %.0f, on %.2f" % mhz(s), "GPU %.2f J" % gpu_joules(a, b))
