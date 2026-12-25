"""Who else is using this Mac? Prints the GPU time and CPU of other processes over a second.
`quiet.py wait 60` returns once both are low (exit 0), or after 60 s (exit 1)."""

import re
import subprocess
import sys
import time
from collections import Counter


SCREEN = [0.0]


def gpu() -> Counter:
    text, used = subprocess.check_output(["ioreg", "-r", "-l", "-w0", "-c", "IOAccelerator"], text=True), Counter()
    for block in text.split("AGXDeviceUserClient")[1:]:
        if who := re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', block):
            used[who[1] + " " + who[2]] += sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', block)))
    return used


def look() -> tuple[float, float, list]:
    a, t = gpu(), time.time()
    time.sleep(1)
    b, t = gpu(), time.time() - t
    top = sorted(((v - a[k]) / 1e7 / t, k) for k, v in b.items())[::-1]
    cpu = [float(x) for x in subprocess.check_output(["ps", "-Ao", "pcpu="], text=True).split()]
    screen = sum(p for p, k in top if k.endswith("WindowServer"))  # cannot be waited out: someone is using the Mac
    SCREEN[0] = screen
    return sum(p for p, _ in top) - screen, sum(cpu), [f"{k} {p:.0f}%" for p, k in top[:3] if p > 1]


if __name__ == "__main__":
    until = time.time() + (float(sys.argv[2]) if len(sys.argv) > 2 else 0)
    while True:
        g, c, who = look()
        calm = "screen" not in sys.argv or g + SCREEN[0] < 40
        if (ok := calm and g < 25 and c < 250) or time.time() > until:
            print(f"{time.strftime('%T')} others: GPU {g:.0f}% without the screen,  CPU {c:.0f}% of 1000  {who}", flush=True)
        if ok:
            sys.exit(0)
        if time.time() > until:
            sys.exit(1)
        time.sleep(3)
