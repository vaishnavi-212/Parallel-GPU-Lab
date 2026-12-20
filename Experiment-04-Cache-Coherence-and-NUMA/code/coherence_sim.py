#!/usr/bin/env python3
"""Small two-core MSI/MESI/MOESI teaching simulator; not a hardware benchmark."""

import argparse


class CacheSimulator:
    def __init__(self, protocol):
        self.protocol = protocol
        self.states = [{}, {}]
        self.stats = {"BusRd": 0, "BusRdX": 0, "BusUpgr": 0,
                      "writebacks": 0, "cache_to_cache": 0,
                      "silent_E_to_M": 0, "invalidations": 0}

    def state(self, core, line):
        return self.states[core].get(line, "I")

    def read(self, core, line):
        current = self.state(core, line)
        if current != "I":
            return

        holders = [other for other in range(2)
                   if other != core and self.state(other, line) != "I"]
        self.stats["BusRd"] += 1
        new_state = "S"
        if not holders and self.protocol in ("MESI", "MOESI"):
            new_state = "E"

        for other in holders:
            other_state = self.state(other, line)
            if other_state == "M":
                self.stats["cache_to_cache"] += 1
                if self.protocol == "MOESI":
                    self.states[other][line] = "O"
                else:
                    self.stats["writebacks"] += 1
                    self.states[other][line] = "S"
            elif other_state == "O":
                self.stats["cache_to_cache"] += 1
            elif other_state == "E":
                self.stats["cache_to_cache"] += 1
                self.states[other][line] = "S"
        self.states[core][line] = new_state

    def write(self, core, line):
        current = self.state(core, line)
        if current == "M":
            return
        if current == "E":
            self.states[core][line] = "M"
            self.stats["silent_E_to_M"] += 1
            return

        holders = [other for other in range(2)
                   if other != core and self.state(other, line) != "I"]
        if current in ("S", "O"):
            self.stats["BusUpgr"] += 1
        else:
            self.stats["BusRdX"] += 1

        for other in holders:
            other_state = self.state(other, line)
            if other_state in ("M", "O"):
                if self.protocol == "MOESI":
                    self.stats["cache_to_cache"] += 1
                else:
                    self.stats["writebacks"] += 1
            self.states[other][line] = "I"
            self.stats["invalidations"] += 1
        self.states[core][line] = "M"

    def execute(self, core, line, operation):
        if operation == "R":
            self.read(core, line)
        else:
            self.write(core, line)


def run(protocol, layout, iterations, show_trace=False):
    simulator = CacheSimulator(protocol)
    x_line, y_line = ("A", "A") if layout == "adjacent" else ("A", "B")
    trace_count = 0
    for _ in range(iterations):
        for core, line, operation in ((0, x_line, "R"), (0, x_line, "W"),
                                      (1, y_line, "R"), (1, y_line, "W")):
            simulator.execute(core, line, operation)
            if show_trace and trace_count < 8:
                states = ", ".join(
                    f"{name}:C0={simulator.state(0, name)}/C1={simulator.state(1, name)}"
                    for name in ("A", "B"))
                print(f"  core{core} {operation} {line} -> {states}")
                trace_count += 1
    return simulator.stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iterations", nargs="?", type=int, default=1000)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")

    print("CACHE COHERENCE MODEL: MSI / MESI / MOESI")
    print("Two logical cores; this is a protocol simulation, not hardware timing.")
    print(f"Iterations per layout = {args.iterations}")
    for protocol in ("MSI", "MESI", "MOESI"):
        print(f"\n{protocol} adjacent layout trace (first two iterations):")
        run(protocol, "adjacent", min(args.iterations, 2), show_trace=True)

    print("\nProtocol and layout transaction counts")
    print("Layout   | Protocol | BusRd | BusRdX | BusUpgr | Writebacks | Cache-to-cache | Silent E->M")
    print("--------------------------------------------------------------------------------------------")
    for layout in ("adjacent", "padded"):
        for protocol in ("MSI", "MESI", "MOESI"):
            stats = run(protocol, layout, args.iterations)
            bus_total = stats["BusRd"] + stats["BusRdX"] + stats["BusUpgr"]
            print(f"{layout:<8} | {protocol:<8} | {stats['BusRd']:5d} | {stats['BusRdX']:6d} | "
                  f"{stats['BusUpgr']:7d} | {stats['writebacks']:10d} | "
                  f"{stats['cache_to_cache']:14d} | {stats['silent_E_to_M']:11d}  (bus total={bus_total})")


if __name__ == "__main__":
    main()
