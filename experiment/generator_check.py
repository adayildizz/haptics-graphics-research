"""Rig check: can this PC reach the EA signal generator, and does it take commands?

    python -m experiment.generator_check            # reach it, open it as a session does, read its errors
    python -m experiment.generator_check --feel 20  # and switch the 125 Hz signal on/off every second for 20 s
    python -m experiment.generator_check --address 169.254.x.y  # try another address

1. This PC's own addresses on the generator's link-local network (169.254.x.x, the Ethernet cable).
2. TCP to the generator's VXI-11 port mapper (port 111) at the host in config.VISA_ADDRESS.
3. If nothing answers there: a VXI-11 broadcast on every 169.254 interface, listing each instrument that answers.
4. If it answers: open it exactly as a session does (stimulus.connect_hardware), read *IDN? and its error queue.
   With --feel, switch the signal as a bar crossing does, so a finger sliding on the screen feels it come and go.
The output is always left off at the end.
"""

from __future__ import annotations

import argparse
import os
import random
import socket
import struct
import subprocess
import time
from pathlib import Path

from . import stimulus
from .config import VISA_ADDRESS, load_experiment_config

SESSION_CONFIG = Path(__file__).resolve().parent / "configs" / "session.yaml"
PORTMAPPER_PORT = 111
VXI11_CORE_PROGRAM = 0x0607AF  # DEVICE_CORE, version 1, over TCP


def host_of(visa_address: str) -> str:
    """'TCPIP0::169.254.2.20::inst0::INSTR' -> '169.254.2.20'."""
    return visa_address.split("::")[1]


def _powershell(command: str) -> str:
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=20
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def local_link_local_addresses() -> dict[str, str]:
    """This PC's IPv4 addresses in 169.254.0.0/16, with the adapter each is on: {ip: adapter description}."""
    out = _powershell(
        "Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -like '169.254.*' | ForEach-Object { "
        "$a = Get-NetAdapter -InterfaceIndex $_.InterfaceIndex -ErrorAction SilentlyContinue; "
        "$_.IPAddress + '|' + $(if ($a) { $a.InterfaceDescription } else { $_.InterfaceAlias }) + "
        "' (' + $_.AddressState + ')' }"
    )
    found = dict(line.strip().split("|", 1) for line in out.splitlines() if "|" in line)
    if not found:  # no PowerShell answer: at least the addresses
        try:
            found = {a: "?" for a in socket.gethostbyname_ex(socket.gethostname())[2] if a.startswith("169.254.")}
        except OSError:
            pass
    return found


def usb_adapter_problem() -> str | None:
    """Why the generator's USB Ethernet adapter (Realtek RTL8152) is not a working network card, or None if it is.

    21 Dec 2026: Windows' network troubleshooter ("Reset the Ethernet 2 adapter") left it disabled. A disabled
    RTL8152 waits ~8 s for its driver, then turns into a virtual CD drive offering the driver ("install RTL...").
    """
    out = _powershell(
        "Get-PnpDevice | Where-Object InstanceId -match 'VID_0BDA&PID_815[12]' | ForEach-Object { "
        "$_.InstanceId + '|' + $_.Present + '|' + "
        "(Get-ItemProperty ('HKLM:\\SYSTEM\\CurrentControlSet\\Enum\\' + $_.InstanceId)).ConfigFlags }"
    )
    rows = [line.strip().split("|") for line in out.splitlines() if line.count("|") == 2]
    if not rows:
        return None  # not this rig's adapter, or no answer: nothing to say
    nic = [r for r in rows if "PID_8152" in r[0]]
    if any((int(flags or 0) & 1) for _id, _present, flags in nic):
        return (
            "it is DISABLED in Windows. Device Manager > View > Show hidden devices > Network adapters > "
            "Realtek USB FE Family Controller > Enable device (or run enable_generator_adapter.ps1 as administrator), "
            "then unplug and replug the adapter."
        )
    if not any(present == "True" for _id, present, _flags in nic):
        if any(present == "True" for i, present, _flags in rows if "PID_8151" in i):
            return "it is in its virtual CD-drive mode (its driver did not start). Unplug it, wait 5 s, plug it back in."
        return "it is not plugged in (or its USB port gives it no power)."
    return None


def tcp_open(host: str, port: int, timeout_s: float = 2.0) -> str:
    """'open', 'refused' or the reason nothing answered."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return "open"
    except ConnectionRefusedError:
        return "refused"
    except socket.timeout:
        return "no answer"
    except OSError as exc:
        return f"error ({exc})"


def _getport_call(xid: int) -> bytes:
    """An RPC call to the port mapper: which TCP port does the VXI-11 core program listen on?"""
    header = struct.pack(">6I", xid, 0, 2, 100000, 2, 3)  # call, RPC v2, portmapper v2, GETPORT
    auth = struct.pack(">4I", 0, 0, 0, 0)  # AUTH_NULL credentials and verifier
    args = struct.pack(">4I", VXI11_CORE_PROGRAM, 1, 6, 0)
    return header + auth + args


def broadcast_vxi11(local_ips: list[str], wait_s: float = 2.0) -> dict[str, int]:
    """Every instrument on these interfaces that answers a VXI-11 broadcast: {ip: its core port}."""
    found: dict[str, int] = {}
    for local_ip in local_ips:
        xid = random.getrandbits(32)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            try:
                sock.bind((local_ip, 0))
            except OSError as exc:  # an address still being assigned (tentative) cannot be bound yet
                print(f"   {local_ip}: skipped ({exc.strerror or exc})")
                continue
            for target in ("169.254.255.255", "255.255.255.255"):
                try:
                    sock.sendto(_getport_call(xid), (target, PORTMAPPER_PORT))
                except OSError as exc:
                    print(f"   broadcast to {target} from {local_ip} failed: {exc}")
            end = time.monotonic() + wait_s
            while (left := end - time.monotonic()) > 0:
                sock.settimeout(left)
                try:
                    data, (ip, _port) = sock.recvfrom(1024)
                except (socket.timeout, OSError):
                    break
                if len(data) >= 28 and struct.unpack(">I", data[:4])[0] == xid:
                    msg_type, reply_stat, _vf, _vl, accept_stat, port = struct.unpack(">6I", data[4:28])
                    if msg_type == 1 and reply_stat == 0 and accept_stat == 0 and ip != local_ip:
                        found[ip] = port
        finally:
            sock.close()
    return found


def neighbours(prefix: str = "169.254.") -> list[str]:
    """Lines of the ARP table for this prefix: hosts this PC has heard from lately."""
    try:
        out = os.popen("arp -a").read()
    except OSError:
        return []
    return [line.strip() for line in out.splitlines() if line.strip().startswith(prefix) and "ff-ff-ff" not in line]


def query(instrument, command: str) -> str:
    try:
        return str(instrument.query(command)).strip()
    except Exception as exc:  # noqa: BLE001 -- a rig check reports, it does not stop
        return f"(no answer: {exc})"


def read_errors(instrument, limit: int = 10) -> list[str]:
    errors = []
    for _ in range(limit):
        answer = query(instrument, "SYST:ERR?")
        errors.append(answer)
        if answer.startswith(("0", "+0")) or answer.startswith("(no answer"):
            break
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiment.generator_check", description=__doc__.split("\n")[0])
    parser.add_argument("--address", help=f"Generator IP to try (default: the one in config.py, {host_of(VISA_ADDRESS)}).")
    parser.add_argument(
        "--feel", type=float, default=0.0, metavar="SECONDS",
        help="After connecting, switch the signal on 1 s / off 1 s for this long (EA at the session's voltage).",
    )  # fmt: skip
    args = parser.parse_args(argv)

    host = args.address or host_of(VISA_ADDRESS)
    address = f"TCPIP0::{host}::inst0::INSTR"
    print(f"Signal generator expected at {host}  ({address})\n")

    addresses = local_link_local_addresses()
    local_ips = sorted(addresses)
    print("1. This PC on 169.254.x.x (the generator's network):")
    for ip, adapter in addresses.items():
        print(f"     {ip}  on  {adapter}")
    if not addresses:
        print("     NONE: no adapter has a 169.254 address.")
    problem = usb_adapter_problem()
    if problem:
        print(f"   -> The generator's USB Ethernet adapter (Realtek USB FE) does not work: {problem}")
    else:
        print("   The generator's USB Ethernet adapter (Realtek USB FE) is a working network card.")

    state = tcp_open(host, PORTMAPPER_PORT)
    print(f"2. {host} port {PORTMAPPER_PORT} (VXI-11): {state}")
    if state != "open":
        print("3. Looking for any VXI-11 instrument on the Ethernet (broadcast, 2 s) ...")
        found = broadcast_vxi11(local_ips) if local_ips else {}
        if found:
            for ip, port in found.items():
                print(f"   FOUND an instrument at {ip} (VXI-11 core port {port})")
            other = [ip for ip in found if ip != host]
            if other:
                print(
                    f"\n   -> The generator answers at {other[0]}, not at {host}. Its IP changed. Either set it back to "
                    f"{host} on its front panel (Utility / I/O / LAN), or try it here:\n"
                    f"      python -m experiment.generator_check --address {other[0]}"
                )
        else:
            print("   nothing answered.")
            seen = neighbours()
            if seen:
                print("   but the PC has heard from these on 169.254 lately (ARP):")
                for line in seen:
                    print(f"     {line}")
            print(
                "\n   -> No instrument on the Ethernet. Is the generator on and finished booting (~30 s)? Is the cable in "
                "the generator's LAN port and this PC's Ethernet port (link light on at both ends)? Is LAN / VXI-11 "
                "enabled in its I/O menu?"
            )
        print("\nRESULT: NOT CONNECTED - a session now would have no EA control (no bars to feel).")
        return 1

    print("3. Opening it as a session does (stimulus.connect_hardware) ...")
    cfg = load_experiment_config(SESSION_CONFIG)
    instrument = stimulus.connect_hardware(cfg, address)
    if instrument is None:
        print(
            "\nRESULT: NOT CONNECTED - port 111 answers but the VXI-11 link was refused every time. Something else may "
            "hold the generator (another program, or a link left open by a crash): power the generator off and on."
        )
        return 1
    try:
        instrument.timeout = 3000
        print(f"   *IDN?      {query(instrument, '*IDN?')}")
        print(f"   errors     {' | '.join(read_errors(instrument))}")
        print(f"   FUNC?      {query(instrument, 'FUNC?')}   FREQ? {query(instrument, 'FREQ?')}   VOLT? {query(instrument, 'VOLT?')}")
        print(f"   OUTP?      {query(instrument, 'OUTP?')}  (0 = off, as it should be between bars)")
        if args.feel > 0:
            print(
                f"\n4. Switching EA on/off every second for {args.feel:g} s ({cfg.carrier_freq_hz:g} Hz, "
                f"{cfg.voltage_peak:g} Vpp before the amplifier). Slide a finger on the screen: rougher when ON."
            )
            end = time.monotonic() + args.feel
            on = False
            while time.monotonic() < end:
                on = not on
                stimulus.signal_on(instrument) if on else stimulus.signal_off(instrument)
                print(f"   {'ON ' if on else 'off'}  OUTP? {query(instrument, 'OUTP?')}")
                time.sleep(1.0)
            stimulus.signal_off(instrument)
            print(f"   errors after switching: {' | '.join(read_errors(instrument))}")
    finally:
        stimulus.close_hardware(instrument)
        print("\nOutput switched off, connection closed.")
    print(
        "\nRESULT: CONNECTED - the PC controls the generator. If the bars still cannot be felt with --feel, the fault is "
        "after the generator: its output cable, the amplifier (power, gain, its own output), or the screen's wiring."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
