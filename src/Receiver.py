"""
Receives the fire-detection results sent by the ESP32 over UDP, shows them live
and logs them to results_log.csv.

    python receiver.py
"""
import socket, json, csv, time

PORT = 5001
BAR = 30

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))
sock.settimeout(1.0)          # lets Ctrl+C work on Windows
print(f"Listening on UDP port {PORT} ... (Ctrl+C to stop)")

with open("results_log.csv", "a", newline="") as f:
    log = csv.writer(f)
    if f.tell() == 0:
        log.writerow(["pc_time", "esp_ms", "prob", "fire", "alarm", "rms", "infer_ms"])
    try:
        while True:
            try:
                data, addr = sock.recvfrom(512)
            except socket.timeout:
                continue
            try:
                d = json.loads(data)
            except ValueError:
                continue
            p = d["p"]
            bar = "#" * int(max(0.0, min(1.0, p)) * BAR)
            tag = "  <<< FIRE ALARM" if d["alarm"] else ("  fire?" if d["fire"] else "")
            print(f"p={p:5.2f} |{bar:<{BAR}}| rms={d['rms']:.3f} infer={d['ms']}ms{tag}")
            log.writerow([time.strftime("%H:%M:%S"), d["t"], p, d["fire"], d["alarm"], d["rms"], d["ms"]])
            f.flush()
    except KeyboardInterrupt:
        print("\nStopped.")