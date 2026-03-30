"""
examples/measure_latency.py

Измеряет реальную задержку между двумя узлами в Yggdrasil.
Помогает выбрать правильный H для DiLoCo.

Режимы:
  1. ping-pong: RTT туда-обратно
  2. throughput: скорость передачи данных разного размера
  3. recommend: рекомендует H на основе измерений

Запуск:
    # Машина A (сервер):
    python examples/measure_latency.py server

    # Машина B (клиент):
    python examples/measure_latency.py client 200:cafe::1

    # Только локальный тест (localhost):
    python examples/measure_latency.py local
"""

import asyncio
import sys, os, time, struct, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grove_p2p.transport.yggdrasil import (
    YggdrasilServer, connect_to_coordinator,
    _send_message, _recv_message, PeerConnection
)

PORT = 29995

# Размеры payload для throughput теста (байты)
PAYLOAD_SIZES = [
    1 * 1024,        #   1 KB
    10 * 1024,       #  10 KB
    100 * 1024,      # 100 KB
    1 * 1024 * 1024, #   1 MB
    5 * 1024 * 1024, #   5 MB
]

PING_COUNT = 50


# ─── Server ──────────────────────────────────────────────────────────────────

async def run_server(host="::"):
    print(f"🌲 Latency server запущен на порту {PORT}")
    print(f"   Жди подключения клиента...\n")

    done = asyncio.Event()

    async def handle(conn: PeerConnection):
        print(f"Клиент подключился: {conn.peer_addr}")

        # Отвечаем на ping-pong
        while True:
            msg = await conn.recv()
            if msg is None:
                break

            if msg["type"] == "ping":
                await conn.send({"type": "pong", "seq": msg["seq"], "data": msg.get("data", b"")})

            elif msg["type"] == "throughput":
                # Просто эхо
                await conn.send({"type": "throughput_ack", "size": msg["size"]})

            elif msg["type"] == "done":
                print("Клиент завершил измерения.")
                done.set()
                break

    server = YggdrasilServer(port=PORT, on_connect=handle, host=host)
    ygg_addr = await server.start()

    print(f"Yggdrasil адрес этой машины: {ygg_addr}")
    print(f"На клиенте запусти:")
    print(f"  python examples/measure_latency.py client {ygg_addr}\n")

    await done.wait()
    await asyncio.sleep(0.5)
    await server.stop()
    print("Сервер остановлен.")


# ─── Client ───────────────────────────────────────────────────────────────────

async def run_client(server_addr: str):
    print(f"🌲 Latency client → {server_addr}:{PORT}\n")

    conn = await connect_to_coordinator(server_addr, PORT, my_rank=1, timeout=15)
    print(f"✅ Подключились!\n")

    # ── 1. Ping-pong RTT ──────────────────────────────────────────────────────
    print(f"{'─'*50}")
    print(f"Тест 1: Ping-pong RTT ({PING_COUNT} измерений)")
    print(f"{'─'*50}")

    rtts = []
    for i in range(PING_COUNT):
        t0 = time.perf_counter()
        await conn.send({"type": "ping", "seq": i, "data": b""})
        resp = await asyncio.wait_for(conn.recv_filtered("pong"), timeout=10)
        rtt = (time.perf_counter() - t0) * 1000
        rtts.append(rtt)
        await asyncio.sleep(0.02)

    rtts = np.array(rtts)
    print(f"  Avg RTT:    {rtts.mean():.2f} мс")
    print(f"  Median RTT: {np.median(rtts):.2f} мс")
    print(f"  P95 RTT:    {np.percentile(rtts, 95):.2f} мс")
    print(f"  Min/Max:    {rtts.min():.2f} / {rtts.max():.2f} мс")

    # ── 2. Throughput ─────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Тест 2: Throughput (upload speed)")
    print(f"{'─'*50}")
    print(f"  {'Размер':>10}  {'Время':>10}  {'Скорость':>12}")
    print(f"  {'-'*36}")

    throughput_results = []
    for size in PAYLOAD_SIZES:
        data = bytes(size)  # нули, быстро генерируются
        times = []

        for _ in range(3):  # 3 прогона, берём среднее
            t0 = time.perf_counter()
            await conn.send({"type": "throughput", "size": size, "data": data})
            await asyncio.wait_for(conn.recv_filtered("throughput_ack"), timeout=30)
            times.append(time.perf_counter() - t0)

        avg_time = np.mean(times)
        speed_mbps = (size / avg_time) / (1024 * 1024)
        throughput_results.append((size, avg_time, speed_mbps))

        size_str = f"{size/1024:.0f} KB" if size < 1024*1024 else f"{size/1024/1024:.0f} MB"
        print(f"  {size_str:>10}  {avg_time*1000:>8.1f}мс  {speed_mbps:>10.2f} MB/s")

    # ── 3. Рекомендации ───────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Рекомендации для DiLoCo")
    print(f"{'─'*50}")

    avg_rtt_ms = np.median(rtts)
    # Находим throughput для ~100KB (типичный размер градиентов небольшой модели)
    _, time_100k, speed = throughput_results[2]  # 100 KB

    print(f"\n  Медианный RTT: {avg_rtt_ms:.1f} мс")
    print(f"  Скорость (100KB): {speed:.1f} MB/s")

    # Рекомендации по H
    print(f"\n  Рекомендуемые параметры DiLoCo:")
    if avg_rtt_ms < 10:
        h_rec = 50
        algo = "DiLoCo или DeMo"
        note = "Отличное соединение! Можно синхронизироваться часто."
    elif avg_rtt_ms < 50:
        h_rec = 100
        algo = "DiLoCo"
        note = "Хорошее соединение. DiLoCo с небольшим H."
    elif avg_rtt_ms < 150:
        h_rec = 300
        algo = "DiLoCo + quantize=True"
        note = "Умеренная задержка. Увеличь H, включи квантизацию."
    elif avg_rtt_ms < 500:
        h_rec = 1000
        algo = "DiLoCo + quantize=True ИЛИ SparseLoCo"
        note = "Высокая задержка (I2P?). Редкие синхронизации."
    else:
        h_rec = 2000
        algo = "SparseLoCo"
        note = "Очень высокая задержка. SparseLoCo с топ-1%."

    print(f"  ┌────────────────────────────────────────────┐")
    print(f"  │  Алгоритм: {algo:<33}│")
    print(f"  │  H = {h_rec:<39}│")
    print(f"  │  {note:<44}│")
    print(f"  └────────────────────────────────────────────┘")

    # Оценка накладных расходов
    sync_time_est = time_100k * 1000  # ms
    inner_step_time = 5  # ms (примерно для небольшой модели)
    overhead_pct = sync_time_est / (h_rec * inner_step_time) * 100

    print(f"\n  Оценка overhead: ~{overhead_pct:.1f}% времени уходит на синхронизацию")
    if overhead_pct < 5:
        print(f"  ✅ Отличная эффективность")
    elif overhead_pct < 20:
        print(f"  ✅ Приемлемая эффективность")
    else:
        print(f"  ⚠️  Высокий overhead — увеличь H или используй SparseLoCo")

    await conn.send({"type": "done"})
    conn.close()

    print(f"\n{'='*50}")
    print(f"✅ Измерения завершены")
    print(f"{'='*50}")


# ─── Local test ───────────────────────────────────────────────────────────────

async def run_local():
    """Тест на localhost — для проверки без Yggdrasil."""
    print("🌲 Local latency test (localhost)\n")

    server_ready = asyncio.Event()
    server_done = asyncio.Event()

    async def server_task():
        async def handle(conn):
            while True:
                msg = await conn.recv()
                if msg is None: break
                if msg["type"] == "ping":
                    await conn.send({"type": "pong", "seq": msg["seq"], "data": msg.get("data", b"")})
                elif msg["type"] == "throughput":
                    await conn.send({"type": "throughput_ack", "size": msg["size"]})
                elif msg["type"] == "done":
                    server_done.set()
                    break

        s = YggdrasilServer(port=PORT, on_connect=handle, host="::1")
        await s.start()
        server_ready.set()
        await server_done.wait()
        await asyncio.sleep(0.3)
        await s.stop()

    st = asyncio.create_task(server_task())
    await server_ready.wait()
    await asyncio.sleep(0.1)
    await run_client("::1")
    await st


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Измерение задержки Yggdrasil для grove-p2p"
    )
    parser.add_argument("mode", choices=["server", "client", "local"],
                        help="server | client <addr> | local")
    parser.add_argument("addr", nargs="?", default=None,
                        help="Yggdrasil адрес сервера (для режима client)")
    args = parser.parse_args()

    if args.mode == "server":
        asyncio.run(run_server())
    elif args.mode == "client":
        if not args.addr:
            print("❌ Укажи адрес сервера: python measure_latency.py client <addr>")
            sys.exit(1)
        asyncio.run(run_client(args.addr))
    elif args.mode == "local":
        asyncio.run(run_local())


if __name__ == "__main__":
    main()
