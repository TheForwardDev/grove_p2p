"""
examples/train_local_network.py

Обучение в локальной сети — без интернета, без Yggdrasil.
Устройства находят друг друга автоматически через mDNS.

Работает на:
  - Обычный WiFi (через роутер/AP)
  - Проводная сеть (ethernet свитч)
  - WiFi Direct (без роутера, два устройства напрямую)
  - Hotspot с телефона

Запуск:
    # Координатор (любая машина):
    grove-p2p start-local examples/train_local_network.py -n 2 --name my-cluster

    # Воркеры (другие машины в той же WiFi):
    grove-p2p join-local --name my-cluster

    # Прямой запуск для теста (всё на одной машине):
    python examples/train_local_network.py --sim 3
"""

import asyncio
import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from grove_p2p.transport.yggdrasil import YggdrasilServer, connect_to_coordinator
from grove_p2p.collective.ops import CollectiveOps
from grove_p2p.algorithms.diloco import DiLoCo, DiLoCoConfig
from grove_p2p.discovery.mdns import MDNSCoordinator, MDNSWorker, scan_local_clusters, get_local_ip

PORT = 9998


# ── Модель ────────────────────────────────────────────────────────────────────

class TinyModel:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 0.1, (32, 64)).astype(np.float32),
            "b1": np.zeros(64, dtype=np.float32),
            "W2": rng.normal(0, 0.1, (64, 10)).astype(np.float32),
            "b2": np.zeros(10, dtype=np.float32),
        }

    def loss_and_grad(self, x, y):
        batch = x.shape[0]
        h = np.maximum(0, x @ self.params["W1"] + self.params["b1"])
        logits = h @ self.params["W2"] + self.params["b2"]
        logits -= logits.max(1, keepdims=True)
        exp = np.exp(logits); probs = exp / exp.sum(1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y] + 1e-9).mean()
        dl = probs.copy(); dl[np.arange(batch), y] -= 1; dl /= batch
        dW2 = h.T @ dl; db2 = dl.sum(0)
        dh = (dl @ self.params["W2"].T) * (h > 0)
        dW1 = x.T @ dh; db1 = dh.sum(0)
        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def apply_grads(self, g, lr=0.01):
        for k in self.params: self.params[k] -= lr * g[k]

    def get_weights(self): return {k: v.copy() for k, v in self.params.items()}
    def set_weights(self, w): self.params = {k: v.copy() for k, v in w.items()}


# ── Обучение одного узла ─────────────────────────────────────────────────────

async def train_node(rank: int, world_size: int, collective: CollectiveOps,
                     steps=300, label=""):
    model = TinyModel(seed=42)
    cfg = DiLoCoConfig(H=30, outer_lr=0.7)
    diloco = DiLoCo(cfg, collective)
    diloco.init(model.get_weights())

    # Синхронизируем начальные веса
    if collective.is_available():
        synced = await collective.broadcast(model.get_weights(), src=0)
        model.set_weights(synced)

    rng = np.random.default_rng(rank * 7919)
    losses = []; sync_count = 0
    t0 = time.time()

    for step in range(1, steps + 1):
        x = rng.normal(0, 1, (32, 32)).astype(np.float32)
        y = rng.integers(0, 10, 32)
        loss, grads = model.loss_and_grad(x, y)
        model.apply_grads(grads)
        losses.append(float(loss))
        diloco.inner_step()

        if diloco.should_sync():
            sync_count += 1
            t_sync = time.time()
            new_w = await diloco.sync(model.get_weights())
            model.set_weights(new_w)
            dt = (time.time() - t_sync) * 1000

            if rank == 0:
                avg = np.mean(losses[-cfg.H:])
                net_info = f"LAN sync={dt:.0f}мс"
                print(f"  [{label}] Sync #{sync_count} | step={step} | "
                      f"loss={avg:.4f} | {net_info}")

        elif step % 50 == 0 and rank == 0:
            print(f"  [{label}] step={step}/{steps} | "
                  f"loss={np.mean(losses[-50:]):.4f}")

    elapsed = time.time() - t0
    print(f"  [{label}] rank={rank} done | "
          f"loss={np.mean(losses[-20:]):.4f} | "
          f"time={elapsed:.1f}s | syncs={sync_count}")
    return np.mean(losses[-20:])


# ── Режим 1: Координатор с mDNS ──────────────────────────────────────────────

async def run_as_coordinator(cluster_name: str, n_workers: int, steps: int):
    """
    Запустить как координатор.
    Автоматически объявляет себя через mDNS — воркеры найдут сами.
    """
    local_ip = get_local_ip()
    print(f"\n{'='*55}")
    print(f"🌲 grove-p2p LOCAL NETWORK coordinator")
    print(f"   Кластер:  '{cluster_name}'")
    print(f"   IP:       {local_ip}:{PORT}")
    print(f"   Воркеров: {n_workers}")
    print(f"{'='*55}")

    collective = CollectiveOps(rank=0, world_size=n_workers + 1)
    workers_ready = asyncio.Event()
    worker_count = [0]

    async def on_worker(conn):
        worker_count[0] += 1
        collective.add_connection(conn.peer_rank, conn)
        print(f"  ✅ Воркер rank={conn.peer_rank} подключился "
              f"({worker_count[0]}/{n_workers})")
        if worker_count[0] >= n_workers:
            workers_ready.set()

    # Поднимаем TCP сервер
    server = YggdrasilServer(port=PORT, on_connect=on_worker, host="0.0.0.0")
    await server.start()

    # Объявляем себя через mDNS
    async with MDNSCoordinator(cluster_name, tcp_port=PORT):
        print(f"\n  Ожидаем {n_workers} воркеров...")
        print(f"  На воркерах запусти:")
        print(f"  grove-p2p join-local --name {cluster_name}")
        print(f"  Или напрямую: grove-p2p join {local_ip} {PORT}\n")

        await asyncio.wait_for(workers_ready.wait(), timeout=120)
        print(f"\n  ✅ Все воркеры подключились!\n")

        await train_node(0, n_workers + 1, collective, steps, label="coord")

    await server.stop()


# ── Режим 2: Воркер с mDNS ────────────────────────────────────────────────────

async def run_as_worker(cluster_name: str, steps: int, rank: int = 1):
    """
    Запустить как воркер.
    Автоматически найдёт координатора через mDNS.
    """
    print(f"\n{'='*55}")
    print(f"🌲 grove-p2p LOCAL NETWORK worker")
    print(f"   Ищем кластер: '{cluster_name}'")
    print(f"{'='*55}\n")

    # Находим координатора через mDNS
    async with MDNSWorker() as worker:
        info = await worker.find_coordinator(cluster_name, timeout=60)

    # Подключаемся по TCP (обычный IPv4)
    conn = await connect_to_coordinator(
        info.host, info.port, my_rank=rank, timeout=15
    )
    print(f"  ✅ Подключились к координатору {info.host}:{info.port}\n")

    collective = CollectiveOps(rank=rank, world_size=2)
    collective.add_connection(0, conn)

    await train_node(rank, 2, collective, steps, label=f"worker-{rank}")


# ── Режим 3: WiFi Direct (без роутера) ───────────────────────────────────────

async def run_wifi_direct_coordinator(cluster_name: str, n_workers: int, steps: int):
    """
    Запустить координатора через WiFi Direct hotspot.
    Воркеры подключаются к нашей WiFi сети — роутер не нужен.
    """
    from grove_p2p.discovery.wifi_direct import (
        WifiDirectCoordinator, check_wifi_direct_support
    )

    support = check_wifi_direct_support()
    if not support["nmcli"]:
        print("❌ nmcli не найден: apt install network-manager")
        return

    print(f"\n🌲 grove-p2p WIFI DIRECT coordinator")

    coordinator = WifiDirectCoordinator(cluster_name, tcp_port=PORT)
    group = await coordinator.start()

    # Дальше как обычный координатор — поверх WiFi Direct работает обычный TCP
    collective = CollectiveOps(rank=0, world_size=n_workers + 1)
    workers_ready = asyncio.Event()
    wc = [0]

    async def on_worker(conn):
        wc[0] += 1
        collective.add_connection(conn.peer_rank, conn)
        if wc[0] >= n_workers: workers_ready.set()

    server = YggdrasilServer(port=PORT, on_connect=on_worker, host="0.0.0.0")
    await server.start()

    await asyncio.wait_for(workers_ready.wait(), timeout=120)
    print(f"\n✅ Все воркеры подключились!\n")

    await train_node(0, n_workers + 1, collective, steps, label="wifi-direct")

    await server.stop()
    await coordinator.stop()


# ── Режим 4: Локальная симуляция ─────────────────────────────────────────────

async def run_local_sim(n_nodes: int, steps: int):
    """
    Симулировать N узлов на одной машине.
    Использует mDNS на localhost для теста обнаружения.
    """
    print(f"\n{'='*55}")
    print(f"🌲 grove-p2p LOCAL SIM: {n_nodes} узлов")
    print(f"   mDNS discovery на localhost")
    print(f"{'='*55}\n")

    cluster_name = "test-local-sim"
    all_collectives = {r: CollectiveOps(rank=r, world_size=n_nodes)
                       for r in range(n_nodes)}

    worker_events = {r: asyncio.Event() for r in range(1, n_nodes)}
    server_ready = asyncio.Event()

    # ── Координатор ──
    async def coordinator():
        async def on_worker(conn):
            all_collectives[0].add_connection(conn.peer_rank, conn)
            worker_events[conn.peer_rank].set()

        server = YggdrasilServer(port=PORT, on_connect=on_worker, host="0.0.0.0")
        await server.start()

        # mDNS объявление
        mdns_coord = MDNSCoordinator(cluster_name, tcp_port=PORT)
        await mdns_coord.start()
        server_ready.set()

        # Ждём всех воркеров
        await asyncio.gather(*[e.wait() for e in worker_events.values()])
        await asyncio.sleep(0.2)
        print(f"  ✅ Все {n_nodes} узлов в сети\n")

        result = await train_node(0, n_nodes, all_collectives[0], steps, "coord")
        await mdns_coord.stop()
        await server.stop()
        return result

    # ── Воркеры ──
    async def worker(rank: int):
        await server_ready.wait()
        await asyncio.sleep(0.3 * rank)

        # Находим координатора через mDNS
        async with MDNSWorker() as w:
            info = await w.find_coordinator(cluster_name, timeout=15)

        conn = await connect_to_coordinator(
            info.host, info.port, my_rank=rank, timeout=10
        )
        all_collectives[rank].add_connection(0, conn)

        return await train_node(rank, n_nodes, all_collectives[rank], steps,
                                f"worker-{rank}")

    tasks = [asyncio.create_task(coordinator())]
    tasks += [asyncio.create_task(worker(r)) for r in range(1, n_nodes)]

    done, pending = await asyncio.wait(tasks, timeout=300)
    for t in pending:
        t.cancel()

    results = []
    for t in tasks:
        try:
            results.append(t.result())
        except Exception:
            results.append(None)

    results = [r for r in results if r is not None]
    print(f"\n{'='*55}")
    print(f"✅ Симуляция завершена!")
    print(f"   Loss по узлам: {[f'{l:.4f}' for l in results]}")
    print(f"{'='*55}\n")


# ── Сканирование сети ─────────────────────────────────────────────────────────

async def run_scan():
    """Найти все grove-p2p кластеры в локальной сети."""
    print(f"\n🌲 grove-p2p NETWORK SCAN\n")
    print(f"  Мой IP: {get_local_ip()}")

    clusters = await scan_local_clusters(timeout=6.0)

    if clusters:
        print(f"\n  Найдено {len(clusters)} кластеров:")
        for c in clusters:
            print(f"  • {c.cluster_name} @ {c.host}:{c.port}")
        print(f"\n  Подключиться:")
        for c in clusters:
            print(f"  grove-p2p join-local --name {c.cluster_name}")
    else:
        print(f"\n  Кластеров не найдено.")
        print(f"  Запусти координатора: grove-p2p start-local train.py -n 1 --name my-cluster")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="grove-p2p в локальной сети (mDNS/WiFi Direct)"
    )
    sub = parser.add_subparsers(dest="mode")

    p_coord = sub.add_parser("coord", help="Запустить как координатор (mDNS)")
    p_coord.add_argument("--name", default="grove", help="Имя кластера")
    p_coord.add_argument("-n", type=int, default=1, help="Число воркеров")
    p_coord.add_argument("--steps", type=int, default=300)

    p_worker = sub.add_parser("worker", help="Запустить как воркер (mDNS)")
    p_worker.add_argument("--name", default="grove", help="Имя кластера")
    p_worker.add_argument("--rank", type=int, default=1)
    p_worker.add_argument("--steps", type=int, default=300)

    p_wifi = sub.add_parser("wifi-direct", help="Координатор через WiFi Direct")
    p_wifi.add_argument("--name", default="grove")
    p_wifi.add_argument("-n", type=int, default=1)
    p_wifi.add_argument("--steps", type=int, default=300)

    p_sim = sub.add_parser("sim", help="Симуляция N узлов на одной машине")
    p_sim.add_argument("-n", "--nodes", type=int, default=3)
    p_sim.add_argument("--steps", type=int, default=150)

    sub.add_parser("scan", help="Найти кластеры в локальной сети")

    # Deprecated: --sim флаг (для обратной совместимости)
    parser.add_argument("--sim", type=int, default=0, metavar="N",
                        help="Симуляция N узлов (устарело, используй sim -n N)")

    args = parser.parse_args()

    if args.sim > 0 or args.mode == "sim":
        n = args.sim if args.sim > 0 else args.nodes
        asyncio.run(run_local_sim(n, getattr(args, "steps", 150)))
    elif args.mode == "coord":
        asyncio.run(run_as_coordinator(args.name, args.n, args.steps))
    elif args.mode == "worker":
        asyncio.run(run_as_worker(args.name, args.steps, args.rank))
    elif args.mode == "wifi-direct":
        asyncio.run(run_wifi_direct_coordinator(args.name, args.n, args.steps))
    elif args.mode == "scan":
        asyncio.run(run_scan())
    else:
        # Без аргументов — локальная симуляция
        print("Запускаем симуляцию 3 узлов (используй --help для других режимов)")
        asyncio.run(run_local_sim(3, 150))


if __name__ == "__main__":
    main()
