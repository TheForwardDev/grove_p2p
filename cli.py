"""
cli.py

CLI интерфейс для grove-p2p.

Использование:
    grove-p2p start train.py -n 2         # координатор, ждёт 2 воркера
    grove-p2p start train.py -n 2 --i2p   # с I2P discovery
    grove-p2p join 200:cafe::1 9999       # воркер (Yggdrasil адрес)
    grove-p2p join --i2p <i2p_dest>       # воркер через I2P
    grove-p2p run train.py                # одно устройство
    grove-p2p status                      # инфо о сети
"""

import asyncio
import sys
import subprocess
import socket
import logging
import argparse
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)


def get_ygg_addresses() -> list:
    """Найти все Yggdrasil адреса на этой машине (200::/7)."""
    import ipaddress
    addrs = []
    try:
        result = subprocess.run(
            ["ip", "-6", "addr", "show"],
            capture_output=True, text=True
        )
        for line in result.stdout.split("\n"):
            line = line.strip()
            if "inet6" in line:
                addr = line.split()[1].split("/")[0]
                try:
                    ip = ipaddress.ip_address(addr)
                    # Yggdrasil: 200::/7 — первый байт 0x02 или 0x03
                    if ip.packed[0] in (0x02, 0x03):
                        addrs.append(addr)
                except ValueError:
                    continue
    except Exception as e:
        addrs = ["(не удалось определить)"]
    return addrs


def cmd_status(args):
    """Показать информацию о сети."""
    print("\n🌲 grove-p2p status\n")

    ygg_addrs = get_ygg_addresses()
    print("Yggdrasil адреса этой машины:")
    if ygg_addrs:
        for addr in ygg_addrs:
            print(f"  {addr}")
    else:
        print("  (Yggdrasil не запущен или адреса не найдены)")
        print("  Установи Yggdrasil: https://yggdrasil-network.github.io/")

    # Проверяем I2P
    print("\nI2P (i2pd):")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        result = s.connect_ex(("127.0.0.1", 7656))  # SAM port
        s.close()
        if result == 0:
            print("  ✅ SAM bridge доступен (127.0.0.1:7656)")
        else:
            print("  ❌ SAM bridge недоступен")
            print("     Включи в /etc/i2pd/i2pd.conf:")
            print("     [sam]")
            print("     enabled = true")
    except Exception:
        print("  ❌ i2pd не найден")

    print()


def cmd_run(args):
    """Запустить скрипт на одном устройстве."""
    script = Path(args.script)
    if not script.exists():
        print(f"❌ Файл не найден: {script}")
        sys.exit(1)

    print(f"🌲 grove-p2p run {script} (single device)")

    env = {"GROVE_ROLE": "local", "GROVE_RANK": "0", "GROVE_WORLD_SIZE": "1"}
    import os
    env.update(os.environ)

    subprocess.run([sys.executable, str(script)], env=env)


def cmd_start(args):
    """Запустить как координатор."""
    script = Path(args.script)
    if not script.exists():
        print(f"❌ Файл не найден: {script}")
        sys.exit(1)

    n = args.n
    port = args.port
    use_i2p = args.i2p

    async def _run():
        from grove_p2p.world import init_coordinator
        world = await init_coordinator(
            n_workers=n,
            port=port,
            use_i2p=use_i2p,
            cluster_token=args.token,
        )

        # Запускаем скрипт с world в контексте
        import importlib.util, os

        env = {
            "GROVE_ROLE": "coordinator",
            "GROVE_RANK": "0",
            "GROVE_WORLD_SIZE": str(n + 1),
            "GROVE_PORT": str(port),
        }
        os.environ.update(env)

        spec = importlib.util.spec_from_file_location("train_script", str(script))
        module = importlib.util.module_from_spec(spec)

        # Инжектируем world в глобальный контекст скрипта
        module.__dict__["_grove_world"] = world

        try:
            spec.loader.exec_module(module)
            if hasattr(module, "main"):
                if asyncio.iscoroutinefunction(module.main):
                    await module.main(world)
                else:
                    module.main(world)
        except KeyboardInterrupt:
            print("\n🛑 Остановлено пользователем")

    asyncio.run(_run())


def cmd_join(args):
    """Подключиться как воркер."""
    use_i2p = args.i2p

    async def _run():
        from grove_p2p.world import init_worker

        if use_i2p:
            if not args.i2p_dest:
                print("❌ Укажи I2P destination координатора: --i2p-dest <dest>")
                sys.exit(1)
            world = await init_worker(
                coordinator_addr="",
                use_i2p=True,
                coordinator_i2p_dest=args.i2p_dest,
                cluster_name=args.cluster,
            )
        else:
            if not args.addr:
                print("❌ Укажи Yggdrasil адрес координатора")
                sys.exit(1)
            world = await init_worker(
                coordinator_addr=args.addr,
                coordinator_port=args.port,
                cluster_token=args.token,
            )

        if args.script:
            script = Path(args.script)
            import importlib.util
            spec = importlib.util.spec_from_file_location("train_script", str(script))
            module = importlib.util.module_from_spec(spec)
            module.__dict__["_grove_world"] = world
            spec.loader.exec_module(module)
            if hasattr(module, "main"):
                if asyncio.iscoroutinefunction(module.main):
                    await module.main(world)
                else:
                    module.main(world)
        else:
            # Просто держим соединение
            print("Воркер готов. Ctrl+C для выхода.")
            try:
                await asyncio.sleep(float("inf"))
            except KeyboardInterrupt:
                print("\n🛑 Воркер остановлен")

    asyncio.run(_run())


def main():
    parser = argparse.ArgumentParser(
        prog="grove-p2p",
        description="Распределённое ML обучение через Yggdrasil + I2P",
    )
    subparsers = parser.add_subparsers(dest="command")

    # status
    subparsers.add_parser("status", help="Показать состояние сети")

    # run
    p_run = subparsers.add_parser("run", help="Запустить на одном устройстве")
    p_run.add_argument("script", help="Путь к training script")

    # start (coordinator)
    p_start = subparsers.add_parser("start", help="Запустить как координатор")
    p_start.add_argument("script", help="Путь к training script")
    p_start.add_argument("-n", type=int, required=True, help="Число воркеров")
    p_start.add_argument("--port", type=int, default=9999, help="TCP порт (default: 9999)")
    p_start.add_argument("--i2p", action="store_true", help="Включить I2P discovery")
    p_start.add_argument("--name", default=None, help="Имя кластера (для I2P)")
    p_start.add_argument("--token", default=None, help="Токен кластера (генерируется автоматически если не задан)")

    # join (worker)
    p_join = subparsers.add_parser("join", help="Подключиться как воркер")
    p_join.add_argument("addr", nargs="?", default=None, help="Yggdrasil адрес координатора")
    p_join.add_argument("port", nargs="?", type=int, default=9999, help="Порт")
    p_join.add_argument("--script", default=None, help="Training script (опционально)")
    p_join.add_argument("--i2p", action="store_true", help="Использовать I2P discovery")
    p_join.add_argument("--i2p-dest", default=None, help="I2P destination координатора")
    p_join.add_argument("--cluster", default="grove", help="Имя кластера")
    p_join.add_argument("--token", default=None, help="Токен кластера (от координатора)")

    args = parser.parse_args()

    if args.command == "status":
        cmd_status(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "start":
        cmd_start(args)
    elif args.command == "join":
        cmd_join(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
