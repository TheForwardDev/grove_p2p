"""
discovery/wifi_direct.py

WiFi Direct (P2P) — соединение без роутера, как AirDrop.
Два устройства создают прямую WiFi сеть между собой.

Принцип:
  1. Coordinator поднимает WiFi Direct группу (становится "GO" — Group Owner)
     Это аналог "точки доступа" — но не роутер, а peer
  2. Worker находит группу через WiFi scan и подключается
  3. После P2P соединения — обычный TCP поверх него

Требования на Linux:
  - wpa_supplicant с поддержкой P2P
  - nmcli (NetworkManager) — обычно уже есть
  - WiFi карта с поддержкой P2P (большинство современных)

Проверить поддержку:
  iw list | grep "P2P-GO\|P2P-client"

Дальность:
  ~50-100м (WiFi 2.4GHz), до 200м в прямой видимости

Скорость:
  ~50-200 Mbps (WiFi 5), идеально для синхронизации градиентов
"""

import asyncio
import subprocess
import logging
import re
import time
import os
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("grove_p2p.discovery.wifi_direct")


@dataclass
class WifiDirectGroup:
    """Информация о WiFi Direct группе."""
    interface: str   # p2p-wlan0-0 или похожее
    ip: str          # IP координатора в P2P сети (обычно 192.168.49.1)
    ssid: str        # DIRECT-xx-grove-cluster
    passphrase: str  # пароль для подключения
    go_ip: str = "192.168.49.1"  # стандартный IP Group Owner


# ── Проверка окружения ────────────────────────────────────────────────────────

def check_wifi_direct_support() -> dict:
    """
    Проверить что система поддерживает WiFi Direct.
    Возвращает dict с результатами проверок.
    """
    results = {
        "nmcli": False,
        "wpa_supplicant_p2p": False,
        "wifi_interface": None,
        "p2p_capable": False,
    }

    # Проверяем nmcli
    try:
        subprocess.run(["nmcli", "--version"], capture_output=True, check=True)
        results["nmcli"] = True
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    # Находим WiFi интерфейс
    try:
        r = subprocess.run(
            ["nmcli", "-t", "-f", "DEVICE,TYPE", "device"],
            capture_output=True, text=True
        )
        for line in r.stdout.split("\n"):
            if ":wifi" in line:
                results["wifi_interface"] = line.split(":")[0]
                break
    except Exception:
        pass

    # Проверяем P2P поддержку через iw
    if results["wifi_interface"]:
        try:
            r = subprocess.run(
                ["iw", "list"],
                capture_output=True, text=True
            )
            if "P2P-GO" in r.stdout or "P2P-client" in r.stdout:
                results["p2p_capable"] = True
                results["wpa_supplicant_p2p"] = True
        except FileNotFoundError:
            pass

    return results


# ── WiFi Direct Coordinator (Group Owner) ────────────────────────────────────

class WifiDirectCoordinator:
    """
    Поднять WiFi Direct группу и ждать подключения воркеров.

    Использует nmcli hotspot как упрощённую альтернативу WPA P2P —
    это более совместимо и не требует специальных драйверов.
    """

    def __init__(
        self,
        cluster_name: str,
        tcp_port: int = 9999,
        wifi_interface: str = "auto",
    ):
        self.cluster_name = cluster_name
        self.tcp_port = tcp_port
        self.wifi_interface = wifi_interface
        self._hotspot_ssid = f"GROVE-{cluster_name[:10].upper()}"
        self._hotspot_pass = self._gen_password()
        self._connection_name = f"grove-p2p-{cluster_name}"
        self._active = False

    def _gen_password(self) -> str:
        """Простой пароль из 8 символов."""
        import random, string
        return ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))

    async def _find_wifi_interface(self) -> str:
        if self.wifi_interface != "auto":
            return self.wifi_interface
        try:
            r = await asyncio.create_subprocess_exec(
                "nmcli", "-t", "-f", "DEVICE,TYPE", "device",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await r.communicate()
            for line in stdout.decode().split("\n"):
                if ":wifi" in line:
                    return line.split(":")[0]
        except Exception:
            pass
        return "wlan0"  # fallback

    async def start(self) -> WifiDirectGroup:
        """
        Поднять WiFi hotspot.
        Возвращает информацию о группе для передачи воркерам.
        """
        iface = await self._find_wifi_interface()

        print(f"\n  📡 WiFi Direct: поднимаем hotspot...")
        print(f"  SSID:     {self._hotspot_ssid}")
        print(f"  Пароль:   {self._hotspot_pass}")
        print(f"  Интерфейс: {iface}")

        # nmcli создаёт hotspot (AP mode)
        cmd = [
            "nmcli", "device", "wifi", "hotspot",
            "ifname", iface,
            "ssid", self._hotspot_ssid,
            "password", self._hotspot_pass,
            "con-name", self._connection_name,
        ]

        try:
            r = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await r.communicate()

            if r.returncode != 0:
                raise RuntimeError(
                    f"nmcli hotspot error: {stderr.decode()}\n"
                    f"Убедись что NetworkManager запущен: systemctl status NetworkManager"
                )
        except FileNotFoundError:
            raise RuntimeError(
                "nmcli не найден. Установи: apt install network-manager"
            )

        # IP координатора в hotspot сети — обычно 10.42.0.1
        await asyncio.sleep(2)
        hotspot_ip = await self._get_hotspot_ip(iface)

        self._active = True
        group = WifiDirectGroup(
            interface=iface,
            ip=hotspot_ip,
            ssid=self._hotspot_ssid,
            passphrase=self._hotspot_pass,
            go_ip=hotspot_ip,
        )

        print(f"\n  ✅ Hotspot активен!")
        print(f"  IP координатора: {hotspot_ip}")
        print(f"  TCP порт: {self.tcp_port}")
        print(f"\n  Воркеры подключаются командой:")
        print(f"  grove-p2p join-wifi {self._hotspot_ssid} {self._hotspot_pass} {hotspot_ip} {self.tcp_port}")

        return group

    async def _get_hotspot_ip(self, iface: str) -> str:
        """Найти IP адрес на hotspot интерфейсе."""
        for _ in range(10):
            try:
                r = await asyncio.create_subprocess_exec(
                    "ip", "-4", "addr", "show", iface,
                    stdout=asyncio.subprocess.PIPE,
                )
                stdout, _ = await r.communicate()
                for line in stdout.decode().split("\n"):
                    if "inet " in line and "127." not in line:
                        return line.strip().split()[1].split("/")[0]
            except Exception:
                pass
            await asyncio.sleep(0.5)
        return "10.42.0.1"  # стандартный для NetworkManager hotspot

    async def stop(self):
        """Отключить hotspot."""
        if self._active:
            try:
                await asyncio.create_subprocess_exec(
                    "nmcli", "connection", "delete", self._connection_name,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                self._active = False
                logger.info("WiFi Direct hotspot остановлен")
            except Exception as e:
                logger.warning(f"Ошибка при остановке hotspot: {e}")

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *_):
        await self.stop()


# ── WiFi Direct Worker ────────────────────────────────────────────────────────

class WifiDirectWorker:
    """
    Воркер подключается к WiFi Direct группе координатора.
    """

    def __init__(self, wifi_interface: str = "auto"):
        self.wifi_interface = wifi_interface
        self._connection_name: Optional[str] = None
        self._connected = False

    async def connect(
        self,
        ssid: str,
        passphrase: str,
        coordinator_ip: str,
        coordinator_port: int,
        timeout: float = 30.0,
    ) -> str:
        """
        Подключиться к WiFi сети координатора.
        Возвращает IP координатора для TCP соединения.
        """
        iface = await self._find_wifi_interface()
        self._connection_name = f"grove-worker-{ssid}"

        print(f"\n  📶 Подключаемся к WiFi: {ssid}")

        # nmcli подключение к WiFi
        cmd = [
            "nmcli", "device", "wifi", "connect", ssid,
            "password", passphrase,
            "ifname", iface,
            "name", self._connection_name,
        ]

        try:
            r = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(r.communicate(), timeout=timeout)

            if r.returncode != 0:
                raise RuntimeError(f"Не удалось подключиться: {stderr.decode()}")
        except FileNotFoundError:
            raise RuntimeError("nmcli не найден: apt install network-manager")
        except asyncio.TimeoutError:
            raise TimeoutError(f"Таймаут подключения к {ssid}")

        self._connected = True

        # Ждём получения IP
        await asyncio.sleep(2)
        my_ip = await self._get_my_ip(iface)
        print(f"  ✅ Подключились! Мой IP: {my_ip}")
        print(f"  Координатор: {coordinator_ip}:{coordinator_port}")

        return coordinator_ip

    async def _find_wifi_interface(self) -> str:
        if self.wifi_interface != "auto":
            return self.wifi_interface
        try:
            r = await asyncio.create_subprocess_exec(
                "nmcli", "-t", "-f", "DEVICE,TYPE", "device",
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await r.communicate()
            for line in stdout.decode().split("\n"):
                if ":wifi" in line:
                    return line.split(":")[0]
        except Exception:
            pass
        return "wlan0"

    async def _get_my_ip(self, iface: str) -> str:
        for _ in range(10):
            try:
                r = await asyncio.create_subprocess_exec(
                    "ip", "-4", "addr", "show", iface,
                    stdout=asyncio.subprocess.PIPE,
                )
                stdout, _ = await r.communicate()
                for line in stdout.decode().split("\n"):
                    if "inet " in line and "127." not in line:
                        return line.strip().split()[1].split("/")[0]
            except Exception:
                pass
            await asyncio.sleep(0.5)
        return "unknown"

    async def disconnect(self):
        """Отключиться от WiFi Direct сети."""
        if self._connected and self._connection_name:
            try:
                await asyncio.create_subprocess_exec(
                    "nmcli", "connection", "delete", self._connection_name,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                self._connected = False
            except Exception as e:
                logger.warning(f"Ошибка при отключении WiFi: {e}")


# ── Сканирование WiFi сетей grove ─────────────────────────────────────────────

async def scan_wifi_clusters(timeout: float = 10.0) -> list:
    """
    Найти grove-p2p кластеры через WiFi scan.
    Ищет сети с именем GROVE-*
    """
    print(f"  📶 Сканируем WiFi {timeout:.0f}с...")

    try:
        r = await asyncio.create_subprocess_exec(
            "nmcli", "-t", "-f", "SSID,SIGNAL,SECURITY", "device", "wifi", "list",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await r.communicate()
    except FileNotFoundError:
        print("  ❌ nmcli не найден")
        return []

    clusters = []
    for line in stdout.decode().split("\n"):
        parts = line.split(":")
        if len(parts) >= 2:
            ssid = parts[0]
            if ssid.startswith("GROVE-"):
                signal = parts[1] if len(parts) > 1 else "?"
                cluster_name = ssid[6:].lower()  # убираем "GROVE-"
                clusters.append({
                    "ssid": ssid,
                    "cluster_name": cluster_name,
                    "signal": signal,
                })
                print(f"  📡 Найден: {ssid} (сигнал: {signal}%)")

    if not clusters:
        print("  ℹ️  grove-p2p кластеров не найдено")

    return clusters


# ── QR код для передачи данных подключения ────────────────────────────────────

def print_connection_qr(ssid: str, password: str, ip: str, port: int):
    """
    Вывести QR код с данными подключения.
    Воркер может отсканировать телефоном и передать на свою машину.
    Требует: pip install qrcode
    """
    try:
        import qrcode
        data = f"GROVE:{ssid}:{password}:{ip}:{port}"
        qr = qrcode.QRCode(border=1)
        qr.add_data(data)
        qr.make(fit=True)
        qr.print_ascii()
        print(f"\n  Отсканируй QR или введи вручную:")
        print(f"  grove-p2p join-wifi {ssid} {password} {ip} {port}")
    except ImportError:
        print(f"\n  Данные для подключения (pip install qrcode для QR):")
        print(f"  grove-p2p join-wifi {ssid} {password} {ip} {port}")
