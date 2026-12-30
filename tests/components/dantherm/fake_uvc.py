"""A minimal Dantherm/Pluggit controller that speaks Modbus TCP."""

import asyncio
import contextlib
import struct
from typing import Self


def u32(value: int) -> list[int]:
    """Encode an unsigned integer, low word first."""
    return [value & 0xFFFF, value >> 16 & 0xFFFF]


def f32(value: float) -> list[int]:
    """Encode a float, low word first."""
    high, low = struct.unpack(">HH", struct.pack(">f", value))
    return [low, high]


class FakeUVC:
    """Serve holding registers with function codes 3 and 16, like the real unit."""

    def __init__(self) -> None:
        """Start with a unit in demand mode that has a bypass and an RH sensor."""
        self.registers: dict[int, int] = {}
        self.reads: list[tuple[int, int]] = []
        self.writes: list[tuple[int, list[int]]] = []
        self.failing_reads: set[int] = set()
        self.reject_writes = False
        self.open_connections = 0
        self.max_open_connections = 0
        self._writers: list[asyncio.StreamWriter] = []

        components = 0x0002 | 0x0004 | 0x0040  # week program, bypass, RH sensor
        for address, value in {
            2: 9 << 24 | components,
            4: 1234,
            6: 0,
            24: 3 << 8 | 14,
            86: 1,
            168: 0x0002,
            196: 45,
            264: 60,
            324: 2,
            340: 45,
            472: 2,
            540: 1,
            554: 100,
            556: 180,
            610: components,
            624: 1000,
            768: 50,
        }.items():
            self.put(address, u32(value))
        for address, temperature in {
            132: 5.0,
            134: 18.0,
            136: 21.0,
            138: 8.0,
            444: 14.0,
            446: 23.0,
            764: 23.0,
            766: 14.0,
        }.items():
            self.put(address, f32(temperature))

    def put(self, address: int, words: list[int]) -> None:
        """Set consecutive registers."""
        self.registers.update(enumerate(words, address))

    async def start(self) -> Self:
        """Listen on a free local port."""
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        """Stop listening and drop all clients."""
        self._server.close()
        self.drop_connections()

    def drop_connections(self) -> None:
        """Close the connections of all clients."""
        for writer in self._writers:
            writer.close()

    def _respond(self, pdu: bytes) -> bytes:
        function, address, count = struct.unpack(">BHH", pdu[:5])
        if function == 3:
            self.reads.append((address, count))
            if address in self.failing_reads:
                return bytes([0x83, 4])
            words = [self.registers.get(address + i, 0) for i in range(count)]
            return struct.pack(f">BB{count}H", 3, count * 2, *words)
        if function == 16:
            words = list(struct.unpack(f">{count}H", pdu[6:]))
            self.writes.append((address, words))
            if self.reject_writes:
                return bytes([0x90, 4])
            # The mode and clock registers are commands, not the resulting state
            if address not in (110, 168):
                self.put(address, words)
            return struct.pack(">BHH", 16, address, count)
        return bytes([function | 0x80, 1])

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._writers.append(writer)
        self.open_connections += 1
        self.max_open_connections = max(
            self.max_open_connections, self.open_connections
        )
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                header = await reader.readexactly(7)
                transaction, _, length, unit = struct.unpack(">HHHB", header)
                response = self._respond(await reader.readexactly(length - 1))
                writer.write(
                    struct.pack(">HHHB", transaction, 0, len(response) + 1, unit)
                    + response
                )
                await writer.drain()
        self.open_connections -= 1
        writer.close()
