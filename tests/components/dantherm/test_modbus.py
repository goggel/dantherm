"""Test the Dantherm modbus functionality."""

from unittest.mock import patch

from custom_components.dantherm.modbus import (
    MODBUS_REGISTER_ALARM,
    MODBUS_REGISTER_FAN_LEVEL,
    MODBUS_REGISTER_FILTER_REMAIN,
    MODBUS_REGISTER_OUTDOOR_TEMP,
    MODBUS_REGISTER_SERIAL_NUMBER,
    MODBUS_REGISTER_SYSTEM_ID,
    DanthermModbus,
)
from modbus_connection import ModbusError
from modbus_connection.mock import MockModbusConnection, MockModbusUnit, WriteEvent
import pytest

from homeassistant.exceptions import HomeAssistantError


@pytest.fixture
def unit() -> MockModbusUnit:
    """Return a unit on an in-memory connection."""
    return MockModbusConnection().for_unit(1)


@pytest.fixture
def writes(unit: MockModbusUnit) -> list[WriteEvent]:
    """Record the writes a unit accepts."""
    events: list[WriteEvent] = []
    unit.on_write(events.append)
    return events


@pytest.fixture
def modbus(unit: MockModbusUnit) -> DanthermModbus:
    """Return the Modbus layer without retry delays."""
    with patch("custom_components.dantherm.modbus.asyncio.sleep"):
        yield DanthermModbus(unit, "192.168.1.100")


async def test_specific_register_addresses() -> None:
    """Test that specific register addresses are correctly defined."""
    assert MODBUS_REGISTER_ALARM == 516
    assert MODBUS_REGISTER_FAN_LEVEL == 324
    assert MODBUS_REGISTER_FILTER_REMAIN == 554
    assert MODBUS_REGISTER_OUTDOOR_TEMP == 132
    assert MODBUS_REGISTER_SERIAL_NUMBER == 4


async def test_connect_and_verify(modbus: DanthermModbus, unit: MockModbusUnit) -> None:
    """Test that an answering unit is verified and marked available."""
    unit.holding.update(
        {MODBUS_REGISTER_SYSTEM_ID: 1, MODBUS_REGISTER_SYSTEM_ID + 1: 0}
    )

    await modbus.connect_and_verify()

    assert modbus._attr_available is True


async def test_connect_and_verify_failure(
    modbus: DanthermModbus, unit: MockModbusUnit
) -> None:
    """Test that a silent unit fails the verification after retrying."""
    unit.fail_requests(ModbusError("no answer"))

    with pytest.raises(ValueError, match="failed to respond"):
        await modbus.connect_and_verify()

    assert modbus._attr_available is False
    assert len(unit.read_events) == 3


async def test_reads_decode_low_word_first(
    modbus: DanthermModbus, unit: MockModbusUnit
) -> None:
    """Test decoding of 16, 32, 64 bit and float values."""
    unit.holding.update({324: 3, 325: 0, 4: 0x8CF9, 5: 0xFDAE, 6: 0x01BC, 7: 0})
    unit.holding.update({132: 0x0000, 133: 0x41AC})

    assert await modbus.read_holding_registers(address=324) == 3
    assert await modbus.read_holding_registers(address=324, scale=2) == 6
    assert await modbus._read_holding_uint64(4) == 0x01BCFDAE8CF9
    assert await modbus._read_holding_float32(132, 1) == 21.5


async def test_read_failure_returns_none(
    modbus: DanthermModbus, unit: MockModbusUnit
) -> None:
    """Test that a failing register does not raise."""
    unit.fail_read(324, ModbusError("rejected"))

    assert await modbus.read_holding_registers(address=324) is None


async def test_cached_reads(modbus: DanthermModbus, unit: MockModbusUnit) -> None:
    """Test that a register is requested once while the cache is active."""
    unit.holding.update({324: 3, 325: 0})

    async with modbus.cached_reads():
        assert await modbus._read_holding_uint32(324) == 3
        unit.holding[324] = 4
        assert await modbus._read_holding_uint32(324) == 3
        assert len(unit.read_events) == 1

    assert await modbus._read_holding_uint32(324) == 4


async def test_write_uses_one_request(
    modbus: DanthermModbus, writes: list[WriteEvent]
) -> None:
    """Test that both halves of a value are written together, low word first."""
    await modbus._write_holding_uint32(110, 0x6B35155F)
    await modbus._write_holding_float32(446, 21.5)

    assert [(event.address, event.values) for event in writes] == [
        (110, [0x155F, 0x6B35]),
        (446, [0x0000, 0x41AC]),
    ]


async def test_write_scale(modbus: DanthermModbus, writes: list[WriteEvent]) -> None:
    """Test writing a raw register with a scale factor."""
    await modbus.write_holding_registers(address=324, value=5, scale=2)

    assert [(event.address, event.values) for event in writes] == [(324, [10])]


async def test_rejected_write_raises(
    modbus: DanthermModbus, unit: MockModbusUnit
) -> None:
    """Test that a rejected write reaches the caller."""
    unit.fail_write(324, ModbusError("illegal value"))

    with pytest.raises(HomeAssistantError, match="Writing register 324 failed"):
        await modbus._write_holding_uint32(324, 3)
