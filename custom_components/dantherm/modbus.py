"""Modbus implementation."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from homeassistant.exceptions import HomeAssistantError
from modbus_connection import ModbusError, ModbusUnit
from modbus_connection.decode import (
    decode_float32,
    decode_int32,
    decode_uint32,
    decode_uint64,
)
from modbus_connection.encode import encode_float32, encode_uint32

if TYPE_CHECKING:
    from .device_map import DanthermEntityDescription

# Modbus Register Constants
MODBUS_REGISTER_AB_SWITCH_POSITION_HAL_LEFT = 84
MODBUS_REGISTER_AB_SWITCH_POSITION_HAL_RIGHT = 86
MODBUS_REGISTER_ACTIVE_MODE = 168
MODBUS_REGISTER_AIR_QUALITY = 430
MODBUS_REGISTER_AIR_QUALITY_LOW_THRESHOLD = 562
MODBUS_REGISTER_AIR_QUALITY_MIDDLE_THRESHOLD = 564
MODBUS_REGISTER_AIR_QUALITY_HIGH_THRESHOLD = 566
MODBUS_REGISTER_ALARM = 516
MODBUS_REGISTER_ALARM_RESET = 514
MODBUS_REGISTER_BYPASS_DAMPER = 198
MODBUS_REGISTER_BYPASS_MAX_TEMP = 446
MODBUS_REGISTER_BYPASS_MIN_TEMP = 444
MODBUS_REGISTER_BYPASS_MAX_TEMP_SUMMER = 764
MODBUS_REGISTER_BYPASS_MIN_TEMP_SUMMER = 766
MODBUS_REGISTER_CURRENT_MODE = 472
MODBUS_REGISTER_DATETIME = 108
MODBUS_REGISTER_DATETIME_SET = 110
MODBUS_REGISTER_EXHAUST_TEMP = 138
MODBUS_REGISTER_EXTRACT_TEMP = 136
MODBUS_REGISTER_FAN_LEVEL = 324
MODBUS_REGISTER_FAN1_SPEED = 100
MODBUS_REGISTER_FAN2_SPEED = 102
MODBUS_REGISTER_FILTER_DIRTINESS = 612
MODBUS_REGISTER_FILTER_LIFETIME = 556
MODBUS_REGISTER_FILTER_REMAIN = 554
MODBUS_REGISTER_FILTER_RESET = 558
MODBUS_REGISTER_FIREPLACE_PRESENT = 540
MODBUS_REGISTER_FIRMWARE_VERSION = 24
MODBUS_REGISTER_HUMIDITY = 196
MODBUS_REGISTER_HUMIDITY_SETPOINT = 340
MODBUS_REGISTER_HUMIDITY_SETPOINT_SUMMER = 768
MODBUS_REGISTER_INTERNAL_PREHEATER_DUTYCYCLE = 160
MODBUS_REGISTER_MANUAL_BYPASS_DURATION = 264
MODBUS_REGISTER_NIGHT_MODE_END_HOUR = 336
MODBUS_REGISTER_NIGHT_MODE_END_MINUTE = 338
MODBUS_REGISTER_NIGHT_MODE_START_HOUR = 332
MODBUS_REGISTER_NIGHT_MODE_START_MINUTE = 334
MODBUS_REGISTER_OUTDOOR_TEMP = 132
MODBUS_REGISTER_ROOM_TEMP = 140
MODBUS_REGISTER_SERIAL_NUMBER = 4
MODBUS_REGISTER_SERVOFLOW_ENABLED = 448
MODBUS_REGISTER_SUPPLY_TEMP = 134
MODBUS_REGISTER_SYSTEM_ID = 2
MODBUS_REGISTER_SYSTEM_ID_COMPONENTS = 610
MODBUS_REGISTER_WEEK_PROGRAM_SELECTION = 466
MODBUS_REGISTER_WORK_TIME = 624
MODBUS_REGISTER_HAC_CARBON_DIOXIDE = 574
MODBUS_REGISTER_HAC_CARBON_DIOXIDE_LOW_THRESHOLD = 568
MODBUS_REGISTER_HAC_CARBON_DIOXIDE_MIDDLE_THRESHOLD = 570
MODBUS_REGISTER_HAC_CARBON_DIOXIDE_HIGH_THRESHOLD = 572
MODBUS_REGISTER_HAC_COMPONENTS = 244
MODBUS_REGISTER_HAC_ACTIVE_COMPONENTS = 300
MODBUS_REGISTER_HAC_AFTER_HEATER_SUPPLY_SETPOINT = 344
MODBUS_REGISTER_HAC_AFTER_HEATER_EXTRACT_SETPOINT = 346
MODBUS_REGISTER_HAC_AFTER_HEATER_ROOM_SETPOINT = 348


class DataClass(IntEnum):
    """Dantherm modbus data class."""

    Int32 = 1
    UInt32 = 2
    UInt64 = 3
    Float32 = 4


class ABSwitchPosition(IntEnum):
    """Dantherm A/B switch position class."""

    Unknown = 0
    A = 1
    B = 2


class Hac1ComponentClass(IntEnum):
    """Dantherm HAC components class."""

    CO2Sensor = 0x0001
    PreHeater = 0x0004
    PreCooler = 0x0008
    AfterHeater = 0x0010
    AfterCooler = 0x0020
    Hygrostat = 0x0040


_LOGGER = logging.getLogger(__name__)


class DanthermModbus:
    """Dantherm Modbus."""

    def __init__(self, unit: ModbusUnit, host: str) -> None:
        """Initialize with a unit on Home Assistant's shared connection."""
        self._unit = unit
        self._host = host
        self._attr_available = False
        self._read_errors = 0
        # Results by address and count while a poll is running
        self._read_cache: dict[tuple[int, int], list[int] | None] | None = None
        # coordinator will be set by subclass

    @property
    def coordinator(self) -> Any:
        """Coordinator property - to be implemented by subclass."""
        # This will be overridden in DanthermDevice
        return None

    @coordinator.setter
    def coordinator(self, value: Any) -> None:
        """Set coordinator - for testing purposes."""
        # This setter is mainly for test mocking

    async def connect_and_verify(self) -> None:
        """Verify that the unit answers."""
        if await self._read_holding_uint32(MODBUS_REGISTER_SYSTEM_ID) is None:
            raise ValueError("Modbus unit failed to respond")
        self._attr_available = True

    async def read_holding_registers(
        self,
        description: DanthermEntityDescription | None = None,
        address: int | None = None,
        count: int = 1,
        precision: int | None = None,
        scale: int = 1,
    ) -> int | float | str | list[bool] | list[int] | list[float] | None:
        """Read modbus holding registers."""
        result: int | float | str | list[bool] | list[int] | list[float] | None = None
        if description:
            if address is None:
                address = description.data_address
            if address is not None:
                match description.data_class:
                    case DataClass.Int32:
                        result = await self._read_holding_int32(address)
                    case DataClass.UInt32:
                        result = await self._read_holding_uint32(address)
                    case DataClass.UInt64:
                        result = await self._read_holding_uint64(address)
                    case DataClass.Float32:
                        if precision is None:
                            precision = getattr(description, "data_precision", None)
                        result = await self._read_holding_float32(address, precision)
        elif address:
            match count:
                case 1:
                    result = await self._read_holding_uint16(address)
                case 2:
                    result = await self._read_holding_uint32(address)
                case 4:
                    result = await self._read_holding_uint64(address)
        if result is None:
            _LOGGER.debug("Reading holding register=%s failed", str(address))
            return None
        result *= scale
        _LOGGER.debug("Reading holding register=%s result=%s", str(address), result)
        return result

    async def write_holding_registers(
        self,
        description: DanthermEntityDescription | None = None,
        address: int | None = None,
        value: int = 0,
        scale: int = 1,
    ) -> None:
        """Write modbus holding registers."""
        value *= scale
        if description:
            if not address:
                address = description.data_setaddress or description.data_address
            data_class = description.data_setclass or description.data_class
            match data_class:
                case DataClass.UInt32:
                    if address is not None:
                        # Note: coordinator queue handling is done internally in _write_holding_uint32
                        await self._write_holding_uint32(address, value)
                case DataClass.Float32:
                    if address is not None:
                        # Note: coordinator queue handling is done internally in _write_holding_float32
                        await self._write_holding_float32(address, value)
        else:
            if address is not None:
                if self.coordinator is not None:
                    await self.coordinator.enqueue_backend(
                        self.__write_holding_registers, address, [value]
                    )
                else:
                    await self.__write_holding_registers(address, [value])

    async def get_device_ab_switch_position(self) -> ABSwitchPosition:
        """Get device A/B switch position."""

        HALLeft = await self._read_holding_uint32(
            MODBUS_REGISTER_AB_SWITCH_POSITION_HAL_LEFT
        )
        _LOGGER.debug("HALLeft = %s", HALLeft)
        HALRight = await self._read_holding_uint32(
            MODBUS_REGISTER_AB_SWITCH_POSITION_HAL_RIGHT
        )
        _LOGGER.debug("HALRight = %s", HALRight)

        result = ABSwitchPosition.Unknown
        if HALRight == 1 and HALLeft == 0:
            result = ABSwitchPosition.A
        elif HALRight == 0 and HALLeft == 1:
            result = ABSwitchPosition.B
        _LOGGER.debug("Device A/B switch position = %s", result.name)
        return result

    @asynccontextmanager
    async def cached_reads(self) -> AsyncIterator[None]:
        """Read every register at most once while the context is active.

        The caller must hold off writes meanwhile, as the coordinator does.
        """
        self._read_cache = {}
        try:
            yield
        finally:
            self._read_cache = None

    async def __read_holding_registers(
        self, address: int, count: int
    ) -> list[int] | None:
        """Read holding registers, reusing a result from the current poll."""
        cache = self._read_cache
        if cache is None:
            return await self.__read_holding_registers_with_retry(address, count)
        if (address, count) not in cache:
            cache[address, count] = await self.__read_holding_registers_with_retry(
                address, count
            )
        return cache[address, count]

    async def __read_holding_registers_with_retry(
        self, address: int, count: int, retries: int = 3, initial_delay: float = 0.5
    ) -> list[int] | None:
        """Read holding registers with retry using exponential backoff."""
        delay = initial_delay
        for attempt in range(retries):
            try:
                result = await self._unit.read_holding_registers(address, count)
            except ModbusError as err:
                _LOGGER.debug("Reading register %s failed: %s", address, err)
                self._read_errors += 1
            else:
                self._read_errors = 0
                self._attr_available = True
                return result
            if attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
        _LOGGER.error("Failed to read holding registers for address %s", address)
        return None

    async def __write_holding_registers(self, address: int, values: list[int]) -> None:
        """Write holding registers."""
        try:
            await self._unit.write_registers(address, values)
        except ModbusError as err:
            raise HomeAssistantError(
                f"Writing register {address} failed: {err}"
            ) from err
        _LOGGER.debug("Written %s to register address %d", values, address)

    async def _read_holding_uint16(self, address: int) -> int | None:
        result = await self._read_holding_uint32(address)
        return result & 0xFFFF if result is not None else None

    async def _read_holding_int32(self, address: int) -> int | None:
        result = await self.__read_holding_registers(address, 2)
        if result is None:
            return None
        converted = decode_int32(result, word_order="little")
        if converted is not None and isinstance(converted, (int, float)):
            return int(converted)
        return None

    async def _read_holding_uint32(self, address: int) -> int | None:
        result = await self.__read_holding_registers(address, 2)
        if result is None:
            return None
        converted = decode_uint32(result, word_order="little")
        if converted is not None and isinstance(converted, (int, float)):
            return int(converted)
        return None

    async def _write_holding_uint32(self, address: int, value: int | None) -> None:
        if value is None:
            return
        payload = encode_uint32(int(value), word_order="little")
        if self.coordinator is not None:
            await self.coordinator.enqueue_backend(
                self.__write_holding_registers, address, payload
            )
        else:
            await self.__write_holding_registers(address, payload)

    async def _read_holding_uint64(self, address: int) -> int | None:
        result = await self.__read_holding_registers(address, 4)
        if result is None:
            return None
        converted = decode_uint64(result, word_order="little")
        if converted is not None and isinstance(converted, (int, float)):
            return int(converted)
        return None

    async def _read_holding_float32(
        self, address: int, precision: int | None
    ) -> float | None:
        result = await self.__read_holding_registers(address, 2)
        if result is None:
            return None
        converted = decode_float32(result, word_order="little")
        if converted is not None and isinstance(converted, (int, float)):
            value = float(converted)
            if precision is not None:
                if precision >= 0:
                    value = round(value, precision)
                if precision == 0:
                    value = int(value)
            return value
        return None

    async def _write_holding_float32(self, address: int, value: float | None) -> None:
        if value is None:
            return
        payload = encode_float32(value, word_order="little")
        if self.coordinator is not None:
            await self.coordinator.enqueue_backend(
                self.__write_holding_registers, address, payload
            )
        else:
            await self.__write_holding_registers(address, payload)

    def _to_hex(self, value: int | str) -> str:
        """Convert value to hex string."""
        if isinstance(value, int):
            return hex(value)
        # value must be str at this point
        # Check if the string is a valid hexadecimal number
        if re.match(r"^0x[0-9a-fA-F]+$", value):
            return value
        # If not, convert it to an integer and then to hex
        return hex(int(value))

    async def _read_hac_controller(self) -> None:
        """Read HAC controller data."""

        _LOGGER.critical(
            "HAC controller found, please reach out for support collaboration"
        )

        result = await self._read_holding_uint32(MODBUS_REGISTER_HAC_CARBON_DIOXIDE)
        _LOGGER.debug(
            "HAC CO2 Level = %s ppm (%s)", result, MODBUS_REGISTER_HAC_CARBON_DIOXIDE
        )
        result = await self._read_holding_uint32(
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_LOW_THRESHOLD
        )
        _LOGGER.debug(
            "Low Threshold of CO2 = %s ppm (%s)",
            result,
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_LOW_THRESHOLD,
        )
        result = await self._read_holding_uint32(
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_MIDDLE_THRESHOLD
        )
        _LOGGER.debug(
            "Middle Threshold of CO2 = %s ppm (%s)",
            result,
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_MIDDLE_THRESHOLD,
        )
        result = await self._read_holding_uint32(
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_HIGH_THRESHOLD
        )
        _LOGGER.debug(
            "High Threshold of CO2 = %s ppm (%s)",
            result,
            MODBUS_REGISTER_HAC_CARBON_DIOXIDE_HIGH_THRESHOLD,
        )
        result = await self._read_holding_uint32(MODBUS_REGISTER_HAC_COMPONENTS)
        if result is not None:
            _LOGGER.debug(
                "Installed Hac components = %s (%s)",
                hex(result),
                MODBUS_REGISTER_HAC_COMPONENTS,
            )
            if result & Hac1ComponentClass.CO2Sensor == Hac1ComponentClass.CO2Sensor:
                _LOGGER.debug("CO2 sensor found")
            if result & Hac1ComponentClass.PreHeater == Hac1ComponentClass.PreHeater:
                _LOGGER.debug("Pre-heater found")
            if result & Hac1ComponentClass.PreCooler == Hac1ComponentClass.PreCooler:
                _LOGGER.debug("Pre-cooler found")
            if (
                result & Hac1ComponentClass.AfterHeater
                == Hac1ComponentClass.AfterHeater
            ):
                _LOGGER.debug("After-heater found")
            if (
                result & Hac1ComponentClass.AfterCooler
                == Hac1ComponentClass.AfterCooler
            ):
                _LOGGER.debug("After-cooler found")
            if result & Hac1ComponentClass.Hygrostat == Hac1ComponentClass.Hygrostat:
                _LOGGER.debug("Hygrostat found")
        result = await self._read_holding_uint32(MODBUS_REGISTER_HAC_ACTIVE_COMPONENTS)
        if result is not None:
            _LOGGER.debug(
                "Hac active components = %s (%s)",
                hex(result),
                MODBUS_REGISTER_HAC_ACTIVE_COMPONENTS,
            )
        result = await self._read_holding_int32(
            MODBUS_REGISTER_HAC_AFTER_HEATER_SUPPLY_SETPOINT
        )
        _LOGGER.debug(
            "Setpoint of the after heater supply = %s °C (%s)",
            result,
            MODBUS_REGISTER_HAC_AFTER_HEATER_SUPPLY_SETPOINT,
        )
        result = await self._read_holding_int32(
            MODBUS_REGISTER_HAC_AFTER_HEATER_EXTRACT_SETPOINT
        )
        _LOGGER.debug(
            "Setpoint of the after heater extract = %s °C (%s)",
            result,
            MODBUS_REGISTER_HAC_AFTER_HEATER_EXTRACT_SETPOINT,
        )
        result = await self._read_holding_int32(
            MODBUS_REGISTER_HAC_AFTER_HEATER_ROOM_SETPOINT
        )
        _LOGGER.debug(
            "Setpoint of the after heater room = %s °C (%s)",
            result,
            MODBUS_REGISTER_HAC_AFTER_HEATER_ROOM_SETPOINT,
        )
