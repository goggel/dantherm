"""Test the integration against a fake unit on the shared Modbus connection."""

import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta
from pathlib import Path
import time
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import custom_components
from custom_components.dantherm import modbus as dantherm_modbus
from custom_components.dantherm.const import DOMAIN
from custom_components.dantherm.coordinator import DanthermCoordinator
from custom_components.dantherm.device import DanthermDevice
from custom_components.dantherm.helpers import is_primary_entry
from modbus_connection import ModbusTcpParams
import pytest
import pytest_socket

from homeassistant.components.modbus import async_get_unit
from homeassistant.components.modbus.connection import async_get_connection_info
from homeassistant.config_entries import (
    SOURCE_DHCP,
    SOURCE_IGNORE,
    SOURCE_USER,
    ConfigEntryState,
)
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.service_info.dhcp import DhcpServiceInfo
from homeassistant.loader import async_get_dhcp
from homeassistant.util import dt as dt_util

from tests.common import MockConfigEntry

from .fake_uvc import FakeUVC, f32, u32


@pytest.fixture(autouse=True)
def setup_environment(
    hass: HomeAssistant,
    enable_custom_integrations: None,
    socket_enabled: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load this repository's integration and allow local connections."""
    monkeypatch.setattr(
        custom_components,
        "__path__",
        [str(Path(dantherm_modbus.__file__).parents[1])],
    )
    pytest_socket.socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    sleep = asyncio.sleep

    async def short_sleep(delay: float, *args: Any) -> None:
        await sleep(min(delay, 0.01))

    monkeypatch.setattr(dantherm_modbus.asyncio, "sleep", short_sleep)


@pytest.fixture
async def uvc() -> AsyncGenerator[FakeUVC]:
    """Run a fake unit."""
    server = await FakeUVC().start()
    yield server
    await server.stop()


@pytest.fixture
async def entry(hass: HomeAssistant, uvc: FakeUVC) -> AsyncGenerator[MockConfigEntry]:
    """Return a config entry for the fake unit."""
    config_entry = MockConfigEntry(
        domain=DOMAIN,
        version=5,
        unique_id="1234",
        data={
            "name": "Dantherm",
            "host": "127.0.0.1",
            "port": uvc.port,
            "scan_interval": 30,
            "manufacturer": "Dantherm",
        },
        options={"disable_notifications": True},
    )
    config_entry.add_to_hass(hass)
    yield config_entry
    if config_entry.state is ConfigEntryState.LOADED:
        await hass.config_entries.async_unload(config_entry.entry_id)
    await hass.async_block_till_done()


@pytest.fixture
async def coordinator(
    hass: HomeAssistant, uvc: FakeUVC, entry: MockConfigEntry
) -> DanthermCoordinator:
    """Set up the entry and return its coordinator."""
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    uvc.reads.clear()
    uvc.writes.clear()
    return hass.data[DOMAIN][entry.entry_id]["coordinator"]


def entity_id(
    hass: HomeAssistant, entry: MockConfigEntry, platform: str, key: str
) -> str:
    """Look up an entity id by entity key."""
    found = er.async_get(hass).async_get_entity_id(
        platform, DOMAIN, f"{entry.entry_id}_{key}"
    )
    assert found
    return found


async def test_poll_reads_each_register_once(
    coordinator: DanthermCoordinator, uvc: FakeUVC
) -> None:
    """Test that a poll does not request a register twice."""
    await coordinator.async_refresh()

    assert uvc.reads
    assert len(uvc.reads) == len(set(uvc.reads))


async def test_connection_is_shared_restored_and_closed(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
) -> None:
    """Test the life cycle of the connection shared with other integrations."""
    uvc.drop_connections()
    await asyncio.sleep(0.05)
    uvc.put(136, f32(22.5))
    await coordinator.async_refresh()
    assert coordinator.last_update_success
    assert coordinator.data["extract_temperature"]["state"] == 22.5

    other = MockConfigEntry(domain="other")
    other.add_to_hass(hass)
    unit = async_get_unit(
        hass, other, ModbusTcpParams(host="127.0.0.1", port=uvc.port), 1
    )
    await asyncio.gather(
        unit.read_holding_registers(132, 2), coordinator.async_refresh()
    )
    assert uvc.max_open_connections == 1

    await other._async_process_on_unload(hass)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await asyncio.sleep(0.05)
    assert uvc.open_connections == 0
    assert not async_get_connection_info(hass)


@pytest.mark.parametrize(
    ("service", "damper", "active_mode", "written"),
    [
        ("open_cover", 0, 0x0002, 0x0080),
        ("close_cover", 255, 0x0082, 0x8080),
        ("open_cover", 255, 0x0082, None),
        ("close_cover", 0, 0x0002, None),
        # Manual bypass accepted, but the unit keeps the damper closed
        ("open_cover", 0, 0x0084, None),
        ("close_cover", 0, 0x0084, 0x8080),
    ],
)
async def test_bypass_damper(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
    service: str,
    damper: int,
    active_mode: int,
    written: int | None,
) -> None:
    """Test that the bypass cover toggles the manual bypass."""
    uvc.put(198, u32(damper))
    uvc.put(168, u32(active_mode))
    await coordinator.async_refresh()

    await hass.services.async_call(
        "cover",
        service,
        {"entity_id": entity_id(hass, entry, "cover", "bypass_damper")},
        blocking=True,
    )

    assert uvc.writes == ([] if written is None else [(168, u32(written))])


async def test_bypass_damper_shows_movement(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
) -> None:
    """Test that the cover is opening until the next poll."""
    cover = entity_id(hass, entry, "cover", "bypass_damper")
    assert hass.states.get(cover).state == "closed"

    await hass.services.async_call(
        "cover", "open_cover", {"entity_id": cover}, blocking=True
    )

    assert hass.states.get(cover).state == "opening"


async def test_rejected_write_raises(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
) -> None:
    """Test that an action fails if the unit rejects the write."""
    uvc.reject_writes = True

    with pytest.raises(HomeAssistantError, match="Writing register"):
        await hass.services.async_call(
            "select",
            "select_option",
            {
                "entity_id": entity_id(hass, entry, "select", "fan_level_selection"),
                "option": "3",
            },
            blocking=True,
        )


async def test_rejected_write_keeps_state(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
) -> None:
    """Test that an entity shows its last state again after a rejected write."""
    select = entity_id(hass, entry, "select", "fan_level_selection")
    before = hass.states.get(select).state
    uvc.reject_writes = True

    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            "select",
            "select_option",
            {"entity_id": select, "option": "3"},
            blocking=True,
        )

    assert before == "2"
    assert hass.states.get(select).state == before


async def test_cancelled_action_does_not_stay_pending(
    hass: HomeAssistant, coordinator: DanthermCoordinator, uvc: FakeUVC
) -> None:
    """Test that adaptive triggers continue after an automation was restarted."""
    async with coordinator._rw_lock:
        task = hass.async_create_task(
            coordinator.async_set_entity_state_by_key("operation_selection", "away")
        )
        await asyncio.sleep(0.05)
        assert coordinator.hub._is_operation_change_pending()
        task.cancel()
    await asyncio.sleep(0.5)
    assert uvc.writes == [(168, u32(0x0010))]

    coordinator._pending_min_read_delay = timedelta(0)
    await coordinator.async_refresh()
    assert not coordinator.hub._is_operation_change_pending()


async def test_trigger_during_poll(
    coordinator: DanthermCoordinator,
) -> None:
    """Test that a trigger is noticed while a poll is running."""
    coordinator.data["boost_mode"] = {"state": True}
    trigger = coordinator.hub._adaptive_triggers["boost_mode_trigger"]
    update_entity = coordinator.async_update_entity

    async def trigger_and_update(*args: Any) -> Any:
        if trigger["detected"] is None:
            await coordinator.hub._boost_mode_trigger_changed(
                Mock(
                    data={"old_state": Mock(state="off"), "new_state": Mock(state="on")}
                )
            )
            assert trigger["detected"]
        return await update_entity(*args)

    with patch.object(coordinator, "async_update_entity", trigger_and_update):
        await coordinator.async_refresh()
    assert coordinator.last_update_success


async def test_temperature_is_unknown_with_open_bypass(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
) -> None:
    """Test that a temperature that does not apply is unknown, not unavailable."""
    sensor = entity_id(hass, entry, "sensor", "exhaust_temperature")
    uvc.put(198, u32(255))
    await coordinator.async_refresh()
    assert hass.states.get(sensor).state == "unknown"

    uvc.put(198, u32(0))
    await coordinator.async_refresh()
    assert hass.states.get(sensor).state == "8.0"

    uvc.failing_reads.add(138)
    await coordinator.async_refresh()
    assert hass.states.get(sensor).state == "unavailable"


@pytest.mark.parametrize(
    ("present", "available"), [(1, True), (0, False), (None, True)]
)
async def test_fireplace_mode(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    uvc: FakeUVC,
    present: int | None,
    available: bool,
) -> None:
    """Test that only a unit without a fireplace hides the fireplace mode."""
    if present is None:
        uvc.failing_reads.add(540)
    else:
        uvc.put(540, u32(present))
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    switch = er.async_get(hass).async_get_entity_id(
        "switch", DOMAIN, f"{entry.entry_id}_fireplace_mode"
    )
    assert (switch is not None) is available
    options = hass.states.get(
        entity_id(hass, entry, "select", "operation_selection")
    ).attributes["options"]
    assert ("fireplace" in options) is available


async def test_all_documented_features(
    hass: HomeAssistant, entry: MockConfigEntry, uvc: FakeUVC
) -> None:
    """Test that a fully equipped unit gets the entities of all its components."""
    components = 0x0002 | 0x0004 | 0x0010 | 0x0040 | 0x0080 | 0x0200 | 0x0400
    uvc.put(2, u32(9 << 24 | components))
    uvc.put(610, u32(components))
    uvc.put(244, u32(0x0001 | 0x0010))  # HAC with CO2 sensor and after-heater
    uvc.put(300, u32(0x0010))
    uvc.put(430, u32(700))
    uvc.put(574, u32(800))
    uvc.put(140, f32(21.5))
    for address in (344, 346, 348):
        uvc.put(address, u32(22))
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    keys = {
        registry_entry.unique_id.removeprefix(f"{entry.entry_id}_")
        for registry_entry in er.async_entries_for_config_entry(
            er.async_get(hass), entry.entry_id
        )
    }
    assert keys >= {
        "after_heater_active",
        "after_heater_extract_control",
        "after_heater_room_control",
        "after_heater_supply_control",
        "air_quality",
        "air_quality_level",
        "bypass_damper",
        "carbon_dioxide",
        "fireplace_mode",
        "humidity",
        "humidity_level",
        "humidity_setpoint",
        "internal_preheater_dutycycle",
        "manual_bypass_mode",
        "room_temperature",
        "week_program_selection",
    }

    # The after-heater stays usable while the supply temperature does not apply
    uvc.put(198, u32(255))
    coordinator = hass.data[DOMAIN][entry.entry_id]["coordinator"]
    await coordinator.async_refresh()  # the cover reads the damper after the climate
    await coordinator.async_refresh()
    climate = hass.states.get(
        entity_id(hass, entry, "climate", "after_heater_supply_control")
    )
    assert climate.state == "heat"
    assert climate.attributes["current_temperature"] is None


async def test_rejected_adaptive_write_keeps_poll(
    coordinator: DanthermCoordinator, uvc: FakeUVC
) -> None:
    """Test that a rejected automatic operation change is retried, not fatal."""
    coordinator.hub._startup_restore_operation = "level_3"
    uvc.reject_writes = True
    await coordinator.async_refresh()
    assert coordinator.last_update_success
    assert uvc.writes

    uvc.reject_writes = False
    uvc.writes.clear()
    await coordinator.async_refresh()
    assert uvc.writes == [(168, u32(0x0004)), (324, u32(3))]
    assert coordinator.hub._startup_restore_operation is None


@pytest.mark.parametrize(
    ("current_mode", "active_mode", "written"),
    [
        pytest.param(1, 0x0004, [(324, u32(3))], id="manual"),
        pytest.param(2, 0x0002, [(168, u32(4)), (324, u32(3))], id="demand"),
        pytest.param(5, 0x0010, [(168, u32(4)), (324, u32(3))], id="away"),
    ],
)
@pytest.mark.parametrize(
    ("platform", "key", "service", "data"),
    [
        ("fan", "ventilation", "set_percentage", {"percentage": 75}),
        ("select", "fan_level_selection", "select_option", {"option": "3"}),
    ],
)
async def test_fan_level_needs_manual_mode(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
    current_mode: int,
    active_mode: int,
    written: list[tuple[int, list[int]]],
    platform: str,
    key: str,
    service: str,
    data: dict[str, Any],
) -> None:
    """Test that setting a fan level switches to manual mode first."""
    uvc.put(472, u32(current_mode))
    uvc.put(168, u32(active_mode))
    await coordinator.async_refresh()
    uvc.writes.clear()

    await hass.services.async_call(
        platform,
        service,
        {"entity_id": entity_id(hass, entry, platform, key), **data},
        blocking=True,
    )

    assert uvc.writes == written


async def test_fan_preset_is_not_overridden_by_level(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    entry: MockConfigEntry,
    uvc: FakeUVC,
) -> None:
    """Test that turning on with a preset does not end up in manual mode."""
    uvc.put(472, u32(1))
    uvc.put(168, u32(0x0004))
    await coordinator.async_refresh()

    await hass.services.async_call(
        "fan",
        "turn_on",
        {
            "entity_id": entity_id(hass, entry, "fan", "ventilation"),
            "preset_mode": "automatic",
        },
        blocking=True,
    )

    assert uvc.writes == [(168, u32(0x0002))]


@pytest.mark.parametrize(
    ("humidity", "levels"),
    [
        ((29, 31, 32, 33), ["0", "0", "0", "1"]),
        ((41, 39, 38, 42, 43), ["2", "2", "1", "1", "2"]),
        ((61, 59, 58), ["3", "3", "2"]),
        ((20, 70, 20), ["0", "3", "0"]),
    ],
)
async def test_humidity_level_hysteresis(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    uvc: FakeUVC,
    humidity: tuple[int, ...],
    levels: list[str],
) -> None:
    """Test that the level only changes once the hysteresis is exceeded."""
    uvc.put(196, u32(humidity[0]))
    er.async_get(hass).async_get_or_create(
        "sensor",
        DOMAIN,
        f"{entry.entry_id}_humidity_level",
        config_entry=entry,
        disabled_by=None,
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    coordinator = hass.data[DOMAIN][entry.entry_id]["coordinator"]

    result = [coordinator.data["humidity_level"]["state"]]
    for value in humidity[1:]:
        uvc.put(196, u32(value))
        await coordinator.async_refresh()
        result.append(coordinator.data["humidity_level"]["state"])

    assert result == levels


async def test_failed_first_poll_is_retried(
    hass: HomeAssistant, entry: MockConfigEntry, uvc: FakeUVC
) -> None:
    """Test that a failing first poll cleans up and can be set up again."""
    uvc.failing_reads.add(472)
    assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert entry.entry_id not in hass.data[DOMAIN]
    assert not async_get_connection_info(hass)

    uvc.failing_reads.clear()
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED


async def test_backend_survives_cancelled_caller(
    hass: HomeAssistant, coordinator: DanthermCoordinator, uvc: FakeUVC
) -> None:
    """Test that writes continue after a caller was cancelled while waiting."""
    async with coordinator._rw_lock:
        task = hass.async_create_task(coordinator.hub.set_week_program_selection(1))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0)

    await coordinator.hub.set_week_program_selection(2)

    assert uvc.writes[-1] == (466, u32(2))


@pytest.mark.parametrize(
    "local_time", [datetime(2026, 1, 15, 12), datetime(2026, 7, 15, 12)]
)
async def test_device_time(
    hass: HomeAssistant,
    coordinator: DanthermCoordinator,
    uvc: FakeUVC,
    monkeypatch: pytest.MonkeyPatch,
    local_time: datetime,
) -> None:
    """Test that the clock is read as local time, as Home Assistant OS runs."""
    await hass.config.async_update(time_zone="Europe/Berlin")
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        local = local_time.replace(tzinfo=dt_util.get_default_time_zone())
        uvc.put(108, u32(int(local_time.replace(tzinfo=dt_util.UTC).timestamp())))
        with patch("custom_components.dantherm.helpers.ha_now", return_value=local):
            assert await coordinator.hub.async_get_current_datetime() == local
        assert coordinator.hub._to_device_timestamp(local) == int(
            local_time.replace(tzinfo=dt_util.UTC).timestamp()
        )
    finally:
        monkeypatch.undo()
        time.tzset()


async def test_rediscovery_updates_host(
    hass: HomeAssistant, entry: MockConfigEntry, uvc: FakeUVC
) -> None:
    """Test that a unit found at another address is matched by serial number."""
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "host": "localhost"}
    )
    hass.data[DOMAIN][entry.entry_id] = {"setup_attempts": 3}
    connect = DanthermDevice.async_init_and_connect

    async def connect_unless_old_host(device: DanthermDevice) -> Any:
        if device._host == "localhost":
            raise ValueError("no answer")
        return await connect(device)

    with (
        patch.object(DanthermDevice, "async_init_and_connect", connect_unless_old_host),
        patch(
            "custom_components.dantherm.async_discover",
            AsyncMock(return_value=[{"ip": "127.0.0.1", "name": "Ventilation unit"}]),
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert entry.data["host"] == "127.0.0.1"
    assert uvc.max_open_connections == 1


async def test_config_flow(hass: HomeAssistant, uvc: FakeUVC) -> None:
    """Test the config flow, including a second attempt for the same unit."""

    async def submit(host: str) -> Any:
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        for user_input in (
            {"manufacturer": "Dantherm"},
            {"use_discovery": False},
            {"name": "Dantherm", "host": host, "port": uvc.port},
        ):
            result = await hass.config_entries.flow.async_configure(
                result["flow_id"], user_input
            )
        await hass.async_block_till_done()
        return result

    result = await submit("127.0.0.1")
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    assert entry.unique_id == "1234"
    assert entry.state is ConfigEntryState.LOADED

    hass.config_entries.async_update_entry(entry, data={**entry.data, "host": "old"})
    result = await submit("127.0.0.1")
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"

    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def start_dhcp_flow(hass: HomeAssistant, port: int) -> Any:
    """Report the fake unit as Home Assistant's DHCP discovery does."""
    with patch("custom_components.dantherm.config_flow.DEFAULT_PORT", port):
        return await hass.config_entries.flow.async_init(
            DOMAIN,
            context={"source": SOURCE_DHCP},
            data=DhcpServiceInfo(
                ip="127.0.0.1", hostname="", macaddress="00256f800000"
            ),
        )


async def test_dhcp_matcher(hass: HomeAssistant) -> None:
    """Test that Home Assistant looks for the MAC address range of the units."""
    assert {"domain": DOMAIN, "macaddress": "00256F*"} in await async_get_dhcp(hass)


async def test_dhcp_discovery(hass: HomeAssistant, uvc: FakeUVC) -> None:
    """Test adding a discovered unit."""
    result = await start_dhcp_flow(hass, uvc.port)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "discovery_confirm"
    assert result["description_placeholders"] == {"host": "127.0.0.1"}
    assert uvc.writes == []

    duplicate = await start_dhcp_flow(hass, uvc.port)
    assert duplicate["type"] is FlowResultType.ABORT
    assert duplicate["reason"] == "already_in_progress"

    with patch("custom_components.dantherm.config_flow.DEFAULT_PORT", uvc.port):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {"manufacturer": "Fränkische", "name": "Lüftung"}
        )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    assert entry.title == "Lüftung"
    assert entry.unique_id == "1234"
    assert entry.data == {
        "manufacturer": "Fränkische",
        "name": "Lüftung",
        "host": "127.0.0.1",
        "port": uvc.port,
        "scan_interval": 30,
    }
    assert entry.state is ConfigEntryState.LOADED

    result = await start_dhcp_flow(hass, uvc.port)
    assert result["reason"] == "already_configured"

    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_ignored_unit_can_be_added(hass: HomeAssistant, uvc: FakeUVC) -> None:
    """Test that ignoring a discovered unit does not block a later setup."""
    await start_dhcp_flow(hass, uvc.port)
    ignored = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_IGNORE},
        data={"unique_id": "1234", "title": "Dantherm"},
    )
    assert ignored["type"] is FlowResultType.CREATE_ENTRY
    again = await start_dhcp_flow(hass, uvc.port)
    assert again["reason"] == "already_configured"

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    for user_input in (
        {"manufacturer": "Dantherm"},
        {"use_discovery": False},
        {"name": "Dantherm", "host": "127.0.0.1", "port": uvc.port},
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    assert entry.state is ConfigEntryState.LOADED
    assert is_primary_entry(hass, entry.entry_id)

    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def test_dhcp_updates_address(
    hass: HomeAssistant, entry: MockConfigEntry, uvc: FakeUVC
) -> None:
    """Test that a configured unit is found again at a new address."""
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "host": "192.0.2.1"}
    )

    result = await start_dhcp_flow(hass, uvc.port)
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"
    assert entry.data["host"] == "127.0.0.1"


async def test_dhcp_ignores_other_devices(hass: HomeAssistant, uvc: FakeUVC) -> None:
    """Test that a device that does not answer like a unit is not offered."""
    uvc.failing_reads.add(2)
    result = await start_dhcp_flow(hass, uvc.port)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


@pytest.mark.parametrize(
    ("unit_type", "model"),
    [
        (4, "profi-air 180 flat"),
        (11, "profi-air 250 flex"),
        (15, "profi-air 360 flex"),
        (27, "profi-air 130 flat"),
    ],
)
async def test_fraenkische_model_and_entity_ids(
    hass: HomeAssistant,
    uvc: FakeUVC,
    entry: MockConfigEntry,
    unit_type: int,
    model: str,
) -> None:
    """Test the model name and the spelling of new entity ids."""
    hass.config.language = "de"
    uvc.put(2, u32(unit_type << 24 | 0xFFFF))
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "manufacturer": "Fränkische", "name": "Fränkische"}
    )
    registry = er.async_get(hass)
    kept = registry.async_get_or_create(
        "sensor",
        DOMAIN,
        f"{entry.entry_id}_alarm",
        config_entry=entry,
        suggested_object_id="frankische_alarm",
    )

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    device = dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id)[0]
    assert device.manufacturer == device.name == "Fränkische"
    assert device.model.startswith(model)

    entries = er.async_entries_for_config_entry(registry, entry.entry_id)
    ids = {item.entity_id for item in entries}
    assert len(ids) > 20
    assert kept.entity_id in ids
    assert all(
        entity_id.split(".")[1].startswith("fraenkische")
        for entity_id in ids - {kept.entity_id}
    )
    assert "button.fraenkische_filter_zuruecksetzen" in ids


@pytest.mark.parametrize(
    ("user_name", "regenerated", "shown"),
    [
        (None, "fan.fraenkische", "Fränkische"),
        ("", "fan.fraenkische", "Fränkische"),
        ("Keller", "fan.frankische_keller", "Keller"),
    ],
)
async def test_fraenkische_fan_is_main_entity(
    hass: HomeAssistant,
    uvc: FakeUVC,
    entry: MockConfigEntry,
    user_name: str | None,
    regenerated: str,
    shown: str,
) -> None:
    """Test that the fan id keeps its spelling when it is regenerated."""
    hass.config.language = "de"
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "manufacturer": "Fränkische", "name": "Fränkische"}
    )
    registry = er.async_get(hass)
    fan = registry.async_get_or_create(
        "fan",
        DOMAIN,
        f"{entry.entry_id}_ventilation",
        config_entry=entry,
        suggested_object_id="fraenkische",
    )
    registry.async_update_entity(fan.entity_id, name=user_name)

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    fan = registry.async_get("fan.fraenkische")
    assert registry.async_regenerate_entity_id(fan) == regenerated
    assert hass.states.get("fan.fraenkische").attributes["friendly_name"] == shown


async def test_dantherm_entity_ids_are_left_to_home_assistant(
    hass: HomeAssistant, coordinator: DanthermCoordinator, entry: MockConfigEntry
) -> None:
    """Test that no entity id is suggested for other manufacturers."""
    entries = er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
    assert entries
    assert all(item.suggested_object_id is None for item in entries)


@pytest.mark.parametrize("unit_type", [2, 7])
async def test_bosch_model(
    hass: HomeAssistant, uvc: FakeUVC, entry: MockConfigEntry, unit_type: int
) -> None:
    """Test that both type numbers of a Bosch unit show its name."""
    uvc.put(2, u32(unit_type << 24 | 0xFFFF))
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "manufacturer": "Bosch"}
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    device = dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id)[0]
    assert device.model.startswith("Vent 5000 C HR 230 W")
