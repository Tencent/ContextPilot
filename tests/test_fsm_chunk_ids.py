from types import SimpleNamespace

import pytest

from infer.src.contextpilot import ToolLibrary
from infer.src.contextpilot_fsm import ContextPilotFSM, FSMState


@pytest.mark.parametrize("raw", [1, "1", ["1"]])
def test_multi_read_dispatches_a_valid_scalar_as_one_chunk(raw):
    tools = SimpleNamespace(index=[{"chunk_id": 0}, {"chunk_id": 1}], _max_read_multi_chunks=2)
    agent = SimpleNamespace(
        tool_library=tools, _last_retrieved_chunks=[], _read_chunk_ids_this_cycle=set(),
        _fsm_state=FSMState.S4_READ,
    )
    params = {"chunk_ids": raw}
    ContextPilotFSM._autocorrect_invalid_read(agent, "readMultiChunks", params)
    ContextPilotFSM._autocorrect_duplicate_read(agent, "readMultiChunks", params)
    result = ToolLibrary.readMultiChunks(tools, params)
    assert result["retrieved_chunks"] == [{"chunk_id": 1}]
