import pytest
import pytest_asyncio
import asyncio
import torch
from unittest.mock import MagicMock, patch

from serving_engine.engine import Engine, InferenceRequest

VOCAB_SIZE = 50
EOS_ID = 1


# ── helpers ───────────────────────────────────────────────────────────────────

def model_always_returns(token_id):
    """Mock model forward that always predicts token_id as the next token."""
    def forward(*args, **kwargs):
        B = kwargs["input_ids"].shape[0]
        logits = torch.zeros(B, 1, VOCAB_SIZE)
        logits[:, 0, token_id] = 10.0
        out = MagicMock()
        out.logits = logits
        out.past_key_values = None
        return out
    return forward


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_tokenizer():
    tok = MagicMock()
    tok.eos_token_id = EOS_ID
    tok.pad_token_id = EOS_ID
    tok.eos_token = "<eos>"
    tok.decode.return_value = "output"
    return tok


@pytest_asyncio.fixture
async def eng(mock_tokenizer):
    """Engine with model and tokenizer mocked; created inside running event loop."""
    with patch("serving_engine.engine.AutoTokenizer.from_pretrained", return_value=mock_tokenizer), \
         patch("serving_engine.engine.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()):
        e = Engine()
    return e


# ── run_inference unit tests ──────────────────────────────────────────────────

async def test_stops_at_eos(eng, mock_tokenizer):
    """Generation stops as soon as EOS is produced."""
    mock_tokenizer.encode.return_value = torch.tensor([[5, 6, 7]])
    eng.model.side_effect = model_always_returns(EOS_ID)

    result = eng.run_inference([InferenceRequest(prompt="hi", max_tokens=10)])

    assert result[0] == [EOS_ID]


async def test_stops_at_max_tokens(eng, mock_tokenizer):
    """Generation stops at max_tokens when EOS is never produced."""
    mock_tokenizer.encode.return_value = torch.tensor([[5, 6, 7]])
    eng.model.side_effect = model_always_returns(42)  # 42 is not EOS

    result = eng.run_inference([InferenceRequest(prompt="hi", max_tokens=3)])

    assert len(result[0]) == 3


async def test_left_padding_shapes(eng, mock_tokenizer):
    """Sequences of different lengths are left-padded to [B, max_len] on the first step."""
    mock_tokenizer.encode.side_effect = [
        torch.tensor([[1, 2]]),     # len 2
        torch.tensor([[3, 4, 5]]), # len 3
    ]
    captured_shapes = []

    def forward(*args, **kwargs):
        captured_shapes.append(tuple(kwargs["input_ids"].shape))
        B = kwargs["input_ids"].shape[0]
        logits = torch.zeros(B, 1, VOCAB_SIZE)
        logits[:, 0, EOS_ID] = 10.0  # stop after one token
        out = MagicMock()
        out.logits = logits
        out.past_key_values = None
        return out

    eng.model.side_effect = forward
    eng.run_inference([
        InferenceRequest(prompt="ab", max_tokens=1),
        InferenceRequest(prompt="abc", max_tokens=1),
    ])

    assert captured_shapes[0] == (2, 3)  # batch=2, padded to max_len=3


# ── async_loop integration tests ──────────────────────────────────────────────

async def test_single_request_resolves(eng, mock_tokenizer):
    """A single request is resolved after the batch timeout elapses."""
    eng.timer_s = 0.05
    mock_tokenizer.encode.return_value = torch.tensor([[1, 2]])
    eng.model.side_effect = model_always_returns(EOS_ID)

    task = asyncio.create_task(eng.async_loop())
    req = InferenceRequest(prompt="hi", max_tokens=5)
    await eng.request_queue.put(req)

    result = await asyncio.wait_for(req.result, timeout=2.0)
    task.cancel()

    assert result["text"] == "output"
    assert result["tokens_generated"] == 1


async def test_requests_batched_within_window(eng):
    """Requests arriving within the batch window are processed in one forward pass."""
    eng.timer_s = 0.2
    batch_sizes = []

    def capture(batch):
        batch_sizes.append(len(batch))
        return [[EOS_ID]] * len(batch)

    eng.run_inference = capture

    task = asyncio.create_task(eng.async_loop())
    req1 = InferenceRequest(prompt="a", max_tokens=1)
    req2 = InferenceRequest(prompt="b", max_tokens=1)
    await eng.request_queue.put(req1)
    await eng.request_queue.put(req2)

    await asyncio.wait_for(asyncio.gather(req1.result, req2.result), timeout=2.0)
    task.cancel()

    assert batch_sizes == [2]


async def test_flush_at_max_batch_size(eng):
    """Batch flushes when max_batch_size is reached without waiting for the timeout."""
    eng.max_batch_size = 2
    eng.timer_s = 10.0  # long timeout — must not be reached

    eng.run_inference = lambda batch: [[EOS_ID]] * len(batch)

    task = asyncio.create_task(eng.async_loop())
    t_start = asyncio.get_event_loop().time()
    req1 = InferenceRequest(prompt="a", max_tokens=1)
    req2 = InferenceRequest(prompt="b", max_tokens=1)
    await eng.request_queue.put(req1)
    await eng.request_queue.put(req2)

    await asyncio.wait_for(req1.result, timeout=2.0)
    elapsed = asyncio.get_event_loop().time() - t_start
    task.cancel()

    assert elapsed < 1.0
