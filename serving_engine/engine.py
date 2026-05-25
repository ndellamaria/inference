import threading
from transformers import AutoTokenizer, AutoModelForCausalLM
import time
import torch
import asyncio
from dataclasses import dataclass, field

@dataclass
class InferenceRequest:
	prompt: str
	max_tokens: int
	# Future lets the API handler await the result without blocking the event loop
	result: asyncio.Future = field(default_factory=asyncio.Future)

class Engine:

	_BATCH_WAIT_S = 5
	_MAX_BATCH_SIZE = 50  # max number of requests in a batch before forcing a flush

	def __init__(self):
		model_name = "gpt2"  # 124M params, ~500MB, runs on CPU

		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)

		# TODO: set device (cpu / cuda / mps) and move model: self.model.to(self.device)

		# switch from training to inference mode — disables dropout
		self.model.eval()

		# GPT-2 has no pad token - EOS is the standard workaround
		self.tokenizer.pad_token = self.tokenizer.eos_token

		self.max_batch_size = self._MAX_BATCH_SIZE

		self.request_queue = asyncio.Queue()
		self.buffer = []

		self.timer_s = self._BATCH_WAIT_S

	def run_inference(self, batch):
		# Runs a single batched forward pass over all requests currently in self.buffer.

		max_len = 0
		max_max_tokens = 0
		inputs = []
		for req in batch:
			# input_ids is Tensor type
			input_ids = self.tokenizer.encode(req.prompt, return_tensors="pt")
			max_len = max(max_len, input_ids.shape[1])
			max_max_tokens = max(max_max_tokens, req.max_tokens)
			inputs.append(input_ids)  # list of [1, seq_len_i] tensors

		# Left-pad each sequence to max_len and build the attention mask.
		padded_inputs = []
		attention_masks = []
		total_padding = 0 
		for tensor in inputs:  
			padding_len = max_len - tensor.shape[1]
			total_padding += padding_len
			pad = torch.full((1, padding_len), self.tokenizer.pad_token_id)
			padded = torch.cat([pad, tensor], dim=1)           # [1, max_len]
			mask = torch.cat([
				torch.zeros(1, padding_len),
				torch.ones(1, tensor.shape[1])
			], dim=1)                                              # [1, max_len], dtype float
			padded_inputs.append(padded)
			attention_masks.append(mask)

		# Stack into batch tensors: [B, max_len]
		input_tensor = torch.cat(padded_inputs, dim=0).long()
		attention_tensor = torch.cat(attention_masks, dim=0).long()

		# B * max_len
		total_tokens = input_tensor.shape[0] * input_tensor.shape[1]

		generated = [[] for _ in range(len(batch))]
		finished  = [False for _ in range(len(batch))]

		past_key_values = None
		# t_start = time.perf_counter()

		# step 0: current_input is the full padded prompt [B, max_len]
		# step 1+: current_input is just the new token [B, 1]; KV cache carries prior context
		current_input = input_tensor
		current_mask  = attention_tensor

		# decode loop
		for _ in range(max_max_tokens):
			with torch.no_grad():
				outputs = self.model(
					input_ids      = current_input,  
					attention_mask = current_mask,    
					past_key_values = past_key_values,
					# cache stores key/value tensors from prior steps so attention
					# only runs on the new token each decode step, not the full sequence
					use_cache = True
				)

			# if step == 0:
			# 	ttft = time.perf_counter() - t_start

			logits = outputs.logits              # [B, seq_len, vocab_size]
			past_key_values = outputs.past_key_values

			# greedy decode: pick highest-probability token for each sequence in the batch
			new_tokens = logits[:, -1, :].argmax(dim=-1)  # [B]

			for i, tok in enumerate(new_tokens.tolist()):
				# input i reached eos during earlier iteration, no need to continue to append to generated
				if finished[i]:
					continue
				generated[i].append(tok)

				if tok == self.tokenizer.eos_token_id or len(generated[i]) >= batch[i].max_tokens:
					finished[i] = True

			if all(finished):
				break

			# advance input to only the new tokens; mask grows by one real-token column
			current_input = new_tokens.unsqueeze(1)                           # [B, 1]
			current_mask  = torch.cat([current_mask, torch.ones(len(batch), 1).long()], dim=1)

		padding_waste = (total_padding / total_tokens) * 100
		print(f"Total padding waste percent: {padding_waste}%")
		return generated

	async def async_loop(self):
		while True:
			request = await self.request_queue.get()
			self.buffer.append(request)

			deadline = asyncio.get_event_loop().time() + self.timer_s

			while len(self.buffer) < self.max_batch_size:
				remaining = deadline - asyncio.get_running_loop().time()
				if remaining <= 0: 
					break
				try: 
					req = await asyncio.wait_for(self.request_queue.get(), timeout=remaining)
					self.buffer.append(req)
				except asyncio.TimeoutError: 
					break

			batch = self.buffer[:]; self.buffer = []

			try:
				generated_results = await self._flush(batch)
			except Exception as e:
				for req in batch:
					if not req.result.done():
						req.result.set_exception(e)
			else:
				for i, req in enumerate(batch):
					text = self.tokenizer.decode(generated_results[i], skip_special_tokens=True)
					req.result.set_result(
						{
							"text": text,
							"tokens_generated": len(generated_results[i])
							# TODO: ttft and total time per request
						}
					)

	async def _flush(self, batch):

		loop = asyncio.get_running_loop()

		return await loop.run_in_executor(None, self.run_inference, batch)