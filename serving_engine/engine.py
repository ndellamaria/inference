from transformers import AutoTokenizer, AutoModelForCausalLM
import time
import torch 
import asyncio
from dataclasses import dataclass, field

@dataclass 
class InferenceRequest: 
	prompt: str
	max_tokens: int 
	result: asyncio.Future = field(default_factory=asyncio.Future)

class Engine: 

	def __init__(self): 
		model_name = "gpt2" # 124M params, ~500MB, runs on CPU
        
        # tokenizer to translate from words to integers (encoding). Has vocab 
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Download weight tensors, cached. Checkpoints weights.
		self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)

        # TODO: choose hardware to run on?? 

        # Switch from training to inference 
        # Disable dropout 
		self.model.eval()

		self.request_queue = asyncio.Queue()

	def run_inference(self, prompt: str, max_tokens: int): 
		input_ids = self.tokenizer.encode(prompt, return_tensors="pt")

		# no prior tokens
		past_key_values = None
		# to store generated text
		generated = []
		# time to first token
		ttft = None
		t_start = time.perf_counter()


		current_input = input_ids 

		# TODO understand this
		for step in range(max_tokens): 
			with torch.no_grad(): 
				outputs = self.model(
					input_ids = current_input, 
					past_key_values = past_key_values,
					use_cache = True
				)

			if step == 0: 
				# calculate time to first token
				ttft = time.perf_counter() - t_start 
			
			logits = outputs.logits # shape?? [1, seq_lenth, vocab]
			past_key_values = outputs.past_key_values 

			next_token_id = logits[0,-1,:].argmax().item() # greedy take next token
			generated.append(next_token_id)

			if next_token_id == self.tokenizer.eos_token_id: 
				break 

			current_input = torch.tensor([[next_token_id]])
		
		t_end = time.perf_counter()
		total_latency = t_end - t_start 

		tokens_per_sec = len(generated) / (t_end - (t_start + ttft)) if len(generated) > 1 else 0

		return {
			"text": self.tokenizer.decode(generated,skip_special_tokens=True),
			"tokens_generated": len(generated),
			"ttft_ms": ttft * 1000,
			"total_latency_ms": total_latency * 1000,
			"tokens_per_s": tokens_per_sec
		}

	async def async_loop(self): 
		while True: 
			request = await self.request_queue.get()
			try: 
				loop = asyncio.get_running_loop()
				result = await loop.run_in_executor(None, self.run_inference,request.prompt, request.max_tokens)
				request.result.set_result(result)
			except Exception as e: 
				request.result.set_exception(e)
			finally: 
				self.request_queue.task_done()

		



		









