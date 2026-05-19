
# fastAPI

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel
from engine import Engine, InferenceRequest

engine = Engine()
request_queue = engine.request_queue


async def worker_loop():
	await engine.async_loop()


@asynccontextmanager
async def lifespan(app: FastAPI):
	task = asyncio.create_task(worker_loop())
	yield
	task.cancel()
	try:
		await task
	except asyncio.CancelledError:
		pass


app = FastAPI(lifespan=lifespan)


class CompletionsRequest(BaseModel):
	prompt: str
	max_tokens: int


class CompletionsResponse(BaseModel):
	completion: str


@app.post("/v1/completions")
async def create_completion(request: CompletionsRequest) -> CompletionsResponse:
	inference_req = InferenceRequest(request.prompt, request.max_tokens)
	await request_queue.put(inference_req)
	result = await inference_req.result
	return result

@app.get("/health")
async def health_check(): 
	return {"status": "ok"}

@app.get("/status")
async def status(): 
	return {"status": "ready", "queue_size": {request_queue.qsize()}}
